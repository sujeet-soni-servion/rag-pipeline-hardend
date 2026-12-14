from pypdf import PdfReader
import os

import chromadb

from app.chunking import STRATEGIES
from . import llm

DEFAULT_STRATEGY = os.getenv("CHUNK_STRATEGY", "recursive")
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", 0.6))   # cosine distance; hits farther than this are "irrelevant"
NO_ANSWER_TEXT = "I couldn't find this in the provided documents."


client=chromadb.PersistentClient(path="./chroma_db")

def collection(strategy: str):
    return client.get_or_create_collection(f"docs_{llm.EMBED_PROVIDER}_{strategy}", metadata={"hnsw:space": "cosine"})

col=collection(strategy="recursive")



def _pages(path:str):
    if path.lower().endswith(".pdf"):
        for n, page in enumerate(PdfReader(path).pages, 1):
            yield n, page.extract_text() or ""
    else:
        yield 1, open(path, encoding="utf-8").read()

def ingest(path:str, strategy:str) -> int:
    name=os.path.basename(path)

    doc_type=name.rsplit(".", 1)[-1].lower()
    ids, docs, metas= [], [], []
    for page_no, text in _pages(path):
        for j, chunk in enumerate(STRATEGIES[strategy](text)):
            ids.append(f"{name}-{page_no}-c{j}")
            docs.append(chunk)
            metas.append({ "source": name, "page": page_no, "doc_type": doc_type, "strategy": strategy})
    if docs:
        col.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=llm.embed(docs))
    return len(docs)

def retrieve(query:str, top_k:int=3):
    resp=col.query(query_embeddings=llm.embed(query), n_results=top_k)
    return [{"text": d, "source": m["source"], "page": m["page"], "distance": dist}
            for d, m, dist in zip(resp["documents"][0], resp["metadatas"][0], resp["distances"][0])]

def build_prompt(question:str, hits:list[dict]) -> list[dict]:
    context= "\n\n".join(f"[{i}], ({h["source"]}, page {h["page"]}\n{h["text"]})"
                        for i, h in enumerate(hits, 1))
    system=("Answer ONLY from the numbered context. Cite sources like [1], [2]. "
              "If the answer is not in the context, say \"I don't know based on the provided documents.\"")
    return [{ "role": "system", "content": system},
            { "role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]

def ask(question:str, model:str, top_k:int):
    hits=retrieve(question, top_k)
    answer=llm.chat(model, build_prompt(question, hits))
    return {
        "question": question,
        "model": model,
        "answer":  answer,
        "sources": [{ "ref": i, "source": h["source"], "page": h["page"], "snippet": h["text"][:200]}
                    for i, h in enumerate(hits, 1)]
    }
