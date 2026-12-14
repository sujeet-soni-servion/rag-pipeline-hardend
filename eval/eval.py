# py -m eval.eval --model llama3.2 --judge llama3.2 --top_k 3

import argparse, json, os, re
from dotenv import load_dotenv
load_dotenv()
from app import rag, llm

DATA = os.path.join(os.path.dirname(__file__), "golden_dataset.json")
UPLOAD_DIR=os.getenv("UPLOAD_DIR")


def judge(model, prompt):
    out = llm.chat(model, [{"role": "user", "content": prompt}])
    m = re.search(r"\{.*?\}", out, re.S)
    try:
        j = json.loads(m.group(0))
        return max(0.0, min(1.0, float(j["score"]))), str(j.get("reason", ""))
    except Exception:
        return 0.0, f"unparseable judge output: {out[:80]}"


def faithfulness(model, answer, context):
    return judge(model, f"""Check whether every answer in the ANSWER is supported by the CONTEXT.
Score = supported answers / total answers (0 to 1). Reply ONLY JSON: {{"score": <0-1>, "reason": "<short>"}}
CONTEXT:\n{context}\n\nANSWER:\n{answer}""")


def relevancy(model, question, answer):
    return judge(model, f"""Rate how directly the ANSWER addresses the QUESTION (1 = fully answers, 0 = off-topic or "I don't know").
Reply ONLY JSON: {{"score": <0-1>, "reason": "<short>"}}
QUESTION: {question}\n\nANSWER:\n{answer}""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.2", help="answer model: llama3.2|llama3.2")
    ap.add_argument("--judge", default="llama3.2", help="judge model for faithfulness/relevancy")
    ap.add_argument("--top_k", type=int, default=4)
    a = ap.parse_args()

    for f in os.listdir(UPLOAD_DIR):
        if f.lower().endswith((".pdf", ".txt")):
            rag.ingest(os.path.join(UPLOAD_DIR, f))

    rows = []
    for g in json.load(open(DATA, encoding="utf-8")):
        hits = rag.retrieve(g["question"], a.top_k)
        texts = [h["text"].lower() for h in hits]
        ev = [e.lower() for e in g["evidence"]]
        precision = sum(any(e in t for e in ev) for t in texts) / len(texts)   # relevant chunks / retrieved
        recall = sum(any(e in t for t in texts) for e in ev) / len(ev)         # evidence found / needed
        answer = llm.chat(a.model, rag.build_prompt(g["question"], hits))
        ctx = "\n".join(h["text"] for h in hits)
        faith, faith_why = faithfulness(a.judge, answer, ctx)
        rel, rel_why = relevancy(a.judge, g["question"], answer)
        rows.append({"id": g["id"], "question": g["question"], "expected_answer": g["expected_answer"],
                     "expected_source": g["expected_source"], "answer": answer,
                     "retrieved_sources": [f'{h["source"]} p{h["page"]}' for h in hits],
                     "precision": precision, "recall": recall, "faithfulness": faith,
                     "relevancy": rel, "faith_reason": faith_why, "rel_reason": rel_why})
        print(f'Q{g["id"]:>2} P={precision:.2f} R={recall:.2f} F={faith:.2f} Rel={rel:.2f}  {g["question"]}')

    avg = {k: sum(r[k] for r in rows) / len(rows) for k in ("precision", "recall", "faithfulness", "relevancy")}
    json.dump({"config": vars(a), "averages": avg, "results": rows}, open("eval_results.json", "w"), indent=2)
    write_report(a, avg, rows)
    print("\nAverages:", {k: round(v, 2) for k, v in avg.items()}, "\nSaved eval_results.json, eval_report.md")


def write_report(a, avg, rows):
    L = [f"# RAG Evaluation Report", f"Answer model: `{a.model}` | Judge: `{a.judge}` | top_k={a.top_k} | "
         f"chunk={os.getenv('CHUNK_WORDS', 60)} words | embeddings={llm.EMBED_PROVIDER}", "",
         "## Averages", "| Precision | Recall | Faithfulness | Relevancy |", "|---|---|---|---|",
         f"| {avg['precision']:.2f} | {avg['recall']:.2f} | {avg['faithfulness']:.2f} | {avg['relevancy']:.2f} |", "",
         "## Per-question results", "| # | Question | Expected | Answer | P | R | F | Rel |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ans = r["answer"].replace("\n", " ")[:120]
        L.append(f"| {r['id']} | {r['question']} | {r['expected_answer']} | {ans} | {r['precision']:.2f} | "
                 f"{r['recall']:.2f} | {r['faithfulness']:.2f} | {r['relevancy']:.2f} |")
    L += ["", "## Observations"]
    weak_r = [r["id"] for r in rows if r["recall"] < 1]
    weak_p = [r["id"] for r in rows if r["precision"] < 0.5]
    weak_f = [r["id"] for r in rows if r["faithfulness"] < 0.7]
    weak_rel = [r["id"] for r in rows if r["relevancy"] < 0.7]
    L += [f"- Questions with missing evidence (recall < 1): {weak_r or 'none'}",
          f"- Questions with noisy retrieval (precision < 0.5): {weak_p or 'none'}",
          f"- Low faithfulness (< 0.7): {weak_f or 'none'}",
          f"- Low relevancy (< 0.7): {weak_rel or 'none'}", "", "## Recommendations"]
    if avg["recall"] < 0.9: L.append("- Low recall: raise top_k, increase chunk overlap, or use a dedicated embedding model (e.g. nomic-embed-text / text-embedding-3-small).")
    if avg["precision"] < 0.5: L.append("- Low precision: lower top_k, use smaller chunks, add a re-ranker or metadata filters.")
    if avg["faithfulness"] < 0.8: L.append("- Low faithfulness: tighten the system prompt, lower temperature, or use a stronger answer model.")
    if avg["relevancy"] < 0.8: L.append("- Low relevancy: rewrite/expand the query before retrieval and check chunks are not splitting facts.")
    L.append("- Re-run this script after every change (chunking, model, prompt) and compare against the previous eval_results.json.")
    open("eval_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
