from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, File, UploadFile, HTTPException
import os
from pydantic import BaseModel

from . import rag, llm

UPLOAD_DIR=os.getenv("UPLOAD_DIR")
INGEST_DIR=os.getenv("INGEST_DIR")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(INGEST_DIR, exist_ok=True)

app=FastAPI(title="RAG Quality Evaluation")

class AskQuestion(BaseModel):
    question: str
    model: str = "llama3.2"
    top_k: int = 3

@app.post("/upload")
def upload_docs(file: UploadFile=File(...)):
    file_path=os.path.join(UPLOAD_DIR, os.path.basename(file.filename))
    
    with open(file_path, "wb") as f:
        f.write(file.file.read())
        
    return {
        "message": "Document uplaoded successfully",
        "chunks": rag.ingest(file_path)
    }

@app.post("/upload-folder")
def upload_folder():
    return {
        f: rag.ingest(os.path.join(INGEST_DIR, f))
            for f in os.listdir(INGEST_DIR) if f.lower().endswith((".pdf", ".txt"))
    }

@app.get("/retrieve")
def retrieve(query:str, top_k:int=3):
    return rag.retrieve(query, top_k)

@app.post("/ask")
def ask(req:AskQuestion):
    if not req.model in llm.MODELS:
        raise HTTPException(400, f"model should be one of {list(llm.MODELS)}")
    return rag.ask(req.question, req.model, req.top_k)
