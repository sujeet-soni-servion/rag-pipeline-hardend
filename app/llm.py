import os
import requests


OLLAMA_URL=os.getenv("OLLAMA_URL", "https://localhost:11434/v1")
EMBED_MODEL=os.getenv("EMBED_PROVIDER", "ollama")
API_KEY=os.getenv("API_KEY", "ollama")
EMBED_PROVIDER=os.getenv("EMBED_PROVIDER", "ollama")

MODELS={
    "nomic-embed-text": ("ollama", os.getenv("EMBED_MODEL", "nomic-embed-text")),
    "llama3.2":("ollama", os.getenv("CHAT_MODEL", "llama3.2")),
    "gemma4":("ollama", "gemma4")
}

def embed(texts: list[str]) -> list[list[float]]:
    response=requests.post(f"{OLLAMA_URL}/api/embed", timeout=300, 
                           json={"model": os.getenv("EMBED_MODEL", "nomic-embed-text"), "input": texts})
    response.raise_for_status()
    return response.json()["embeddings"]

def chat(model_key:str, messages:list[dict]) -> str:
    provider, model= MODELS[model_key]
    r=requests.post(f"{OLLAMA_URL}/api/chat", timeout=600, json={"model": model, "messages": messages, "stream": False,
                        "options": {"temperature": 0}})
    r.raise_for_status()
    return r.json()["message"]["content"]
    
