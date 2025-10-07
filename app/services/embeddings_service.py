import requests
from app.db.mongo import insert_embedding

OLLAMA_API_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"

def generate_embedding(text: str):
    """Gera embeddings usando o Ollama"""
    response = requests.post(
        OLLAMA_API_URL,
        json={"model": EMBED_MODEL, "prompt": text}
    )
    response.raise_for_status()
    return response.json()["embedding"]

def save_text_embedding(text: str, metadata: dict = None):
    """Gera e salva embeddings no MongoDB"""
    embedding = generate_embedding(text)
    return insert_embedding(text, embedding, metadata)
