import requests
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.db.mongo import insert_embedding

OLLAMA_API_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"


def generate_embedding(text: str) -> list:
    """Gera embeddings usando o Ollama."""
    response = requests.post(
        OLLAMA_API_URL,
        json={"model": EMBED_MODEL, "prompt": text}
    )
    response.raise_for_status()
    return response.json()["embedding"]


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 100):
    """Divide o texto em chunks menores usando LangChain."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    docs = splitter.create_documents([text])
    return docs


def save_text_embeddings(text: str, metadata: dict = None) -> dict:
    """
    Divide o texto em chunks, gera embeddings para cada chunk
    e salva no MongoDB com os metadados fornecidos.
    """
    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("O texto não gerou chunks válidos.")

    total_chunks = 0
    for i, chunk in enumerate(chunks, start=1):
        chunk_content = chunk.page_content.strip()
        if not chunk_content:
            continue

        # Gera embedding do chunk
        embedding = generate_embedding(chunk_content)

        # Metadados do chunk
        chunk_metadata = {
            **(metadata or {}),
            "chunk_index": i,
            "chunk_length": len(chunk_content),
        }

        # Salva no MongoDB
        insert_embedding(chunk_content, embedding, chunk_metadata)
        total_chunks += 1

    return {"status": "ok", "chunks_processed": total_chunks}
