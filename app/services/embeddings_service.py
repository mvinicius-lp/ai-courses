import requests
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.db.mongo import insert_embedding, collection

OLLAMA_API_URL = "http://localhost:11434/api/embeddings"
LLM_API_URL = "http://localhost:11434/api/generate"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.1"  


def generate_embedding(text: str):
    """Gera embeddings usando o Ollama."""
    response = requests.post(
        OLLAMA_API_URL,
        json={"model": EMBED_MODEL, "prompt": text}
    )
    response.raise_for_status()
    return response.json()["embedding"]


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 100):
    """Divide o texto em chunks menores."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.create_documents([text])


def save_text_embeddings(text: str, metadata: dict = None):
    """Divide o texto em chunks, gera embeddings e salva cada chunk no MongoDB."""
    chunks = chunk_text(text)
    total_chunks = 0

    for i, chunk in enumerate(chunks, start=1):
        chunk_text = chunk.page_content.strip()
        if not chunk_text:
            continue

        embedding = generate_embedding(chunk_text)

        chunk_metadata = {
            **(metadata or {}),
            "chunk_index": i,
            "chunk_length": len(chunk_text),
        }

        insert_embedding(chunk_text, embedding, chunk_metadata)
        total_chunks += 1

    return {"status": "ok", "chunks_processed": total_chunks}


def cosine_similarity(vec1, vec2):
    """Calcula similaridade entre dois vetores."""
    v1, v2 = np.array(vec1), np.array(vec2)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))


def query_course_embeddings(course_id: str, question: str, k: int = 3):
    """Busca os k chunks mais relevantes para uma pergunta e gera resposta com LLM."""
    query_embedding = generate_embedding(question)

    docs = list(collection.find({"metadata.course_id": course_id}))
    if not docs:
        return {"error": f"Nenhum conteúdo encontrado para o course_id {course_id}"}

    for doc in docs:
        doc["similarity"] = cosine_similarity(query_embedding, doc["embedding"])

    top_docs = sorted(docs, key=lambda x: x["similarity"], reverse=True)[:k]

    context = "\n\n".join([d["text"] for d in top_docs])

    prompt = f"""
    Você é um assistente educacional.
    Com base no conteúdo abaixo, responda de forma clara e didática à pergunta.

    ### Contexto:
    {context}

    ### Pergunta:
    {question}

    ### Resposta:
    """
    response = requests.post(
        LLM_API_URL,
        json={"model": LLM_MODEL, "prompt": prompt, "stream": False}
    )
    response.raise_for_status()

    answer = response.json().get("response", "").strip()

    return {
        "course_id": course_id,
        "question": question,
        "answer": answer,
        "chunks_used": len(top_docs)
    }
