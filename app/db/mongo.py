import os
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("MONGO_DB", "ai_courses")

try:
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    collection = db["embeddings"]
    client.admin.command("ping")  
    print("Conexão com MongoDB Atlas realizada com sucesso")
except Exception as e:
    print(f"Erro de conexão: {e}")

def insert_embedding(text: str, vector: list, metadata: dict = None):
    """Insere texto e embedding no MongoDB"""
    doc = {
        "text": text,
        "embedding": vector,
        "metadata": metadata or {}
    }
    collection.insert_one(doc)
    return {"status": "ok"}
