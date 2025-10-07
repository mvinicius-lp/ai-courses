from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.services.embeddings_service import save_text_embedding

router = APIRouter(prefix="/embeddings", tags=["Embeddings"])

class EmbeddingRequest(BaseModel):
    text: str
    metadata: dict = None

class EmbeddingResponse(BaseModel):
    status: str

@router.post("/", response_model=EmbeddingResponse)
async def create_embedding(request: EmbeddingRequest):
    try:
        result = save_text_embedding(request.text, request.metadata)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
