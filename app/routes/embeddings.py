from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from app.services.embeddings_service import save_text_embeddings
from app.services.pdf_extractor import extract_text_from_pdf
from app.db.mongo import delete_embeddings_by_course

router = APIRouter(prefix="/embeddings", tags=["Embeddings"])


@router.post("/upload")
async def upload_pdf_and_embed(
    file: UploadFile = File(...),
    course_id: str = Form(...)
):
    """
    Faz upload de um PDF, extrai o texto, divide em chunks,
    gera embeddings e armazena no MongoDB com metadados do curso.
    """
    try:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="O arquivo deve ser um PDF.")

        file_bytes = await file.read()
        extracted_text = extract_text_from_pdf(file_bytes)

        if not extracted_text.strip():
            raise HTTPException(status_code=400, detail="Nenhum texto encontrado no PDF.")

        metadata = {
            "course_id": course_id,
            "filename": file.filename
        }

        result = save_text_embeddings(extracted_text, metadata)

        return {
            "status": "ok",
            "course_id": course_id,
            "file": file.filename,
            "chunks_stored": result["chunks_processed"]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/delete/{course_id}")
async def delete_course_embeddings(course_id: str):
    """
    Remove todos os embeddings de um curso específico pelo course_id.
    """
    try:
        result = delete_embeddings_by_course(course_id)
        if result["deleted_count"] == 0:
            return {"status": "ok", "message": "Nenhum embedding encontrado para este course_id."}
        return {"status": "ok", "deleted_count": result["deleted_count"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
