from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Query
from app.services.embeddings_service import LLM_API_URL, LLM_MODEL, save_text_embeddings, query_course_embeddings
from app.services.pdf_extractor import extract_text_from_pdf
from app.db.mongo import delete_embeddings_by_course
from deepeval import evaluate
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams, LLMTestCase
from deepeval.models import DeepEvalBaseLLM
from deepeval.metrics.g_eval import Rubric
import requests

router = APIRouter(prefix="/embeddings", tags=["Embeddings"])


class CustomOllamaLLM(DeepEvalBaseLLM):
    def __init__(self, model: str, api_url: str):
        self.model = model
        self.api_url = api_url

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        response = requests.post(
            self.api_url,
            json={"model": self.model, "prompt": prompt, "stream": False}
        )
        if response.status_code == 200:
            return response.json().get("response", "")
        else:
            raise Exception(f"Ollama API error: {response.status_code} - {response.text}")

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self):
        return self.model


def evaluate_model_response(question: str, answer: str):
    """
    Avalia a resposta do modelo usando métrica de coerência/relevância.
    Retorna score e feedback textual.
    """
    try:
        if not isinstance(answer, str):
            answer = str(answer)

        evaluator_model = CustomOllamaLLM(model="gpt-oss:20b", api_url=LLM_API_URL)

        coherence_metric = GEval(
            name="Avaliação de Resposta",
            criteria=(
                "Avalie a qualidade da resposta em relação à pergunta. "
                "Considere clareza, relevância, completude e coerência. "
                "Penalize respostas vagas, incoerentes ou com erros factuais."
            ),
            model=evaluator_model,
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
            ],
            rubric=[
                Rubric(score_range=(0, 2), expected_outcome="Resposta incorreta, confusa ou incoerente."),
                Rubric(score_range=(3, 5), expected_outcome="Resposta parcialmente correta, mas com falhas."),
                Rubric(score_range=(6, 8), expected_outcome="Resposta coerente e útil, mas com pequenas imprecisões."),
                Rubric(score_range=(9, 10), expected_outcome="Resposta excelente, clara e totalmente correta."),
            ],
            threshold=0.8,
            verbose_mode=False,
        )

        test_case = LLMTestCase(
            input=question,
            actual_output=answer,
            expected_output="Resposta didática e tecnicamente correta sobre o tema em Python."
        )

        result = evaluate(test_cases=[test_case], metrics=[coherence_metric])

        if result and len(result) > 0 and len(result[0].metrics_data) > 0:
            metric_data = result[0].metrics_data[0]
            result_data = {
                "score": metric_data.score,
                "evaluation_name": coherence_metric.name,
                "feedback": metric_data.reason
            }
        else:
            result_data = {
                "score": None,
                "evaluation_name": coherence_metric.name,
                "feedback": "Sem feedback disponível."
            }

        return result_data

    except Exception as e:
        raise Exception(f"Erro ao avaliar resposta: {e}")

@router.post("/upload")
async def upload_pdf_and_embed(
    file: UploadFile = File(...),
    course_id: str = Form(...)
):
    try:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="O arquivo deve ser um PDF.")

        file_bytes = await file.read()
        extracted_text = extract_text_from_pdf(file_bytes)

        if not extracted_text.strip():
            raise HTTPException(status_code=400, detail="Nenhum texto encontrado no PDF.")

        metadata = {"course_id": course_id, "filename": file.filename}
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
    try:
        result = delete_embeddings_by_course(course_id)
        if result["deleted_count"] == 0:
            return {"status": "ok", "message": "Nenhum embedding encontrado para este course_id."}
        return {"status": "ok", "deleted_count": result["deleted_count"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/query")
async def query_with_rag(
    question: str = Query(..., description="Pergunta a ser feita ao modelo com RAG."),
    course_id: str = Query(..., description="ID do curso para busca vetorial."),
    k: int = Query(3, description="Número de chunks relevantes.")
):
    try:
        answer = query_course_embeddings(course_id, question, k)
        if not isinstance(answer, str):
            answer = str(answer)

        evaluation = evaluate_model_response(question, answer)

        return {
            "status": "ok",
            "mode": "rag",
            "course_id": course_id,
            "answer": answer,
            "evaluation": evaluation
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/query/model-only")
async def query_model_only(
    question: str = Query(..., description="Pergunta a ser enviada ao modelo local.")
):
    try:
        prompt = f"""
        Você é um assistente educacional.
        Responda à seguinte pergunta de forma clara e objetiva.

        Pergunta: {question}
        """

        response = requests.post(
            LLM_API_URL,
            json={"model": LLM_MODEL, "prompt": prompt, "stream": False}
        )
        response.raise_for_status()
        data = response.json()
        answer = str(data.get("response", "")).strip()

        evaluation = evaluate_model_response(question, answer)

        return {
            "status": "ok",
            "mode": "model-only",
            "model": LLM_MODEL,
            "answer": answer,
            "evaluation": evaluation
        }

    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=500, detail=f"Erro de conexão com o Ollama: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
