from fastapi import FastAPI
from app.routes import home
from app.routes import home, embeddings

app = FastAPI(
    title="Meu Trabalho de Conclusão de Curso",
    version="1.0.0"
)

app.include_router(home.router)
app.include_router(embeddings.router)


@app.get("/health")
async def health_check():
    return {"status": "ok"}
