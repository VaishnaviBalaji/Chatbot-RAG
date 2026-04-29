from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.retrieval.generator import answer

app = FastAPI(title="Chatbot RAG API")


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 3


class AnswerResponse(BaseModel):
    query: str
    answer: str
    retrieved_chunks: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    result = answer(request.question, top_k=request.top_k)
    return result
