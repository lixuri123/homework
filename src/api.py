"""Service layer: unified FastAPI /chat with intent, sources and evidence."""
import time

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .agent import run_agent
from .rag import rag_answer
from .router import classify_intent
from .safe_query import answer_question

app = FastAPI(title="Enterprise Intelligent Data Platform")


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest):
    started = time.perf_counter()
    intent = classify_intent(request.query)
    if intent == "sql":
        result = answer_question(request.query)
    elif intent == "rag":
        result = rag_answer(request.query)
    else:
        result = run_agent(request.query)
    return {"answer": result["answer"], "intent": intent,
            "sources": result["sources"], "evidence": result["evidence"],
            "execution_time_ms": int((time.perf_counter() - started) * 1000)}
