"""Service layer: unified FastAPI /chat with intent, sources and evidence.

With LLM_API_KEY configured, the LLM layer (src/llm.py) does intent routing,
Text-to-SQL (validated, read-only), grounded RAG generation and Agent tool
planning. Without a key, the deterministic rule baseline serves the same
interface, so the platform always runs; evidence.llm says which path ran.
"""
import time

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import llm
from .agent import margin_trend_task, return_analysis_task, run_agent
from .rag import REFUSAL_THRESHOLD, get_index, rag_answer
from .router import classify_intent
from .safe_query import answer_question

app = FastAPI(title="Enterprise Intelligent Data Platform")


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok", "llm_enabled": llm.llm_available(),
            "llm_model": llm.LLM_MODEL if llm.llm_available() else None,
            "llm_usage": llm.usage()}


@app.post("/chat")
def chat(request: ChatRequest):
    started = time.perf_counter()
    query = request.query
    if llm.llm_available():
        intent = llm.classify_intent_llm(query)
        try:
            if intent == "sql":
                result = llm.text_to_sql(query)
            elif intent == "rag":
                hits = get_index().search(query, top_k=3, hybrid=True)
                if not hits or hits[0]["score"] < REFUSAL_THRESHOLD:
                    result = rag_answer(query)  # refuse before LLM call
                else:
                    result = llm.rag_generate(query, hits)
            else:
                tool = llm.agent_plan(query)
                result = (return_analysis_task()
                          if tool == "return_analysis_task"
                          else margin_trend_task())
                result["evidence"]["llm"] = True
                result["evidence"]["planned_tool"] = tool
        except Exception as exc:  # LLM/SQL failure -> rule baseline, disclosed
            result = _rule_path(query, intent)
            result["evidence"]["llm_error"] = str(exc)
            result["evidence"]["fallback"] = "rule_baseline"
    else:
        intent = classify_intent(query)
        result = _rule_path(query, intent)
        result["evidence"]["llm"] = False
    return {"answer": result["answer"], "intent": intent,
            "sources": result["sources"], "evidence": result["evidence"],
            "execution_time_ms": int((time.perf_counter() - started) * 1000)}


def _rule_path(query, intent):
    if intent == "sql":
        return answer_question(query)
    if intent == "rag":
        return rag_answer(query)
    return run_agent(query)
