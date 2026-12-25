"""LLM layer: intent routing, Text-to-SQL, grounded RAG generation, Agent planning.

Uses any OpenAI-compatible chat API (DeepSeek / Qwen / OpenAI / local vLLM).
Configure via environment:
    LLM_API_KEY   (required to enable; without it the rule baseline serves)
    LLM_BASE_URL  (default https://api.deepseek.com/v1)
    LLM_MODEL     (default deepseek-chat)

Safety contract (difficulty #2/#3/#4):
- Text-to-SQL output is validated before execution: single SELECT only,
  whitelisted tables, no DDL/DML keywords, forced LIMIT, read-only connection.
  Invalid SQL is rejected, never executed.
- RAG generation only sees retrieved chunks and must cite them; below the
  retrieval threshold the system refuses before calling the LLM.
- Agent planning picks from whitelisted tools only; no generated code runs.
- Every LLM call is counted (tokens + latency) in the response evidence so
  cost is observable; identical questions hit an in-process cache.
"""
import hashlib
import os
import re
import sqlite3
import time

import requests

from .common import DB_PATH

LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")

_cache = {}
_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
          "cache_hits": 0}

SCHEMA = """
fact_orders(order_id, customer_id, order_date, year_month, channel, region,
  sales_revenue, sales_cost, status, refund_amount, net_revenue, has_return)
  -- status: completed/cancelled/processing; 完成订单 status='completed'
fact_order_items(order_item_id, order_id, product_id, customer_id, order_date,
  year_month, channel, region, status, category, quantity, unit_price,
  discount_rate, sales_revenue, sales_cost)
monthly_kpis(year_month, sales_revenue, refund_amount, sales_cost,
  completed_orders, return_orders, net_revenue, gross_profit, gross_margin,
  aov, return_order_rate)
monthly_category_sales(year_month, category, sales_revenue, sales_cost,
  refund_amount, net_revenue, gross_profit, gross_margin)
monthly_region_sales(year_month, region, sales_revenue, refund_amount,
  completed_orders, net_revenue)
return_reason_summary(reason, category, events, refund_amount)
inventory_risk(snapshot_date, warehouse_id, product_id, category, on_hand,
  safety_stock, reorder_point, year_month, stockout_risk)
customers(customer_id, region, city, segment, age_band)
products(product_id, category, subcategory, brand, unit_cost, list_price)
指标口径: 净销售额=销售额-退款; 毛利率=毛利/净销售额; 客单价=净销售额/完成订单数;
退货订单率=退货订单数/完成订单数; 退款按原订单月份归属(fact_orders已处理)。
"""

ALLOWED_TABLES = {"fact_orders", "fact_order_items", "monthly_kpis",
                  "monthly_category_sales", "monthly_region_sales",
                  "return_reason_summary", "inventory_risk", "customers",
                  "products"}
FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|pragma|replace|"
    r"truncate|vacuum|reindex)\b", re.I)


def llm_available() -> bool:
    return bool(LLM_API_KEY)


def usage() -> dict:
    return dict(_usage)


def chat_completion(messages, temperature=0.0, max_tokens=800):
    key = hashlib.sha256(
        (LLM_MODEL + str(messages)).encode()).hexdigest()
    if key in _cache:
        _usage["cache_hits"] += 1
        return _cache[key]
    started = time.perf_counter()
    resp = requests.post(
        f"{LLM_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {LLM_API_KEY}"},
        json={"model": LLM_MODEL, "messages": messages,
              "temperature": temperature, "max_tokens": max_tokens},
        timeout=60)
    resp.raise_for_status()
    data = resp.json()
    text = data["choices"][0]["message"]["content"].strip()
    u = data.get("usage", {})
    _usage["calls"] += 1
    _usage["prompt_tokens"] += u.get("prompt_tokens", 0)
    _usage["completion_tokens"] += u.get("completion_tokens", 0)
    result = {"text": text,
              "latency_ms": int((time.perf_counter() - started) * 1000),
              "usage": u}
    _cache[key] = result
    return result


def classify_intent_llm(query: str) -> str:
    out = chat_completion([
        {"role": "system", "content":
         "你是企业数据分析平台的意图路由器。只输出一个词: sql / rag / agent。\n"
         "sql=查具体数值指标; rag=问制度规范流程定义; "
         "agent=趋势对比归因等需要多步分析。"},
        {"role": "user", "content": query}], max_tokens=10)
    word = out["text"].strip().lower()
    return word if word in ("sql", "rag", "agent") else "rag"


def validate_sql(sql: str) -> str:
    """Return cleaned SQL or raise ValueError. Never executes anything."""
    s = sql.strip().strip("`").strip()
    s = re.sub(r"^sql\s*", "", s, flags=re.I).rstrip(";").strip()
    if ";" in s:
        raise ValueError("只允许单条SQL")
    if not re.match(r"(?is)^select\b", s):
        raise ValueError("只允许SELECT查询")
    if FORBIDDEN.search(s):
        raise ValueError("SQL包含禁止的关键字")
    tables = {t.lower() for t in re.findall(
        r"(?i)\b(?:from|join)\s+([a-z_][a-z0-9_]*)", s)}
    bad = tables - ALLOWED_TABLES
    if bad:
        raise ValueError(f"不允许访问的表: {sorted(bad)}")
    if not re.search(r"(?i)\blimit\s+\d+", s):
        s += " LIMIT 100"
    return s


def text_to_sql(query: str) -> dict:
    out = chat_completion([
        {"role": "system", "content":
         "你是Text-to-SQL引擎。只输出一条SQLite SELECT语句,不要解释。\n"
         f"数据库Schema:\n{SCHEMA}"},
        {"role": "user", "content": query}])
    sql = validate_sql(out["text"])
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute(sql).fetchmany(100)]
    finally:
        conn.close()
    return {"answer": _summarize(query, rows), "sources": ["warehouse/retail.db"],
            "evidence": {"sql": sql, "rows": rows, "llm": True,
                         "llm_latency_ms": out["latency_ms"],
                         "llm_usage": usage()}}


def _summarize(query, rows):
    if not rows:
        return "查询无结果。"
    out = chat_completion([
        {"role": "system", "content":
         "根据查询结果用一两句中文回答问题,只使用结果中的数字,不要编造。"},
        {"role": "user", "content": f"问题:{query}\n结果:{rows[:20]}"}],
        max_tokens=300)
    return out["text"]


def rag_generate(query: str, hits: list) -> dict:
    context = "\n\n".join(
        f"[{h['doc_id']} {h['title']}] {h['text']}" for h in hits)
    out = chat_completion([
        {"role": "system", "content":
         "只根据给定文档片段回答,每条结论后标注来源编号如[D01]。"
         "片段中没有的信息必须回答'知识库中没有找到足够证据',禁止拼凑。"},
        {"role": "user", "content": f"文档片段:\n{context}\n\n问题:{query}"}])
    return {"answer": out["text"],
            "sources": [h["doc_id"] for h in hits],
            "evidence": {"hits": [{"doc_id": h["doc_id"], "title": h["title"],
                                   "score": h["score"]} for h in hits],
                         "llm": True, "llm_latency_ms": out["latency_ms"],
                         "llm_usage": usage()}}


AGENT_TOOLS = ["margin_trend_task", "return_analysis_task"]


def agent_plan(query: str) -> str:
    out = chat_completion([
        {"role": "system", "content":
         "你是数据分析智能体的规划器。只能从白名单工具中选一个,只输出工具名:\n"
         "margin_trend_task=品类毛利率趋势与变化分析\n"
         "return_analysis_task=退货原因与退货率分析"},
        {"role": "user", "content": query}], max_tokens=20)
    tool = out["text"].strip()
    return tool if tool in AGENT_TOOLS else "margin_trend_task"
