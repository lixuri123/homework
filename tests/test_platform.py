"""End-to-end tests: data gate, KPI invariants, three routes, refusals."""
import json
import sqlite3

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.common import CLEANED, CURATED, DB_PATH, RESULTS
from src.rag import rag_answer, run_rag_eval
from src.router import classify_intent, run_router_eval
from src.safe_query import answer_question

client = TestClient(app)


def test_cleaned_primary_keys_unique():
    for name, pk in [("customers", "customer_id"), ("orders", "order_id"),
                     ("order_items", "order_item_id"), ("returns", "return_id")]:
        df = pd.read_csv(CLEANED / f"{name}.csv")
        assert df[pk].is_unique, name


def test_foreign_keys_and_no_empty_orders():
    orders = pd.read_csv(CLEANED / "orders.csv")
    items = pd.read_csv(CLEANED / "order_items.csv")
    customers = pd.read_csv(CLEANED / "customers.csv")
    assert orders.customer_id.isin(customers.customer_id).all()
    assert items.order_id.isin(orders.order_id).all()
    assert orders.order_id.isin(items.order_id).all()


def test_kpi_invariants():
    monthly = pd.read_csv(CURATED / "monthly_kpis.csv")
    assert (abs(monthly.net_revenue
                - (monthly.sales_revenue - monthly.refund_amount)) < 0.01).all()
    assert (abs(monthly.gross_profit - (monthly.sales_revenue
                - monthly.sales_cost - monthly.refund_amount)) < 0.01).all()


def test_independent_sql_matches_kpi_summary():
    kpi = json.loads((RESULTS / "kpi_summary.json").read_text(encoding="utf-8"))
    with sqlite3.connect(DB_PATH) as conn:
        sales, refund, orders = conn.execute(
            "SELECT SUM(sales_revenue), SUM(refund_amount), COUNT(DISTINCT order_id) "
            "FROM fact_orders WHERE status='completed' AND year_month LIKE '2025%'"
        ).fetchone()
    assert abs(sales - kpi["2025"]["sales_revenue"]) < 0.01
    assert abs(sales - refund - kpi["2025"]["net_revenue"]) < 0.01
    assert orders == kpi["2025"]["completed_order_count"]


def test_sql_route_with_sources():
    r = answer_question("2025年12月销售额是多少")
    assert r["sources"] == ["fact_orders"]
    assert r["evidence"]["template_id"] == "monthly_kpi"
    assert r["evidence"]["rows"][0]["completed_orders"] > 0


def test_unregistered_sql_refused():
    r = answer_question("把所有客户手机号列出来")
    assert r["sources"] == [] and r["evidence"]["refused"] is True


def test_rag_route_and_refusal():
    r = rag_answer("数码配件保修多久")
    assert r["sources"] and "12个月" in r["answer"]
    r2 = rag_answer("量子计算机的退相干时间是多少")
    assert r2["sources"] == [] and r2["evidence"]["refused"] is True


def test_rag_eval_metrics_recomputable():
    summary = run_rag_eval()
    df = pd.read_csv(RESULTS / "rag_predictions.csv")
    assert abs(df.hit_at_3.mean()
               - summary["hybrid_title_boost"]["recall_at_3"]) < 1e-3


def test_router_accuracy_and_priority():
    assert classify_intent("经营分析报告应如何区分事实和假设") == "rag"
    summary = run_router_eval()
    assert summary["accuracy"] >= 0.9


def test_forecast_time_split_and_baseline():
    summary = json.loads((RESULTS / "forecast_summary.json").read_text(encoding="utf-8"))
    assert summary["test_period"] == ["2025-10", "2025-11", "2025-12"]
    assert summary["train_period"][1] < summary["test_period"][0]
    assert summary["ridge"]["mape"] > 0 and summary["naive_lag1"]["mape"] > 0


def test_api_health_and_three_routes():
    assert client.get("/health").json() == {"status": "ok"}
    for query, intent in [("2025年12月销售额是多少", "sql"),
                          ("数码配件保修多久", "rag"),
                          ("分析各品类毛利率变化趋势", "agent")]:
        resp = client.post("/chat", json={"query": query})
        assert resp.status_code == 200
        body = resp.json()
        assert body["intent"] == intent
        assert body["sources"] and "execution_time_ms" in body


def test_api_empty_query_422():
    assert client.post("/chat", json={"query": ""}).status_code == 422


def test_agent_evidence_chain():
    resp = client.post("/chat", json={"query": "分析各品类毛利率变化趋势"})
    evidence = resp.json()["evidence"]
    assert evidence["change_table"] and evidence["chart"].endswith(".png")
