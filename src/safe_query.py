"""SQL layer: reviewed templates + bound parameters only.

Natural-language questions are matched to a whitelist of templates; anything
unregistered is refused. No model-generated SQL is ever executed.
"""
import re
import sqlite3

import pandas as pd

from .common import DB_PATH, RESULTS

TEMPLATES = {
    "monthly_kpi": (
        "SELECT ROUND(SUM(sales_revenue),2) AS sales_revenue, "
        "ROUND(SUM(refund_amount),2) AS refund_amount, "
        "ROUND(SUM(sales_revenue)-SUM(refund_amount),2) AS net_revenue, "
        "COUNT(DISTINCT order_id) AS completed_orders, "
        "ROUND(SUM(sales_revenue)/COUNT(DISTINCT order_id),2) AS aov "
        "FROM fact_orders WHERE status='completed' AND year_month=?",
        ["fact_orders"]),
    "year_kpi": (
        "SELECT ROUND(SUM(sales_revenue),2) AS sales_revenue, "
        "ROUND(SUM(sales_revenue)-SUM(refund_amount),2) AS net_revenue, "
        "ROUND((SUM(sales_revenue)-SUM(sales_cost)-SUM(refund_amount))"
        "/(SUM(sales_revenue)-SUM(refund_amount)),4) AS gross_margin, "
        "COUNT(DISTINCT order_id) AS completed_orders, "
        "ROUND(SUM(sales_revenue)/COUNT(DISTINCT order_id),2) AS aov, "
        "ROUND(SUM(has_return)*1.0/COUNT(DISTINCT order_id),4) AS return_order_rate "
        "FROM fact_orders WHERE status='completed' AND year_month LIKE ?",
        ["fact_orders"]),
    "category_net": (
        "SELECT category, ROUND(SUM(net_revenue),2) AS net_revenue, "
        "ROUND(SUM(gross_profit)/(SUM(sales_revenue)-SUM(refund_amount)),4) AS gross_margin "
        "FROM monthly_category_sales WHERE year_month LIKE ? "
        "GROUP BY category ORDER BY net_revenue DESC",
        ["monthly_category_sales"]),
    "region_net": (
        "SELECT region, ROUND(SUM(net_revenue),2) AS net_revenue, "
        "SUM(completed_orders) AS completed_orders FROM monthly_region_sales "
        "WHERE year_month LIKE ? GROUP BY region ORDER BY net_revenue DESC",
        ["monthly_region_sales"]),
    "channel_sales": (
        "SELECT channel, ROUND(SUM(sales_revenue),2) AS sales_revenue, "
        "ROUND(SUM(net_revenue),2) AS net_revenue, COUNT(DISTINCT order_id) AS orders "
        "FROM fact_orders WHERE status='completed' AND year_month LIKE ? "
        "GROUP BY channel ORDER BY net_revenue DESC",
        ["fact_orders"]),
    "return_reasons": (
        "SELECT reason, SUM(events) AS events, ROUND(SUM(refund_amount),2) AS refund_amount "
        "FROM return_reason_summary GROUP BY reason ORDER BY events DESC",
        ["return_reason_summary"]),
    "inventory_risk": (
        "SELECT COUNT(DISTINCT product_id) AS risk_products FROM inventory_risk "
        "WHERE year_month=? AND stockout_risk=1",
        ["inventory_risk"]),
    "top_products": (
        "SELECT product_id, category, ROUND(SUM(sales_revenue),2) AS sales_revenue "
        "FROM fact_order_items WHERE status='completed' AND year_month LIKE ? "
        "GROUP BY product_id, category ORDER BY sales_revenue DESC LIMIT ?",
        ["fact_order_items"]),
}


def run_template(template_id, params):
    sql, sources = TEMPLATES[template_id]
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(sql, conn, params=params)
    return df, sql, sources


def _month(query):
    m = re.search(r"(20\d{2})年\s*(\d{1,2})月", query)
    return f"{m.group(1)}-{int(m.group(2)):02d}" if m else None


def _year(query):
    m = re.search(r"(20\d{2})年", query)
    return m.group(1) if m else "2025"


def answer_question(query):
    month, year = _month(query), _year(query)
    if "低于安全库存" in query or "库存风险" in query:
        tid, params = "inventory_risk", [month or "2025-12"]
    elif "退货原因" in query:
        tid, params = "return_reasons", []
    elif "品类" in query and ("排名" in query or "净销售额" in query):
        tid, params = "category_net", [f"{year}%"]
    elif "区域" in query and "最高" in query:
        tid, params = "region_net", [f"{year}%"]
    elif "渠道" in query:
        tid, params = "channel_sales", [f"{year}%"]
    elif "产品" in query and ("最好" in query or "最高" in query or "top" in query.lower()):
        tid, params = "top_products", [f"{year}%", 5]
    elif month and any(k in query for k in ["销售额", "订单", "客单价", "净销售"]):
        tid, params = "monthly_kpi", [month]
    elif any(k in query for k in ["销售额", "毛利率", "客单价", "退货率", "净销售"]):
        tid, params = "year_kpi", [f"{year}%"]
    else:
        return {"answer": "该问题未注册为安全查询模板，已拒绝执行任意SQL。",
                "sources": [], "evidence": {"refused": True, "template_id": None}}
    df, sql, sources = run_template(tid, params)
    return {"answer": df.to_string(index=False), "sources": sources,
            "evidence": {"refused": False, "template_id": tid, "sql": sql,
                         "params": [str(p) for p in params],
                         "rows": df.to_dict("records")}}


REFERENCE_QUESTIONS = [
    ("SQL01", "2025年12月销售额是多少"),
    ("SQL02", "2025年哪个区域净销售额最高"),
    ("SQL03", "2025年各品类净销售额排名"),
    ("SQL04", "2025年退货原因有哪些各多少次"),
    ("SQL05", "2025年客单价是多少"),
    ("SQL06", "2025年12月有多少产品低于安全库存"),
    ("SQL07", "2025年各渠道销售额是多少"),
    ("SQL08", "2025年11月完成订单数是多少"),
]


def run_reference_answers():
    rows = []
    for qid, question in REFERENCE_QUESTIONS:
        result = answer_question(question)
        rows.append({"query_id": qid, "question": question,
                     "template_id": result["evidence"]["template_id"],
                     "sources": ",".join(result["sources"]),
                     "answer": result["answer"]})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "reference_answers.csv", index=False)
    return df
