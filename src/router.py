"""Intent router: deterministic rules, evaluated on a labelled question set.

Priority matters: definition/policy wording (如何/口径/规则) routes to RAG even
when the question also contains 分析, which is the classic rule-order trap.
"""
import json

import pandas as pd

from .common import EVALUATION, RESULTS

RAG_HINTS = ["保修", "退货政策", "申请退货", "审批", "口径", "规则", "规范",
             "如何区分", "是什么", "为什么不能", "限制", "要求是什么", "区别",
             "可以执行", "谁可以", "材料", "上限"]
AGENT_HINTS = ["分析", "趋势", "对比", "复盘", "为什么下降", "上升的原因",
               "生成报告", "结构和", "关系"]
SQL_HINTS = ["多少", "排名", "最高", "各渠道", "各品类", "客单价", "毛利率是",
             "低于安全库存", "订单数"]


def classify_intent(query: str) -> str:
    if any(h in query for h in RAG_HINTS):
        return "rag"
    if any(h in query for h in AGENT_HINTS):
        return "agent"
    if any(h in query for h in SQL_HINTS):
        return "sql"
    return "rag"  # safe default: retrieval with refusal beats arbitrary SQL


def run_router_eval():
    queries = pd.read_csv(EVALUATION / "intent_queries.csv")
    queries["predicted"] = queries.question.map(classify_intent)
    queries["correct"] = (queries.predicted == queries.intent).astype(int)
    queries.to_csv(RESULTS / "router_predictions.csv", index=False)
    confusion = pd.crosstab(queries.intent, queries.predicted).to_dict()
    summary = {"queries": len(queries),
               "accuracy": round(queries.correct.mean(), 4),
               "errors": queries[queries.correct == 0].to_dict("records"),
               "confusion": {k: {kk: int(vv) for kk, vv in v.items()}
                             for k, v in confusion.items()},
               "boundary": "28条人工设计问题上的规则基线，不代表开放域准确率"}
    (RESULTS / "router_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
