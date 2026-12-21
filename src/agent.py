"""Agent layer: Planner -> Executor (whitelisted tools) -> Reporter.

The agent never executes arbitrary SQL/Python. Each step records the tool,
its input, the source table and the key result, so the final report is an
evidence chain rather than a black-box answer.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .common import CURATED, RESULTS

plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

ALLOWED_TOOLS = {"query_topic_table", "compute_change", "build_report"}
TOPIC_TABLES = {"monthly_category_sales", "monthly_kpis", "return_reason_summary",
                "inventory_risk", "monthly_region_sales"}


def query_topic_table(name):
    if name not in TOPIC_TABLES:
        raise ValueError(f"表 {name} 不在白名单内")
    return pd.read_csv(CURATED / f"{name}.csv")


def margin_trend_task():
    steps = [{"step": 1, "tool": "planner",
              "detail": "任务=品类毛利率趋势；证据=monthly_category_sales逐月毛利率；"
                        "输出=端点变化表+逐月图+边界"}]
    cat = query_topic_table("monthly_category_sales")
    steps.append({"step": 2, "tool": "query_topic_table",
                  "detail": f"monthly_category_sales 共{len(cat)}行"})
    pivot = cat.pivot(index="year_month", columns="category", values="gross_margin") * 100
    months2025 = [m for m in pivot.index if m.startswith("2025")]
    change = (pivot.loc[months2025[-1]] - pivot.loc[months2025[0]]).sort_values()
    change_df = change.rename("margin_change_pp").reset_index()
    change_df.to_csv(RESULTS / "agent_margin_changes.csv", index=False)
    steps.append({"step": 3, "tool": "compute_change",
                  "detail": f"{months2025[0]}->{months2025[-1]} 端点变化(百分点): "
                            + ", ".join(f"{r.category} {r.margin_change_pp:+.2f}"
                                        for r in change_df.itertuples())})
    fig, ax = plt.subplots(figsize=(10, 4))
    for col in pivot.columns:
        ax.plot(pivot.index, pivot[col], marker="o", label=col)
    ax.set_title("各品类逐月毛利率(%)"); ax.legend(ncol=3, fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right"); fig.tight_layout()
    fig.savefig(RESULTS / "agent_margin_trends.png", dpi=150); plt.close(fig)
    steps.append({"step": 4, "tool": "build_report",
                  "detail": "results/agent_margin_report.md + agent_margin_trends.png"})
    worst = change_df.iloc[0]
    report = (
        "# Agent分析：品类毛利率变化\n\n"
        f"事实：2025-01到2025-12端点变化最大的是{worst.category}"
        f"（{worst.margin_change_pp:+.2f}个百分点）。\n\n"
        "证据表见 agent_margin_changes.csv，逐月走势见 agent_margin_trends.png。\n\n"
        "边界：端点差异不等于单调趋势；相关线索不等于因果证据，"
        "促销、成本与退款的贡献需另行分解验证。\n")
    (RESULTS / "agent_margin_report.md").write_text(report, encoding="utf-8")
    return {"task": "margin_trend", "steps": steps,
            "sources": ["monthly_category_sales"],
            "answer": report, "evidence": {"change_table": change_df.to_dict("records"),
                                           "chart": "results/agent_margin_trends.png"}}


def return_analysis_task():
    steps = [{"step": 1, "tool": "planner",
              "detail": "任务=退货结构；证据=monthly_kpis退货率+return_reason_summary"}]
    monthly = query_topic_table("monthly_kpis")
    reasons = query_topic_table("return_reason_summary")
    steps.append({"step": 2, "tool": "query_topic_table",
                  "detail": f"monthly_kpis {len(monthly)}行, return_reason_summary {len(reasons)}行"})
    m2025 = monthly[monthly.year_month.str.startswith("2025")]
    rate = m2025.return_orders.sum() / m2025.completed_orders.sum()
    dec = monthly[monthly.year_month == "2025-12"].iloc[0]
    nov = monthly[monthly.year_month == "2025-11"].iloc[0]
    top_reason = reasons.groupby("reason").events.sum().idxmax()
    steps.append({"step": 3, "tool": "compute_change",
                  "detail": f"2025退货订单率{rate:.2%}; 11月{nov.return_order_rate:.2%} "
                            f"12月{dec.return_order_rate:.2%}; 最多原因={top_reason}"})
    report = (
        "# Agent分析：退货结构\n\n"
        f"事实：2025年退货订单率{rate:.2%}；12月{dec.return_order_rate:.2%}，"
        f"11月{nov.return_order_rate:.2%}；退货事件最多的原因是「{top_reason}」。\n\n"
        "边界：退款按原订单月份归属；12月高于全年不等于高于11月，"
        "原因结构是描述性统计，不能直接推断质量或促销因果。\n")
    (RESULTS / "agent_return_report.md").write_text(report, encoding="utf-8")
    steps.append({"step": 4, "tool": "build_report",
                  "detail": "results/agent_return_report.md"})
    return {"task": "return_analysis", "steps": steps,
            "sources": ["monthly_kpis", "return_reason_summary"],
            "answer": report,
            "evidence": {"return_order_rate_2025": round(float(rate), 4),
                         "top_reason": top_reason}}


def run_agent(query):
    if "退货" in query:
        return return_analysis_task()
    return margin_trend_task()
