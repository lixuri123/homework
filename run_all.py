"""One-command offline reproduction: pipeline -> evals -> agent -> forecast."""
import json

from src.agent import margin_trend_task, return_analysis_task
from src.forecast import run_forecast
from src.pipeline import run_pipeline
from src.rag import run_rag_eval
from src.router import run_router_eval
from src.safe_query import run_reference_answers

if __name__ == "__main__":
    summary = run_pipeline()
    run_reference_answers()
    rag = run_rag_eval()
    router = run_router_eval()
    margin_trend_task()
    return_analysis_task()
    forecast = run_forecast()
    print(json.dumps({
        "cleaned_rows": summary["cleaned_rows"],
        "kpi_2025": summary["kpis"]["2025"],
        "rag_hybrid": rag["hybrid_title_boost"],
        "router_accuracy": router["accuracy"],
        "forecast_ridge_mape": forecast["ridge"]["mape"],
        "forecast_naive_mape": forecast["naive_lag1"]["mape"],
    }, ensure_ascii=False, indent=2))
