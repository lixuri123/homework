"""Sales forecast: time split only, naive Lag-1 baseline, closed-form Ridge.

Features use strictly past months (lag/rolling shifted), so the test window
2025-10..12 never leaks into training.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import CURATED, RESULTS

plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False


def build_features():
    cat = pd.read_csv(CURATED / "monthly_category_sales.csv")
    cat = cat.sort_values(["category", "year_month"]).copy()
    for lag in (1, 2, 3):
        cat[f"lag{lag}"] = cat.groupby("category").net_revenue.shift(lag)
    cat["rolling3"] = cat.groupby("category").net_revenue.transform(
        lambda s: s.shift(1).rolling(3).mean())
    month = cat.year_month.str[-2:].astype(int)
    cat["month_sin"] = np.sin(2 * np.pi * month / 12)
    cat["month_cos"] = np.cos(2 * np.pi * month / 12)
    cat["time_index"] = cat.groupby("category").cumcount()
    cat = pd.get_dummies(cat, columns=["category"], prefix="cat")
    return cat.dropna().copy()


def ridge_fit(X, y, alpha=0.8):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    Xs = np.column_stack([np.ones(len(Xs)), Xs])
    penalty = alpha * np.eye(Xs.shape[1]); penalty[0, 0] = 0
    w = np.linalg.solve(Xs.T @ Xs + penalty, Xs.T @ y)
    return w, mu, sd


def ridge_predict(model, X):
    w, mu, sd = model
    Xs = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    return Xs @ w


def metrics(y, pred):
    err = pred - y
    return {"mae": round(float(np.abs(err).mean()), 2),
            "rmse": round(float(np.sqrt((err ** 2).mean())), 2),
            "mape": round(float((np.abs(err) / y).mean()), 4)}


def run_forecast():
    data = build_features()
    test_months = sorted(data.year_month.unique())[-3:]
    train = data[~data.year_month.isin(test_months)]
    test = data[data.year_month.isin(test_months)]
    features = [c for c in data.columns
                if c.startswith(("lag", "rolling", "month_", "time_", "cat_"))]
    model = ridge_fit(train[features].to_numpy(float),
                      np.log1p(train.net_revenue.to_numpy(float)))
    pred = np.expm1(ridge_predict(model, test[features].to_numpy(float)))
    naive = test.lag1.to_numpy(float)
    y = test.net_revenue.to_numpy(float)
    out = test[["year_month"]].copy()
    out["actual"] = y; out["ridge_pred"] = pred.round(2); out["naive_pred"] = naive
    out.to_csv(RESULTS / "forecast_predictions.csv", index=False)
    summary = {"target": "品类月度net_revenue",
               "train_period": [train.year_month.min(), train.year_month.max()],
               "test_period": test_months, "test_rows": int(len(test)),
               "features": features, "model": "标准化 + Ridge(alpha=0.8)，目标log1p",
               "naive_lag1": metrics(y, naive), "ridge": metrics(y, pred),
               "boundary": "18个月合成数据小样本教学实验，不作生产预测承诺"}
    (RESULTS / "forecast_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    agg = out.groupby("year_month")[["actual", "ridge_pred", "naive_pred"]].sum()
    fig, ax = plt.subplots(figsize=(7, 4))
    agg.plot(marker="o", ax=ax); ax.set_title("测试期净销售额：实际 vs Ridge vs 朴素Lag-1")
    fig.tight_layout(); fig.savefig(RESULTS / "forecast_test_comparison.png", dpi=150)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_forecast(), ensure_ascii=False, indent=2))
