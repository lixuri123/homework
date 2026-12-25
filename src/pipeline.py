"""Data layer: Raw -> Cleaned (with quarantine) -> Curated + SQLite warehouse.

Cleaning philosophy: never silently drop a bad row. Every removed record is
written to data/quarantine/ with a `quarantine_reason`, and every rule hit is
counted in results/data_quality_report.csv so the report can cite it.
"""
import json
import sqlite3

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .common import (CLEANED, CURATED, DB_PATH, ORDER_STATUSES, QUARANTINE,
                     RAW, REGIONS, RESULTS, ensure_dirs)

plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False


class Cleaner:
    def __init__(self):
        self.rules = []          # (rule_id, table, description, hit_rows)
        self.quarantine = {}     # table -> list[DataFrame]

    def record(self, rule_id, table, desc, bad: pd.DataFrame):
        self.rules.append({"rule_id": rule_id, "table": table,
                           "description": desc, "hit_rows": int(len(bad))})
        if len(bad):
            q = bad.copy()
            q["quarantine_reason"] = f"{rule_id}: {desc}"
            self.quarantine.setdefault(table, []).append(q)

    def dedup(self, df, table, pk):
        dup = df[df.duplicated(pk, keep="first")]
        prefix={"customers":"C","products":"P","orders":"O","order_items":"I","returns":"R","inventory_daily":"V","customer_feedback":"F","marketing_campaigns":"M","crm_customers":"M"}[table]
        self.record(f"{prefix}01", table, f"主键 {pk} 重复，保留首次出现", dup)
        return df.drop_duplicates(pk, keep="first")

    def warn(self, df, table, rule_id, desc, mask):
        """Count rows matching a soft rule but keep them (new categories in
        on-site data must not silently vanish from the metrics)."""
        self.rules.append({"rule_id": rule_id, "table": table,
                           "description": desc + "（保留，仅报告）",
                           "hit_rows": int(mask.fillna(False).sum())})
        return df

    def reject(self, df, table, rule_id, desc, mask):
        bad = df[mask.fillna(True)]
        self.record(rule_id, table, desc, bad)
        return df[~mask.fillna(True)]

    def flush(self):
        for table, parts in self.quarantine.items():
            pd.concat(parts, ignore_index=True).to_csv(
                QUARANTINE / f"{table}.csv", index=False)
        report = pd.DataFrame(self.rules)
        report.to_csv(RESULTS / "data_quality_report.csv", index=False)
        return report


# Semantic layer: physical column names from different sources (MySQL / CRM /
# Excel exports) mapped to the platform's canonical business fields. This is
# difficulty #1 (schema alignment) implemented as an explicit alias table so
# on-site data with renamed columns still loads; unknown required columns
# fail loudly with the missing names instead of crashing deep in cleaning.
COLUMN_ALIASES = {
    "customers": {"cust_id": "customer_id", "客户编号": "customer_id",
                  "area": "region", "区域": "region", "城市": "city"},
    "products": {"prod_id": "product_id", "产品编号": "product_id",
                 "品类": "category", "成本价": "unit_cost",
                 "标价": "list_price", "售价": "list_price"},
    "orders": {"oid": "order_id", "订单编号": "order_id",
               "cust_id": "customer_id", "客户编号": "customer_id",
               "order_amount": "amount", "total_spent": "amount",
               "消费金额": "amount", "下单日期": "order_date",
               "订单状态": "status", "区域": "region", "渠道": "channel"},
    "order_items": {"item_id": "order_item_id", "明细编号": "order_item_id",
                    "oid": "order_id", "订单编号": "order_id",
                    "prod_id": "product_id", "产品编号": "product_id",
                    "qty": "quantity", "数量": "quantity",
                    "price": "unit_price", "单价": "unit_price",
                    "discount": "discount_rate", "折扣率": "discount_rate"},
    "returns": {"退货编号": "return_id", "退款金额": "refund_amount",
                "退货日期": "return_date", "数量": "quantity"},
    "inventory_daily": {"库存": "on_hand", "安全库存": "safety_stock"},
    "customer_feedback": {"评分": "rating"},
    "marketing_campaigns": {"预算": "budget"},
    "crm_customers": {"cust_id": "customer_id", "客户编号": "customer_id",
                      "total_spent": "amount", "消费金额": "amount"},
}

REQUIRED_COLUMNS = {
    "customers": ["customer_id", "region"],
    "products": ["product_id", "category", "unit_cost", "list_price"],
    "orders": ["order_id", "customer_id", "order_date", "region", "status"],
    "order_items": ["order_item_id", "order_id", "product_id", "quantity",
                    "unit_price", "discount_rate"],
    "returns": ["return_id", "order_item_id", "order_id", "return_date",
                "quantity", "refund_amount"],
    "inventory_daily": ["snapshot_date", "warehouse_id", "product_id",
                        "on_hand"],
    "customer_feedback": ["feedback_id", "rating"],
    "marketing_campaigns": ["campaign_id"],
    "crm_customers": ["customer_id"],
}

# Order status synonyms seen in other systems -> canonical status.
STATUS_ALIASES = {"已完成": "completed", "完成": "completed", "done": "completed",
                  "已取消": "cancelled", "取消": "cancelled",
                  "canceled": "cancelled", "处理中": "processing",
                  "pending": "processing"}


def _align_schema(name, df):
    aliases = COLUMN_ALIASES.get(name, {})
    rename = {c: aliases[c] for c in df.columns
              if c in aliases and aliases[c] not in df.columns}
    df = df.rename(columns=rename)
    missing = [c for c in REQUIRED_COLUMNS[name] if c not in df.columns]
    if missing:
        raise ValueError(
            f"表 {name} 缺少必需字段 {missing}；现有字段 {list(df.columns)}。"
            f"请在 src/pipeline.py 的 COLUMN_ALIASES 中补充字段映射。")
    return df


def load_raw():
    tables = {}
    for name in ["customers", "products", "orders", "order_items", "returns",
                 "inventory_daily", "customer_feedback", "marketing_campaigns"]:
        path = RAW / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"缺少原始数据文件 {path}；请把现场数据按同名文件放入 data/raw/")
        tables[name] = _align_schema(name, pd.read_csv(path))
    crm_path = RAW / "crm_customers.json"
    if not crm_path.exists():
        raise FileNotFoundError(f"缺少原始数据文件 {crm_path}")
    crm = json.loads(crm_path.read_text(encoding="utf-8"))
    items = crm["items"] if isinstance(crm, dict) else crm
    tables["crm_customers"] = _align_schema("crm_customers",
                                            pd.DataFrame(items))
    if "status" in tables["orders"].columns:
        tables["orders"]["status"] = tables["orders"]["status"].replace(
            STATUS_ALIASES)
    return tables


def clean(t):
    c = Cleaner()
    raw_counts = {k: len(v) for k, v in t.items()}

    customers = c.dedup(t["customers"], "customers", "customer_id")
    customers = c.warn(customers, "customers", "C02", "区域不在六大区字典内",
                       ~customers.region.isin(REGIONS))

    products = c.dedup(t["products"], "products", "product_id")
    products = c.reject(products, "products", "P02", "成本或标价非正",
                        (products.unit_cost <= 0) | (products.list_price <= 0))

    orders = t["orders"].copy()
    orders["order_date_parsed"] = pd.to_datetime(orders.order_date, errors="coerce")
    orders = c.reject(orders, "orders", "O02", "订单日期不可解析",
                      orders.order_date_parsed.isna())
    orders = c.reject(orders, "orders", "O03", "客户外键缺失或不存在",
                      ~orders.customer_id.isin(customers.customer_id))
    orders = c.warn(orders, "orders", "O04", "区域不在六大区字典内",
                    ~orders.region.isin(REGIONS))
    orders = c.warn(orders, "orders", "O05", "订单状态不在字典内（非completed不计入完成订单）",
                    ~orders.status.isin(ORDER_STATUSES))
    orders = c.dedup(orders, "orders", "order_id")

    items = t["order_items"].copy()
    items = c.reject(items, "order_items", "I02", "数量非正", items.quantity <= 0)
    items = c.reject(items, "order_items", "I03", "单价非正", items.unit_price <= 0)
    items = c.reject(items, "order_items", "I04", "折扣率超出[0,1]",
                     (items.discount_rate < 0) | (items.discount_rate > 1))
    items = c.warn(items, "order_items", "I07", "折扣率超过0.30（大促销，保留）",
                   items.discount_rate > 0.30)
    items = c.reject(items, "order_items", "I05", "产品外键不存在",
                     ~items.product_id.isin(products.product_id))
    items = c.reject(items, "order_items", "I06", "订单外键不存在（订单已被隔离）",
                     ~items.order_id.isin(orders.order_id))
    items = c.dedup(items, "order_items", "order_item_id")

    # Orders left without any valid line item cannot enter the fact table.
    orders = c.reject(orders, "orders", "O06", "无有效订单明细",
                      ~orders.order_id.isin(items.order_id))
    orders["order_date"] = orders.order_date_parsed.dt.strftime("%Y-%m-%d")
    orders = orders.drop(columns=["order_date_parsed"])

    returns = t["returns"].copy()
    returns["return_date_parsed"] = pd.to_datetime(returns.return_date, errors="coerce")
    order_dates = orders.set_index("order_id").order_date
    returns["order_date_ref"] = returns.order_id.map(order_dates)
    returns = c.reject(returns, "returns", "R02", "退货明细外键不存在",
                       ~returns.order_item_id.isin(items.order_item_id))
    returns = c.reject(returns, "returns", "R03", "退货日期早于订单日期或不可解析",
                       returns.return_date_parsed.isna()
                       | (returns.return_date < returns.order_date_ref))
    returns = c.reject(returns, "returns", "R04", "退款金额为负或数量非正",
                       (returns.refund_amount < 0) | (returns.quantity <= 0))
    returns = c.dedup(returns, "returns", "return_id")
    returns = returns.drop(columns=["return_date_parsed", "order_date_ref"])

    inventory = c.dedup(t["inventory_daily"], "inventory_daily",
                        ["snapshot_date", "warehouse_id", "product_id"])
    inventory = c.reject(inventory, "inventory_daily", "V02", "库存为负或产品不存在",
                         (inventory.on_hand < 0)
                         | ~inventory.product_id.isin(products.product_id))

    feedback = c.dedup(t["customer_feedback"], "customer_feedback", "feedback_id")
    feedback = c.reject(feedback, "customer_feedback", "F02", "评分超出[1,5]",
                        ~feedback.rating.between(1, 5))

    campaigns = c.dedup(t["marketing_campaigns"], "marketing_campaigns", "campaign_id")
    crm = c.dedup(t["crm_customers"], "crm_customers", "customer_id")
    crm = c.reject(crm, "crm_customers", "M02", "CRM客户外键不存在",
                   ~crm.customer_id.isin(customers.customer_id))

    cleaned = {"customers": customers, "products": products, "orders": orders,
               "order_items": items, "returns": returns, "inventory_daily": inventory,
               "customer_feedback": feedback, "marketing_campaigns": campaigns,
               "crm_customers": crm}
    report = c.flush()
    summary = {
        "raw_rows": raw_counts,
        "cleaned_rows": {k: int(len(v)) for k, v in cleaned.items()},
        "rule_hit_rows_raw": int(report.hit_rows.sum()),
        "note": "按规则计数，同一记录可命中多条规则，不等于唯一异常记录数",
    }
    return cleaned, summary


def build_curated(cl):
    orders, items, products, returns = (cl["orders"], cl["order_items"],
                                        cl["products"], cl["returns"])
    fact_items = items.merge(
        orders[["order_id", "customer_id", "order_date", "channel", "region", "status"]],
        on="order_id").merge(products[["product_id", "category"]], on="product_id")
    fact_items["year_month"] = fact_items.order_date.str[:7]
    fact_items["sales_revenue"] = (fact_items.quantity * fact_items.unit_price
                                   * (1 - fact_items.discount_rate)).round(2)
    fact_items["sales_cost"] = (fact_items.quantity
                                * fact_items.unit_cost_snapshot).round(2)

    refund_by_order = returns.groupby("order_id").refund_amount.sum().rename("refund_amount")
    return_orders = set(returns.order_id)
    completed_items = fact_items[fact_items.status == "completed"]
    fact_orders = (completed_items.groupby(
        ["order_id", "customer_id", "order_date", "year_month", "channel", "region"],
        as_index=False).agg(sales_revenue=("sales_revenue", "sum"),
                            sales_cost=("sales_cost", "sum")))
    # Keep non-completed orders too, flagged, so status filtering is auditable.
    other = orders[orders.status != "completed"].copy()
    other_items = fact_items[fact_items.status != "completed"].groupby("order_id").agg(
        sales_revenue=("sales_revenue", "sum"), sales_cost=("sales_cost", "sum"))
    other = other.join(other_items, on="order_id")
    other["year_month"] = other.order_date.str[:7]
    fact_orders = pd.concat(
        [fact_orders.assign(status="completed"),
         other[["order_id", "customer_id", "order_date", "year_month", "channel",
                "region", "sales_revenue", "sales_cost", "status"]]],
        ignore_index=True)
    fact_orders["refund_amount"] = fact_orders.order_id.map(refund_by_order).fillna(0).round(2)
    fact_orders["net_revenue"] = (fact_orders.sales_revenue
                                  - fact_orders.refund_amount).round(2)
    fact_orders["has_return"] = fact_orders.order_id.isin(return_orders).astype(int)

    comp = fact_orders[fact_orders.status == "completed"]
    monthly = comp.groupby("year_month").agg(
        sales_revenue=("sales_revenue", "sum"), refund_amount=("refund_amount", "sum"),
        sales_cost=("sales_cost", "sum"), completed_orders=("order_id", "nunique"),
        return_orders=("has_return", "sum")).reset_index()
    monthly["net_revenue"] = monthly.sales_revenue - monthly.refund_amount
    monthly["gross_profit"] = monthly.sales_revenue - monthly.sales_cost - monthly.refund_amount
    monthly["gross_margin"] = monthly.gross_profit / monthly.net_revenue
    monthly["aov"] = monthly.sales_revenue / monthly.completed_orders
    monthly["return_order_rate"] = monthly.return_orders / monthly.completed_orders

    # Category month table: refunds attributed to the original order month.
    item_refund = returns.groupby("order_item_id").refund_amount.sum().rename("refund_amount")
    ci = completed_items.copy()
    ci["refund_amount"] = ci.order_item_id.map(item_refund).fillna(0)
    monthly_cat = ci.groupby(["year_month", "category"]).agg(
        sales_revenue=("sales_revenue", "sum"), sales_cost=("sales_cost", "sum"),
        refund_amount=("refund_amount", "sum")).reset_index()
    monthly_cat["net_revenue"] = monthly_cat.sales_revenue - monthly_cat.refund_amount
    monthly_cat["gross_profit"] = (monthly_cat.sales_revenue - monthly_cat.sales_cost
                                   - monthly_cat.refund_amount)
    monthly_cat["gross_margin"] = monthly_cat.gross_profit / monthly_cat.net_revenue

    monthly_region = comp.groupby(["year_month", "region"]).agg(
        sales_revenue=("sales_revenue", "sum"), refund_amount=("refund_amount", "sum"),
        completed_orders=("order_id", "nunique")).reset_index()
    monthly_region["net_revenue"] = monthly_region.sales_revenue - monthly_region.refund_amount

    return_reason = returns.merge(products[["product_id", "category"]], on="product_id") \
        .groupby(["reason", "category"]).agg(events=("return_id", "count"),
                                             refund_amount=("refund_amount", "sum")) \
        .reset_index().sort_values("events", ascending=False)

    inv = cl["inventory_daily"].copy()
    inv["year_month"] = inv.snapshot_date.str[:7]
    inv["stockout_risk"] = (inv.on_hand < inv.safety_stock).astype(int)
    inventory_risk = inv.merge(products[["product_id", "category"]], on="product_id")

    curated = {"fact_orders": fact_orders, "fact_order_items": fact_items,
               "monthly_kpis": monthly, "monthly_category_sales": monthly_cat,
               "monthly_region_sales": monthly_region,
               "return_reason_summary": return_reason, "inventory_risk": inventory_risk}
    return curated


def kpi_summary(curated):
    comp = curated["fact_orders"]
    comp = comp[comp.status == "completed"]

    def block(df):
        sales, refund, cost = df.sales_revenue.sum(), df.refund_amount.sum(), df.sales_cost.sum()
        n = df.order_id.nunique()
        return {"sales_revenue": round(sales, 2), "refund_amount": round(refund, 2),
                "net_revenue": round(sales - refund, 2),
                "gross_profit": round(sales - cost - refund, 2),
                "gross_margin": round((sales - cost - refund) / (sales - refund), 6),
                "completed_order_count": int(n),
                "return_order_rate": round(df.has_return.sum() / n, 6),
                "aov": round(sales / n, 2)}

    cat2025 = curated["monthly_category_sales"]
    cat2025 = cat2025[cat2025.year_month.str.startswith("2025")] \
        .groupby("category").net_revenue.sum()
    reg2025 = curated["monthly_region_sales"]
    reg2025 = reg2025[reg2025.year_month.str.startswith("2025")] \
        .groupby("region").net_revenue.sum()
    dec_inv = curated["inventory_risk"]
    dec_inv = dec_inv[dec_inv.year_month == "2025-12"]
    return {
        "2025": block(comp[comp.year_month.str.startswith("2025")]),
        "2025Q4": block(comp[comp.year_month.isin(["2025-10", "2025-11", "2025-12"])]),
        "2025-12": block(comp[comp.year_month == "2025-12"]),
        "top_category_by_2025_net_revenue": {
            "category": cat2025.idxmax(), "net_revenue": round(cat2025.max(), 2)},
        "top_region_by_2025_net_revenue": {
            "region": reg2025.idxmax(), "net_revenue": round(reg2025.max(), 2)},
        "december_stockout_risk_products": int(
            dec_inv[dec_inv.stockout_risk == 1].product_id.nunique()),
        "boundary": "合成教学数据；趋势与相关关系不代表真实企业或因果结论",
    }


def make_charts(curated, quality_report):
    m = curated["monthly_kpis"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(m.year_month, m.net_revenue / 1e4, marker="o")
    ax.set_title("月度净销售额（万元）"); ax.set_ylabel("万元")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right"); fig.tight_layout()
    fig.savefig(RESULTS / "monthly_net_revenue.png", dpi=150); plt.close(fig)

    cat = curated["monthly_category_sales"]
    cat = cat[cat.year_month.str.startswith("2025")].groupby("category").agg(
        net=("net_revenue", "sum"), sales=("sales_revenue", "sum"),
        gross=("gross_profit", "sum"))
    cat["margin"] = cat.gross / cat.net * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(cat.index, cat.net / 1e4, alpha=0.7, label="净销售额(万元)")
    ax2 = ax.twinx(); ax2.plot(cat.index, cat.margin, color="crimson", marker="o",
                               label="毛利率%")
    ax.set_title("2025年各品类净销售额与毛利率"); ax.set_ylabel("净销售额(万元)"); ax2.set_ylabel("毛利率(%)"); fig.tight_layout()
    fig.savefig(RESULTS / "category_margin_2025.png", dpi=150); plt.close(fig)
    cat.reset_index().to_csv(RESULTS / "category_2025_summary.csv", index=False)

    rr = curated["return_reason_summary"].groupby("reason").events.sum() \
        .sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(rr.index, rr.values); ax.set_title("退货原因分布（事件数）")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right"); fig.tight_layout()
    fig.savefig(RESULTS / "return_reason_pareto.png", dpi=150); plt.close(fig)

    hits = quality_report.groupby("table").hit_rows.sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(hits.index, hits.values); ax.set_title("清洗规则命中行数（按表）")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right"); fig.tight_layout()
    fig.savefig(RESULTS / "data_quality_hits.png", dpi=150); plt.close(fig)


def run_pipeline():
    ensure_dirs()
    cleaned, summary = clean(load_raw())
    for name, df in cleaned.items():
        df.to_csv(CLEANED / f"{name}.csv", index=False)
    curated = build_curated(cleaned)
    for name, df in curated.items():
        df.to_csv(CURATED / f"{name}.csv", index=False)
    if DB_PATH.exists():
        DB_PATH.unlink()
    with sqlite3.connect(DB_PATH) as conn:
        for name, df in {**cleaned, **curated}.items():
            df.to_sql(name, conn, index=False)
    kpis = kpi_summary(curated)
    summary["kpis"] = kpis
    (RESULTS / "kpi_summary.json").write_text(
        json.dumps(kpis, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "cleaning_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    make_charts(curated, pd.read_csv(RESULTS / "data_quality_report.csv"))
    return summary


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), ensure_ascii=False, indent=2))
