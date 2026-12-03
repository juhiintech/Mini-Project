"""Exploratory Data Analysis (EDA) and RFM behavioral feature computation."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level transactional KPIs from a cleaned transaction DataFrame."""
    total_customers = int(df["CustomerID"].nunique())
    total_transactions = int(df["InvoiceNo"].nunique())
    total_line_items = int(len(df))
    total_revenue = float(df["TotalAmount"].sum())
    avg_purchase_value = total_revenue / total_transactions if total_transactions > 0 else 0.0
    avg_purchase_frequency = total_transactions / total_customers if total_customers > 0 else 0.0
    avg_customer_revenue = total_revenue / total_customers if total_customers > 0 else 0.0

    orders_per_customer = df.groupby("CustomerID")["InvoiceNo"].nunique()
    repeat_customers = int((orders_per_customer > 1).sum())
    repeat_rate = (repeat_customers / total_customers * 100.0) if total_customers > 0 else 0.0

    min_date = df["InvoiceDate"].min()
    max_date = df["InvoiceDate"].max()
    date_span_days = int((max_date - min_date).days)

    return {
        "total_customers": total_customers,
        "total_transactions": total_transactions,
        "total_line_items": total_line_items,
        "total_revenue": round(total_revenue, 2),
        "avg_purchase_value": round(avg_purchase_value, 2),
        "avg_purchase_frequency": round(avg_purchase_frequency, 2),
        "avg_customer_revenue": round(avg_customer_revenue, 2),
        "repeat_customers": repeat_customers,
        "repeat_rate": round(repeat_rate, 2),
        "date_min": min_date.strftime("%Y-%m-%d"),
        "date_max": max_date.strftime("%Y-%m-%d"),
        "date_span_days": date_span_days,
    }


def compute_monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate revenue, unique orders, active customers, and AOV by calendar month."""
    temp = df.copy()
    temp["YearMonth"] = temp["InvoiceDate"].dt.to_period("M").astype(str)
    monthly = (
        temp.groupby("YearMonth", as_index=False)
        .agg(
            Revenue=("TotalAmount", "sum"),
            Transactions=("InvoiceNo", "nunique"),
            ActiveCustomers=("CustomerID", "nunique"),
            UnitsSold=("Quantity", "sum"),
        )
        .sort_values("YearMonth")
        .reset_index(drop=True)
    )
    monthly["AvgOrderValue"] = (monthly["Revenue"] / monthly["Transactions"].replace(0, np.nan)).fillna(0.0)
    return monthly


def compute_yearly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate revenue, unique orders, active customers, and AOV by calendar year."""
    temp = df.copy()
    temp["Year"] = temp["InvoiceDate"].dt.year.astype(str)
    yearly = (
        temp.groupby("Year", as_index=False)
        .agg(
            Revenue=("TotalAmount", "sum"),
            Transactions=("InvoiceNo", "nunique"),
            ActiveCustomers=("CustomerID", "nunique"),
            UnitsSold=("Quantity", "sum"),
        )
        .sort_values("Year")
        .reset_index(drop=True)
    )
    yearly["AvgOrderValue"] = (yearly["Revenue"] / yearly["Transactions"].replace(0, np.nan)).fillna(0.0)
    return yearly


def _safe_qcut_score(series: pd.Series, q: int = 4, reverse: bool = False) -> pd.Series:
    """Compute quantile scores (1..q) robustly even when ties or small sample sizes exist."""
    n_unique = series.nunique(dropna=True)
    if len(series) < q or n_unique < 2:
        return pd.Series(np.full(len(series), max(1, q // 2), dtype=int), index=series.index)

    ranked = series.rank(method="first")
    effective_q = min(q, n_unique)
    labels = list(range(effective_q, 0, -1)) if reverse else list(range(1, effective_q + 1))
    try:
        binned = pd.qcut(ranked, q=effective_q, labels=labels)
        return binned.astype(int)
    except ValueError:
        return pd.Series(np.full(len(series), max(1, q // 2), dtype=int), index=series.index)


def _assign_rfm_tier(row: pd.Series) -> str:
    """Assign an intuitive behavioral RFM tier from R, F, and M scores (1-4 scale)."""
    r, f, m = int(row["R_Score"]), int(row["F_Score"]), int(row["M_Score"])
    if r >= 4 and f >= 4 and m >= 3:
        return "Champions"
    if r >= 3 and f >= 3 and m >= 3:
        return "Loyal Customers"
    if r >= 3 and f <= 2:
        return "Potential Loyalists"
    if r <= 2 and (f >= 3 or m >= 3):
        return "At Risk"
    if r == 2 and f <= 2:
        return "Need Attention"
    return "Hibernating"


def compute_rfm_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute customer-level RFM and behavioral metrics across the entire transaction history.

    Metrics produced:
    - Recency: days since last purchase relative to (max_date + 1 day)
    - Frequency: count of unique invoices/orders
    - MonetaryValue: total customer spend
    - AverageOrderValue: MonetaryValue / Frequency
    - CustomerTenure: days since first purchase
    - PurchaseFrequency: Frequency / CustomerTenure (orders per day)
    - TotalTransactions: total line items purchased
    - AvgDaysBetweenPurchases: mean inter-purchase interval in days
    """
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    agg_spec: dict[str, tuple[str, Any]] = {
        "LastPurchase": ("InvoiceDate", "max"),
        "FirstPurchase": ("InvoiceDate", "min"),
        "Frequency": ("InvoiceNo", "nunique"),
        "TotalTransactions": ("InvoiceNo", "count"),
        "MonetaryValue": ("TotalAmount", "sum"),
        "TotalQuantity": ("Quantity", "sum"),
    }
    if "CustomerAge" in df.columns:
        agg_spec["CustomerAge"] = ("CustomerAge", "median")
    if "Gender" in df.columns:
        agg_spec["Gender"] = ("Gender", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown")
    if "ProductCategory" in df.columns:
        agg_spec["UniqueCategories"] = ("ProductCategory", "nunique")
        agg_spec["FavoriteCategory"] = (
            "ProductCategory",
            lambda s: s.mode().iloc[0] if not s.mode().empty else "Uncategorized",
        )

    rfm = df.groupby("CustomerID", as_index=False).agg(**agg_spec)

    rfm["Recency"] = (snapshot_date - rfm["LastPurchase"]).dt.days.astype(float)
    rfm["CustomerTenure"] = (snapshot_date - rfm["FirstPurchase"]).dt.days.clip(lower=1).astype(float)
    rfm["AverageOrderValue"] = (rfm["MonetaryValue"] / rfm["Frequency"].replace(0, np.nan)).fillna(0.0)
    rfm["PurchaseFrequency"] = rfm["Frequency"] / rfm["CustomerTenure"]
    rfm["PurchaseFrequencyMonthly"] = rfm["PurchaseFrequency"] * 30.0

    active_span = (rfm["LastPurchase"] - rfm["FirstPurchase"]).dt.days.astype(float)
    rfm["AvgDaysBetweenPurchases"] = np.where(
        rfm["Frequency"] > 1,
        active_span / np.maximum(rfm["Frequency"] - 1, 1),
        rfm["CustomerTenure"],
    )

    rfm["R_Score"] = _safe_qcut_score(rfm["Recency"], q=4, reverse=True)
    rfm["F_Score"] = _safe_qcut_score(rfm["Frequency"], q=4, reverse=False)
    rfm["M_Score"] = _safe_qcut_score(rfm["MonetaryValue"], q=4, reverse=False)
    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
    rfm["RFM_Code"] = (
        rfm["R_Score"].astype(str) + rfm["F_Score"].astype(str) + rfm["M_Score"].astype(str)
    )
    rfm["RFM_Tier"] = rfm.apply(_assign_rfm_tier, axis=1)

    rfm["MonetaryValue"] = rfm["MonetaryValue"].round(2)
    rfm["AverageOrderValue"] = rfm["AverageOrderValue"].round(2)
    rfm["AvgDaysBetweenPurchases"] = rfm["AvgDaysBetweenPurchases"].round(1)
    return rfm.sort_values("MonetaryValue", ascending=False).reset_index(drop=True)


def compute_revenue_pareto(rfm_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute cumulative customer revenue contribution curve and Pareto concentration stats."""
    sorted_df = rfm_df[["CustomerID", "MonetaryValue"]].sort_values(
        "MonetaryValue", ascending=False
    ).reset_index(drop=True)
    n_cust = len(sorted_df)
    total_rev = float(sorted_df["MonetaryValue"].sum())

    if n_cust == 0 or total_rev <= 0:
        return sorted_df, {"top_10_pct_share": 0.0, "top_20_pct_share": 0.0, "top_50_pct_share": 0.0}

    sorted_df["CustomerRank"] = np.arange(1, n_cust + 1)
    sorted_df["CustomerPct"] = sorted_df["CustomerRank"] / n_cust * 100.0
    sorted_df["CumulativeRevenue"] = sorted_df["MonetaryValue"].cumsum()
    sorted_df["CumulativeRevenuePct"] = sorted_df["CumulativeRevenue"] / total_rev * 100.0

    def _share_at(pct: float) -> float:
        idx = max(0, min(n_cust - 1, int(np.ceil(n_cust * pct)) - 1))
        return round(float(sorted_df.loc[idx, "CumulativeRevenuePct"]), 2)

    stats = {
        "top_10_pct_share": _share_at(0.10),
        "top_20_pct_share": _share_at(0.20),
        "top_50_pct_share": _share_at(0.50),
    }
    return sorted_df, stats


def compute_category_breakdown(df: pd.DataFrame) -> pd.DataFrame | None:
    """Aggregate revenue, transactions, and customer reach by ProductCategory if present."""
    if "ProductCategory" not in df.columns:
        return None
    cat_df = (
        df.groupby("ProductCategory", as_index=False)
        .agg(
            Revenue=("TotalAmount", "sum"),
            Transactions=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique"),
            UnitsSold=("Quantity", "sum"),
        )
        .sort_values("Revenue", ascending=False)
        .reset_index(drop=True)
    )
    total_rev = float(cat_df["Revenue"].sum())
    cat_df["RevenueSharePct"] = (cat_df["Revenue"] / total_rev * 100.0).round(2) if total_rev > 0 else 0.0
    return cat_df


def compute_demographic_breakdown(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute gender and age-band summaries when optional demographic fields exist."""
    result: dict[str, pd.DataFrame] = {}
    if "Gender" in df.columns:
        gender_df = (
            df.groupby("Gender", as_index=False)
            .agg(
                Customers=("CustomerID", "nunique"),
                Revenue=("TotalAmount", "sum"),
                Transactions=("InvoiceNo", "nunique"),
            )
            .sort_values("Revenue", ascending=False)
            .reset_index(drop=True)
        )
        result["gender"] = gender_df

    if "CustomerAge" in df.columns:
        cust_age = df.groupby("CustomerID", as_index=False).agg(
            Age=("CustomerAge", "median"),
            Spend=("TotalAmount", "sum"),
            Orders=("InvoiceNo", "nunique"),
        )
        bins = [0, 25, 35, 45, 55, 120]
        labels = ["18-25", "26-35", "36-45", "46-55", "56+"]
        cust_age["AgeGroup"] = pd.cut(cust_age["Age"], bins=bins, labels=labels, right=True)
        age_df = (
            cust_age.groupby("AgeGroup", as_index=False, observed=False)
            .agg(
                Customers=("CustomerID", "count"),
                Revenue=("Spend", "sum"),
                AvgSpend=("Spend", "mean"),
            )
        )
        age_df["AgeGroup"] = age_df["AgeGroup"].astype(str)
        result["age_group"] = age_df

    return result
