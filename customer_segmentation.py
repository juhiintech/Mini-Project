"""Customer segmentation using RFM behavior, P(Alive), and predicted CLV."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


SEGMENT_ORDER = [
    "High Value Customers",
    "Medium Value Customers",
    "Low Value Customers",
    "At-Risk Customers",
]

SEGMENT_COLORS = {
    "High Value Customers": "#1E3A8A",
    "Medium Value Customers": "#6D28D9",
    "Low Value Customers": "#64748B",
    "At-Risk Customers": "#DC2626",
}


def compute_segmentation_thresholds(df: pd.DataFrame, clv_col: str = "Predicted_CLV_365d") -> dict[str, float]:
    """Compute cohort quantile thresholds for consistent customer segmentation."""
    if df.empty:
        return {"clv_q75": 0.0, "clv_q35": 0.0, "recency_q75": 90.0, "p_alive_cutoff": 0.45}

    clv_series = df[clv_col].astype(float)
    rec_series = df["Recency"].astype(float)
    return {
        "clv_q75": float(clv_series.quantile(0.75)),
        "clv_q35": float(clv_series.quantile(0.35)),
        "recency_q75": float(rec_series.quantile(0.75)),
        "p_alive_cutoff": 0.45,
    }


def classify_single_customer_segment(
    predicted_clv_365d: float,
    p_alive: float,
    recency_days: float,
    rfm_score: int,
    thresholds: dict[str, float],
) -> str:
    """Classify one customer into High, Medium, Low Value, or At-Risk using cohort thresholds."""
    p_cutoff = thresholds.get("p_alive_cutoff", 0.45)
    rec_q75 = thresholds.get("recency_q75", 90.0)
    clv_q75 = thresholds.get("clv_q75", 0.0)
    clv_q35 = thresholds.get("clv_q35", 0.0)

    if p_alive < p_cutoff or (recency_days > rec_q75 and p_alive < 0.65):
        return "At-Risk Customers"
    if predicted_clv_365d >= clv_q75 or (predicted_clv_365d >= clv_q35 and rfm_score >= 10):
        return "High Value Customers"
    if predicted_clv_365d >= clv_q35:
        return "Medium Value Customers"
    return "Low Value Customers"


def segment_customers(
    customer_df: pd.DataFrame, clv_col: str = "Predicted_CLV_365d"
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Classify customers into High Value, Medium Value, Low Value, and At-Risk segments
    combining RFM scores, P(Alive) retention probability, and Predicted 365-day CLV.
    """
    out = customer_df.copy()
    thresholds = compute_segmentation_thresholds(out, clv_col=clv_col)

    out["Segment"] = [
        classify_single_customer_segment(
            predicted_clv_365d=float(row.get(clv_col, 0.0)),
            p_alive=float(row.get("P_Alive", 0.5)),
            recency_days=float(row.get("Recency", 0.0)),
            rfm_score=int(row.get("RFM_Score", 6)),
            thresholds=thresholds,
        )
        for _, row in out.iterrows()
    ]
    return out, thresholds


def compute_segment_summary(segmented_df: pd.DataFrame) -> pd.DataFrame:
    """Compute customer counts, revenue shares, and behavioral averages per CLV segment."""
    if segmented_df.empty:
        return pd.DataFrame()

    summary = (
        segmented_df.groupby("Segment", as_index=False)
        .agg(
            CustomerCount=("CustomerID", "count"),
            HistoricalRevenue=("MonetaryValue", "sum"),
            TotalPredictedCLV365d=("Predicted_CLV_365d", "sum"),
            AvgPredictedCLV365d=("Predicted_CLV_365d", "mean"),
            AvgRecency=("Recency", "mean"),
            AvgFrequency=("Frequency", "mean"),
            AvgPAlive=("P_Alive", "mean"),
        )
    )

    total_customers = int(summary["CustomerCount"].sum())
    total_hist_rev = float(summary["HistoricalRevenue"].sum())
    total_pred_clv = float(summary["TotalPredictedCLV365d"].sum())

    summary["CustomerPct"] = (
        (summary["CustomerCount"] / total_customers * 100.0).round(2) if total_customers > 0 else 0.0
    )
    summary["HistoricalRevenuePct"] = (
        (summary["HistoricalRevenue"] / total_hist_rev * 100.0).round(2) if total_hist_rev > 0 else 0.0
    )
    summary["PredictedCLVPct"] = (
        (summary["TotalPredictedCLV365d"] / total_pred_clv * 100.0).round(2) if total_pred_clv > 0 else 0.0
    )

    for col in ("HistoricalRevenue", "TotalPredictedCLV365d", "AvgPredictedCLV365d"):
        summary[col] = summary[col].round(2)
    for col in ("AvgRecency", "AvgFrequency"):
        summary[col] = summary[col].round(1)
    summary["AvgPAlive"] = (summary["AvgPAlive"] * 100.0).round(1)

    order_map = {name: i for i, name in enumerate(SEGMENT_ORDER)}
    summary["_order"] = summary["Segment"].map(lambda s: order_map.get(s, 99))
    summary = summary.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    return summary


def get_segment_recommendations(
    segment_summary_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Return actionable business & marketing recommendations for every CLV segment."""
    stats_lookup: dict[str, dict[str, Any]] = {}
    if segment_summary_df is not None and not segment_summary_df.empty:
        for _, row in segment_summary_df.iterrows():
            stats_lookup[str(row["Segment"])] = row.to_dict()

    templates = [
        {
            "segment": "High Value Customers",
            "priority": "Retain & Maximize Share of Wallet",
            "color": "#1E3A8A",
            "objective": "Protect core revenue base and elevate brand advocacy.",
            "actions": [
                "Invite to VIP loyalty tier with early product launches, dedicated concierge support, and complimentary expedited shipping.",
                "Offer exclusive bundle upgrades and personalized replenishment reminders timed to their purchase cadence.",
                "Launch referral incentives rewarding advocacy among high-LTV peers rather than eroding margins with generic discounts.",
            ],
            "kpis": ["VIP Retention Rate", "Repeat Order Cadence", "Net Promoter Score (NPS)"],
        },
        {
            "segment": "Medium Value Customers",
            "priority": "Grow Basket Size & Purchase Frequency",
            "color": "#6D28D9",
            "objective": "Convert reliable repeat buyers into High Value champions.",
            "actions": [
                "Deploy personalized cross-sell and next-best-category recommendations based on historical category affinity.",
                "Introduce tiered spend thresholds (e.g., free shipping or loyalty bonus points above target AOV).",
                "Send behavior-triggered replenishment nudges slightly ahead of their average inter-purchase interval.",
            ],
            "kpis": ["Average Order Value Lift", "Upgrade Rate to High Value", "Cross-Category Adoption"],
        },
        {
            "segment": "Low Value Customers",
            "priority": "Activate & Build Purchasing Habit",
            "color": "#475569",
            "objective": "Increase second-purchase conversion cost-effectively via automated journeys.",
            "actions": [
                "Run automated post-purchase onboarding sequences highlighting product education and top-rated add-ons.",
                "Use low-cost digital engagement campaigns and seasonal multi-buy offers to encourage a repeat order.",
                "Cap paid acquisition/retargeting spend strictly below predicted 180-day CLV to preserve ROI.",
            ],
            "kpis": ["Second-Purchase Conversion Rate", "Email/Push Engagement", "CAC Payback Ratio"],
        },
        {
            "segment": "At-Risk Customers",
            "priority": "Urgent Reactivation & Churn Prevention",
            "color": "#DC2626",
            "objective": "Recover declining accounts before permanent churn sets in.",
            "actions": [
                "Trigger automated win-back campaigns with time-bound personalized incentives for customers whose P(Alive) drops below 45%.",
                "Prioritize outreach to historically high-spending At-Risk customers first using high-margin offers or feedback surveys.",
                "Diagnose friction points (category drop-off, long gaps since last order) to tailor reactivation messaging.",
            ],
            "kpis": ["Win-Back Conversion Rate", "Recovered Revenue", "Churn Rate Reduction"],
        },
    ]

    for item in templates:
        seg_stats = stats_lookup.get(item["segment"], {})
        item["customer_count"] = int(seg_stats.get("CustomerCount", 0))
        item["customer_pct"] = float(seg_stats.get("CustomerPct", 0.0))
        item["predicted_clv_total"] = float(seg_stats.get("TotalPredictedCLV365d", 0.0))
        item["predicted_clv_pct"] = float(seg_stats.get("PredictedCLVPct", 0.0))
        item["avg_clv"] = float(seg_stats.get("AvgPredictedCLV365d", 0.0))
        item["avg_p_alive"] = float(seg_stats.get("AvgPAlive", 0.0))
    return templates
