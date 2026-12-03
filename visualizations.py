"""Interactive Plotly and analytical Seaborn/Matplotlib visualizations for CLV BI dashboard."""

from __future__ import annotations

from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

from customer_segmentation import SEGMENT_COLORS


NAVY = "#1E3A8A"
DEEP_NAVY = "#0F172A"
PURPLE = "#6D28D9"
VIOLET = "#8B5CF6"
SKY = "#0284C7"
SLATE = "#64748B"
CRIMSON = "#DC2626"
GRID_COLOR = "#E2E8F0"

PALETTE = [NAVY, PURPLE, SKY, "#4F46E5", "#0D9488", "#D97706", CRIMSON]


def _apply_bi_layout(fig: go.Figure, title: str, height: int = 400) -> go.Figure:
    """Apply consistent commercial light-theme navy & purple styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=DEEP_NAVY, family="Inter, Segoe UI, sans-serif"), x=0.01),
        height=height,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#334155", size=12, family="Inter, Segoe UI, sans-serif"),
        margin=dict(l=48, r=28, t=54, b=44),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.8)",
        ),
        hovermode="closest",
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID_COLOR, tickfont=dict(color="#475569"))
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, tickfont=dict(color="#475569"))
    return fig


def plot_monthly_revenue_trend(monthly_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=monthly_df["YearMonth"],
            y=monthly_df["Revenue"],
            name="Revenue ($)",
            marker_color=NAVY,
            opacity=0.88,
            hovertemplate="Month: %{x}<br>Revenue: $%{y:,.2f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=monthly_df["YearMonth"],
            y=monthly_df["Transactions"],
            name="Transactions",
            mode="lines+markers",
            line=dict(color=PURPLE, width=3),
            marker=dict(size=7, color=VIOLET),
            hovertemplate="Month: %{x}<br>Transactions: %{y:,}<extra></extra>",
        ),
        secondary_y=True,
    )
    _apply_bi_layout(fig, "Monthly Revenue & Transaction Volume Trend", height=410)
    fig.update_yaxes(title_text="Revenue ($)", secondary_y=False)
    fig.update_yaxes(title_text="Transactions", secondary_y=True, showgrid=False)
    return fig


def plot_yearly_revenue_trend(yearly_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=yearly_df["Year"],
            y=yearly_df["Revenue"],
            name="Annual Revenue ($)",
            marker_color=[NAVY, PURPLE] * ((len(yearly_df) + 1) // 2),
            text=[f"${v:,.0f}" for v in yearly_df["Revenue"]],
            textposition="outside",
        )
    )
    _apply_bi_layout(fig, "Yearly Revenue Performance", height=360)
    fig.update_yaxes(title_text="Revenue ($)")
    return fig


def plot_purchase_distributions(rfm_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Purchase Frequency Distribution", "Customer Monetary Spend Distribution"),
    )
    fig.add_trace(
        go.Histogram(
            x=rfm_df["Frequency"],
            nbinsx=25,
            name="Frequency",
            marker_color=NAVY,
            opacity=0.88,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=rfm_df["MonetaryValue"],
            nbinsx=28,
            name="Total Spend ($)",
            marker_color=PURPLE,
            opacity=0.85,
        ),
        row=1,
        col=2,
    )
    _apply_bi_layout(fig, "Customer Purchase Frequency & Spend Distributions", height=380)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Orders per Customer", row=1, col=1)
    fig.update_xaxes(title_text="Total Historical Spend ($)", row=1, col=2)
    fig.update_yaxes(title_text="Customers", row=1, col=1)
    return fig


def plot_pareto_revenue(pareto_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pareto_df["CustomerPct"],
            y=pareto_df["CumulativeRevenuePct"],
            mode="lines",
            name="Cumulative Revenue %",
            line=dict(color=NAVY, width=3),
            fill="tozeroy",
            fillcolor="rgba(30, 58, 138, 0.10)",
            hovertemplate="Top %{x:.1f}% Customers -> %{y:.1f}% Revenue<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[0, 100],
            mode="lines",
            name="Equal Distribution Baseline",
            line=dict(color=SLATE, dash="dash", width=1.5),
        )
    )
    fig.add_vline(x=20, line_dash="dot", line_color=PURPLE, annotation_text="Top 20% Customers")
    _apply_bi_layout(fig, "Revenue Concentration Curve (Pareto Analysis)", height=380)
    fig.update_xaxes(title_text="Cumulative % of Customers (Highest to Lowest Spend)")
    fig.update_yaxes(title_text="Cumulative % of Total Revenue", range=[0, 105])
    return fig


def plot_rfm_scatter(rfm_df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        rfm_df,
        x="Recency",
        y="MonetaryValue",
        size="Frequency",
        color="RFM_Tier",
        color_discrete_sequence=PALETTE,
        hover_data=["CustomerID", "Frequency", "AverageOrderValue", "RFM_Score"],
        size_max=28,
    )
    _apply_bi_layout(fig, "RFM Customer Landscape (Recency vs. Monetary Value)", height=420)
    fig.update_xaxes(title_text="Recency (Days Since Last Purchase)")
    fig.update_yaxes(title_text="Total Historical Spend ($)")
    return fig


def plot_category_revenue(cat_df: pd.DataFrame) -> go.Figure:
    ordered = cat_df.sort_values("Revenue", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=ordered["Revenue"],
            y=ordered["ProductCategory"],
            orientation="h",
            marker_color=PURPLE,
            text=[f"${r:,.0f} ({p:.1f}%)" for r, p in zip(ordered["Revenue"], ordered["RevenueSharePct"])],
            textposition="auto",
        )
    )
    _apply_bi_layout(fig, "Revenue Contribution by Product Category", height=360)
    fig.update_xaxes(title_text="Revenue ($)")
    return fig


def plot_p_alive_matrix(master_df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        master_df,
        x="Recency",
        y="Frequency",
        color="P_Alive",
        color_continuous_scale=[[0.0, CRIMSON], [0.5, VIOLET], [1.0, NAVY]],
        hover_data=["CustomerID", "MonetaryValue", "Prob_CLV_365d", "Segment"],
    )
    _apply_bi_layout(fig, "BG/NBD Active Retention Probability P(Alive) Across Recency & Frequency", height=420)
    fig.update_xaxes(title_text="Recency (Days Since Last Purchase)")
    fig.update_yaxes(title_text="Total Purchase Orders (Frequency)")
    fig.update_coloraxes(colorbar_title="P(Alive)")
    return fig


def plot_clv_horizons_summary(master_df: pd.DataFrame) -> go.Figure:
    horizons = [30, 90, 180, 365]
    prob_means = [float(master_df[f"Prob_CLV_{h}d"].mean()) for h in horizons]
    ml_means = [float(master_df[f"ML_CLV_{h}d"].mean()) for h in horizons]
    hybrid_means = [float(master_df[f"Hybrid_CLV_{h}d"].mean()) for h in horizons]

    labels = [f"{h} Days" for h in horizons]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Probabilistic (BG/NBD + GG)", x=labels, y=prob_means, marker_color=NAVY))
    fig.add_trace(go.Bar(name="Machine Learning (Best Model)", x=labels, y=ml_means, marker_color=PURPLE))
    fig.add_trace(go.Bar(name="Hybrid Ensemble", x=labels, y=hybrid_means, marker_color=SKY))
    fig.update_layout(barmode="group")
    _apply_bi_layout(fig, "Average Predicted Customer Lifetime Value by Horizon", height=390)
    fig.update_yaxes(title_text="Mean Predicted CLV ($)")
    return fig


def plot_model_comparison(model_comp_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Holdout Error (RMSE & MAE — Lower is Better)", "Explained Variance (R² Score — Higher is Better)"),
    )
    fig.add_trace(
        go.Bar(
            name="RMSE",
            x=model_comp_df["Model"],
            y=model_comp_df["RMSE"],
            marker_color=NAVY,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="MAE",
            x=model_comp_df["Model"],
            y=model_comp_df["MAE"],
            marker_color=VIOLET,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="R² Score",
            x=model_comp_df["Model"],
            y=model_comp_df["R2"],
            marker_color=PURPLE,
            text=[f"{v:.3f}" for v in model_comp_df["R2"]],
            textposition="outside",
        ),
        row=1,
        col=2,
    )
    _apply_bi_layout(fig, "Model Performance Benchmark (Temporal Holdout Validation)", height=410)
    fig.update_layout(barmode="group")
    fig.update_xaxes(tickangle=-15)
    return fig


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> go.Figure:
    max_val = float(max(np.max(y_true), np.max(y_pred), 1.0))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            name="Test Customers",
            marker=dict(color=NAVY, opacity=0.65, size=8, line=dict(width=0.5, color="#FFFFFF")),
            hovertemplate="Actual: $%{x:,.2f}<br>Predicted: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color=PURPLE, dash="dash", width=2),
        )
    )
    _apply_bi_layout(fig, f"Actual vs. Predicted Future Spend — {model_name}", height=390)
    fig.update_xaxes(title_text="Actual Future Revenue ($)")
    fig.update_yaxes(title_text="Predicted Future Revenue ($)")
    return fig


def plot_feature_importance(feature_imp_df: pd.DataFrame, model_name: str) -> go.Figure:
    sub = feature_imp_df[feature_imp_df["Model"] == model_name].sort_values("ImportancePct", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=sub["ImportancePct"],
            y=sub["Feature"],
            orientation="h",
            marker_color=NAVY,
            text=[f"{v:.1f}%" for v in sub["ImportancePct"]],
            textposition="auto",
        )
    )
    _apply_bi_layout(fig, f"Feature Importance Drivers — {model_name}", height=380)
    fig.update_xaxes(title_text="Relative Importance (%)")
    return fig


def plot_segmentation_breakdown(segment_summary_df: pd.DataFrame) -> go.Figure:
    colors = [SEGMENT_COLORS.get(s, SLATE) for s in segment_summary_df["Segment"]]
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "domain"}, {"type": "xy"}]],
        subplot_titles=("Customer Share by Segment", "Historical Revenue vs. Predicted CLV Share (%)"),
    )
    fig.add_trace(
        go.Pie(
            labels=segment_summary_df["Segment"],
            values=segment_summary_df["CustomerCount"],
            hole=0.52,
            marker=dict(colors=colors),
            textinfo="percent+label",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="Historical Revenue %",
            x=segment_summary_df["Segment"],
            y=segment_summary_df["HistoricalRevenuePct"],
            marker_color=NAVY,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="Predicted 365d CLV %",
            x=segment_summary_df["Segment"],
            y=segment_summary_df["PredictedCLVPct"],
            marker_color=PURPLE,
        ),
        row=1,
        col=2,
    )
    _apply_bi_layout(fig, "Customer Value Segmentation & Revenue Contribution", height=420)
    fig.update_layout(barmode="group")
    fig.update_xaxes(tickangle=-12, row=1, col=2)
    fig.update_yaxes(title_text="Share of Total (%)", row=1, col=2)
    return fig


def plot_customer_horizon_forecast(pred_dict: dict[str, Any]) -> go.Figure:
    horizons = [30, 90, 180, 365]
    labels = [f"{h} Days" for h in horizons]
    prob_vals = [float(pred_dict.get(f"prob_clv_{h}d", 0.0)) for h in horizons]
    ml_vals = [float(pred_dict.get(f"ml_clv_{h}d", 0.0)) for h in horizons]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Probabilistic (BG/NBD + GG)",
            x=labels,
            y=prob_vals,
            marker_color=NAVY,
            text=[f"${v:,.0f}" for v in prob_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"ML ({pred_dict.get('best_ml_model', 'Best ML')})",
            x=labels,
            y=ml_vals,
            marker_color=PURPLE,
            text=[f"${v:,.0f}" for v in ml_vals],
            textposition="outside",
        )
    )
    fig.update_layout(barmode="group")
    _apply_bi_layout(
        fig,
        f"Multi-Horizon CLV Forecast — {pred_dict.get('customer_id', 'Customer')}",
        height=380,
    )
    fig.update_yaxes(title_text="Predicted CLV ($)")
    return fig


def plot_rfm_correlation_heatmap_mpl(master_df: pd.DataFrame) -> plt.Figure:
    """Create a Matplotlib/Seaborn correlation heatmap of RFM features and predicted CLV."""
    cols = [
        c
        for c in [
            "Recency",
            "Frequency",
            "MonetaryValue",
            "AverageOrderValue",
            "CustomerTenure",
            "P_Alive",
            "Prob_CLV_365d",
            "ML_CLV_365d",
        ]
        if c in master_df.columns
    ]
    corr = master_df[cols].corr()

    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    cmap = sns.diverging_palette(245, 275, s=85, l=45, as_cmap=True)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=0.0,
        linewidths=0.6,
        linecolor="#F1F5F9",
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Behavioral & CLV Correlation Matrix", fontsize=12, fontweight="bold", color=DEEP_NAVY, pad=12)
    plt.xticks(rotation=30, ha="right", fontsize=9, color="#334155")
    plt.yticks(rotation=0, fontsize=9, color="#334155")
    plt.tight_layout()
    return fig
