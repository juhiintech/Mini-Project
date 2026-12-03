"""Streamlit Dashboard for Customer Lifetime Value (CLV) Prediction using Random Forest."""

from __future__ import annotations

from pathlib import Path
import sys

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from model import (
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    SAMPLE_DATA_PATH,
    build_rfm_features,
    load_retail_csv,
    load_saved_model,
    preprocess_retail_data,
    train_random_forest_clv,
)


st.set_page_config(
    page_title="Customer Lifetime Value (CLV) Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid")


def apply_custom_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        .hero-banner {
            background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 65%, #4F46E5 100%);
            padding: 1.4rem 1.75rem;
            border-radius: 12px;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.12);
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .hero-banner p {
            margin: 0.4rem 0 0 0;
            font-size: 0.92rem;
            color: #E2E8F0;
        }
        .metric-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #1E3A8A;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
        .metric-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
        }
        .metric-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.2rem;
        }
        .metric-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_active_dataset(uploaded_file) -> tuple[pd.DataFrame, dict, str]:
    """Load either the uploaded CSV or bundled sample dataset and preprocess it."""
    if uploaded_file is not None:
        raw_df = load_retail_csv(uploaded_file)
        source_name = uploaded_file.name
    else:
        raw_df = load_retail_csv(SAMPLE_DATA_PATH)
        source_name = SAMPLE_DATA_PATH.name

    cleaned_df, stats = preprocess_retail_data(raw_df)
    return cleaned_df, stats, source_name


def main() -> None:
    apply_custom_styles()

    st.sidebar.title("CLV Analytics")
    st.sidebar.markdown("Upload your **Kaggle Online Retail CSV** or explore with the built-in sample dataset.")
    uploaded_file = st.sidebar.file_uploader("Upload Online Retail CSV", type=["csv"])

    try:
        file_sig = f"{uploaded_file.name}_{uploaded_file.size}" if uploaded_file is not None else "sample_default"
        if st.session_state.get("dataset_sig") != file_sig:
            cleaned_df, stats, source_name = load_active_dataset(uploaded_file)
            rfm_df = build_rfm_features(cleaned_df)
            st.session_state["dataset_sig"] = file_sig
            st.session_state["cleaned_df"] = cleaned_df
            st.session_state["stats"] = stats
            st.session_state["source_name"] = source_name
            st.session_state["rfm_df"] = rfm_df
            # Reset training state when dataset changes
            st.session_state.pop("train_result", None)
    except Exception as exc:
        st.error(f"Dataset Error: {exc}")
        st.info(
            "Required columns: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, "
            "`InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`."
        )
        st.stop()

    cleaned_df: pd.DataFrame = st.session_state["cleaned_df"]
    stats: dict = st.session_state["stats"]
    source_name: str = st.session_state["source_name"]
    rfm_df: pd.DataFrame = st.session_state["rfm_df"]

    st.sidebar.markdown("---")
    section = st.sidebar.radio(
        "Dashboard Sections",
        [
            "A. Project Overview",
            "B. Customer Analytics",
            "C. CLV Prediction",
            "D. Model Insights",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Active Dataset: `{source_name}`")
    st.sidebar.caption(f"Cleaned Rows: `{stats['cleaned_rows']:,}`")
    st.sidebar.caption(f"Model: `RandomForestRegressor`")

    st.markdown(
        """
        <div class="hero-banner">
            <h1>A Data-Driven Approach to Customer Lifetime Value Prediction Using Probability and Machine Learning Models</h1>
            <p>Temporal RFM Feature Engineering &amp; Random Forest Regression on Online Retail Transactions</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # A. Project Overview
    # ------------------------------------------------------------------
    if section == "A. Project Overview":
        st.subheader("A. Project Overview")
        st.markdown(
            """
            This application predicts **90-day Future Customer Lifetime Value (`FutureCLV`)** from historical
            e-commerce transaction logs. It combines probabilistic **RFM (Recency, Frequency, Monetary)** behavioral
            concepts with a **Random Forest Regressor** trained on a leak-free temporal split (historical observation
            window vs. final 90-day prediction window).
            """
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            render_metric_card("Total Customers", f"{stats['total_customers']:,}", "Unique valid CustomerIDs")
        with c2:
            render_metric_card("Total Transactions", f"{stats['total_transactions']:,}", "Unique non-cancelled invoices")
        with c3:
            render_metric_card("Total Revenue", f"${stats['total_revenue']:,.2f}", "Quantity × UnitPrice")

        st.markdown("#### Dataset & Preprocessing Summary")
        info_col1, info_col2 = st.columns(2)
        with info_col1:
            summary_table = pd.DataFrame(
                [
                    {"Metric": "Dataset File", "Value": source_name},
                    {"Metric": "Date Range", "Value": f"{stats['date_min']} to {stats['date_max']}"},
                    {"Metric": "Raw Rows Loaded", "Value": f"{stats['raw_rows']:,}"},
                    {"Metric": "Valid Cleaned Rows", "Value": f"{stats['cleaned_rows']:,}"},
                ]
            )
            st.dataframe(summary_table, width="stretch", hide_index=True)
        with info_col2:
            audit_table = pd.DataFrame(
                [
                    {"Cleaning Step": "Missing CustomerID Removed", "Records Removed": stats["missing_customer_removed"]},
                    {"Cleaning Step": "Cancelled Invoices ('C') Removed", "Records Removed": stats["cancelled_removed"]},
                    {"Cleaning Step": "Zero / Negative Quantity Removed", "Records Removed": stats["non_positive_qty_removed"]},
                    {"Cleaning Step": "Zero / Negative UnitPrice Removed", "Records Removed": stats["non_positive_price_removed"]},
                    {"Cleaning Step": "Invalid InvoiceDate Removed", "Records Removed": stats["invalid_dates_removed"]},
                ]
            )
            st.dataframe(audit_table, width="stretch", hide_index=True)

        st.markdown("#### Sample of Cleaned Transactions")
        st.dataframe(cleaned_df.head(15), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # B. Customer Analytics
    # ------------------------------------------------------------------
    elif section == "B. Customer Analytics":
        st.subheader("B. Customer Analytics (RFM Analysis)")

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            render_metric_card("Mean Recency", f"{rfm_df['Recency'].mean():.1f} days", "Days since last purchase")
        with r2:
            render_metric_card("Mean Frequency", f"{rfm_df['Frequency'].mean():.2f}", "Unique invoices per customer")
        with r3:
            render_metric_card("Mean Monetary", f"${rfm_df['Monetary'].mean():,.2f}", "Historical spend per customer")
        with r4:
            render_metric_card("Mean Avg Order Value", f"${rfm_df['AverageOrderValue'].mean():,.2f}", "Monetary / Frequency")

        top_10 = rfm_df.sort_values("Monetary", ascending=False).head(10).reset_index(drop=True)
        col_top1, col_top2 = st.columns([1.0, 1.1])
        with col_top1:
            st.markdown("#### Top 10 Customers by Historical Spending")
            st.dataframe(
                top_10[["CustomerID", "Monetary", "Frequency", "Recency", "AverageOrderValue", "Tenure"]],
                width="stretch",
                hide_index=True,
            )
        with col_top2:
            fig_top, ax_top = plt.subplots(figsize=(7, 4.2))
            ordered_top = top_10.sort_values("Monetary", ascending=True)
            sns.barplot(
                data=ordered_top,
                x="Monetary",
                y="CustomerID",
                color="#1E3A8A",
                ax=ax_top,
            )
            ax_top.set_title("Top 10 Customers by Total Spend", fontsize=12, fontweight="bold")
            ax_top.set_xlabel("Historical Spending ($)")
            ax_top.set_ylabel("Customer ID")
            plt.tight_layout()
            st.pyplot(fig_top)
            plt.close(fig_top)

        dist1, dist2 = st.columns(2)
        with dist1:
            st.markdown("#### Customer Purchase Distribution (Frequency)")
            fig_freq, ax_freq = plt.subplots(figsize=(6.5, 4.0))
            sns.histplot(rfm_df["Frequency"], bins=25, kde=True, color="#1E3A8A", ax=ax_freq)
            ax_freq.set_title("Distribution of Customer Purchase Frequency", fontsize=11, fontweight="bold")
            ax_freq.set_xlabel("Unique Invoices (Frequency)")
            ax_freq.set_ylabel("Number of Customers")
            plt.tight_layout()
            st.pyplot(fig_freq)
            plt.close(fig_freq)

        with dist2:
            st.markdown("#### Revenue Distribution (Monetary Value)")
            fig_mon, ax_mon = plt.subplots(figsize=(6.5, 4.0))
            sns.histplot(rfm_df["Monetary"], bins=25, kde=True, color="#4F46E5", ax=ax_mon)
            ax_mon.set_title("Distribution of Customer Historical Spending", fontsize=11, fontweight="bold")
            ax_mon.set_xlabel("Total Customer Spend ($)")
            ax_mon.set_ylabel("Number of Customers")
            plt.tight_layout()
            st.pyplot(fig_mon)
            plt.close(fig_mon)

        st.markdown("#### RFM Summary Statistics")
        st.dataframe(rfm_df[FEATURE_COLUMNS].describe().round(2), width="stretch")

    # ------------------------------------------------------------------
    # C. CLV Prediction
    # ------------------------------------------------------------------
    elif section == "C. CLV Prediction":
        st.subheader("C. CLV Prediction (Random Forest Regressor)")
        st.markdown(
            "Trains a **RandomForestRegressor** (`n_estimators=200`, `max_depth=10`, `random_state=42`) "
            "using historical RFM features to predict **90-day `FutureCLV`** on an 80% / 20% customer split."
        )

        train_clicked = st.button("Train Random Forest Regressor", type="primary")
        if train_clicked:
            progress = st.progress(0, text="Preparing temporal feature & target split...")
            try:
                progress.progress(30, text="Computing historical RFM features and 90-day FutureCLV...")
                result = train_random_forest_clv(cleaned_df, prediction_days=90, model_path=DEFAULT_MODEL_PATH)
                progress.progress(85, text="Evaluating on 20% holdout test set and saving Joblib model...")
                st.session_state["train_result"] = result
                progress.progress(100, text=f"Training complete! Model saved to `{DEFAULT_MODEL_PATH.name}`.")
                st.success(
                    f"Trained on {result['train_samples']} customers and evaluated on {result['test_samples']} "
                    f"customers (cutoff date: {result['cutoff_date']}). Saved with Joblib."
                )
            except Exception as exc:
                progress.empty()
                st.error(f"Training failed: {exc}")

        train_result = st.session_state.get("train_result")
        if train_result is None:
            saved_model = load_saved_model(DEFAULT_MODEL_PATH)
            if saved_model is not None:
                st.info(
                    f"A saved model (`{DEFAULT_MODEL_PATH.name}`) exists on disk. Click "
                    "**Train Random Forest Regressor** above to train and compute live evaluation metrics "
                    "on the active dataset."
                )
            else:
                st.info("Click **Train Random Forest Regressor** above to train and evaluate the model.")
            return

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("MAE", f"${train_result['mae']:,.2f}", "Mean Absolute Error (20% test)")
        with m2:
            render_metric_card("RMSE", f"${train_result['rmse']:,.2f}", "Root Mean Squared Error")
        with m3:
            render_metric_card("R² Score", f"{train_result['r2']:.4f}", "Explained variance on test set")
        with m4:
            render_metric_card("Temporal Cutoff", train_result["cutoff_date"], "Final 90 days = FutureCLV")

        col_plot, col_cust = st.columns([1.2, 1.0])
        with col_plot:
            st.markdown("#### Actual vs. Predicted CLV (20% Test Set)")
            eval_df = train_result["eval_df"]
            fig_avp, ax_avp = plt.subplots(figsize=(6.8, 4.4))
            sns.scatterplot(
                data=eval_df,
                x="ActualCLV",
                y="PredictedCLV",
                alpha=0.7,
                color="#1E3A8A",
                edgecolor="white",
                s=55,
                ax=ax_avp,
            )
            max_val = float(max(eval_df["ActualCLV"].max(), eval_df["PredictedCLV"].max(), 1.0))
            ax_avp.plot([0, max_val], [0, max_val], linestyle="--", color="#DC2626", linewidth=1.8, label="Ideal Fit (y = x)")
            ax_avp.set_title("Actual vs. Predicted 90-Day FutureCLV", fontsize=12, fontweight="bold")
            ax_avp.set_xlabel("Actual FutureCLV ($)")
            ax_avp.set_ylabel("Predicted FutureCLV ($)")
            ax_avp.legend()
            plt.tight_layout()
            st.pyplot(fig_avp)
            plt.close(fig_avp)

        with col_cust:
            st.markdown("#### Individual Customer CLV Prediction")
            preds_df = train_result["customer_predictions_df"]
            cust_list = sorted(preds_df["CustomerID"].astype(str).tolist())
            selected_id = st.selectbox("Select a Customer ID", cust_list)
            cust_row = preds_df[preds_df["CustomerID"] == selected_id].iloc[0]

            render_metric_card(
                f"Predicted Future 90-Day CLV (Customer {selected_id})",
                f"${float(cust_row['PredictedFutureCLV']):,.2f}",
                "Scored using Joblib-persisted Random Forest Regressor",
            )
            profile_df = pd.DataFrame(
                [
                    {"Feature": "Recency (Days)", "Value": f"{cust_row['Recency']:.0f}"},
                    {"Feature": "Frequency (Invoices)", "Value": f"{cust_row['Frequency']:.0f}"},
                    {"Feature": "Monetary ($)", "Value": f"${cust_row['Monetary']:,.2f}"},
                    {"Feature": "Average Order Value ($)", "Value": f"${cust_row['AverageOrderValue']:,.2f}"},
                    {"Feature": "Total Quantity", "Value": f"{cust_row['TotalQuantity']:.0f}"},
                    {"Feature": "Customer Tenure (Days)", "Value": f"{cust_row['Tenure']:.0f}"},
                ]
            )
            st.dataframe(profile_df, width="stretch", hide_index=True)

        st.markdown("#### Top Predicted Future CLV Customers")
        st.dataframe(preds_df.head(20), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # D. Model Insights
    # ------------------------------------------------------------------
    elif section == "D. Model Insights":
        st.subheader("D. Model Insights & Feature Importance")
        train_result = st.session_state.get("train_result")
        if train_result is None:
            st.info("Train the Random Forest Regressor in **C. CLV Prediction** first to view feature importance insights.")
            return

        imp_df = train_result["importance_df"]
        col_i1, col_i2 = st.columns([1.3, 1.0])
        with col_i1:
            fig_imp, ax_imp = plt.subplots(figsize=(7.0, 4.2))
            ordered_imp = imp_df.sort_values("ImportancePct", ascending=True)
            sns.barplot(
                data=ordered_imp,
                x="ImportancePct",
                y="Feature",
                color="#4F46E5",
                ax=ax_imp,
            )
            ax_imp.set_title("Random Forest Feature Importance (%)", fontsize=12, fontweight="bold")
            ax_imp.set_xlabel("Relative Importance (%)")
            ax_imp.set_ylabel("Customer Feature")
            plt.tight_layout()
            st.pyplot(fig_imp)
            plt.close(fig_imp)

        with col_i2:
            st.markdown("#### Feature Importance Ranking")
            st.dataframe(imp_df, width="stretch", hide_index=True)

        top_feat = imp_df.iloc[0]
        second_feat = imp_df.iloc[1]
        third_feat = imp_df.iloc[2]
        st.markdown("#### Which Customer Features Influence Predictions Most?")
        st.markdown(
            f"""
            Based on the trained Random Forest Regressor:
            1. **`{top_feat['Feature']}` ({top_feat['ImportancePct']:.2f}%)** is the strongest driver of predicted 90-day `FutureCLV`.
            2. **`{second_feat['Feature']}` ({second_feat['ImportancePct']:.2f}%)** is the second most influential behavioral signal.
            3. **`{third_feat['Feature']}` ({third_feat['ImportancePct']:.2f}%)** provides the third largest contribution.

            **Business Interpretation:**
            - Higher **Monetary** spend and **Frequency** reflect established purchasing power and repeat buying habits.
            - Lower **Recency** (more recent purchases) indicates the customer is still active rather than churned.
            - **Average Order Value**, **Total Quantity**, and **Tenure** refine expected basket size and account maturity.
            """
        )


if __name__ == "__main__":
    main()
