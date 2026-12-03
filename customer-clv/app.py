"""Streamlit Dashboard for Customer Lifetime Value (CLV) Prediction."""

from __future__ import annotations

from pathlib import Path
import sys

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils import (
    DATA_PATH,
    EXCEL_DATA_CANDIDATES,
    FEATURE_COLUMNS,
    MODEL_PATH,
    PROBABILITY_MODEL_NOTES,
    align_features_for_model,
    compute_customer_features,
    estimate_probability_clv,
    evaluate_holdout_customers,
    load_and_clean_data,
    normalize_loaded_model_artifact,
)


st.set_page_config(
    page_title="Customer Lifetime Value Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def cached_load_dataset_path(path_str: str) -> tuple[pd.DataFrame, dict]:
    return load_and_clean_data(path_str)


@st.cache_data(show_spinner=False)
def cached_load_uploaded_bytes(raw_bytes: bytes, filename: str) -> tuple[pd.DataFrame, dict]:
    import io
    return load_and_clean_data(io.BytesIO(raw_bytes), filename=filename)


@st.cache_resource(show_spinner=False)
def load_trained_bundle(model_path_str: str) -> dict | None:
    path = Path(model_path_str)
    if not path.exists():
        return None
    loaded = joblib.load(path)
    return normalize_loaded_model_artifact(loaded)


def show_missing_dataset_instructions() -> None:
    st.warning("Online Retail II dataset not found.")
    st.markdown(
        f"""
        ### How to Upload or Add the Dataset
        1. Upload the original **Online Retail II** CSV or Excel (`.xlsx` / `.xls`) file in the **sidebar uploader**, OR
        2. Save it locally at `{DATA_PATH}` (or `data/online_retail_II.xlsx`).
        3. Expected columns (auto-detected): `Invoice`, `InvoiceDate`, `Quantity`, `Price`, `Customer ID`, `Country`.
        """
    )


def main() -> None:
    st.title("A Data-Driven Approach to Customer Lifetime Value Prediction Using Probability and Machine Learning Models")

    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Select Page",
        [
            "Page 1: Project Overview",
            "Page 2: Customer Analytics",
            "Page 3: CLV Prediction",
            "Page 4: Model Evaluation",
            "Page 5: Business Insights",
        ],
    )

    st.sidebar.markdown("---")
    uploaded_file = st.sidebar.file_uploader(
        "Upload Online Retail II (CSV / Excel)",
        type=["csv", "xlsx", "xls"],
        help="Accepts original transaction-level CSV or multi-sheet Excel (.xlsx/.xls) files.",
    )

    # Load dataset without generating fake data
    cleaned_df: pd.DataFrame | None = None
    data_summary: dict | None = None
    data_source_label = str(DATA_PATH)

    try:
        if uploaded_file is not None:
            cleaned_df, data_summary = cached_load_uploaded_bytes(
                uploaded_file.getvalue(), uploaded_file.name
            )
            data_source_label = uploaded_file.name
        elif DATA_PATH.exists():
            cleaned_df, data_summary = cached_load_dataset_path(str(DATA_PATH))
        else:
            existing_excel = next((p for p in EXCEL_DATA_CANDIDATES if p.exists()), None)
            if existing_excel is not None:
                cleaned_df, data_summary = cached_load_dataset_path(str(existing_excel))
                data_source_label = str(existing_excel)
    except Exception as exc:
        st.error(f"Dataset error: {exc}")
        st.stop()

    # Load pre-trained Joblib model (never retrain inside dashboard)
    model_bundle = load_trained_bundle(str(MODEL_PATH))

    # ------------------------------------------------------------------
    # Page 1: Project Overview
    # ------------------------------------------------------------------
    if page == "Page 1: Project Overview":
        st.header("Page 1: Project Overview")
        st.markdown(
            """
            This application forecasts future **Customer Lifetime Value (CLV)** using two complementary approaches:
            1. **Probability-Based CLV Estimation:** Estimates expected future purchases using each customer's
               historical purchase rate and recency activity factor, multiplied by their average order value.
            2. **Machine Learning (`RandomForestRegressor`):** Learns nonlinear RFM relationships on a leakage-safe
               chronological split to predict future customer revenue.
            """
        )

        if cleaned_df is None or data_summary is None:
            show_missing_dataset_instructions()
            return

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Customers", f"{data_summary['total_customers']:,}")
        c2.metric("Total Invoices", f"{data_summary['total_invoices']:,}")
        c3.metric("Total Revenue", f"${data_summary['total_revenue']:,.2f}")
        c4.metric("Cleaned Transactions", f"{data_summary['cleaned_rows']:,}")

        st.subheader("Dataset Overview & Preprocessing Summary")
        col_left, col_right = st.columns(2)
        with col_left:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Property": "Dataset Source", "Value": data_source_label},
                        {"Property": "Date Range", "Value": f"{data_summary['date_min']} to {data_summary['date_max']}"},
                        {"Property": "Raw Rows", "Value": f"{data_summary['raw_rows']:,}"},
                        {"Property": "Cleaned Rows", "Value": f"{data_summary['cleaned_rows']:,}"},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        with col_right:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Cleaning Step": "Missing Customer ID Removed", "Count": data_summary["missing_customer_removed"]},
                        {"Cleaning Step": "Cancelled Invoices Removed", "Count": data_summary["cancelled_removed"]},
                        {"Cleaning Step": "Zero / Negative Qty & Price Removed", "Count": data_summary["invalid_numeric_removed"]},
                        {"Cleaning Step": "Invalid Dates Removed", "Count": data_summary["invalid_dates_removed"]},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

        st.subheader("Cleaned Data Preview")
        st.dataframe(cleaned_df.head(20), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # Page 2: Customer Analytics
    # ------------------------------------------------------------------
    elif page == "Page 2: Customer Analytics":
        st.header("Page 2: Customer Analytics")
        if cleaned_df is None:
            show_missing_dataset_instructions()
            return

        rfm_df = compute_customer_features(cleaned_df)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Mean Recency", f"{rfm_df['Recency'].mean():.1f} days")
        k2.metric("Mean Frequency", f"{rfm_df['Frequency'].mean():.2f} orders")
        k3.metric("Mean Monetary", f"${rfm_df['Monetary'].mean():,.2f}")
        k4.metric("Mean Avg Order Value", f"${rfm_df['Average Order Value'].mean():,.2f}")

        col_seg, col_rev = st.columns(2)
        with col_seg:
            st.subheader("Customer Segments (RFM)")
            seg_counts = rfm_df["Segment"].value_counts()
            fig_seg, ax_seg = plt.subplots(figsize=(6, 4))
            colors = ["#1E3A8A", "#6D28D9", "#64748B", "#DC2626"]
            ax_seg.bar(seg_counts.index, seg_counts.values, color=colors[: len(seg_counts)])
            ax_seg.set_title("Customer Count by RFM Segment")
            ax_seg.set_ylabel("Customers")
            ax_seg.grid(axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig_seg)
            plt.close(fig_seg)

        with col_rev:
            st.subheader("Revenue Distribution")
            fig_rev, ax_rev = plt.subplots(figsize=(6, 4))
            ax_rev.hist(rfm_df["Monetary"], bins=25, color="#1E3A8A", edgecolor="white", alpha=0.88)
            ax_rev.set_title("Distribution of Customer Historical Revenue")
            ax_rev.set_xlabel("Historical Monetary Spend ($)")
            ax_rev.set_ylabel("Number of Customers")
            ax_rev.grid(axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig_rev)
            plt.close(fig_rev)

        st.subheader("Customer RFM Table")
        st.dataframe(
            rfm_df.sort_values("Monetary", ascending=False).head(50),
            width="stretch",
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # Page 3: CLV Prediction
    # ------------------------------------------------------------------
    elif page == "Page 3: CLV Prediction":
        st.header("Page 3: CLV Prediction & Holdout Testing")
        if cleaned_df is None:
            show_missing_dataset_instructions()
            return

        if model_bundle is None:
            st.warning(f"Trained model not found at `{MODEL_PATH}`.")
            st.info("Run `python train.py` in the `customer-clv` folder first to train and save `model/model.pkl`.")
            return

        rf_model = model_bundle["model"]
        feat_cols = model_bundle["feature_columns"]
        trained_horizon = int(model_bundle.get("horizon_days", 90))

        st.caption(
            f"Using pre-trained `{model_bundle['model_name']}` (`{MODEL_PATH.name}`) with a "
            f"fixed **{trained_horizon}-day** prediction horizon (identical to training)."
        )

        # Forward 90-day features & predictions across full uploaded history
        rfm_df = compute_customer_features(cleaned_df)
        prob_df = estimate_probability_clv(rfm_df, horizon_days=trained_horizon)
        X_pred = align_features_for_model(prob_df, feat_cols)
        prob_df["Predicted_90d_Revenue"] = np.round(np.clip(rf_model.predict(X_pred), 0.0, None), 2)

        # Chronological holdout ground truth (final 90 days) when dataset spans > 90 days
        holdout_df, holdout_metrics = evaluate_holdout_customers(
            cleaned_df, rf_model, feat_cols, horizon_days=trained_horizon
        )

        cust_ids = sorted(prob_df["Customer ID"].astype(str).tolist())
        selected_id = st.selectbox("Select Actual Customer ID from Dataset", cust_ids)
        row = prob_df[prob_df["Customer ID"] == selected_id].iloc[0]

        st.subheader(f"Forward {trained_horizon}-Day Forecast — Customer `{selected_id}`")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Customer ID", str(row["Customer ID"]))
        m2.metric("Recency", f"{row['Recency']:.0f} days")
        m3.metric("Frequency", f"{row['Frequency']:.0f} orders")
        m4.metric("Monetary", f"${row['Monetary']:,.2f}")
        m5.metric(f"Predicted {trained_horizon}d Revenue", f"${row['Predicted_90d_Revenue']:,.2f}")
        m6.metric("Customer Segment", str(row["Segment"]))

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.subheader("ML vs. Probability-Based 90-Day Forecast")
            fig_cmp, ax_cmp = plt.subplots(figsize=(5.5, 3.6))
            methods = ["Random Forest (ML)", "Probability-Based"]
            vals = [float(row["Predicted_90d_Revenue"]), float(row["Probability_CLV"])]
            ax_cmp.bar(methods, vals, color=["#1E3A8A", "#6D28D9"], width=0.48)
            ax_cmp.set_ylabel(f"Predicted {trained_horizon}-Day Revenue ($)")
            ax_cmp.set_title(f"Customer {selected_id}")
            ax_cmp.grid(axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig_cmp)
            plt.close(fig_cmp)

        with col_c2:
            st.subheader("Full Historical Features (Auto-Calculated)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Feature": "Recency (Days)", "Value": f"{row['Recency']:.0f}"},
                        {"Feature": "Frequency (Invoices)", "Value": f"{row['Frequency']:.0f}"},
                        {"Feature": "Monetary ($)", "Value": f"${row['Monetary']:,.2f}"},
                        {"Feature": "Average Order Value ($)", "Value": f"${row['Average Order Value']:,.2f}"},
                        {"Feature": "Customer Tenure (Days)", "Value": f"{row['Customer Tenure']:.0f}"},
                        {"Feature": "Total Quantity", "Value": f"{row['Total Quantity']:.0f}"},
                        {"Feature": "Probability-Based 90d CLV", "Value": f"${row['Probability_CLV']:,.2f}"},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

        st.info(PROBABILITY_MODEL_NOTES)

        # Holdout Ground Truth Comparison
        if holdout_df is not None and holdout_metrics is not None:
            st.markdown("---")
            st.subheader(
                f"Historical {trained_horizon}-Day Holdout Verification (Cutoff: {holdout_metrics['cutoff_date']})"
            )

            h_match = holdout_df[holdout_df["Customer ID"] == selected_id]
            if not h_match.empty:
                hr = h_match.iloc[0]
                hc1, hc2, hc3, hc4 = st.columns(4)
                hc1.metric("Holdout Predicted 90d", f"${hr['Predicted_Future_Revenue']:,.2f}")
                hc2.metric("Actual Future 90d Revenue", f"${hr['Actual_Future_Revenue']:,.2f}")
                hc3.metric("Error (Pred - Actual)", f"${hr['Error']:,.2f}")
                hc4.metric("Absolute Error", f"${hr['Absolute_Error']:,.2f}")
                st.caption(
                    f"Customer `{selected_id}` holdout features (<= {holdout_metrics['cutoff_date']}): "
                    f"Recency={hr['Recency']:.0f}d, Frequency={hr['Frequency']:.0f}, Monetary=${hr['Monetary']:,.2f}"
                )
            else:
                st.caption(
                    f"Customer `{selected_id}` made their first purchase after {holdout_metrics['cutoff_date']}, "
                    "so no pre-cutoff observation window exists for holdout ground truth."
                )

            hm1, hm2, hm3, hm4 = st.columns(4)
            hm1.metric("Holdout Customers", f"{holdout_metrics['n_holdout_customers']:,}")
            hm2.metric("Holdout MAE", f"${holdout_metrics['mae']:,.2f}")
            hm3.metric("Holdout RMSE", f"${holdout_metrics['rmse']:,.2f}")
            hm4.metric("Holdout R² Score", f"{holdout_metrics['r2']:.4f}")

            st.dataframe(
                holdout_df[
                    [
                        "Customer ID",
                        "Segment",
                        "Recency",
                        "Frequency",
                        "Monetary",
                        "Predicted_Future_Revenue",
                        "Actual_Future_Revenue",
                        "Error",
                        "Absolute_Error",
                    ]
                ].head(100),
                width="stretch",
                hide_index=True,
            )

            st.download_button(
                "Download Holdout Actual vs. Predicted Errors (CSV)",
                data=holdout_df.to_csv(index=False).encode("utf-8"),
                file_name="holdout_actual_vs_predicted.csv",
                mime="text/csv",
            )
        else:
            st.warning(
                f"Uploaded dataset spans <= {trained_horizon} days, so historical {trained_horizon}-day "
                "holdout ground truth is unavailable."
            )

        st.markdown("---")
        st.subheader("All Customer 90-Day CLV Predictions")
        export_cols = [
            "Customer ID",
            "Country",
            "Segment",
            "Recency",
            "Frequency",
            "Monetary",
            "Average Order Value",
            "Customer Tenure",
            "Total Quantity",
            "Predicted_90d_Revenue",
            "Probability_CLV",
        ]
        export_df = prob_df[export_cols].sort_values("Predicted_90d_Revenue", ascending=False).reset_index(drop=True)
        st.dataframe(export_df.head(50), width="stretch", hide_index=True)
        st.download_button(
            "Download All Customer Predictions (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="customer_clv_predictions.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # Page 4: Model Evaluation
    # ------------------------------------------------------------------
    elif page == "Page 4: Model Evaluation":
        st.header("Page 4: Model Evaluation")
        if model_bundle is None:
            st.warning(f"No trained model found at `{MODEL_PATH}`.")
            st.info("Run `python train.py` first to train `RandomForestRegressor` and save evaluation results.")
            return

        metrics = model_bundle["metrics"]
        test_res = model_bundle["test_results"]
        cutoff_display = model_bundle["cutoff_date"]

        if metrics is None and cleaned_df is not None:
            holdout_df, holdout_metrics = evaluate_holdout_customers(
                cleaned_df,
                model_bundle["model"],
                model_bundle["feature_columns"],
                horizon_days=int(model_bundle.get("horizon_days", 90)),
            )
            if holdout_metrics is not None and holdout_df is not None:
                metrics = {
                    **holdout_metrics,
                    "train_samples": "Pre-trained",
                    "test_samples": holdout_metrics["n_holdout_customers"],
                }
                test_res = holdout_df.rename(
                    columns={"Actual_Future_Revenue": "Actual", "Predicted_Future_Revenue": "Predicted"}
                )[["Actual", "Predicted"]]
                cutoff_display = holdout_metrics["cutoff_date"]

        imp_df = model_bundle["feature_importance"]

        if metrics is not None and test_res is not None:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("MAE", f"${metrics['mae']:,.2f}")
            e2.metric("RMSE", f"${metrics['rmse']:,.2f}")
            e3.metric("R² Score", f"{metrics['r2']:.4f}")
            e4.metric("Train / Test Customers", f"{metrics['train_samples']} / {metrics['test_samples']}")

            st.caption(
                f"Model: `{model_bundle['model_name']}` | Cutoff Date: `{cutoff_display}` | "
                f"Horizon: `{model_bundle['horizon_days']} days` | Status: `{model_bundle['trained_at']}`"
            )
        else:
            st.info(
                f"Loaded pre-trained `{model_bundle['model_name']}` (`{MODEL_PATH.name}`). "
                "Place or upload an Online Retail II CSV spanning > 90 days to evaluate MAE, RMSE, and R² on holdout data."
            )

        col_ev1, col_ev2 = st.columns(2)
        with col_ev1:
            st.subheader("Actual vs. Predicted CLV")
            if test_res is not None:
                fig_avp, ax_avp = plt.subplots(figsize=(6, 4.3))
                ax_avp.scatter(test_res["Actual"], test_res["Predicted"], alpha=0.7, color="#1E3A8A", edgecolors="white")
                max_v = float(max(test_res["Actual"].max(), test_res["Predicted"].max(), 1.0))
                ax_avp.plot([0, max_v], [0, max_v], linestyle="--", color="#DC2626", label="Ideal Fit (y = x)")
                ax_avp.set_xlabel("Actual Future Revenue ($)")
                ax_avp.set_ylabel("Predicted Future Revenue ($)")
                ax_avp.set_title("Random Forest Holdout Predictions")
                ax_avp.legend()
                ax_avp.grid(True, linestyle="--", alpha=0.4)
                plt.tight_layout()
                st.pyplot(fig_avp)
                plt.close(fig_avp)
            else:
                st.caption("Upload or add `data/online_retail.csv` to plot Actual vs. Predicted values.")

        with col_ev2:
            st.subheader("Feature Importance")
            ordered_imp = imp_df.sort_values("Importance", ascending=True)
            fig_imp, ax_imp = plt.subplots(figsize=(6, 4.3))
            ax_imp.barh(ordered_imp["Feature"], ordered_imp["Importance"] * 100.0, color="#6D28D9")
            ax_imp.set_xlabel("Importance (%)")
            ax_imp.set_title("Random Forest Feature Drivers")
            ax_imp.grid(axis="x", linestyle="--", alpha=0.4)
            plt.tight_layout()
            st.pyplot(fig_imp)
            plt.close(fig_imp)

    # ------------------------------------------------------------------
    # Page 5: Business Insights
    # ------------------------------------------------------------------
    elif page == "Page 5: Business Insights":
        st.header("Page 5: Business Insights")
        if cleaned_df is None:
            show_missing_dataset_instructions()
            return

        rfm_df = compute_customer_features(cleaned_df)
        high_val = rfm_df[rfm_df["Segment"] == "High-Value"].sort_values("Monetary", ascending=False)
        at_risk = rfm_df[rfm_df["Segment"] == "At-Risk"].sort_values("Monetary", ascending=False)

        total_rev = float(rfm_df["Monetary"].sum())
        hv_rev = float(high_val["Monetary"].sum())
        ar_rev = float(at_risk["Monetary"].sum())

        b1, b2, b3 = st.columns(3)
        b1.metric("High-Value Customers", f"{len(high_val):,}", f"${hv_rev:,.2f} historical spend")
        b2.metric("At-Risk Customers", f"{len(at_risk):,}", f"${ar_rev:,.2f} historical spend")
        b3.metric(
            "High-Value Revenue Share",
            f"{(hv_rev / total_rev * 100.0) if total_rev > 0 else 0.0:.1f}%",
        )

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.subheader("High-Value Customers")
            st.dataframe(
                high_val[["Customer ID", "Recency", "Frequency", "Monetary", "Average Order Value", "Country"]].head(20),
                width="stretch",
                hide_index=True,
            )
        with col_b2:
            st.subheader("At-Risk Customers")
            st.dataframe(
                at_risk[["Customer ID", "Recency", "Frequency", "Monetary", "Average Order Value", "Country"]].head(20),
                width="stretch",
                hide_index=True,
            )

        st.subheader("Customer Retention Recommendations")
        st.markdown(
            """
            - **High-Value Customers:** Protect loyalty with VIP perks, early access to new inventory, priority support, and personalized bundle offers rather than heavy discounting.
            - **Medium-Value Customers:** Increase order frequency and basket size via targeted cross-sell emails and tiered free-shipping thresholds.
            - **Low-Value Customers:** Use automated onboarding and low-cost seasonal promotions to encourage a repeat purchase while keeping marketing spend below expected CLV.
            - **At-Risk Customers:** Trigger win-back campaigns focused first on historically high-spending accounts whose Recency has climbed sharply, pairing time-bound incentives with reactivation feedback surveys.
            """
        )


if __name__ == "__main__":
    main()
