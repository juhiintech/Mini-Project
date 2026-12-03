"""Commercial-grade Customer Lifetime Value (CLV) Intelligence Dashboard built with Streamlit."""

from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd
import streamlit as st

from data_preprocessing import (
    inspect_raw_data,
    load_csv_data,
    load_sample_dataset,
    preprocess_transactions,
)
from eda import (
    compute_category_breakdown,
    compute_demographic_breakdown,
    compute_eda_summary,
    compute_monthly_trends,
    compute_revenue_pareto,
    compute_yearly_trends,
)
from clv_prediction import (
    CLVPipelineResult,
    evaluate_trained_models_on_new_data,
    generate_sample_new_test_transactions,
    predict_custom_customer,
    predict_individual_customer,
    run_full_clv_pipeline,
)
from customer_segmentation import get_segment_recommendations
from database import CLVDatabase
import visualizations as viz


st.set_page_config(
    page_title="CLV Intelligence Studio | Predictive Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply clean commercial BI styling with light canvas, navy headers, and purple accents."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        section[data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid #1E293B;
        }
        section[data-testid="stSidebar"] * {
            color: #E2E8F0 !important;
        }
        section[data-testid="stSidebar"] .stRadio label {
            padding: 6px 8px;
            border-radius: 6px;
        }
        .bi-header {
            background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 58%, #6D28D9 100%);
            padding: 1.35rem 1.75rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        }
        .bi-header h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .bi-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.92rem;
            color: #CBD5E1;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #1E3A8A;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
        .kpi-card.purple {
            border-top-color: #6D28D9;
        }
        .kpi-card.danger {
            border-top-color: #DC2626;
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.3rem;
        }
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
            margin-bottom: 1rem;
        }
        .segment-badge {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            color: #FFFFFF;
        }
        .rec-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #1E3A8A;
            border-radius: 10px;
            padding: 1.1rem 1.3rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px 8px 0 0;
            padding: 8px 16px;
            font-weight: 600;
            color: #475569;
        }
        .stTabs [aria-selected="true"] {
            background-color: #EEF2FF !important;
            color: #1E3A8A !important;
            border-color: #1E3A8A !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", accent: str = "navy") -> None:
    cls = "kpi-card"
    if accent == "purple":
        cls += " purple"
    elif accent == "danger":
        cls += " danger"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_db() -> CLVDatabase:
    if "db" not in st.session_state:
        st.session_state["db"] = CLVDatabase()
    return st.session_state["db"]


def _compute_df_signature(df: pd.DataFrame, dataset_name: str, holdout_days: int, discount_rate: float) -> str:
    payload = f"{dataset_name}|{len(df)}|{df['TotalAmount'].sum():.2f}|{holdout_days}|{discount_rate:.4f}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def load_and_initialize_dataset(
    raw_df: pd.DataFrame,
    dataset_name: str,
    holdout_days: int = 90,
    discount_rate_annual: float = 0.10,
    enable_ml_tuning: bool = True,
) -> None:
    """Preprocess raw dataset, execute CLV modeling pipeline, and persist snapshot to SQLite."""
    raw_info = inspect_raw_data(raw_df)
    cleaned_df, quality_report = preprocess_transactions(raw_df)

    pipeline_result = run_full_clv_pipeline(
        cleaned_df,
        holdout_days=holdout_days,
        discount_rate_annual=discount_rate_annual,
        enable_ml_tuning=enable_ml_tuning,
    )

    sig = _compute_df_signature(cleaned_df, dataset_name, holdout_days, discount_rate_annual)
    db = get_db()

    if st.session_state.get("persisted_sig") != sig:
        dataset_id = db.save_dataset_info(
            dataset_name=dataset_name,
            raw_row_count=quality_report.raw_rows,
            cleaned_row_count=quality_report.cleaned_rows,
            customer_count=quality_report.cleaned_customers,
            date_min=quality_report.date_min,
            date_max=quality_report.date_max,
            total_revenue=float(cleaned_df["TotalAmount"].sum()),
            notes=f"Holdout={pipeline_result.ml_result.holdout_days}d | Best ML={pipeline_result.ml_result.best_model_name}",
        )
        db.save_customer_profiles(dataset_id, pipeline_result.master_clv_df)
        db.save_batch_predictions(
            dataset_id,
            pipeline_result.master_clv_df,
            best_ml_model=pipeline_result.ml_result.best_model_name,
        )
        db.save_model_evaluations(
            dataset_id,
            pipeline_result.model_comparison_df,
            train_size=pipeline_result.ml_result.train_size,
            test_size=pipeline_result.ml_result.test_size,
            cutoff_date=pipeline_result.ml_result.cutoff_date,
        )
        st.session_state["dataset_id"] = dataset_id
        st.session_state["persisted_sig"] = sig

    st.session_state["raw_info"] = raw_info
    st.session_state["raw_df"] = raw_df
    st.session_state["cleaned_df"] = cleaned_df
    st.session_state["quality_report"] = quality_report
    st.session_state["dataset_name"] = dataset_name
    st.session_state["pipeline_result"] = pipeline_result


def ensure_session_ready() -> None:
    """Auto-load bundled sample dataset on initial launch so dashboard works out of the box."""
    if "pipeline_result" not in st.session_state:
        with st.spinner("Initializing CLV Intelligence Studio with sample dataset..."):
            sample_raw = load_sample_dataset()
            load_and_initialize_dataset(sample_raw, dataset_name="sample_transactions.csv")


def render_executive_dashboard(
    cleaned_df: pd.DataFrame, pipeline: CLVPipelineResult
) -> None:
    kpis = pipeline.dashboard_kpis
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card("Total Customers", f"{kpis['total_customers']:,}", "Active & historical base")
    with c2:
        render_kpi_card("Total Revenue", f"${kpis['total_revenue']:,.0f}", "Historical gross spend", accent="purple")
    with c3:
        render_kpi_card("Average CLV (365d)", f"${kpis['average_clv']:,.2f}", "Hybrid predicted value")
    with c4:
        render_kpi_card("Highest Pred. CLV", f"${kpis['highest_predicted_clv']:,.2f}", "Top customer 365d", accent="purple")
    with c5:
        render_kpi_card("High-Value Count", f"{kpis['high_value_count']:,}", "VIP & Champion tier")
    with c6:
        render_kpi_card("At-Risk Count", f"{kpis['at_risk_count']:,}", "Churn watch cohort", accent="danger")

    if pipeline.warnings:
        with st.expander("Pipeline Diagnostics & Statistical Notes", expanded=False):
            for w in pipeline.warnings:
                st.warning(w)

    col_a, col_b = st.columns([1.05, 1.15])
    with col_a:
        st.plotly_chart(viz.plot_clv_horizons_summary(pipeline.master_clv_df), width="stretch")
    with col_b:
        st.plotly_chart(viz.plot_segmentation_breakdown(pipeline.segment_summary_df), width="stretch")

    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Top 10 Highest Predicted CLV Customers")
        top_cols = [
            "CustomerID",
            "MonetaryValue",
            "Frequency",
            "P_Alive",
            "Prob_CLV_365d",
            "ML_CLV_365d",
            "Predicted_CLV_365d",
            "Segment",
        ]
        st.dataframe(
            pipeline.master_clv_df[top_cols].head(10),
            width="stretch",
            hide_index=True,
        )
    with col_d:
        st.subheader("Priority At-Risk Watchlist (High Historical Value)")
        at_risk = (
            pipeline.master_clv_df[pipeline.master_clv_df["Segment"] == "At-Risk Customers"]
            .sort_values("MonetaryValue", ascending=False)
        )
        if at_risk.empty:
            st.info("No customers currently classified as At-Risk.")
        else:
            st.dataframe(
                at_risk[["CustomerID", "Recency", "Frequency", "MonetaryValue", "P_Alive", "Predicted_CLV_365d"]].head(10),
                width="stretch",
                hide_index=True,
            )


def render_dataset_management() -> None:
    st.subheader("Dataset Upload & Quality Governance")
    col_u1, col_u2 = st.columns([1.6, 1.0])
    with col_u1:
        uploaded = st.file_uploader(
            "Upload Customer Transaction Dataset (CSV)",
            type=["csv"],
            help="Expected columns: CustomerID, InvoiceDate, InvoiceNo, Quantity, UnitPrice, TotalAmount (and optional CustomerAge, Gender, ProductCategory).",
        )
    with col_u2:
        st.markdown("<br>", unsafe_allow_html=True)
        use_sample_btn = st.button("Reload Built-in Sample Dataset", width="stretch")

    if uploaded is not None:
        file_key = f"{uploaded.name}_{uploaded.size}"
        if st.session_state.get("last_uploaded_key") != file_key:
            try:
                raw_df = load_csv_data(uploaded)
                with st.spinner(f"Validating, cleaning, and modeling '{uploaded.name}'..."):
                    load_and_initialize_dataset(
                        raw_df,
                        dataset_name=uploaded.name,
                        holdout_days=st.session_state.get("cfg_holdout", 90),
                        discount_rate_annual=st.session_state.get("cfg_discount", 0.10),
                        enable_ml_tuning=st.session_state.get("cfg_tuning", True),
                    )
                st.session_state["last_uploaded_key"] = file_key
                st.success(f"Successfully loaded and modeled `{uploaded.name}`!")
            except Exception as exc:
                st.error(f"Dataset validation error: {exc}")

    if use_sample_btn:
        try:
            raw_df = load_sample_dataset()
            with st.spinner("Reloading sample dataset and retraining models..."):
                load_and_initialize_dataset(
                    raw_df,
                    dataset_name="sample_transactions.csv",
                    holdout_days=st.session_state.get("cfg_holdout", 90),
                    discount_rate_annual=st.session_state.get("cfg_discount", 0.10),
                    enable_ml_tuning=st.session_state.get("cfg_tuning", True),
                )
            st.session_state["last_uploaded_key"] = None
            st.success("Built-in sample dataset reloaded.")
        except Exception as exc:
            st.error(f"Failed to load sample dataset: {exc}")

    report = st.session_state["quality_report"]
    cleaned_df = st.session_state["cleaned_df"]
    raw_info = st.session_state["raw_info"]

    q1, q2, q3, q4, q5 = st.columns(5)
    with q1:
        render_kpi_card("Raw Rows", f"{report.raw_rows:,}", f"Dataset: {st.session_state['dataset_name']}")
    with q2:
        render_kpi_card("Cleaned Rows", f"{report.cleaned_rows:,}", f"{report.cleaned_customers:,} unique customers", accent="purple")
    with q3:
        render_kpi_card("Duplicates Removed", f"{report.duplicate_rows_removed:,}", "Exact duplicate records")
    with q4:
        render_kpi_card(
            "Filtered Invalid",
            f"{report.invalid_dates_removed + report.missing_customer_id_removed + report.non_positive_rows_removed:,}",
            "Bad dates / <=0 values",
            accent="danger",
        )
    with q5:
        render_kpi_card("Calculated Totals", f"{report.computed_total_amount_rows:,}", "Quantity x UnitPrice")

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("#### Missing Values Audit (Raw Dataset)")
        miss_df = pd.DataFrame(
            [{"Column": k, "MissingCount": v} for k, v in raw_info["missing_counts"].items()]
        )
        st.dataframe(miss_df, width="stretch", hide_index=True)
    with col_m2:
        st.markdown("#### Schema Mapping & Date Coverage")
        map_df = pd.DataFrame(
            [{"Source Column": k, "Canonical Field": v} for k, v in report.column_mapping.items()]
        )
        st.dataframe(map_df, width="stretch", hide_index=True)
        st.caption(f"Valid transaction window: **{report.date_min}** to **{report.date_max}**")

    if report.warnings:
        for w in report.warnings:
            st.info(w)

    st.markdown("#### Cleaned Transaction Preview")
    st.dataframe(cleaned_df.head(100), width="stretch", hide_index=True)
    csv_bytes = cleaned_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Cleaned Transactions (CSV)",
        data=csv_bytes,
        file_name="cleaned_transactions.csv",
        mime="text/csv",
    )


def render_eda(cleaned_df: pd.DataFrame, pipeline: CLVPipelineResult) -> None:
    summary = compute_eda_summary(cleaned_df)
    rfm_df = pipeline.master_clv_df

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Customers", f"{summary['total_customers']:,}", f"Repeat rate: {summary['repeat_rate']}%")
    with k2:
        render_kpi_card("Total Orders", f"{summary['total_transactions']:,}", f"{summary['total_line_items']:,} line items", accent="purple")
    with k3:
        render_kpi_card("Total Revenue", f"${summary['total_revenue']:,.2f}", f"{summary['date_min']} → {summary['date_max']}")
    with k4:
        render_kpi_card("Avg Purchase Value", f"${summary['avg_purchase_value']:,.2f}", "Revenue per invoice", accent="purple")
    with k5:
        render_kpi_card("Avg Frequency", f"{summary['avg_purchase_frequency']:.2f}", "Orders per customer")

    monthly_df = compute_monthly_trends(cleaned_df)
    yearly_df = compute_yearly_trends(cleaned_df)

    t1, t2 = st.columns([1.65, 1.0])
    with t1:
        st.plotly_chart(viz.plot_monthly_revenue_trend(monthly_df), width="stretch")
    with t2:
        st.plotly_chart(viz.plot_yearly_revenue_trend(yearly_df), width="stretch")

    st.plotly_chart(viz.plot_purchase_distributions(rfm_df), width="stretch")

    pareto_df, pareto_stats = compute_revenue_pareto(rfm_df)
    p1, p2 = st.columns([1.35, 1.0])
    with p1:
        st.plotly_chart(viz.plot_pareto_revenue(pareto_df), width="stretch")
    with p2:
        st.markdown("#### Revenue Concentration Highlights")
        render_kpi_card("Top 10% Customers Share", f"{pareto_stats['top_10_pct_share']:.1f}%", "of historical revenue")
        render_kpi_card("Top 20% Customers Share", f"{pareto_stats['top_20_pct_share']:.1f}%", "Pareto 80/20 benchmark", accent="purple")
        render_kpi_card("Top 50% Customers Share", f"{pareto_stats['top_50_pct_share']:.1f}%", "Upper half contribution")

    st.plotly_chart(viz.plot_rfm_scatter(rfm_df), width="stretch")

    cat_df = compute_category_breakdown(cleaned_df)
    demo = compute_demographic_breakdown(cleaned_df)
    d1, d2 = st.columns(2)
    with d1:
        if cat_df is not None and not cat_df.empty:
            st.plotly_chart(viz.plot_category_revenue(cat_df), width="stretch")
        else:
            st.info("Upload a dataset with `ProductCategory` to inspect category revenue breakdown.")
    with d2:
        fig_corr = viz.plot_rfm_correlation_heatmap_mpl(rfm_df)
        st.pyplot(fig_corr, width="stretch")

    if demo:
        st.markdown("#### Customer Demographics Breakdown")
        dc1, dc2 = st.columns(2)
        if "gender" in demo:
            with dc1:
                st.dataframe(demo["gender"], width="stretch", hide_index=True)
        if "age_group" in demo:
            with dc2:
                st.dataframe(demo["age_group"], width="stretch", hide_index=True)

    st.markdown("#### Customer RFM Table")
    rfm_cols = [
        "CustomerID",
        "Recency",
        "Frequency",
        "MonetaryValue",
        "AverageOrderValue",
        "CustomerTenure",
        "AvgDaysBetweenPurchases",
        "R_Score",
        "F_Score",
        "M_Score",
        "RFM_Score",
        "RFM_Tier",
    ]
    st.dataframe(rfm_df[rfm_cols], width="stretch", hide_index=True)


def render_modeling_page(cleaned_df: pd.DataFrame, pipeline: CLVPipelineResult) -> None:
    st.subheader("Probabilistic & Machine Learning Modeling Workbench")

    with st.expander("Modeling Configuration & Retraining Controls", expanded=False):
        c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
        with c1:
            holdout_days = st.number_input("Temporal Holdout Window (Days)", min_value=14, max_value=180, value=int(st.session_state.get("cfg_holdout", 90)), step=15)
        with c2:
            discount_pct = st.number_input("Annual Discount Rate (%)", min_value=0.0, max_value=30.0, value=float(st.session_state.get("cfg_discount", 0.10) * 100.0), step=1.0)
        with c3:
            enable_tuning = st.checkbox("Enable CV Hyperparameter Tuning", value=bool(st.session_state.get("cfg_tuning", True)))
        with c4:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Re-run Modeling Pipeline", type="primary", width="stretch"):
                st.session_state["cfg_holdout"] = int(holdout_days)
                st.session_state["cfg_discount"] = float(discount_pct) / 100.0
                st.session_state["cfg_tuning"] = bool(enable_tuning)
                with st.spinner("Retraining probabilistic & ML models..."):
                    load_and_initialize_dataset(
                        st.session_state["raw_df"],
                        dataset_name=st.session_state["dataset_name"],
                        holdout_days=int(holdout_days),
                        discount_rate_annual=float(discount_pct) / 100.0,
                        enable_ml_tuning=bool(enable_tuning),
                    )
                st.rerun()

    tab_prob, tab_ml = st.tabs(["Probabilistic Models (BG/NBD & Gamma-Gamma)", "Machine Learning Models & Benchmark"])

    with tab_prob:
        prob = pipeline.prob_result
        assump = prob.assumptions

        a1, a2, a3, a4 = st.columns(4)
        with a1:
            render_kpi_card("BG/NBD Status", "Converged" if prob.bgnbd_converged else "Fallback", f"Customers: {assump['n_customers']}")
        with a2:
            render_kpi_card("Gamma-Gamma Status", "Valid (q > 1)" if prob.gamma_gamma_valid_q else "Stabilized", f"Repeat buyers: {assump['n_repeat_buyers']} ({assump['repeat_buyer_pct']}%)", accent="purple")
        with a3:
            corr_txt = f"{assump['freq_monetary_corr']:.3f}" if assump["freq_monetary_corr"] is not None else "N/A"
            render_kpi_card("Freq-Spend Correlation", corr_txt, "Passed (< 0.30)" if assump["independence_passed"] else "Warning (>= 0.30)")
        with a4:
            render_kpi_card("Mean P(Alive)", f"{pipeline.dashboard_kpis['avg_p_alive_pct']}%", "Expected active cohort", accent="purple")

        st.info(assump["independence_note"])

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown("#### Fitted BG/NBD Parameters")
            if prob.bgnbd_params:
                st.dataframe(
                    pd.DataFrame([{"Parameter": k, "Estimate": v} for k, v in prob.bgnbd_params.items()]),
                    width="stretch",
                    hide_index=True,
                )
        with p_col2:
            st.markdown("#### Fitted Gamma-Gamma Parameters")
            if prob.gamma_gamma_params:
                st.dataframe(
                    pd.DataFrame([{"Parameter": k, "Estimate": v} for k, v in prob.gamma_gamma_params.items()]),
                    width="stretch",
                    hide_index=True,
                )

        st.plotly_chart(viz.plot_p_alive_matrix(pipeline.master_clv_df), width="stretch")
        st.plotly_chart(viz.plot_clv_horizons_summary(pipeline.master_clv_df), width="stretch")

    with tab_ml:
        ml = pipeline.ml_result
        if pipeline.model_comparison_df.empty:
            st.warning("Model comparison unavailable for the current dataset due to insufficient temporal span or customer count.")
            return

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Best ML Model", ml.best_model_name, "Lowest holdout RMSE")
        with m2:
            render_kpi_card("Temporal Cutoff", ml.cutoff_date, f"Target horizon: {ml.holdout_days} days", accent="purple")
        with m3:
            render_kpi_card("Train / Test Split", f"{ml.train_size} / {ml.test_size}", "Zero-leakage observation split")
        with m4:
            xgb_lbl = "Enabled" if ml.xgboost_available else "Not Installed (Skipped)"
            render_kpi_card("XGBoost Status", xgb_lbl, "Optional booster", accent="purple")

        st.markdown("#### Model Evaluation Comparison (ML vs. Probabilistic Holdout)")
        display_comp = pipeline.model_comparison_df.copy()
        if "Best_Params" in display_comp.columns:
            display_comp["Best_Params"] = display_comp["Best_Params"].apply(lambda x: str(x) if x else "Default")
        st.dataframe(display_comp, width="stretch", hide_index=True)

        st.plotly_chart(viz.plot_model_comparison(pipeline.model_comparison_df), width="stretch")

        v1, v2 = st.columns(2)
        with v1:
            available_models = list(ml.test_predictions.keys())
            if pipeline.prob_result.holdout_metrics:
                available_models.append("BG/NBD + Gamma-Gamma")
            chosen_model = st.selectbox("Inspect Actual vs. Predicted Scatter", available_models, index=0)
            if chosen_model == "BG/NBD + Gamma-Gamma":
                hm = pipeline.prob_result.holdout_metrics
                st.plotly_chart(viz.plot_actual_vs_predicted(hm["y_true"], hm["y_pred"], chosen_model), width="stretch")
            elif chosen_model in ml.test_predictions:
                tp = ml.test_predictions[chosen_model]
                st.plotly_chart(viz.plot_actual_vs_predicted(tp["y_true"], tp["y_pred"], chosen_model), width="stretch")
        with v2:
            imp_models = list(ml.feature_importance_df["Model"].unique()) if not ml.feature_importance_df.empty else []
            if imp_models:
                default_idx = imp_models.index(ml.best_model_name) if ml.best_model_name in imp_models else 0
                imp_choice = st.selectbox("Inspect Feature Importance", imp_models, index=default_idx)
                st.plotly_chart(viz.plot_feature_importance(ml.feature_importance_df, imp_choice), width="stretch")


def render_predictions_page(cleaned_df: pd.DataFrame, pipeline: CLVPipelineResult) -> None:
    st.subheader("Individual & Custom Customer CLV Predictions")
    tab_ind, tab_cust = st.tabs(["Individual Customer Lookup", "Custom Behavioral Simulator"])
    db = get_db()
    dataset_id = st.session_state.get("dataset_id")

    with tab_ind:
        cust_ids = sorted(pipeline.master_clv_df["CustomerID"].astype(str).unique().tolist())
        selected_cid = st.selectbox("Select Customer ID", cust_ids, index=0)
        pred = predict_individual_customer(pipeline, cleaned_df, selected_cid)

        seg = pred["segment"]
        seg_color = {"High Value Customers": "#1E3A8A", "Medium Value Customers": "#6D28D9", "Low Value Customers": "#475569", "At-Risk Customers": "#DC2626"}.get(seg, "#1E3A8A")
        st.markdown(
            f"**Customer:** `{selected_cid}` &nbsp;|&nbsp; **RFM Tier:** `{pred['rfm_tier']}` &nbsp;|&nbsp; "
            f"<span class='segment-badge' style='background:{seg_color};'>{seg}</span>",
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            render_kpi_card("Recency", f"{pred['recency_days']:.0f} days", f"Tenure: {pred['tenure_days']:.0f} days")
        with c2:
            render_kpi_card("Frequency / Monetary", f"{pred['frequency']} orders", f"Total: ${pred['monetary_value']:,.2f}", accent="purple")
        with c3:
            render_kpi_card("P(Alive)", f"{pred['p_alive']*100:.1f}%", "BG/NBD active probability")
        with c4:
            render_kpi_card("Pred. Avg Order Value", f"${pred['predicted_avg_order_value']:,.2f}", f"Exp. 365d orders: {pred['expected_purchases_365d']:.2f}", accent="purple")
        with c5:
            render_kpi_card("Hybrid 365d CLV", f"${pred['hybrid_clv_365d']:,.2f}", f"Prob: ${pred['prob_clv_365d']:,.0f} | ML: ${pred['ml_clv_365d']:,.0f}")

        horizon_rows = [
            {
                "Horizon": f"{h} Days",
                "Expected Purchases (BG/NBD)": pred[f"expected_purchases_{h}d"],
                "Probabilistic CLV ($)": pred[f"prob_clv_{h}d"],
                f"ML CLV ({pred['best_ml_model']}) ($)": pred[f"ml_clv_{h}d"],
            }
            for h in (30, 90, 180, 365)
        ]

        h_col1, h_col2 = st.columns([1.2, 1.0])
        with h_col1:
            st.plotly_chart(viz.plot_customer_horizon_forecast(pred), width="stretch")
        with h_col2:
            st.markdown("#### Multi-Horizon Prediction Breakdown")
            st.dataframe(pd.DataFrame(horizon_rows), width="stretch", hide_index=True)
            if st.button("Save Individual Prediction to SQLite History", key="save_ind_btn"):
                db.save_single_prediction(dataset_id, pred)
                st.success(f"Saved prediction snapshot for `{selected_cid}` to database.")

        st.markdown(f"#### Transaction History for `{selected_cid}`")
        st.dataframe(pred["history_df"], width="stretch", hide_index=True)

    with tab_cust:
        st.markdown("Enter custom behavioral metrics below to predict future lifetime value in real time:")
        with st.form("custom_clv_form"):
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                cust_label = st.text_input("Customer Label / Reference ID", value="PROSPECT-001")
                recency_days = st.number_input("Recency (Days Since Last Purchase)", min_value=0, max_value=1500, value=25)
                frequency = st.number_input("Purchase Frequency (Total Orders)", min_value=1, max_value=500, value=6)
            with fc2:
                avg_order_value = st.number_input("Average Order Value ($)", min_value=1.0, max_value=50000.0, value=120.0, step=10.0)
                tenure_days = st.number_input("Customer Tenure (Days Since First Purchase)", min_value=1, max_value=3000, value=240)
            with fc3:
                total_tx = st.number_input("Total Line Items / Transactions", min_value=1, max_value=2000, value=8)
                avg_gap = st.number_input("Avg Days Between Purchases", min_value=1.0, max_value=730.0, value=38.0, step=1.0)
            submitted = st.form_submit_button("Generate Real-Time CLV Prediction", type="primary")

        if submitted or "last_custom_pred" in st.session_state:
            if submitted:
                custom_pred = predict_custom_customer(
                    pipeline,
                    recency_days=float(recency_days),
                    frequency=int(frequency),
                    avg_order_value=float(avg_order_value),
                    tenure_days=float(tenure_days),
                    total_transactions=int(total_tx),
                    avg_days_between=float(avg_gap),
                    customer_label=cust_label.strip() or "Custom-Profile",
                )
                st.session_state["last_custom_pred"] = custom_pred
                db.save_single_prediction(dataset_id, custom_pred)
                st.success(f"Prediction generated and saved to SQLite history for `{custom_pred['customer_id']}`.")

            cp = st.session_state["last_custom_pred"]
            sc1, sc2, sc3, sc4 = st.columns(4)
            with sc1:
                render_kpi_card("Predicted Segment", cp["segment"], f"Est. RFM Score: {cp['rfm_score']}/12")
            with sc2:
                render_kpi_card("P(Alive)", f"{cp['p_alive']*100:.1f}%", f"Exp. 365d orders: {cp['expected_purchases_365d']:.2f}", accent="purple")
            with sc3:
                render_kpi_card("Probabilistic 365d CLV", f"${cp['prob_clv_365d']:,.2f}", f"Exp. AOV: ${cp['predicted_avg_order_value']:,.2f}")
            with sc4:
                render_kpi_card("ML 365d CLV", f"${cp['ml_clv_365d']:,.2f}", f"Model: {cp['best_ml_model']}", accent="purple")

            st.plotly_chart(viz.plot_customer_horizon_forecast(cp), width="stretch")


def render_segmentation_page(pipeline: CLVPipelineResult) -> None:
    st.subheader("CLV-Driven Customer Segmentation & Actionable Strategy")

    st.plotly_chart(viz.plot_segmentation_breakdown(pipeline.segment_summary_df), width="stretch")

    st.markdown("#### Segment Performance Summary")
    st.dataframe(pipeline.segment_summary_df, width="stretch", hide_index=True)

    st.markdown("#### Strategic Business Recommendations by Segment")
    recs = get_segment_recommendations(pipeline.segment_summary_df)
    r_cols = st.columns(2)
    for idx, rec in enumerate(recs):
        with r_cols[idx % 2]:
            actions_html = "".join(f"<li>{a}</li>" for a in rec["actions"])
            kpis_html = " &bull; ".join(rec["kpis"])
            st.markdown(
                f"""
                <div class="rec-card" style="border-left-color: {rec['color']};">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <strong style="font-size:1.05rem;color:#0F172A;">{rec['segment']}</strong>
                        <span class="segment-badge" style="background:{rec['color']};">{rec['customer_count']} customers ({rec['customer_pct']:.1f}%)</span>
                    </div>
                    <div style="font-size:0.84rem;color:#475569;margin-top:0.35rem;">
                        <strong>Focus:</strong> {rec['priority']} &nbsp;|&nbsp; <strong>Avg 365d CLV:</strong> ${rec['avg_clv']:,.2f} &nbsp;|&nbsp; <strong>Avg P(Alive):</strong> {rec['avg_p_alive']:.1f}%
                    </div>
                    <p style="font-size:0.87rem;color:#334155;margin:0.45rem 0 0.35rem 0;">{rec['objective']}</p>
                    <ul style="font-size:0.85rem;color:#334155;margin:0.25rem 0 0.5rem 1.1rem;">{actions_html}</ul>
                    <div style="font-size:0.78rem;color:#64748B;"><strong>Track KPIs:</strong> {kpis_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Segment Customer Explorer")
    seg_filter = st.multiselect(
        "Filter by Segment",
        options=pipeline.segment_summary_df["Segment"].tolist(),
        default=pipeline.segment_summary_df["Segment"].tolist(),
    )
    filtered = pipeline.master_clv_df[pipeline.master_clv_df["Segment"].isin(seg_filter)]
    cols_show = [
        "CustomerID",
        "Segment",
        "RFM_Tier",
        "Recency",
        "Frequency",
        "MonetaryValue",
        "P_Alive",
        "Prob_CLV_30d",
        "Prob_CLV_90d",
        "Prob_CLV_180d",
        "Prob_CLV_365d",
        "ML_CLV_365d",
        "Predicted_CLV_365d",
    ]
    st.dataframe(filtered[cols_show], width="stretch", hide_index=True)
    st.download_button(
        "Export Segmented CLV Table (CSV)",
        data=filtered[cols_show].to_csv(index=False).encode("utf-8"),
        file_name="clv_customer_segments.csv",
        mime="text/csv",
    )


def render_database_history_page() -> None:
    st.subheader("SQLite Prediction History & Model Audit Log")
    db = get_db()

    h_col1, h_col2 = st.columns([4, 1])
    with h_col2:
        if st.button("Clear All Stored History", type="secondary", width="stretch"):
            db.clear_history()
            st.session_state.pop("persisted_sig", None)
            st.success("Database history cleared.")
            st.rerun()

    t_pred, t_eval, t_ds, t_prof = st.tabs(
        ["Predictions Log", "Model Evaluations", "Uploaded Datasets", "Customer Profiles"]
    )
    with t_pred:
        pred_type = st.selectbox("Filter Prediction Type", ["All", "individual", "custom", "batch"], index=0)
        df_preds = db.get_predictions(
            prediction_type=None if pred_type == "All" else pred_type, limit=500
        )
        st.dataframe(df_preds, width="stretch", hide_index=True)
    with t_eval:
        st.dataframe(db.get_model_evaluations(limit=200), width="stretch", hide_index=True)
    with t_ds:
        st.dataframe(db.get_datasets(limit=50), width="stretch", hide_index=True)
    with t_prof:
        st.dataframe(db.get_customer_profiles(limit=500), width="stretch", hide_index=True)


def render_test_new_data_page(cleaned_df: pd.DataFrame, pipeline: CLVPipelineResult) -> None:
    st.subheader("Test Trained Models on New / Unseen Data")
    ml = pipeline.ml_result
    ds_name = st.session_state.get("dataset_name", "sample_transactions.csv")

    st.info(
        f"**Active Trained Models:** Trained on `{ds_name}` "
        f"({pipeline.dashboard_kpis['total_customers']:,} customers | Best ML Model: `{ml.best_model_name}` | "
        f"Probabilistic: `BG/NBD + Gamma-Gamma`). Upload any new CSV below to score and verify accuracy "
        "without overwriting the trained models."
    )

    sample_test_df = generate_sample_new_test_transactions(pipeline, cleaned_df, days_forward=90, seed=99)
    sample_test_csv = sample_test_df.to_csv(index=False).encode("utf-8")

    col_t1, col_t2, col_t3 = st.columns([1.8, 1.0, 1.0])
    with col_t1:
        test_file = st.file_uploader(
            "Upload New Test Dataset (CSV)",
            type=["csv"],
            key="new_test_csv_uploader",
            help=(
                "Accepts: (1) Future/unseen transactions CSV (CustomerID, InvoiceDate, TotalAmount or Quantity & UnitPrice), "
                "(2) Standalone unseen-cohort transactions CSV, or "
                "(3) Customer-level ground-truth CSV with Recency, Frequency, MonetaryValue, and ActualCLV."
            ),
        )
    with col_t2:
        st.markdown("<br>", unsafe_allow_html=True)
        run_sample_test = st.button("Test on 90-Day Unseen Sample Data", type="primary", width="stretch")
    with col_t3:
        st.markdown("<br>", unsafe_allow_html=True)
        st.download_button(
            "Download Sample Test CSV",
            data=sample_test_csv,
            file_name="sample_new_test_transactions.csv",
            mime="text/csv",
            width="stretch",
        )

    if test_file is not None:
        test_key = f"{test_file.name}_{test_file.size}"
        if st.session_state.get("last_test_file_key") != test_key:
            try:
                new_raw = load_csv_data(test_file)
                with st.spinner(f"Evaluating trained models against '{test_file.name}'..."):
                    eval_res = evaluate_trained_models_on_new_data(
                        pipeline,
                        new_raw,
                        trained_transactions_df=cleaned_df,
                        holdout_days=st.session_state.get("cfg_holdout", 90),
                    )
                st.session_state["new_data_eval_result"] = eval_res
                st.session_state["last_test_file_key"] = test_key
                st.session_state["last_test_name"] = test_file.name
                get_db().save_model_evaluations(
                    st.session_state.get("dataset_id"),
                    eval_res["metrics_df"],
                    train_size=ml.train_size,
                    test_size=eval_res["n_evaluated"],
                    cutoff_date=f"NewTest:{test_file.name}",
                )
                st.success(f"Accuracy evaluation completed on `{test_file.name}`!")
            except Exception as exc:
                st.error(f"Could not evaluate uploaded test dataset: {exc}")

    if run_sample_test:
        try:
            with st.spinner("Evaluating trained models on generated 90-day unseen transactions..."):
                eval_res = evaluate_trained_models_on_new_data(
                    pipeline,
                    sample_test_df,
                    trained_transactions_df=cleaned_df,
                    holdout_days=90,
                )
            st.session_state["new_data_eval_result"] = eval_res
            st.session_state["last_test_file_key"] = "sample_90d_test"
            st.session_state["last_test_name"] = "sample_new_test_transactions.csv"
            get_db().save_model_evaluations(
                st.session_state.get("dataset_id"),
                eval_res["metrics_df"],
                train_size=ml.train_size,
                test_size=eval_res["n_evaluated"],
                cutoff_date="NewTest:sample_90d",
            )
            st.success("Evaluated trained models on 90-day unseen sample test transactions!")
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")

    eval_res = st.session_state.get("new_data_eval_result")
    if eval_res is None:
        st.markdown(
            """
            <div class="section-card">
                <strong>Ready to Test Model Accuracy</strong><br>
                Upload a new CSV file above or click <em>"Test on 90-Day Unseen Sample Data"</em> to score your trained
                Probabilistic (BG/NBD + Gamma-Gamma) and Machine Learning models against real unseen outcomes and inspect
                <code>RMSE</code>, <code>MAE</code>, <code>R²</code>, <code>MAPE</code>, and per-customer error diagnostics.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    metrics_df = eval_res["metrics_df"]
    best_row = metrics_df.iloc[0]
    st.markdown(
        f"**Evaluation Mode:** `{eval_res['evaluation_mode']}` &nbsp;|&nbsp; "
        f"**Test Source:** `{st.session_state.get('last_test_name', 'Uploaded CSV')}`"
    )
    st.caption(eval_res["description"])

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Best Model on New Data", str(best_row["Model"]), f"Evaluated {eval_res['n_evaluated']:,} customers")
    with k2:
        render_kpi_card("Test RMSE", f"${float(best_row['RMSE']):,.2f}", f"Horizon: {eval_res['horizon_days']} days", accent="purple")
    with k3:
        render_kpi_card("Test MAE", f"${float(best_row['MAE']):,.2f}", "Mean absolute error")
    with k4:
        render_kpi_card("Test R² Score", f"{float(best_row['R2']):.4f}", "Explained variance", accent="purple")
    with k5:
        mape_txt = f"{float(best_row['MAPE']):.2f}%" if pd.notna(best_row.get("MAPE")) else "N/A"
        render_kpi_card("Test MAPE", mape_txt, "On positive actuals")

    st.markdown("#### Model Accuracy Comparison on New Test Data")
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    c_v1, c_v2 = st.columns(2)
    with c_v1:
        st.plotly_chart(viz.plot_model_comparison(metrics_df), width="stretch")
    with c_v2:
        model_opts = list(eval_res["predictions_by_model"].keys())
        sel_m = st.selectbox("Select Model for Actual vs. Predicted Plot", model_opts, index=0, key="new_test_model_sel")
        st.plotly_chart(
            viz.plot_actual_vs_predicted(eval_res["y_true"], eval_res["predictions_by_model"][sel_m], sel_m),
            width="stretch",
        )

    st.markdown("#### Per-Customer Actual vs. Predicted Comparison")
    comp_df = eval_res["customer_comparison_df"]
    st.dataframe(comp_df.head(200), width="stretch", hide_index=True)
    st.download_button(
        "Download New-Data Test Predictions & Errors (CSV)",
        data=comp_df.to_csv(index=False).encode("utf-8"),
        file_name="new_data_accuracy_results.csv",
        mime="text/csv",
    )


def render_methodology_page() -> None:
    st.subheader("Statistical & Machine Learning Methodology")
    st.markdown(
        """
        ### 1. Probability-Based CLV Models
        * **BG/NBD (Beta-Geometric / Negative Binomial Distribution):** Models two stochastic processes simultaneously — transaction frequency while active (Poisson with Gamma heterogeneity across customers) and customer dropout after any transaction (Geometric with Beta heterogeneity). It yields `P(Alive)` and expected future orders over any time horizon `t`.
        * **Gamma-Gamma Monetary Model:** Assumes order values vary around each customer's latent average spend (Gamma distributed) and estimates expected average transaction value using Bayesian shrinkage between individual spend history and the population mean (`E[M] = v·p / (q - 1)`, requiring `q > 1` and low correlation between frequency and monetary value).
        * **Combined Discounted CLV:** Multiplies projected purchases per period by Gamma-Gamma expected order value and discounts cash flows using the configured monthly discount rate across 30, 90, 180, and 365 days.

        ### 2. Machine Learning Models & Anti-Leakage Design
        * **Temporal Split (Zero Data Leakage):** The transaction timeline is split at a historical cutoff date `T_cutoff`. All engineered features (`Recency`, `Frequency`, `MonetaryValue`, `AverageOrderValue`, `PurchaseFrequency`, `CustomerTenure`, `TotalTransactions`, `AvgDaysBetweenPurchases`) are computed strictly from transactions `<= T_cutoff`, while the regression target is actual future revenue generated strictly after `T_cutoff`.
        * **Linear Regression:** Interpretable linear baseline with `StandardScaler` preprocessing inside a `Pipeline`.
        * **Random Forest Regressor:** Bagged ensemble of decorrelated decision trees capturing nonlinear interactions and threshold effects.
        * **Gradient Boosting Regressor:** Sequential additive trees minimizing residual prediction error with `RandomizedSearchCV` cross-validation tuning.
        * **XGBoost Regressor (Optional):** Regularized gradient boosting automatically enabled when `xgboost` is installed.
        """
    )


def main() -> None:
    inject_custom_css()
    ensure_session_ready()

    with st.sidebar:
        st.markdown("## CLV Intelligence")
        st.caption("Probabilistic + ML Revenue Studio")
        st.markdown("---")
        nav = st.radio(
            "Navigation",
            [
                "Executive Dashboard",
                "Dataset Management",
                "Exploratory Data Analysis",
                "Probability & ML Modeling",
                "Test Model on New Data",
                "Customer CLV Predictions",
                "Segmentation & Strategy",
                "Prediction History (SQLite)",
                "Methodology & Guide",
            ],
            index=0,
        )
        st.markdown("---")
        ds_name = st.session_state.get("dataset_name", "sample_transactions.csv")
        kpis = st.session_state["pipeline_result"].dashboard_kpis
        st.markdown(f"**Active Dataset:** `{ds_name}`")
        st.markdown(f"**Customers:** `{kpis['total_customers']:,}`")
        st.markdown(f"**Best ML Model:** `{kpis['best_ml_model']}`")
        st.markdown(f"**Avg 365d CLV:** `${kpis['average_clv']:,.2f}`")

    st.markdown(
        """
        <div class="bi-header">
            <h1>Customer Lifetime Value (CLV) Intelligence Studio</h1>
            <p>End-to-End Probabilistic (BG/NBD &amp; Gamma-Gamma) and Leak-Free Machine Learning Revenue Forecasting</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cleaned_df = st.session_state["cleaned_df"]
    pipeline = st.session_state["pipeline_result"]

    if nav == "Executive Dashboard":
        render_executive_dashboard(cleaned_df, pipeline)
    elif nav == "Dataset Management":
        render_dataset_management()
    elif nav == "Exploratory Data Analysis":
        render_eda(cleaned_df, pipeline)
    elif nav == "Probability & ML Modeling":
        render_modeling_page(cleaned_df, pipeline)
    elif nav == "Test Model on New Data":
        render_test_new_data_page(cleaned_df, pipeline)
    elif nav == "Customer CLV Predictions":
        render_predictions_page(cleaned_df, pipeline)
    elif nav == "Segmentation & Strategy":
        render_segmentation_page(pipeline)
    elif nav == "Prediction History (SQLite)":
        render_database_history_page()
    elif nav == "Methodology & Guide":
        render_methodology_page()


if __name__ == "__main__":
    main()
