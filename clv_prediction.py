"""Unified CLV orchestration combining Probabilistic (BG/NBD + Gamma-Gamma) and ML models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from data_preprocessing import preprocess_transactions
from eda import compute_rfm_table
from probability_models import (
    ProbabilisticModelResult,
    _compute_probabilistic_outputs,
    predict_single_customer_probabilistic,
    run_probabilistic_models,
)
from ml_models import (
    ML_FEATURE_COLUMNS,
    MLTrainingResult,
    _compute_regression_metrics,
    build_customer_features,
    build_temporal_training_dataset,
    determine_temporal_split,
    predict_single_customer_ml,
    train_and_evaluate_ml_models,
)
from customer_segmentation import (
    classify_single_customer_segment,
    compute_segment_summary,
    segment_customers,
)


@dataclass
class CLVPipelineResult:
    """Complete end-to-end modeling, prediction, evaluation, and segmentation bundle."""

    master_clv_df: pd.DataFrame
    segment_summary_df: pd.DataFrame
    segmentation_thresholds: dict[str, float]
    model_comparison_df: pd.DataFrame
    prob_result: ProbabilisticModelResult
    ml_result: MLTrainingResult
    dashboard_kpis: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


def run_full_clv_pipeline(
    df: pd.DataFrame,
    holdout_days: int = 90,
    discount_rate_annual: float = 0.10,
    enable_ml_tuning: bool = True,
) -> CLVPipelineResult:
    """
    Execute the complete CLV analytics pipeline:
    1. RFM & behavioral feature extraction
    2. Probabilistic BG/NBD + Gamma-Gamma modeling & temporal holdout check
    3. Leak-free temporal Machine Learning training, tuning, & scoring
    4. Hybrid CLV synthesis & multi-horizon forecasts (30, 90, 180, 365 days)
    5. Customer segmentation & executive KPI computation
    """
    rfm_df = compute_rfm_table(df)
    cutoff_date, actual_holdout_days, _ = determine_temporal_split(df, holdout_days)

    prob_result = run_probabilistic_models(
        df,
        horizons=(30, 90, 180, 365),
        discount_rate_annual=discount_rate_annual,
        holdout_cutoff_date=cutoff_date,
    )

    ml_result = train_and_evaluate_ml_models(
        df,
        holdout_days=actual_holdout_days if actual_holdout_days > 0 else holdout_days,
        enable_tuning=enable_ml_tuning,
    )

    # Merge RFM + Probabilistic + ML customer predictions
    master = rfm_df.merge(prob_result.predictions_df, on="CustomerID", how="left")
    master = master.merge(ml_result.customer_predictions_df, on="CustomerID", how="left")

    for h in (30, 90, 180, 365):
        prob_col = f"Prob_CLV_{h}d"
        ml_col = f"ML_CLV_{h}d"
        master[prob_col] = master[prob_col].fillna(0.0)
        if ml_col in master.columns and ml_result.best_pipeline is not None:
            master[ml_col] = master[ml_col].fillna(0.0)
            master[f"Hybrid_CLV_{h}d"] = np.round(0.5 * master[prob_col] + 0.5 * master[ml_col], 2)
        else:
            master[ml_col] = 0.0
            master[f"Hybrid_CLV_{h}d"] = master[prob_col].round(2)

    master["Predicted_CLV_365d"] = master["Hybrid_CLV_365d"]

    # Customer segmentation
    master, thresholds = segment_customers(master, clv_col="Predicted_CLV_365d")
    master = master.sort_values("Predicted_CLV_365d", ascending=False).reset_index(drop=True)
    segment_summary_df = compute_segment_summary(master)

    # Unified model comparison table (ML + Probabilistic holdout)
    comp_frames = []
    if not ml_result.metrics_df.empty:
        comp_frames.append(ml_result.metrics_df.copy())
    if prob_result.holdout_metrics:
        prob_row = {k: v for k, v in prob_result.holdout_metrics.items() if k not in ("y_true", "y_pred")}
        comp_frames.append(pd.DataFrame([prob_row]))

    if comp_frames:
        model_comparison_df = (
            pd.concat(comp_frames, ignore_index=True)
            .sort_values("RMSE", ascending=True)
            .reset_index(drop=True)
        )
    else:
        model_comparison_df = pd.DataFrame()

    # Executive Dashboard KPIs
    high_val_count = int((master["Segment"] == "High Value Customers").sum())
    at_risk_count = int((master["Segment"] == "At-Risk Customers").sum())
    total_customers = int(len(master))
    total_revenue = float(df["TotalAmount"].sum())
    avg_clv = float(master["Predicted_CLV_365d"].mean()) if total_customers > 0 else 0.0
    highest_clv = float(master["Predicted_CLV_365d"].max()) if total_customers > 0 else 0.0
    avg_p_alive = float(master["P_Alive"].mean() * 100.0) if total_customers > 0 else 0.0

    dashboard_kpis = {
        "total_customers": total_customers,
        "total_revenue": round(total_revenue, 2),
        "average_clv": round(avg_clv, 2),
        "highest_predicted_clv": round(highest_clv, 2),
        "high_value_count": high_val_count,
        "at_risk_count": at_risk_count,
        "avg_p_alive_pct": round(avg_p_alive, 1),
        "total_predicted_clv_365d": round(float(master["Predicted_CLV_365d"].sum()), 2),
        "best_ml_model": ml_result.best_model_name,
    }

    combined_warnings = list(dict.fromkeys(prob_result.warnings + ml_result.warnings))
    return CLVPipelineResult(
        master_clv_df=master,
        segment_summary_df=segment_summary_df,
        segmentation_thresholds=thresholds,
        model_comparison_df=model_comparison_df,
        prob_result=prob_result,
        ml_result=ml_result,
        dashboard_kpis=dashboard_kpis,
        warnings=combined_warnings,
    )


def predict_individual_customer(
    pipeline_result: CLVPipelineResult,
    transactions_df: pd.DataFrame,
    customer_id: str,
) -> dict[str, Any]:
    """Retrieve complete transaction history and multi-model CLV forecast for a specific CustomerID."""
    master = pipeline_result.master_clv_df
    match = master[master["CustomerID"] == str(customer_id)]
    if match.empty:
        raise KeyError(f"CustomerID '{customer_id}' not found in the active dataset.")

    row = match.iloc[0]
    history_df = (
        transactions_df[transactions_df["CustomerID"] == str(customer_id)]
        .sort_values("InvoiceDate", ascending=False)
        .reset_index(drop=True)
    )

    ml_detail = predict_single_customer_ml(
        pipeline_result.ml_result,
        recency_days=float(row["Recency"]),
        frequency=int(row["Frequency"]),
        monetary_value=float(row["MonetaryValue"]),
        avg_order_value=float(row["AverageOrderValue"]),
        tenure_days=float(row["CustomerTenure"]),
        total_transactions=int(row["TotalTransactions"]),
        avg_days_between=float(row["AvgDaysBetweenPurchases"]),
    )

    return {
        "customer_id": str(customer_id),
        "prediction_type": "individual",
        "recency_days": float(row["Recency"]),
        "frequency": int(row["Frequency"]),
        "monetary_value": float(row["MonetaryValue"]),
        "avg_order_value": float(row["AverageOrderValue"]),
        "tenure_days": float(row["CustomerTenure"]),
        "total_transactions": int(row["TotalTransactions"]),
        "avg_days_between": float(row["AvgDaysBetweenPurchases"]),
        "rfm_score": int(row["RFM_Score"]),
        "rfm_tier": str(row["RFM_Tier"]),
        "p_alive": float(row["P_Alive"]),
        "predicted_avg_order_value": float(row["Predicted_Avg_Order_Value"]),
        "expected_purchases_30d": float(row["Expected_Purchases_30d"]),
        "expected_purchases_90d": float(row["Expected_Purchases_90d"]),
        "expected_purchases_180d": float(row["Expected_Purchases_180d"]),
        "expected_purchases_365d": float(row["Expected_Purchases_365d"]),
        "prob_clv_30d": float(row["Prob_CLV_30d"]),
        "prob_clv_90d": float(row["Prob_CLV_90d"]),
        "prob_clv_180d": float(row["Prob_CLV_180d"]),
        "prob_clv_365d": float(row["Prob_CLV_365d"]),
        "ml_clv_30d": float(row["ML_CLV_30d"]),
        "ml_clv_90d": float(row["ML_CLV_90d"]),
        "ml_clv_180d": float(row["ML_CLV_180d"]),
        "ml_clv_365d": float(row["ML_CLV_365d"]),
        "ml_predicted_clv": float(row["ML_CLV_365d"]),
        "hybrid_clv_365d": float(row["Predicted_CLV_365d"]),
        "best_ml_model": pipeline_result.ml_result.best_model_name,
        "per_model_ml_365d": ml_detail.get("per_model_365d", {}),
        "segment": str(row["Segment"]),
        "history_df": history_df,
    }


def predict_custom_customer(
    pipeline_result: CLVPipelineResult,
    recency_days: float,
    frequency: int,
    avg_order_value: float,
    tenure_days: float,
    total_transactions: int | None = None,
    avg_days_between: float | None = None,
    customer_label: str = "Custom-Profile",
) -> dict[str, Any]:
    """Generate real-time probabilistic and ML CLV forecasts from user-supplied behavioral inputs."""
    freq_safe = max(int(frequency), 1)
    tenure_safe = max(float(tenure_days), float(recency_days), 1.0)
    aov_safe = max(float(avg_order_value), 1.0)
    monetary_total = round(freq_safe * aov_safe, 2)
    tx_count = int(total_transactions) if total_transactions is not None else freq_safe

    if avg_days_between is None:
        if freq_safe > 1:
            avg_gap = max(tenure_safe - recency_days, 1.0) / float(freq_safe - 1)
        else:
            avg_gap = tenure_safe
    else:
        avg_gap = float(avg_days_between)

    prob_pred = predict_single_customer_probabilistic(
        pipeline_result.prob_result,
        recency_days=recency_days,
        total_orders=freq_safe,
        avg_order_value=aov_safe,
        tenure_days=tenure_safe,
        horizons=(30, 90, 180, 365),
    )

    ml_pred = predict_single_customer_ml(
        pipeline_result.ml_result,
        recency_days=recency_days,
        frequency=freq_safe,
        monetary_value=monetary_total,
        avg_order_value=aov_safe,
        tenure_days=tenure_safe,
        total_transactions=tx_count,
        avg_days_between=avg_gap,
        horizons=(30, 90, 180, 365),
    )

    if pipeline_result.ml_result.best_pipeline is not None:
        hybrid_365 = round(0.5 * prob_pred["prob_clv_365d"] + 0.5 * ml_pred["ml_clv_365d"], 2)
    else:
        hybrid_365 = round(prob_pred["prob_clv_365d"], 2)

    # Approximate RFM score relative to cohort medians
    master = pipeline_result.master_clv_df
    r_est = 4 if recency_days <= master["Recency"].quantile(0.25) else (3 if recency_days <= master["Recency"].median() else (2 if recency_days <= master["Recency"].quantile(0.75) else 1))
    f_est = 4 if freq_safe >= master["Frequency"].quantile(0.75) else (3 if freq_safe >= master["Frequency"].median() else (2 if freq_safe >= master["Frequency"].quantile(0.25) else 1))
    m_est = 4 if monetary_total >= master["MonetaryValue"].quantile(0.75) else (3 if monetary_total >= master["MonetaryValue"].median() else (2 if monetary_total >= master["MonetaryValue"].quantile(0.25) else 1))
    rfm_score = r_est + f_est + m_est

    segment = classify_single_customer_segment(
        predicted_clv_365d=hybrid_365,
        p_alive=prob_pred["p_alive"],
        recency_days=recency_days,
        rfm_score=rfm_score,
        thresholds=pipeline_result.segmentation_thresholds,
    )

    return {
        "customer_id": customer_label,
        "prediction_type": "custom",
        "recency_days": float(recency_days),
        "frequency": freq_safe,
        "monetary_value": monetary_total,
        "avg_order_value": aov_safe,
        "tenure_days": tenure_safe,
        "total_transactions": tx_count,
        "avg_days_between": round(avg_gap, 1),
        "rfm_score": rfm_score,
        "p_alive": prob_pred["p_alive"],
        "predicted_avg_order_value": prob_pred["predicted_avg_order_value"],
        "expected_purchases_30d": prob_pred["expected_purchases_30d"],
        "expected_purchases_90d": prob_pred["expected_purchases_90d"],
        "expected_purchases_180d": prob_pred["expected_purchases_180d"],
        "expected_purchases_365d": prob_pred["expected_purchases_365d"],
        "prob_clv_30d": prob_pred["prob_clv_30d"],
        "prob_clv_90d": prob_pred["prob_clv_90d"],
        "prob_clv_180d": prob_pred["prob_clv_180d"],
        "prob_clv_365d": prob_pred["prob_clv_365d"],
        "ml_clv_30d": ml_pred["ml_clv_30d"],
        "ml_clv_90d": ml_pred["ml_clv_90d"],
        "ml_clv_180d": ml_pred["ml_clv_180d"],
        "ml_clv_365d": ml_pred["ml_clv_365d"],
        "ml_predicted_clv": ml_pred["ml_clv_365d"],
        "hybrid_clv_365d": hybrid_365,
        "best_ml_model": ml_pred["best_ml_model"],
        "per_model_ml_365d": ml_pred.get("per_model_365d", {}),
        "segment": segment,
    }


def _evaluate_probabilistic_on_features(
    prob_result: ProbabilisticModelResult,
    obs_df: pd.DataFrame,
    customer_index: pd.Index,
    horizon_days: int,
) -> np.ndarray:
    """Score unseen observation transactions using the already-fitted BG/NBD and Gamma-Gamma models."""
    from lifetimes.utils import summary_data_from_transaction_data

    summary_df = summary_data_from_transaction_data(
        obs_df,
        customer_id_col="CustomerID",
        datetime_col="InvoiceDate",
        monetary_value_col="TotalAmount",
        freq="D",
    )
    inv_totals = obs_df.groupby(["CustomerID", "InvoiceNo"], as_index=False)["TotalAmount"].sum()
    obs_aov = inv_totals.groupby("CustomerID")["TotalAmount"].mean()

    preds_df = _compute_probabilistic_outputs(
        summary_df=summary_df,
        obs_aov_series=obs_aov,
        bgf=prob_result.bgnbd_model,
        ggf=prob_result.gamma_gamma_model,
        gg_valid_q=prob_result.gamma_gamma_valid_q,
        horizons=(horizon_days,),
        discount_rate_monthly=prob_result.discount_rate_monthly,
    ).set_index("CustomerID")

    col = f"Prob_CLV_{horizon_days}d"
    return preds_df[col].reindex(customer_index).fillna(0.0).values.astype(float)


def evaluate_trained_models_on_new_data(
    pipeline_result: CLVPipelineResult,
    new_raw_df: pd.DataFrame,
    trained_transactions_df: pd.DataFrame | None = None,
    holdout_days: int = 90,
) -> dict[str, Any]:
    """
    Evaluate the ALREADY-TRAINED ML and Probabilistic CLV models on newly uploaded data
    without retraining.

    Supports three input formats automatically:
    1. Customer-level ground-truth CSV containing actual CLV/revenue + behavioral features.
    2. Future-period transaction CSV overlapping with trained CustomerIDs (scored against actual
       spend in the new period).
    3. Standalone unseen-cohort transaction CSV (split temporally into observation vs. future
       window and scored by the already-fitted ML & Probabilistic models).
    """
    if new_raw_df is None or new_raw_df.empty:
        raise ValueError("Uploaded test dataset is empty.")

    ml_res = pipeline_result.ml_result
    prob_res = pipeline_result.prob_result
    if ml_res.best_pipeline is None or not ml_res.trained_models:
        raise ValueError("ML models have not been trained yet. Please train on a valid dataset first.")

    # Check if input is pre-aggregated customer ground-truth CSV
    lower_cols = {c.strip().lower(): c for c in new_raw_df.columns}
    target_aliases = ["actualclv", "actual_clv", "actualrevenue", "actual_revenue", "futurerevenue", "future_revenue", "target"]
    target_col = next((lower_cols[a] for a in target_aliases if a in lower_cols), None)

    if target_col is not None and "recency" in lower_cols and "frequency" in lower_cols:
        test_df = new_raw_df.copy()
        feat_map = {
            "recency": "Recency",
            "frequency": "Frequency",
            "monetaryvalue": "MonetaryValue",
            "monetary": "MonetaryValue",
            "averageordervalue": "AverageOrderValue",
            "aov": "AverageOrderValue",
            "purchasefrequency": "PurchaseFrequency",
            "customertenure": "CustomerTenure",
            "tenure": "CustomerTenure",
            "totaltransactions": "TotalTransactions",
            "avgdaysbetweenpurchases": "AvgDaysBetweenPurchases",
        }
        rename_dict = {orig: feat_map[low] for low, orig in lower_cols.items() if low in feat_map}
        test_df = test_df.rename(columns=rename_dict)
        if "MonetaryValue" not in test_df.columns and "AverageOrderValue" in test_df.columns:
            test_df["MonetaryValue"] = test_df["Frequency"] * test_df["AverageOrderValue"]
        if "AverageOrderValue" not in test_df.columns and "MonetaryValue" in test_df.columns:
            test_df["AverageOrderValue"] = test_df["MonetaryValue"] / np.maximum(test_df["Frequency"], 1)
        if "CustomerTenure" not in test_df.columns:
            test_df["CustomerTenure"] = np.maximum(test_df["Recency"] + 30.0, 30.0)
        if "PurchaseFrequency" not in test_df.columns:
            test_df["PurchaseFrequency"] = test_df["Frequency"] / np.maximum(test_df["CustomerTenure"], 1.0)
        if "TotalTransactions" not in test_df.columns:
            test_df["TotalTransactions"] = test_df["Frequency"]
        if "AvgDaysBetweenPurchases" not in test_df.columns:
            test_df["AvgDaysBetweenPurchases"] = test_df["CustomerTenure"] / np.maximum(test_df["Frequency"] - 1, 1)

        X_eval = test_df[ML_FEATURE_COLUMNS].astype(float)
        y_true = pd.to_numeric(test_df[target_col], errors="coerce").fillna(0.0).values.astype(float)
        cust_ids = (
            test_df[lower_cols["customerid"]].astype(str).tolist()
            if "customerid" in lower_cols
            else [f"Row-{i+1}" for i in range(len(test_df))]
        )

        metrics_rows = []
        pred_cols: dict[str, np.ndarray] = {}
        predictions_table = pd.DataFrame({"CustomerID": cust_ids, "Actual_Value": np.round(y_true, 2)})
        for name, pipe in ml_res.trained_models.items():
            y_pred = np.clip(pipe.predict(X_eval), 0.0, None)
            pred_cols[name] = y_pred
            predictions_table[f"Pred_{name}"] = np.round(y_pred, 2)
            m = _compute_regression_metrics(y_true, y_pred)
            metrics_rows.append({"Model": name, "Family": "ML", **m})

        metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
        best_test_model = str(metrics_df.iloc[0]["Model"])
        predictions_table["Best_Model_Prediction"] = predictions_table[f"Pred_{best_test_model}"]
        predictions_table["Absolute_Error"] = np.round(
            np.abs(predictions_table["Actual_Value"] - predictions_table["Best_Model_Prediction"]), 2
        )

        return {
            "evaluation_mode": "Customer-Level Ground Truth Test",
            "description": f"Evaluated {len(X_eval)} customer profiles directly against ground-truth '{target_col}'.",
            "n_evaluated": int(len(X_eval)),
            "horizon_days": int(ml_res.holdout_days),
            "metrics_df": metrics_df,
            "best_model": best_test_model,
            "y_true": y_true,
            "predictions_by_model": pred_cols,
            "customer_comparison_df": predictions_table,
            "quality_report": None,
        }

    # Otherwise treat as raw transaction CSV
    cleaned_new, quality_rep = preprocess_transactions(new_raw_df)
    trained_ids = set(pipeline_result.master_clv_df["CustomerID"].astype(str))
    new_ids = set(cleaned_new["CustomerID"].astype(str))
    overlap_ids = sorted(trained_ids.intersection(new_ids))

    trained_max_date = (
        trained_transactions_df["InvoiceDate"].max()
        if trained_transactions_df is not None and not trained_transactions_df.empty
        else None
    )
    is_subsequent_future = (
        trained_max_date is not None and cleaned_new["InvoiceDate"].min() > trained_max_date
    )

    # Mode A: New transactions occur after training period (or strong ID overlap with short span)
    new_span_days = max(int((cleaned_new["InvoiceDate"].max() - cleaned_new["InvoiceDate"].min()).days) + 1, 1)
    if len(overlap_ids) >= 10 and (is_subsequent_future or new_span_days <= 180):
        eval_ids = sorted(trained_ids) if is_subsequent_future else overlap_ids
        actual_spend = (
            cleaned_new.groupby("CustomerID")["TotalAmount"]
            .sum()
            .reindex(eval_ids)
            .fillna(0.0)
            .values.astype(float)
        )

        # Features from full training transactions to predict the future test window
        if trained_transactions_df is not None and not trained_transactions_df.empty:
            feat_df = build_customer_features(
                trained_transactions_df, trained_transactions_df["InvoiceDate"].max()
            ).set_index("CustomerID").reindex(eval_ids)
        else:
            feat_df = (
                pipeline_result.master_clv_df.set_index("CustomerID")[ML_FEATURE_COLUMNS].reindex(eval_ids)
            )

        X_eval = feat_df[ML_FEATURE_COLUMNS].astype(float)
        scale_factor = float(new_span_days) / float(max(ml_res.holdout_days, 1))

        metrics_rows = []
        pred_cols: dict[str, np.ndarray] = {}
        predictions_table = pd.DataFrame({"CustomerID": eval_ids, "Actual_Value": np.round(actual_spend, 2)})

        for name, pipe in ml_res.trained_models.items():
            y_pred = np.clip(pipe.predict(X_eval), 0.0, None) * scale_factor
            pred_cols[name] = y_pred
            predictions_table[f"Pred_{name}"] = np.round(y_pred, 2)
            m = _compute_regression_metrics(actual_spend, y_pred)
            metrics_rows.append({"Model": name, "Family": "ML", **m})

        # Also evaluate already-fitted Probabilistic model for the exact test span
        prob_scaled = (
            pipeline_result.master_clv_df.set_index("CustomerID")["Prob_CLV_90d"]
            .reindex(eval_ids)
            .fillna(0.0)
            .values.astype(float)
            * (float(new_span_days) / 90.0)
        )
        pred_cols["BG/NBD + Gamma-Gamma"] = prob_scaled
        predictions_table["Pred_BG/NBD + Gamma-Gamma"] = np.round(prob_scaled, 2)
        m_prob = _compute_regression_metrics(actual_spend, prob_scaled)
        metrics_rows.append({"Model": "BG/NBD + Gamma-Gamma", "Family": "Probabilistic", **m_prob})

        metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
        best_test_model = str(metrics_df.iloc[0]["Model"])
        predictions_table["Best_Model_Prediction"] = predictions_table[f"Pred_{best_test_model}"]
        predictions_table["Absolute_Error"] = np.round(
            np.abs(predictions_table["Actual_Value"] - predictions_table["Best_Model_Prediction"]), 2
        )

        return {
            "evaluation_mode": "Unseen Future Period Transaction Test",
            "description": (
                f"Evaluated {len(eval_ids)} trained customers against actual spending across "
                f"{new_span_days} unseen days ({cleaned_new['InvoiceDate'].min().strftime('%Y-%m-%d')} "
                f"to {cleaned_new['InvoiceDate'].max().strftime('%Y-%m-%d')})."
            ),
            "n_evaluated": int(len(eval_ids)),
            "horizon_days": int(new_span_days),
            "metrics_df": metrics_df,
            "best_model": best_test_model,
            "y_true": actual_spend,
            "predictions_by_model": pred_cols,
            "customer_comparison_df": predictions_table.sort_values("Actual_Value", ascending=False).reset_index(drop=True),
            "quality_report": quality_rep,
        }

    # Mode B: Standalone unseen cohort transaction CSV -> split temporally and score with trained models
    X_new_df, y_new_series, cutoff_dt, actual_holdout = build_temporal_training_dataset(
        cleaned_new, holdout_days=holdout_days
    )
    if len(X_new_df) < 5:
        raise ValueError(
            "Uploaded test CSV does not have enough customers (>= 5) in the observation window for evaluation."
        )

    X_eval = X_new_df[ML_FEATURE_COLUMNS].astype(float)
    y_true = y_new_series.values.astype(float)
    scale_factor = float(actual_holdout) / float(max(ml_res.holdout_days, 1))
    eval_ids = X_new_df["CustomerID"].astype(str).tolist()

    metrics_rows = []
    pred_cols = {}
    predictions_table = pd.DataFrame({"CustomerID": eval_ids, "Actual_Value": np.round(y_true, 2)})

    for name, pipe in ml_res.trained_models.items():
        y_pred = np.clip(pipe.predict(X_eval), 0.0, None) * scale_factor
        pred_cols[name] = y_pred
        predictions_table[f"Pred_{name}"] = np.round(y_pred, 2)
        m = _compute_regression_metrics(y_true, y_pred)
        metrics_rows.append({"Model": name, "Family": "ML", **m})

    obs_new_df = cleaned_new[cleaned_new["InvoiceDate"] <= cutoff_dt]
    y_prob_new = _evaluate_probabilistic_on_features(
        prob_res, obs_new_df, pd.Index(eval_ids), horizon_days=actual_holdout
    )
    pred_cols["BG/NBD + Gamma-Gamma"] = y_prob_new
    predictions_table["Pred_BG/NBD + Gamma-Gamma"] = np.round(y_prob_new, 2)
    m_prob = _compute_regression_metrics(y_true, y_prob_new)
    metrics_rows.append({"Model": "BG/NBD + Gamma-Gamma", "Family": "Probabilistic", **m_prob})

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
    best_test_model = str(metrics_df.iloc[0]["Model"])
    predictions_table["Best_Model_Prediction"] = predictions_table[f"Pred_{best_test_model}"]
    predictions_table["Absolute_Error"] = np.round(
        np.abs(predictions_table["Actual_Value"] - predictions_table["Best_Model_Prediction"]), 2
    )

    return {
        "evaluation_mode": "Unseen Cohort Temporal Holdout Test",
        "description": (
            f"Evaluated {len(eval_ids)} unseen customers using pre-trained models "
            f"(features <= {cutoff_dt.strftime('%Y-%m-%d')}, actual revenue over next {actual_holdout} days)."
        ),
        "n_evaluated": int(len(eval_ids)),
        "horizon_days": int(actual_holdout),
        "metrics_df": metrics_df,
        "best_model": best_test_model,
        "y_true": y_true,
        "predictions_by_model": pred_cols,
        "customer_comparison_df": predictions_table.sort_values("Actual_Value", ascending=False).reset_index(drop=True),
        "quality_report": quality_rep,
    }


def generate_sample_new_test_transactions(
    pipeline_result: CLVPipelineResult,
    cleaned_transactions_df: pd.DataFrame,
    days_forward: int = 90,
    seed: int = 99,
) -> pd.DataFrame:
    """
    Generate a realistic unseen future-period transaction CSV (starting the day after the
    training window ends) so users can immediately test the trained models' out-of-time accuracy.
    """
    rng = np.random.default_rng(seed)
    start_date = cleaned_transactions_df["InvoiceDate"].max() + pd.Timedelta(days=1)
    master = pipeline_result.master_clv_df
    categories = (
        cleaned_transactions_df["ProductCategory"].unique().tolist()
        if "ProductCategory" in cleaned_transactions_df.columns
        else ["General"]
    )

    rows: list[dict[str, Any]] = []
    inv_num = 900001
    for _, cust in master.iterrows():
        p_alive = float(cust["P_Alive"])
        exp_orders = float(cust["Expected_Purchases_90d"]) * (float(days_forward) / 90.0)
        if rng.random() > min(0.98, max(0.02, p_alive)):
            continue
        n_orders = int(rng.poisson(max(exp_orders, 0.05)))
        if n_orders <= 0:
            continue
        aov = max(float(cust["Predicted_Avg_Order_Value"]), 15.0)
        for _ in range(n_orders):
            offset = int(rng.integers(0, max(days_forward, 1)))
            inv_date = (start_date + pd.Timedelta(days=offset)).strftime("%Y-%m-%d")
            qty = int(rng.integers(1, 5))
            order_total = float(np.clip(rng.lognormal(np.log(aov), 0.30), 10.0, aov * 4.0))
            unit_price = round(order_total / qty, 2)
            rows.append(
                {
                    "CustomerID": str(cust["CustomerID"]),
                    "InvoiceDate": inv_date,
                    "InvoiceNo": f"TEST-{inv_num}",
                    "Quantity": qty,
                    "UnitPrice": unit_price,
                    "TotalAmount": round(qty * unit_price, 2),
                    "ProductCategory": str(rng.choice(categories)),
                }
            )
            inv_num += 1

    if not rows:
        # Fallback row if tiny dataset
        rows.append(
            {
                "CustomerID": str(master.iloc[0]["CustomerID"]),
                "InvoiceDate": start_date.strftime("%Y-%m-%d"),
                "InvoiceNo": f"TEST-{inv_num}",
                "Quantity": 1,
                "UnitPrice": round(float(master.iloc[0]["AverageOrderValue"]), 2),
                "TotalAmount": round(float(master.iloc[0]["AverageOrderValue"]), 2),
                "ProductCategory": str(categories[0]),
            }
        )

    return pd.DataFrame(rows).sort_values(["InvoiceDate", "CustomerID"]).reset_index(drop=True)
