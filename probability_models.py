"""Probabilistic Customer Lifetime Value models (BG/NBD and Gamma-Gamma) via lifetimes."""

from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass, field
import io
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import calibration_and_holdout_data, summary_data_from_transaction_data


BGNBD_PENALIZERS = [0.0, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.5, 1.0]
GG_PENALIZERS = [0.0, 1e-5, 1e-4, 1e-3, 0.01, 0.05]


@dataclass
class ProbabilisticModelResult:
    """Container for fitted BG/NBD & Gamma-Gamma models, diagnostics, and customer predictions."""

    predictions_df: pd.DataFrame
    assumptions: dict[str, Any]
    bgnbd_params: dict[str, float]
    gamma_gamma_params: dict[str, float]
    bgnbd_converged: bool
    gamma_gamma_converged: bool
    gamma_gamma_valid_q: bool
    holdout_metrics: dict[str, Any] = field(default_factory=dict)
    bgnbd_model: BetaGeoFitter | None = None
    gamma_gamma_model: GammaGammaFitter | None = None
    cohort_mean_aov: float = 0.0
    discount_rate_monthly: float = 0.008
    warnings: list[str] = field(default_factory=list)


def check_probabilistic_assumptions(summary_df: pd.DataFrame) -> dict[str, Any]:
    """
    Validate mathematical and statistical conditions required for BG/NBD and Gamma-Gamma models:
    1. Sufficient customer count & date span.
    2. Presence of repeat buyers (frequency > 0 and monetary_value > 0) for Gamma-Gamma.
    3. Independence assumption: low Pearson correlation between frequency and monetary_value.
    """
    n_customers = int(len(summary_df))
    repeat_df = summary_df[(summary_df["frequency"] > 0) & (summary_df["monetary_value"] > 0)]
    n_repeat = int(len(repeat_df))
    max_T = float(summary_df["T"].max()) if n_customers > 0 else 0.0

    corr_val: float | None = None
    corr_p: float | None = None
    independence_passed = True
    independence_note = "Insufficient repeat buyers to test correlation."

    if n_repeat >= 5 and repeat_df["frequency"].nunique() > 1 and repeat_df["monetary_value"].nunique() > 1:
        r, p = pearsonr(repeat_df["frequency"], repeat_df["monetary_value"])
        corr_val = round(float(r), 4)
        corr_p = round(float(p), 4)
        independence_passed = abs(corr_val) < 0.30
        if independence_passed:
            independence_note = (
                f"Pearson r = {corr_val:.3f} (|r| < 0.30): Gamma-Gamma independence assumption satisfied."
            )
        else:
            independence_note = (
                f"Pearson r = {corr_val:.3f} (|r| >= 0.30): Moderate/strong correlation between frequency "
                "and spend; Gamma-Gamma estimates should be interpreted alongside ML models."
            )

    sufficient_for_bgnbd = n_customers >= 15 and max_T >= 7.0 and n_repeat >= 3
    sufficient_for_gg = n_repeat >= 5

    return {
        "n_customers": n_customers,
        "n_repeat_buyers": n_repeat,
        "repeat_buyer_pct": round((n_repeat / n_customers * 100.0) if n_customers > 0 else 0.0, 2),
        "max_observation_days": round(max_T, 1),
        "freq_monetary_corr": corr_val,
        "freq_monetary_pvalue": corr_p,
        "independence_passed": independence_passed,
        "independence_note": independence_note,
        "sufficient_for_bgnbd": sufficient_for_bgnbd,
        "sufficient_for_gg": sufficient_for_gg,
    }


def _fit_bgnbd_safe(summary_df: pd.DataFrame) -> tuple[BetaGeoFitter | None, bool, float | None, str]:
    """Fit BG/NBD starting with unpenalized MLE and stepping up regularization only if needed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for pen in BGNBD_PENALIZERS:
            try:
                bgf = BetaGeoFitter(penalizer_coef=pen)
                with redirect_stdout(io.StringIO()):
                    bgf.fit(summary_df["frequency"], summary_df["recency"], summary_df["T"])
                params = bgf.params_
                if np.all(np.isfinite(params.values)) and np.all(params.values > 0):
                    return bgf, True, pen, ""
            except Exception:
                continue
    return None, False, None, "BG/NBD failed to converge even with regularization."


def _fit_gamma_gamma_safe(
    repeat_df: pd.DataFrame,
) -> tuple[GammaGammaFitter | None, bool, bool, float | None, str]:
    """
    Fit Gamma-Gamma on repeat buyers starting from unpenalized MLE and enforce
    the mathematical condition q > 1 (required so E(M) = v * p / (q - 1) > 0).
    Note: large L2 penalizers shrink log(v) and log(q) toward 0 (exp(0)=1), which can
    artificially push q <= 1, so unpenalized / tiny-penalizer MLE is preferred.
    """
    if len(repeat_df) < 5:
        return None, False, False, None, "Fewer than 5 repeat customers for Gamma-Gamma fitting."

    last_converged_model: GammaGammaFitter | None = None
    last_pen: float | None = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for pen in GG_PENALIZERS:
            try:
                ggf = GammaGammaFitter(penalizer_coef=pen)
                with redirect_stdout(io.StringIO()):
                    ggf.fit(repeat_df["frequency"], repeat_df["monetary_value"])
                params = ggf.params_
                if np.all(np.isfinite(params.values)) and np.all(params.values > 0):
                    last_converged_model = ggf
                    last_pen = pen
                    if float(params["q"]) > 1.02:
                        return ggf, True, True, pen, ""
            except Exception:
                continue

    if last_converged_model is not None:
        return (
            last_converged_model,
            True,
            False,
            last_pen,
            "Gamma-Gamma converged with q <= 1.02; applying empirical Bayesian AOV fallback for stability.",
        )
    return None, False, False, None, "Gamma-Gamma failed to converge; using empirical Bayesian AOV fallback."


def _compute_probabilistic_outputs(
    summary_df: pd.DataFrame,
    obs_aov_series: pd.Series,
    bgf: BetaGeoFitter | None,
    ggf: GammaGammaFitter | None,
    gg_valid_q: bool,
    horizons: tuple[int, ...] = (30, 90, 180, 365),
    discount_rate_monthly: float = 0.008,
) -> pd.DataFrame:
    """Compute P(Alive), expected purchases, expected AOV, and discounted CLV safely."""
    out = pd.DataFrame(index=summary_df.index)
    out.index.name = "CustomerID"

    freq = summary_df["frequency"].astype(float)
    rec = summary_df["recency"].astype(float)
    T = summary_df["T"].astype(float)
    T_safe = np.maximum(T, 1.0)
    mon = summary_df["monetary_value"].astype(float)
    cohort_aov = float(obs_aov_series.mean()) if len(obs_aov_series) > 0 else 50.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if bgf is not None:
            p_alive = bgf.conditional_probability_alive(freq, rec, T_safe)
            p_alive = np.where(T <= 0, 1.0, p_alive)
            out["P_Alive"] = np.clip(np.nan_to_num(p_alive, nan=0.5), 0.0, 1.0)

            for h in horizons:
                exp_p = bgf.conditional_expected_number_of_purchases_up_to_time(h, freq, rec, T_safe)
                out[f"Expected_Purchases_{h}d"] = np.clip(np.nan_to_num(exp_p, nan=0.0), 0.0, None)
        else:
            # Empirical heuristic fallback when dataset is too small for BG/NBD convergence
            recency_days = T_safe - rec
            p_alive = np.exp(-recency_days / np.maximum(T_safe * 0.5, 30.0))
            out["P_Alive"] = np.clip(p_alive, 0.05, 0.99)
            daily_rate = np.maximum(freq + 1.0, 1.0) / np.maximum(T_safe, 30.0)
            for h in horizons:
                out[f"Expected_Purchases_{h}d"] = np.clip(daily_rate * h * out["P_Alive"], 0.0, None)

        if ggf is not None and gg_valid_q:
            pred_aov = ggf.conditional_expected_average_profit(freq, mon)
            pred_aov = np.where(
                np.isfinite(pred_aov) & (pred_aov > 0),
                pred_aov,
                obs_aov_series.reindex(summary_df.index).fillna(cohort_aov),
            )
            out["Predicted_Avg_Order_Value"] = np.clip(pred_aov, 0.0, None)

            if bgf is not None:
                for h in horizons:
                    months = h / 30.0
                    clv_vals = ggf.customer_lifetime_value(
                        bgf,
                        freq,
                        rec,
                        T_safe,
                        mon,
                        time=months,
                        discount_rate=discount_rate_monthly,
                        freq="D",
                    )
                    fallback_clv = out[f"Expected_Purchases_{h}d"] * out["Predicted_Avg_Order_Value"]
                    out[f"Prob_CLV_{h}d"] = np.clip(
                        np.where(np.isfinite(clv_vals) & (clv_vals >= 0), clv_vals, fallback_clv),
                        0.0,
                        None,
                    )
            else:
                for h in horizons:
                    months = max(h / 30.0, 1.0)
                    disc_factor = (1.0 / (1.0 + discount_rate_monthly)) ** (months / 2.0)
                    out[f"Prob_CLV_{h}d"] = (
                        out[f"Expected_Purchases_{h}d"] * out["Predicted_Avg_Order_Value"] * disc_factor
                    )
        else:
            # Empirical Bayesian shrinkage toward cohort mean AOV when Gamma-Gamma cannot be fitted
            cust_aov = obs_aov_series.reindex(summary_df.index).fillna(cohort_aov).values
            prior_weight = 2.0
            total_orders = freq.values + 1.0
            shrunk_aov = (total_orders * cust_aov + prior_weight * cohort_aov) / (total_orders + prior_weight)
            out["Predicted_Avg_Order_Value"] = np.clip(shrunk_aov, 0.0, None)
            for h in horizons:
                months = max(h / 30.0, 1.0)
                disc_factor = (1.0 / (1.0 + discount_rate_monthly)) ** (months / 2.0)
                out[f"Prob_CLV_{h}d"] = (
                    out[f"Expected_Purchases_{h}d"] * out["Predicted_Avg_Order_Value"] * disc_factor
                )

    for col in out.columns:
        out[col] = out[col].round(4 if col == "P_Alive" else 2)
    return out.reset_index()


def _evaluate_probabilistic_holdout(
    df: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    discount_rate_monthly: float = 0.008,
) -> dict[str, Any]:
    """Evaluate BG/NBD + Gamma-Gamma out-of-sample on the same temporal holdout window as ML."""
    max_date = df["InvoiceDate"].max()
    holdout_days = int((max_date - cutoff_date).days)
    if holdout_days < 7:
        return {}

    try:
        cal_hold = calibration_and_holdout_data(
            df,
            customer_id_col="CustomerID",
            datetime_col="InvoiceDate",
            monetary_value_col="TotalAmount",
            calibration_period_end=cutoff_date,
            observation_period_end=max_date,
            freq="D",
        )
    except Exception:
        return {}

    if cal_hold.empty or len(cal_hold) < 10:
        return {}

    cal_summary = pd.DataFrame(
        {
            "frequency": cal_hold["frequency_cal"],
            "recency": cal_hold["recency_cal"],
            "T": cal_hold["T_cal"],
            "monetary_value": cal_hold["monetary_value_cal"],
        },
        index=cal_hold.index,
    )
    cal_df = df[df["InvoiceDate"] <= cutoff_date]
    cal_obs_aov = cal_df.groupby("CustomerID")["TotalAmount"].mean()

    bgf_cal, bg_ok, _, _ = _fit_bgnbd_safe(cal_summary)
    rep_cal = cal_summary[(cal_summary["frequency"] > 0) & (cal_summary["monetary_value"] > 0)]
    ggf_cal, _, gg_q_ok, _, _ = _fit_gamma_gamma_safe(rep_cal)

    pred_df = _compute_probabilistic_outputs(
        cal_summary,
        cal_obs_aov,
        bgf_cal,
        ggf_cal,
        gg_q_ok,
        horizons=(holdout_days,),
        discount_rate_monthly=discount_rate_monthly,
    ).set_index("CustomerID")

    # Actual holdout total spend per calibration customer
    fut_df = df[(df["InvoiceDate"] > cutoff_date) & (df["InvoiceDate"] <= max_date)]
    actual_spend = fut_df.groupby("CustomerID")["TotalAmount"].sum().reindex(cal_summary.index).fillna(0.0)
    pred_spend = pred_df[f"Prob_CLV_{holdout_days}d"].reindex(cal_summary.index).fillna(0.0)

    y_true = actual_spend.values.astype(float)
    y_pred = pred_spend.values.astype(float)

    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred)) if np.var(y_true) > 0 else 0.0

    pos_mask = y_true > 0
    mape = float(np.mean(np.abs((y_true[pos_mask] - y_pred[pos_mask]) / y_true[pos_mask])) * 100.0) if pos_mask.any() else None

    return {
        "Model": "BG/NBD + Gamma-Gamma",
        "Family": "Probabilistic",
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "MAPE": round(mape, 2) if mape is not None else None,
        "CV_RMSE": None,
        "Best_Params": {"bg_converged": bg_ok, "gg_valid_q": gg_q_ok},
        "y_true": y_true,
        "y_pred": y_pred,
    }


def run_probabilistic_models(
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (30, 90, 180, 365),
    discount_rate_annual: float = 0.10,
    holdout_cutoff_date: pd.Timestamp | None = None,
) -> ProbabilisticModelResult:
    """
    Fit BG/NBD and Gamma-Gamma probabilistic CLV models on customer transaction data.

    Note: `summary_data_from_transaction_data` defines:
    - frequency: count of *repeat* purchase days (total purchase days - 1)
    - recency: age of customer at last purchase (days between first and last purchase)
    - T: customer tenure / observation age (days between first purchase and period end)
    - monetary_value: average spend per repeat purchase day
    """
    discount_rate_monthly = (1.0 + discount_rate_annual) ** (1.0 / 12.0) - 1.0
    model_warnings: list[str] = []

    summary_df = summary_data_from_transaction_data(
        df,
        customer_id_col="CustomerID",
        datetime_col="InvoiceDate",
        monetary_value_col="TotalAmount",
        freq="D",
    )

    # Observed average order value per customer (across invoices) as fallback anchor
    invoice_totals = df.groupby(["CustomerID", "InvoiceNo"], as_index=False)["TotalAmount"].sum()
    obs_aov_series = invoice_totals.groupby("CustomerID")["TotalAmount"].mean()
    cohort_mean_aov = float(obs_aov_series.mean()) if not obs_aov_series.empty else 0.0

    assumptions = check_probabilistic_assumptions(summary_df)
    if not assumptions["sufficient_for_bgnbd"]:
        model_warnings.append(
            "Dataset has limited customers or repeat purchases; probabilistic forecasts use stabilized shrinkage."
        )
    if not assumptions["independence_passed"]:
        model_warnings.append(assumptions["independence_note"])

    bgf, bg_converged, bg_pen, bg_msg = _fit_bgnbd_safe(summary_df)
    if bg_msg:
        model_warnings.append(bg_msg)

    repeat_df = summary_df[(summary_df["frequency"] > 0) & (summary_df["monetary_value"] > 0)]
    ggf, gg_converged, gg_valid_q, gg_pen, gg_msg = _fit_gamma_gamma_safe(repeat_df)
    if gg_msg:
        model_warnings.append(gg_msg)

    preds_df = _compute_probabilistic_outputs(
        summary_df=summary_df,
        obs_aov_series=obs_aov_series,
        bgf=bgf,
        ggf=ggf,
        gg_valid_q=gg_valid_q,
        horizons=horizons,
        discount_rate_monthly=discount_rate_monthly,
    )

    # Attach lifetimes summary columns cleanly for transparency
    summary_export = summary_df.reset_index().rename(
        columns={
            "frequency": "LT_Frequency",
            "recency": "LT_Recency",
            "T": "LT_T",
            "monetary_value": "LT_MonetaryValue",
        }
    )
    preds_df = preds_df.merge(summary_export, on="CustomerID", how="left")

    bg_params = (
        {k: round(float(v), 5) for k, v in bgf.params_.items()} if bgf is not None else {}
    )
    if bg_pen is not None:
        bg_params["penalizer_coef"] = bg_pen

    gg_params = (
        {k: round(float(v), 5) for k, v in ggf.params_.items()} if ggf is not None else {}
    )
    if gg_pen is not None:
        gg_params["penalizer_coef"] = gg_pen

    holdout_metrics: dict[str, Any] = {}
    if holdout_cutoff_date is not None:
        holdout_metrics = _evaluate_probabilistic_holdout(
            df,
            cutoff_date=holdout_cutoff_date,
            discount_rate_monthly=discount_rate_monthly,
        )

    return ProbabilisticModelResult(
        predictions_df=preds_df,
        assumptions=assumptions,
        bgnbd_params=bg_params,
        gamma_gamma_params=gg_params,
        bgnbd_converged=bg_converged,
        gamma_gamma_converged=gg_converged,
        gamma_gamma_valid_q=gg_valid_q,
        holdout_metrics=holdout_metrics,
        bgnbd_model=bgf,
        gamma_gamma_model=ggf,
        cohort_mean_aov=round(cohort_mean_aov, 2),
        discount_rate_monthly=discount_rate_monthly,
        warnings=model_warnings,
    )


def predict_single_customer_probabilistic(
    prob_result: ProbabilisticModelResult,
    recency_days: float,
    total_orders: int,
    avg_order_value: float,
    tenure_days: float,
    horizons: tuple[int, ...] = (30, 90, 180, 365),
) -> dict[str, float]:
    """
    Predict probabilistic CLV metrics for a single or custom customer profile.

    Converts business RFM inputs:
    - `total_orders` (>= 1) -> `frequency = max(total_orders - 1, 0)` (repeat purchases)
    - `tenure_days` -> `T = max(tenure_days, recency_days, 1.0)`
    - `recency_days` -> `recency = max(T - recency_days, 0.0)` when repeat > 0 else 0.0
    - `avg_order_value` -> `monetary_value` if repeat > 0 else 0.0
    """
    repeat_freq = float(max(int(total_orders) - 1, 0))
    T_val = float(max(tenure_days, recency_days, 1.0))
    lt_recency = float(max(T_val - recency_days, 0.0)) if repeat_freq > 0 else 0.0
    lt_monetary = float(max(avg_order_value, 0.0)) if repeat_freq > 0 else 0.0

    single_summary = pd.DataFrame(
        {
            "frequency": [repeat_freq],
            "recency": [lt_recency],
            "T": [T_val],
            "monetary_value": [lt_monetary],
        },
        index=pd.Index(["Custom"], name="CustomerID"),
    )
    obs_aov = pd.Series([max(avg_order_value, prob_result.cohort_mean_aov, 1.0)], index=single_summary.index)

    out_df = _compute_probabilistic_outputs(
        summary_df=single_summary,
        obs_aov_series=obs_aov,
        bgf=prob_result.bgnbd_model,
        ggf=prob_result.gamma_gamma_model,
        gg_valid_q=prob_result.gamma_gamma_valid_q,
        horizons=horizons,
        discount_rate_monthly=prob_result.discount_rate_monthly,
    )
    row = out_df.iloc[0]
    res = {
        "p_alive": float(row["P_Alive"]),
        "predicted_avg_order_value": float(row["Predicted_Avg_Order_Value"]),
    }
    for h in horizons:
        res[f"expected_purchases_{h}d"] = float(row[f"Expected_Purchases_{h}d"])
        res[f"prob_clv_{h}d"] = float(row[f"Prob_CLV_{h}d"])
    return res
