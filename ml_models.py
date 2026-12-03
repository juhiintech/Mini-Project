"""Leak-free Machine Learning pipeline for Customer Lifetime Value prediction."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBRegressor = None
    XGBOOST_AVAILABLE = importlib.util.find_spec("xgboost") is not None


ML_FEATURE_COLUMNS: list[str] = [
    "Recency",
    "Frequency",
    "MonetaryValue",
    "AverageOrderValue",
    "PurchaseFrequency",
    "CustomerTenure",
    "TotalTransactions",
    "AvgDaysBetweenPurchases",
]


@dataclass
class MLTrainingResult:
    """Outputs of temporal ML training, evaluation, feature importance, and scoring."""

    metrics_df: pd.DataFrame
    best_model_name: str
    best_pipeline: Pipeline | None
    trained_models: dict[str, Pipeline]
    feature_columns: list[str]
    feature_importance_df: pd.DataFrame
    test_predictions: dict[str, dict[str, np.ndarray]]
    customer_predictions_df: pd.DataFrame
    cutoff_date: str
    holdout_days: int
    train_size: int
    test_size: int
    xgboost_available: bool
    warnings: list[str] = field(default_factory=list)


def determine_temporal_split(
    df: pd.DataFrame, requested_holdout_days: int = 90
) -> tuple[pd.Timestamp | None, int, str | None]:
    """
    Determine a leak-free temporal cutoff date separating past observation features
    from future revenue targets.
    """
    min_date = df["InvoiceDate"].min()
    max_date = df["InvoiceDate"].max()
    total_span = int((max_date - min_date).days)

    if total_span < 14:
        return (
            None,
            0,
            f"Date span is only {total_span} days; at least 14 days are required for temporal ML validation.",
        )

    if total_span >= 180:
        holdout_days = min(requested_holdout_days, max(30, int(total_span * 0.30)))
    else:
        holdout_days = max(7, int(total_span * 0.30))

    cutoff_date = max_date - pd.Timedelta(days=holdout_days)
    return cutoff_date, holdout_days, None


def build_customer_features(
    obs_df: pd.DataFrame, reference_date: pd.Timestamp
) -> pd.DataFrame:
    """
    Engineer customer behavioral features strictly from transactions on or before `reference_date`.
    Prevents any future data leakage into model inputs.
    """
    ref_plus_one = reference_date + pd.Timedelta(days=1)

    feat = obs_df.groupby("CustomerID", as_index=False).agg(
        LastPurchase=("InvoiceDate", "max"),
        FirstPurchase=("InvoiceDate", "min"),
        Frequency=("InvoiceNo", "nunique"),
        TotalTransactions=("InvoiceNo", "count"),
        MonetaryValue=("TotalAmount", "sum"),
    )

    feat["Recency"] = (ref_plus_one - feat["LastPurchase"]).dt.days.clip(lower=0).astype(float)
    feat["CustomerTenure"] = (ref_plus_one - feat["FirstPurchase"]).dt.days.clip(lower=1).astype(float)
    feat["AverageOrderValue"] = (feat["MonetaryValue"] / feat["Frequency"].replace(0, np.nan)).fillna(0.0)
    feat["PurchaseFrequency"] = feat["Frequency"] / feat["CustomerTenure"]

    active_span = (feat["LastPurchase"] - feat["FirstPurchase"]).dt.days.astype(float)
    feat["AvgDaysBetweenPurchases"] = np.where(
        feat["Frequency"] > 1,
        active_span / np.maximum(feat["Frequency"] - 1, 1),
        feat["CustomerTenure"],
    )

    return feat[["CustomerID"] + ML_FEATURE_COLUMNS].copy()


def build_temporal_training_dataset(
    df: pd.DataFrame, holdout_days: int = 90
) -> tuple[pd.DataFrame, pd.Series, pd.Timestamp, int]:
    """
    Construct leak-free supervised dataset:
    - Features X: computed strictly from transactions <= cutoff_date
    - Target y: actual future spend in (cutoff_date, cutoff_date + holdout_days]
    """
    cutoff_date, actual_holdout_days, err = determine_temporal_split(df, holdout_days)
    if cutoff_date is None:
        raise ValueError(err or "Unable to determine temporal split.")

    obs_df = df[df["InvoiceDate"] <= cutoff_date]
    if obs_df.empty:
        raise ValueError("Observation window before cutoff date contains no transactions.")

    fut_end = cutoff_date + pd.Timedelta(days=actual_holdout_days)
    fut_df = df[(df["InvoiceDate"] > cutoff_date) & (df["InvoiceDate"] <= fut_end)]

    features_df = build_customer_features(obs_df, cutoff_date)
    future_spend = fut_df.groupby("CustomerID")["TotalAmount"].sum()
    target_y = future_spend.reindex(features_df["CustomerID"]).fillna(0.0).astype(float)
    target_y.index = features_df.index
    return features_df, target_y, cutoff_date, actual_holdout_days


def _compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float | None]:
    """Compute MAE, MSE, RMSE, R2, and mathematically valid MAPE (y_true > 0)."""
    y_pred_clipped = np.clip(y_pred, 0.0, None)
    mae = float(mean_absolute_error(y_true, y_pred_clipped))
    mse = float(mean_squared_error(y_true, y_pred_clipped))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred_clipped)) if np.var(y_true) > 0 else 0.0

    pos_mask = y_true > 0
    if pos_mask.sum() >= 3:
        mape: float | None = float(
            np.mean(np.abs((y_true[pos_mask] - y_pred_clipped[pos_mask]) / y_true[pos_mask])) * 100.0
        )
    else:
        mape = None

    return {
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "MAPE": round(mape, 2) if mape is not None else None,
    }


def _extract_feature_importance(
    model_name: str, pipeline: Pipeline, feature_columns: list[str]
) -> pd.DataFrame:
    """Extract normalized feature importance or standardized linear coefficients."""
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        raw_imp = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw_imp = np.abs(np.asarray(estimator.coef_, dtype=float).ravel())
    else:
        raw_imp = np.zeros(len(feature_columns), dtype=float)

    total = float(raw_imp.sum())
    norm_imp = (raw_imp / total * 100.0) if total > 0 else raw_imp
    return pd.DataFrame(
        {
            "Model": model_name,
            "Feature": feature_columns,
            "ImportancePct": np.round(norm_imp, 2),
        }
    )


def train_and_evaluate_ml_models(
    df: pd.DataFrame,
    holdout_days: int = 90,
    enable_tuning: bool = True,
    random_state: int = 42,
) -> MLTrainingResult:
    """
    Train, tune, cross-validate, and compare ML regression models on leak-free temporal splits,
    then score all current customers across 30, 90, 180, and 365-day horizons.
    """
    ml_warnings: list[str] = []
    if not XGBOOST_AVAILABLE:
        ml_warnings.append(
            "XGBoost is not installed in the current environment; comparing Linear Regression, "
            "Random Forest, and Gradient Boosting."
        )

    cutoff_date, actual_holdout_days, split_err = determine_temporal_split(df, holdout_days)
    full_features_df = build_customer_features(df, df["InvoiceDate"].max())

    if cutoff_date is None:
        ml_warnings.append(split_err or "Temporal split unavailable.")
        empty_preds = full_features_df[["CustomerID"]].copy()
        empty_preds["ML_Predicted_CLV"] = 0.0
        for h in (30, 90, 180, 365):
            empty_preds[f"ML_CLV_{h}d"] = 0.0
        return MLTrainingResult(
            metrics_df=pd.DataFrame(),
            best_model_name="Unavailable",
            best_pipeline=None,
            trained_models={},
            feature_columns=ML_FEATURE_COLUMNS,
            feature_importance_df=pd.DataFrame(),
            test_predictions={},
            customer_predictions_df=empty_preds,
            cutoff_date="",
            holdout_days=0,
            train_size=0,
            test_size=0,
            xgboost_available=XGBOOST_AVAILABLE,
            warnings=ml_warnings,
        )

    X_df, y_series, cutoff_date, actual_holdout_days = build_temporal_training_dataset(
        df, holdout_days=actual_holdout_days
    )
    n_samples = len(X_df)
    if n_samples < 15:
        ml_warnings.append(
            f"Only {n_samples} customers observed before {cutoff_date.strftime('%Y-%m-%d')}; "
            "insufficient sample size for reliable ML train-test evaluation."
        )
        empty_preds = full_features_df[["CustomerID"]].copy()
        empty_preds["ML_Predicted_CLV"] = 0.0
        for h in (30, 90, 180, 365):
            empty_preds[f"ML_CLV_{h}d"] = 0.0
        return MLTrainingResult(
            metrics_df=pd.DataFrame(),
            best_model_name="Unavailable",
            best_pipeline=None,
            trained_models={},
            feature_columns=ML_FEATURE_COLUMNS,
            feature_importance_df=pd.DataFrame(),
            test_predictions={},
            customer_predictions_df=empty_preds,
            cutoff_date=cutoff_date.strftime("%Y-%m-%d"),
            holdout_days=actual_holdout_days,
            train_size=n_samples,
            test_size=0,
            xgboost_available=XGBOOST_AVAILABLE,
            warnings=ml_warnings,
        )

    X = X_df[ML_FEATURE_COLUMNS].astype(float)
    y = y_series.values.astype(float)

    test_size_frac = 0.25 if n_samples < 60 else 0.20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size_frac, random_state=random_state
    )

    n_splits = min(5, max(2, len(X_train) // 8))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    model_specs: list[tuple[str, Pipeline, dict[str, list[Any]]]] = [
        (
            "Linear Regression",
            Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
            {"model__fit_intercept": [True]},
        ),
        (
            "Random Forest Regressor",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", RandomForestRegressor(random_state=random_state, n_jobs=-1)),
                ]
            ),
            {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [4, 6, 10, None],
                "model__min_samples_leaf": [2, 5, 10],
            },
        ),
        (
            "Gradient Boosting Regressor",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", GradientBoostingRegressor(random_state=random_state)),
                ]
            ),
            {
                "model__n_estimators": [100, 150, 220],
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__subsample": [0.8, 1.0],
            },
        ),
    ]

    if XGBOOST_AVAILABLE and XGBRegressor is not None:
        model_specs.append(
            (
                "XGBoost Regressor",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "model",
                            XGBRegressor(
                                random_state=random_state,
                                objective="reg:squarederror",
                                n_jobs=-1,
                                verbosity=0,
                            ),
                        ),
                    ]
                ),
                {
                    "model__n_estimators": [100, 200],
                    "model__learning_rate": [0.03, 0.08],
                    "model__max_depth": [3, 5],
                    "model__subsample": [0.8, 1.0],
                },
            )
        )

    metric_rows: list[dict[str, Any]] = []
    trained_models: dict[str, Pipeline] = {}
    importance_frames: list[pd.DataFrame] = []
    test_predictions: dict[str, dict[str, np.ndarray]] = {}

    for name, pipe, param_grid in model_specs:
        if enable_tuning and len(param_grid) > 1 and len(X_train) >= 20:
            n_iter = min(8, int(np.prod([len(v) for v in param_grid.values()])))
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=param_grid,
                n_iter=n_iter,
                cv=cv,
                scoring="neg_root_mean_squared_error",
                random_state=random_state,
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            fitted_pipe = search.best_estimator_
            cv_rmse = round(float(-search.best_score_), 2)
            best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        else:
            fitted_pipe = pipe.fit(X_train, y_train)
            cv_rmse = None
            best_params = {}

        y_pred_test = np.clip(fitted_pipe.predict(X_test), 0.0, None)
        eval_metrics = _compute_regression_metrics(y_test, y_pred_test)

        metric_rows.append(
            {
                "Model": name,
                "Family": "ML",
                **eval_metrics,
                "CV_RMSE": cv_rmse,
                "Best_Params": best_params,
            }
        )
        trained_models[name] = fitted_pipe
        test_predictions[name] = {"y_true": y_test, "y_pred": y_pred_test}
        importance_frames.append(_extract_feature_importance(name, fitted_pipe, ML_FEATURE_COLUMNS))

    metrics_df = pd.DataFrame(metric_rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
    best_model_name = str(metrics_df.iloc[0]["Model"])
    best_pipeline = trained_models[best_model_name]

    # Score all current customers using the best pipeline on full observation history
    X_full = full_features_df[ML_FEATURE_COLUMNS].astype(float)
    raw_horizon_pred = np.clip(best_pipeline.predict(X_full), 0.0, None)

    customer_preds = full_features_df[["CustomerID"]].copy()
    customer_preds["ML_Predicted_CLV"] = np.round(raw_horizon_pred, 2)
    for h in (30, 90, 180, 365):
        scale_factor = float(h) / float(max(actual_holdout_days, 1))
        customer_preds[f"ML_CLV_{h}d"] = np.round(raw_horizon_pred * scale_factor, 2)

    feature_importance_df = (
        pd.concat(importance_frames, ignore_index=True) if importance_frames else pd.DataFrame()
    )

    return MLTrainingResult(
        metrics_df=metrics_df,
        best_model_name=best_model_name,
        best_pipeline=best_pipeline,
        trained_models=trained_models,
        feature_columns=ML_FEATURE_COLUMNS,
        feature_importance_df=feature_importance_df,
        test_predictions=test_predictions,
        customer_predictions_df=customer_preds,
        cutoff_date=cutoff_date.strftime("%Y-%m-%d"),
        holdout_days=actual_holdout_days,
        train_size=int(len(X_train)),
        test_size=int(len(X_test)),
        xgboost_available=XGBOOST_AVAILABLE,
        warnings=ml_warnings,
    )


def predict_single_customer_ml(
    ml_result: MLTrainingResult,
    recency_days: float,
    frequency: int,
    monetary_value: float,
    avg_order_value: float,
    tenure_days: float,
    total_transactions: int,
    avg_days_between: float,
    horizons: tuple[int, ...] = (30, 90, 180, 365),
) -> dict[str, Any]:
    """Generate ML CLV predictions for an individual or custom customer profile."""
    if ml_result.best_pipeline is None or ml_result.holdout_days <= 0:
        return {
            "best_ml_model": "Unavailable",
            "ml_horizon_clv": 0.0,
            **{f"ml_clv_{h}d": 0.0 for h in horizons},
        }

    tenure_safe = max(float(tenure_days), 1.0)
    purchase_freq = float(frequency) / tenure_safe

    input_df = pd.DataFrame(
        [
            {
                "Recency": float(recency_days),
                "Frequency": float(frequency),
                "MonetaryValue": float(monetary_value),
                "AverageOrderValue": float(avg_order_value),
                "PurchaseFrequency": float(purchase_freq),
                "CustomerTenure": float(tenure_safe),
                "TotalTransactions": float(total_transactions),
                "AvgDaysBetweenPurchases": float(avg_days_between),
            }
        ]
    )[ml_result.feature_columns]

    base_pred = float(np.clip(ml_result.best_pipeline.predict(input_df)[0], 0.0, None))
    out: dict[str, Any] = {
        "best_ml_model": ml_result.best_model_name,
        "ml_horizon_clv": round(base_pred, 2),
    }
    for h in horizons:
        scale_factor = float(h) / float(max(ml_result.holdout_days, 1))
        out[f"ml_clv_{h}d"] = round(base_pred * scale_factor, 2)

    # Also collect per-model predictions for comparison
    per_model = {}
    for model_name, pipe in ml_result.trained_models.items():
        val = float(np.clip(pipe.predict(input_df)[0], 0.0, None))
        per_model[model_name] = round(val * (365.0 / float(max(ml_result.holdout_days, 1))), 2)
    out["per_model_365d"] = per_model
    return out
