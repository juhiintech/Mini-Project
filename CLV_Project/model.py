"""Data preprocessing, RFM feature engineering, and Random Forest CLV modeling."""

from __future__ import annotations

from pathlib import Path
from typing import Any, BinaryIO

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE_DATA_PATH = PROJECT_DIR / "data" / "online_retail_sample.csv"
DEFAULT_MODEL_PATH = PROJECT_DIR / "best_clv_model.pkl"

REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]

FEATURE_COLUMNS = [
    "Recency",
    "Frequency",
    "Monetary",
    "AverageOrderValue",
    "TotalQuantity",
    "Tenure",
]


def load_retail_csv(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Load an Online Retail CSV file with UTF-8 / Latin-1 encoding fallback."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")
        try:
            return pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="latin-1")

    if hasattr(source, "seek"):
        source.seek(0)
    try:
        return pd.read_csv(source, encoding="utf-8")
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source, encoding="latin-1")


def preprocess_retail_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Validate and clean Kaggle Online Retail transaction data:
    - Remove missing CustomerID records
    - Remove cancelled invoices (InvoiceNo starting with 'C')
    - Remove transactions with zero or negative Quantity
    - Remove transactions with zero or negative UnitPrice
    - Convert InvoiceDate to datetime
    - Calculate TotalAmount = Quantity * UnitPrice
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("The CSV file is empty. Please upload a valid Online Retail dataset.")

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}"
        )

    raw_rows = int(len(df))

    # Remove missing CustomerID
    before = len(df)
    df = df.dropna(subset=["CustomerID"]).copy()
    df["CustomerID"] = df["CustomerID"].astype(str).str.strip()
    df = df[df["CustomerID"] != ""].copy()
    # Normalize numeric-looking IDs like "12347.0" -> "12347"
    df["CustomerID"] = df["CustomerID"].str.replace(r"\.0$", "", regex=True)
    missing_customer_removed = int(before - len(df))

    # Remove cancelled invoices (InvoiceNo starts with 'C' or 'c')
    before = len(df)
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df = df[~df["InvoiceNo"].str.upper().str.startswith("C")].copy()
    cancelled_removed = int(before - len(df))

    # Coerce Quantity and UnitPrice and remove <= 0 records
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")

    before = len(df)
    df = df[df["Quantity"].notna() & (df["Quantity"] > 0)].copy()
    non_positive_qty_removed = int(before - len(df))

    before = len(df)
    df = df[df["UnitPrice"].notna() & (df["UnitPrice"] > 0)].copy()
    non_positive_price_removed = int(before - len(df))

    # Convert InvoiceDate to datetime
    before = len(df)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"]).copy()
    invalid_dates_removed = int(before - len(df))

    if df.empty:
        raise ValueError("No valid positive transactions remain after preprocessing.")

    # Calculate TotalAmount = Quantity * UnitPrice
    df["TotalAmount"] = (df["Quantity"] * df["UnitPrice"]).round(2)
    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    stats = {
        "raw_rows": raw_rows,
        "cleaned_rows": int(len(df)),
        "missing_customer_removed": missing_customer_removed,
        "cancelled_removed": cancelled_removed,
        "non_positive_qty_removed": non_positive_qty_removed,
        "non_positive_price_removed": non_positive_price_removed,
        "invalid_dates_removed": invalid_dates_removed,
        "total_customers": int(df["CustomerID"].nunique()),
        "total_transactions": int(df["InvoiceNo"].nunique()),
        "total_revenue": round(float(df["TotalAmount"].sum()), 2),
        "date_min": df["InvoiceDate"].min().strftime("%Y-%m-%d"),
        "date_max": df["InvoiceDate"].max().strftime("%Y-%m-%d"),
    }
    return df, stats


def build_rfm_features(
    tx_df: pd.DataFrame, reference_date: pd.Timestamp | None = None
) -> pd.DataFrame:
    """
    Create customer-level RFM behavioral features strictly from `tx_df`:
    - Recency: Days since last purchase
    - Frequency: Number of unique invoices
    - Monetary: Total historical spending
    - AverageOrderValue: Monetary / Frequency
    - TotalQuantity: Sum of purchased item quantities
    - Tenure: Days between first purchase and reference date
    """
    if tx_df.empty:
        raise ValueError("Transaction DataFrame is empty; cannot compute RFM features.")

    ref_dt = reference_date if reference_date is not None else tx_df["InvoiceDate"].max()
    ref_plus_one = ref_dt + pd.Timedelta(days=1)

    rfm = tx_df.groupby("CustomerID", as_index=False).agg(
        LastPurchase=("InvoiceDate", "max"),
        FirstPurchase=("InvoiceDate", "min"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalAmount", "sum"),
        TotalQuantity=("Quantity", "sum"),
    )

    rfm["Recency"] = (ref_plus_one - rfm["LastPurchase"]).dt.days.clip(lower=0).astype(float)
    rfm["Tenure"] = (ref_plus_one - rfm["FirstPurchase"]).dt.days.clip(lower=1).astype(float)
    rfm["AverageOrderValue"] = (rfm["Monetary"] / rfm["Frequency"].replace(0, np.nan)).fillna(0.0)

    rfm["Monetary"] = rfm["Monetary"].round(2)
    rfm["AverageOrderValue"] = rfm["AverageOrderValue"].round(2)
    return rfm[["CustomerID"] + FEATURE_COLUMNS].copy()


def build_temporal_training_data(
    cleaned_df: pd.DataFrame, prediction_days: int = 90
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """
    Split transactions temporally without data leakage:
    - Observation period: transactions <= cutoff_date (used to compute RFM features)
    - Prediction period: final `prediction_days` (used to compute actual FutureCLV target)
    """
    min_date = cleaned_df["InvoiceDate"].min()
    max_date = cleaned_df["InvoiceDate"].max()
    total_span_days = int((max_date - min_date).days)

    if total_span_days <= prediction_days:
        raise ValueError(
            f"Dataset spans {total_span_days} days, which is not longer than the {prediction_days}-day "
            "prediction window. Please provide a dataset spanning more than 90 days."
        )

    cutoff_date = max_date - pd.Timedelta(days=prediction_days)
    obs_df = cleaned_df[cleaned_df["InvoiceDate"] <= cutoff_date].copy()
    fut_df = cleaned_df[cleaned_df["InvoiceDate"] > cutoff_date].copy()

    if obs_df.empty:
        raise ValueError("Observation period before the final 90 days has no transactions.")

    features_df = build_rfm_features(obs_df, reference_date=cutoff_date)
    future_spend = fut_df.groupby("CustomerID")["TotalAmount"].sum()
    features_df["FutureCLV"] = (
        future_spend.reindex(features_df["CustomerID"]).fillna(0.0).round(2).values
    )

    if len(features_df) < 10:
        raise ValueError(
            f"Only {len(features_df)} customers exist in the observation window; at least 10 are required."
        )
    return features_df, cutoff_date


def train_random_forest_clv(
    cleaned_df: pd.DataFrame,
    prediction_days: int = 90,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """
    Train ONLY ONE model (RandomForestRegressor: n_estimators=200, max_depth=10, random_state=42)
    on 80% / 20% customer split, evaluate MAE, RMSE, and R2, and save with Joblib.
    """
    temporal_df, cutoff_date = build_temporal_training_data(
        cleaned_df, prediction_days=prediction_days
    )

    X = temporal_df[FEATURE_COLUMNS].astype(float)
    y = temporal_df["FutureCLV"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = np.clip(model.predict(X_test), 0.0, None)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred)) if np.var(y_test) > 0 else 0.0

    # Save trained model using Joblib
    save_path = Path(model_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, save_path)

    # Feature importance DataFrame
    importance_df = (
        pd.DataFrame(
            {
                "Feature": FEATURE_COLUMNS,
                "Importance": np.round(model.feature_importances_, 4),
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_df["ImportancePct"] = (importance_df["Importance"] * 100.0).round(2)

    # Score all current customers on full history for forward 90-day CLV predictions
    current_rfm_df = build_rfm_features(cleaned_df)
    current_rfm_df["PredictedFutureCLV"] = np.round(
        np.clip(model.predict(current_rfm_df[FEATURE_COLUMNS].astype(float)), 0.0, None), 2
    )
    current_rfm_df = current_rfm_df.sort_values(
        "PredictedFutureCLV", ascending=False
    ).reset_index(drop=True)

    eval_df = pd.DataFrame(
        {
            "ActualCLV": np.round(y_test.values, 2),
            "PredictedCLV": np.round(y_pred, 2),
        }
    )

    return {
        "model": model,
        "model_path": str(save_path),
        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "prediction_days": prediction_days,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "eval_df": eval_df,
        "importance_df": importance_df,
        "customer_predictions_df": current_rfm_df,
    }


def load_saved_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> RandomForestRegressor | None:
    """Load a previously saved Joblib RandomForestRegressor if available."""
    path = Path(model_path)
    if not path.exists():
        return None
    return joblib.load(path)
