"""Shared utilities for preprocessing, RFM engineering, and probability-based CLV."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "online_retail.csv"
EXCEL_DATA_CANDIDATES = [
    BASE_DIR / "data" / "online_retail_II.xlsx",
    BASE_DIR / "data" / "online_retail.xlsx",
]
MODEL_PATH = BASE_DIR / "model" / "model.pkl"

FEATURE_COLUMNS = [
    "Recency",
    "Frequency",
    "Monetary",
    "Average Order Value",
    "Customer Tenure",
    "Total Quantity",
]

# Maps common Online Retail / Online Retail II column variations to canonical names
COLUMN_ALIASES: dict[str, list[str]] = {
    "Customer ID": ["customer id", "customerid", "customer_id", "cust_id"],
    "Invoice": ["invoice", "invoiceno", "invoice_no", "invoice no", "orderid", "order_id"],
    "InvoiceDate": ["invoicedate", "invoice_date", "invoice date", "orderdate", "date"],
    "Quantity": ["quantity", "qty", "units"],
    "Price": ["price", "unitprice", "unit_price", "unit price"],
    "Country": ["country", "region"],
}

PROBABILITY_MODEL_NOTES = (
    "This probability-inspired CLV estimate uses each customer's historical purchase rate "
    "(Frequency / Tenure) weighted by an exponential recency activity factor "
    "exp(-Recency / max(Tenure, 90)), multiplied by Average Order Value and the selected horizon. "
    "Assumptions & Limitations: It assumes relatively steady purchase rates over time and does not "
    "fit full parametric BG/NBD or Gamma-Gamma maximum-likelihood distributions."
)


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Detect and map common Online Retail II column variations to standard names."""
    lookup: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        lookup[canonical.lower()] = canonical
        for alias in aliases:
            lookup[alias.lower()] = canonical

    rename_map: dict[str, str] = {}
    used_targets: set[str] = set()
    for col in df.columns:
        key = str(col).strip().lower()
        target = lookup.get(key)
        if target is None:
            compact = key.replace(" ", "").replace("_", "")
            for alias_key, canonical in lookup.items():
                if alias_key.replace(" ", "").replace("_", "") == compact:
                    target = canonical
                    break
        if target and target not in used_targets:
            rename_map[col] = target
            used_targets.add(target)

    return df.rename(columns=rename_map).copy()


def _read_tabular_source(source: str | Path | Any, filename: str | None = None) -> pd.DataFrame:
    """Read a CSV or Excel (single or multi-sheet Online Retail II) file into one DataFrame."""
    name = filename or (str(source) if isinstance(source, (str, Path)) else getattr(source, "name", ""))
    is_excel = str(name).lower().endswith((".xlsx", ".xls"))

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found at '{path}'. Please download the Online Retail II CSV/Excel "
                f"and place it at: {DATA_PATH}"
            )

    if is_excel:
        if hasattr(source, "seek"):
            source.seek(0)
        sheets = pd.read_excel(source, sheet_name=None)
        if isinstance(sheets, dict):
            non_empty = [df for df in sheets.values() if isinstance(df, pd.DataFrame) and not df.empty]
            if not non_empty:
                raise ValueError("The uploaded Excel workbook contains no data sheets.")
            return pd.concat(non_empty, ignore_index=True)
        return sheets

    if isinstance(source, (str, Path)):
        try:
            return pd.read_csv(source, encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(source, encoding="latin-1")

    if hasattr(source, "seek"):
        source.seek(0)
    try:
        return pd.read_csv(source, encoding="utf-8")
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source, encoding="latin-1")


def load_and_clean_data(
    source: str | Path | Any, filename: str | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load an Online Retail II CSV or Excel file, validate required columns, and clean transactions:
    1. Remove missing Customer IDs
    2. Remove cancelled invoices (Invoice starting with 'C')
    3. Remove invalid, zero, or negative Quantity and Price records
    4. Convert InvoiceDate into datetime
    5. Calculate TotalAmount = Quantity * Price
    """
    raw_df = _read_tabular_source(source, filename=filename)

    if raw_df.empty:
        raise ValueError("The uploaded file is empty.")

    df = map_columns(raw_df)
    required = ["Customer ID", "Invoice", "InvoiceDate", "Quantity", "Price"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            "Expected Online Retail II columns: Customer ID, Invoice, InvoiceDate, Quantity, Price, Country."
        )

    if "Country" not in df.columns:
        df["Country"] = "Unknown"

    raw_rows = int(len(df))

    # 1. Remove missing Customer IDs
    before = len(df)
    df = df.dropna(subset=["Customer ID"]).copy()
    df["Customer ID"] = df["Customer ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df = df[df["Customer ID"] != ""].copy()
    missing_customer_removed = int(before - len(df))

    # 2. Remove cancelled invoices ('C' prefix)
    before = len(df)
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df = df[~df["Invoice"].str.upper().str.startswith("C")].copy()
    cancelled_removed = int(before - len(df))

    # 3. Remove invalid or non-positive Quantity and Price
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    before = len(df)
    df = df[df["Quantity"].notna() & df["Price"].notna() & (df["Quantity"] > 0) & (df["Price"] > 0)].copy()
    invalid_numeric_removed = int(before - len(df))

    # 4. Convert InvoiceDate to datetime
    before = len(df)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"]).copy()
    invalid_dates_removed = int(before - len(df))

    if df.empty:
        raise ValueError("No valid positive transactions remain after preprocessing.")

    # 5. Calculate TotalAmount = Quantity * Price
    df["TotalAmount"] = (df["Quantity"] * df["Price"]).round(2)
    df["Country"] = df["Country"].fillna("Unknown").astype(str)
    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    summary = {
        "raw_rows": raw_rows,
        "cleaned_rows": int(len(df)),
        "missing_customer_removed": missing_customer_removed,
        "cancelled_removed": cancelled_removed,
        "invalid_numeric_removed": invalid_numeric_removed,
        "invalid_dates_removed": invalid_dates_removed,
        "total_customers": int(df["Customer ID"].nunique()),
        "total_invoices": int(df["Invoice"].nunique()),
        "total_revenue": round(float(df["TotalAmount"].sum()), 2),
        "date_min": df["InvoiceDate"].min().strftime("%Y-%m-%d"),
        "date_max": df["InvoiceDate"].max().strftime("%Y-%m-%d"),
    }
    return df, summary


def _safe_qcut_score(series: pd.Series, q: int = 4, reverse: bool = False) -> pd.Series:
    """Assign 1..q quantile scores safely even when duplicate values or small samples exist."""
    n_unique = series.nunique(dropna=True)
    if len(series) < q or n_unique < 2:
        return pd.Series(np.full(len(series), 2, dtype=int), index=series.index)
    ranked = series.rank(method="first")
    eff_q = min(q, n_unique)
    labels = list(range(eff_q, 0, -1)) if reverse else list(range(1, eff_q + 1))
    return pd.qcut(ranked, q=eff_q, labels=labels).astype(int)


def compute_customer_features(
    tx_df: pd.DataFrame, reference_date: pd.Timestamp | None = None
) -> pd.DataFrame:
    """
    Engineer customer-level behavioral features strictly from `tx_df`:
    - Recency, Frequency, Monetary, Average Order Value,
      Total Quantity, Average Purchase Frequency, Customer Tenure
    Plus RFM scores and customer segments.
    """
    ref_dt = reference_date if reference_date is not None else tx_df["InvoiceDate"].max()
    ref_plus_one = ref_dt + pd.Timedelta(days=1)

    cust = tx_df.groupby("Customer ID", as_index=False).agg(
        LastPurchase=("InvoiceDate", "max"),
        FirstPurchase=("InvoiceDate", "min"),
        Frequency=("Invoice", "nunique"),
        Monetary=("TotalAmount", "sum"),
        Total_Quantity=("Quantity", "sum"),
        Country=("Country", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
    )

    cust["Recency"] = (ref_plus_one - cust["LastPurchase"]).dt.days.clip(lower=0).astype(float)
    cust["Customer Tenure"] = (ref_plus_one - cust["FirstPurchase"]).dt.days.clip(lower=1).astype(float)
    cust["Average Order Value"] = (cust["Monetary"] / cust["Frequency"].replace(0, np.nan)).fillna(0.0).round(2)
    cust["Total Quantity"] = cust["Total_Quantity"].astype(float)
    cust["Average Purchase Frequency"] = (cust["Frequency"] / cust["Customer Tenure"]).round(5)
    cust["Monetary"] = cust["Monetary"].round(2)

    # RFM scoring and segmentation
    cust["R_Score"] = _safe_qcut_score(cust["Recency"], q=4, reverse=True)
    cust["F_Score"] = _safe_qcut_score(cust["Frequency"], q=4, reverse=False)
    cust["M_Score"] = _safe_qcut_score(cust["Monetary"], q=4, reverse=False)
    cust["RFM_Score"] = cust["R_Score"] + cust["F_Score"] + cust["M_Score"]

    def _segment(row: pd.Series) -> str:
        r, f, m = int(row["R_Score"]), int(row["F_Score"]), int(row["M_Score"])
        if r >= 3 and f >= 3 and m >= 3:
            return "High-Value"
        if r <= 2 and (f >= 2 or m >= 3):
            return "At-Risk"
        if r >= 2 and (f >= 2 or m >= 2):
            return "Medium-Value"
        return "Low-Value"

    cust["Segment"] = cust.apply(_segment, axis=1)
    return cust.drop(columns=["Total_Quantity", "LastPurchase", "FirstPurchase"]).reset_index(drop=True)


def estimate_probability_clv(
    customer_df: pd.DataFrame, horizon_days: int = 90
) -> pd.DataFrame:
    """
    Compute transparent probability-inspired CLV over `horizon_days`:
    - Estimated active probability = exp(-Recency / max(Customer Tenure, 90))
    - Expected purchases = Average Purchase Frequency * horizon_days * active_probability
    - Probability CLV = Expected purchases * Average Order Value
    """
    out = customer_df.copy()
    tenure_scale = np.maximum(out["Customer Tenure"].values, 90.0)
    active_prob = np.exp(-out["Recency"].values / tenure_scale)
    active_prob = np.clip(active_prob, 0.01, 1.0)

    exp_purchases = out["Average Purchase Frequency"].values * float(horizon_days) * active_prob
    prob_clv = exp_purchases * out["Average Order Value"].values

    out["Estimated_Active_Prob"] = np.round(active_prob, 3)
    out["Expected_Purchases"] = np.round(exp_purchases, 2)
    out["Probability_CLV"] = np.round(np.clip(prob_clv, 0.0, None), 2)
    return out


def align_features_for_model(customer_df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Align spaced RFM feature names to match a saved model's expected column names."""
    alias_to_source = {
        "Recency": "Recency",
        "Frequency": "Frequency",
        "Monetary": "Monetary",
        "AverageOrderValue": "Average Order Value",
        "Average Order Value": "Average Order Value",
        "TotalQuantity": "Total Quantity",
        "Total Quantity": "Total Quantity",
        "Tenure": "Customer Tenure",
        "Customer Tenure": "Customer Tenure",
    }
    aligned = pd.DataFrame(index=customer_df.index)
    for col in feature_columns:
        src = alias_to_source.get(col, col)
        aligned[col] = customer_df[src].astype(float)
    return aligned


def normalize_loaded_model_artifact(loaded_obj: Any) -> dict[str, Any]:
    """
    Normalize either a train.py artifact dict or a raw scikit-learn RandomForestRegressor
    (.pkl uploaded by user) into a unified dictionary for the Streamlit dashboard.
    """
    if isinstance(loaded_obj, dict) and "model" in loaded_obj:
        return loaded_obj

    feat_cols = [str(c) for c in getattr(loaded_obj, "feature_names_in_", FEATURE_COLUMNS)]
    importances = getattr(loaded_obj, "feature_importances_", None)
    if importances is not None:
        imp_df = (
            pd.DataFrame({"Feature": feat_cols, "Importance": np.round(importances, 4)})
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
    else:
        imp_df = pd.DataFrame({"Feature": feat_cols, "Importance": [0.0] * len(feat_cols)})

    return {
        "model": loaded_obj,
        "model_name": type(loaded_obj).__name__,
        "feature_columns": feat_cols,
        "horizon_days": 90,
        "cutoff_date": "Pre-trained (.pkl)",
        "metrics": None,
        "test_results": None,
        "feature_importance": imp_df,
        "trained_at": "Loaded from pre-trained model.pkl",
    }


def split_chronological_holdout(
    cleaned_df: pd.DataFrame, horizon_days: int = 90
) -> tuple[pd.DataFrame, pd.Series, pd.Timestamp]:
    """
    Perform a leakage-safe chronological split:
    - Observation window: transactions <= cutoff_date -> compute historical RFM features
    - Prediction window: final `horizon_days` after cutoff_date -> actual future 90-day revenue
    """
    min_dt = cleaned_df["InvoiceDate"].min()
    max_dt = cleaned_df["InvoiceDate"].max()
    total_span = int((max_dt - min_dt).days)

    if total_span <= horizon_days:
        raise ValueError(
            f"Dataset spans {total_span} days, which must exceed the {horizon_days}-day "
            "prediction horizon for chronological holdout ground truth."
        )

    cutoff_date = max_dt - pd.Timedelta(days=horizon_days)
    obs_df = cleaned_df[cleaned_df["InvoiceDate"] <= cutoff_date].copy()
    fut_df = cleaned_df[cleaned_df["InvoiceDate"] > cutoff_date].copy()

    if obs_df.empty:
        raise ValueError("Observation window before cutoff date contains no transactions.")

    features_df = compute_customer_features(obs_df, reference_date=cutoff_date)
    future_rev = fut_df.groupby("Customer ID")["TotalAmount"].sum()
    actual_y = future_rev.reindex(features_df["Customer ID"]).fillna(0.0).astype(float)
    actual_y.index = features_df.index
    return features_df, actual_y, cutoff_date


def evaluate_holdout_customers(
    cleaned_df: pd.DataFrame,
    model: Any,
    feature_columns: list[str],
    horizon_days: int = 90,
) -> tuple[pd.DataFrame, dict[str, Any]] | tuple[None, None]:
    """
    Evaluate an already-trained model on chronological holdout customers (final `horizon_days`).
    Returns (holdout_df, metrics_dict) or (None, None) if dataset span <= horizon_days.
    """
    try:
        obs_rfm, actual_y, cutoff_dt = split_chronological_holdout(
            cleaned_df, horizon_days=horizon_days
        )
    except ValueError:
        return None, None

    X_eval = align_features_for_model(obs_rfm, feature_columns)
    y_pred = np.clip(model.predict(X_eval), 0.0, None)
    y_true = actual_y.values.astype(float)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if np.var(y_true) > 0 else 0.0

    holdout_df = obs_rfm.copy()
    holdout_df["Actual_Future_Revenue"] = np.round(y_true, 2)
    holdout_df["Predicted_Future_Revenue"] = np.round(y_pred, 2)
    holdout_df["Error"] = np.round(holdout_df["Predicted_Future_Revenue"] - holdout_df["Actual_Future_Revenue"], 2)
    holdout_df["Absolute_Error"] = np.round(np.abs(holdout_df["Error"]), 2)
    holdout_df = holdout_df.sort_values("Actual_Future_Revenue", ascending=False).reset_index(drop=True)

    metrics = {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "cutoff_date": cutoff_dt.strftime("%Y-%m-%d"),
        "horizon_days": int(horizon_days),
        "n_holdout_customers": int(len(holdout_df)),
    }
    return holdout_df, metrics
