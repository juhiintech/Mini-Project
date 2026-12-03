"""Data loading, validation, cleaning, and quality reporting for CLV analytics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO
import numpy as np
import pandas as pd


SAMPLE_DATA_PATH = Path(__file__).resolve().parent / "data" / "sample_transactions.csv"

COLUMN_ALIASES: dict[str, list[str]] = {
    "CustomerID": [
        "customerid",
        "customer_id",
        "cust_id",
        "client_id",
        "user_id",
        "customer id",
        "member_id",
    ],
    "InvoiceDate": [
        "invoicedate",
        "invoice_date",
        "orderdate",
        "order_date",
        "transactiondate",
        "transaction_date",
        "purchasedate",
        "purchase_date",
        "date",
        "invoice date",
    ],
    "InvoiceNo": [
        "invoiceno",
        "invoice_no",
        "invoicenumber",
        "invoice_number",
        "orderid",
        "order_id",
        "transactionid",
        "transaction_id",
        "invoice",
        "invoice no",
    ],
    "Quantity": ["quantity", "qty", "units", "item_count", "count"],
    "UnitPrice": ["unitprice", "unit_price", "price", "item_price", "unit price"],
    "TotalAmount": [
        "totalamount",
        "total_amount",
        "amount",
        "revenue",
        "sales",
        "totalprice",
        "total_price",
        "total",
        "spend",
        "monetary",
    ],
    "CustomerAge": ["customerage", "customer_age", "age"],
    "Gender": ["gender", "sex"],
    "ProductCategory": [
        "productcategory",
        "product_category",
        "category",
        "department",
        "product_type",
    ],
}


@dataclass
class DataQualityReport:
    """Structured summary of raw dataset inspection and cleaning actions."""

    raw_rows: int
    raw_columns: int
    cleaned_rows: int
    cleaned_customers: int
    duplicate_rows_removed: int
    missing_customer_id_removed: int
    invalid_dates_removed: int
    non_positive_rows_removed: int
    computed_total_amount_rows: int
    missing_by_column: dict[str, int] = field(default_factory=dict)
    column_mapping: dict[str, str] = field(default_factory=dict)
    date_min: str = ""
    date_max: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_rows": self.raw_rows,
            "raw_columns": self.raw_columns,
            "cleaned_rows": self.cleaned_rows,
            "cleaned_customers": self.cleaned_customers,
            "duplicate_rows_removed": self.duplicate_rows_removed,
            "missing_customer_id_removed": self.missing_customer_id_removed,
            "invalid_dates_removed": self.invalid_dates_removed,
            "non_positive_rows_removed": self.non_positive_rows_removed,
            "computed_total_amount_rows": self.computed_total_amount_rows,
            "missing_by_column": self.missing_by_column,
            "column_mapping": self.column_mapping,
            "date_min": self.date_min,
            "date_max": self.date_max,
            "warnings": self.warnings,
        }


def load_csv_data(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Load transaction data from a CSV path or file-like object with encoding fallback."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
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


def load_sample_dataset() -> pd.DataFrame:
    """Load the bundled sample customer transaction dataset."""
    return load_csv_data(SAMPLE_DATA_PATH)


def _normalize_column_names(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Map standard and common alias column names to canonical schema names."""
    normalized_lookup: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        normalized_lookup[canonical.lower()] = canonical
        for alias in aliases:
            normalized_lookup[alias.lower()] = canonical

    rename_map: dict[str, str] = {}
    already_claimed: set[str] = set()
    for col in df.columns:
        clean_key = str(col).strip().lower()
        compact_key = clean_key.replace(" ", "").replace("-", "").replace("_", "")
        target = normalized_lookup.get(clean_key)
        if target is None:
            for alias_key, canonical in normalized_lookup.items():
                if alias_key.replace(" ", "").replace("-", "").replace("_", "") == compact_key:
                    target = canonical
                    break
        if target and target not in already_claimed:
            rename_map[col] = target
            already_claimed.add(target)

    mapped_df = df.rename(columns=rename_map).copy()
    return mapped_df, rename_map


def inspect_raw_data(df: pd.DataFrame) -> dict[str, Any]:
    """Return raw dataset diagnostics prior to cleaning."""
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": [str(c) for c in df.columns],
        "missing_counts": {str(k): int(v) for k, v in df.isna().sum().items()},
        "duplicate_count": int(df.duplicated().sum()),
    }


def preprocess_transactions(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """
    Validate, clean, and standardize a customer transaction dataset.

    Steps:
    1. Normalize column names using canonical names and known aliases.
    2. Validate presence of CustomerID, InvoiceDate, and monetary columns.
    3. Remove exact duplicates and rows with missing CustomerID or invalid dates.
    4. Compute TotalAmount = Quantity * UnitPrice wherever missing/needed.
    5. Filter non-positive transaction values required for probabilistic CLV modeling.
    6. Impute optional demographic/product columns cleanly.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("The uploaded dataset is empty. Please provide at least one transaction row.")

    df, column_mapping = _normalize_column_names(raw_df)
    raw_rows = int(len(df))
    raw_columns = int(len(raw_df.columns))
    missing_by_col = {str(k): int(v) for k, v in df.isna().sum().items()}
    warnings: list[str] = []

    missing_required = [col for col in ("CustomerID", "InvoiceDate") if col not in df.columns]
    if missing_required:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing_required)}. "
            "Expected columns include CustomerID, InvoiceDate, and TotalAmount (or Quantity & UnitPrice)."
        )

    has_total = "TotalAmount" in df.columns
    has_qty_price = "Quantity" in df.columns and "UnitPrice" in df.columns
    if not has_total and not has_qty_price:
        raise ValueError(
            "Dataset must contain either 'TotalAmount' or both 'Quantity' and 'UnitPrice'."
        )

    # Strip whitespace on string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()

    # Remove exact duplicate rows
    before_dup = len(df)
    df = df.drop_duplicates().copy()
    duplicate_rows_removed = int(before_dup - len(df))

    # Validate CustomerID
    df["CustomerID"] = df["CustomerID"].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "NaN": pd.NA})
    before_cid = len(df)
    df = df.dropna(subset=["CustomerID"]).copy()
    df["CustomerID"] = df["CustomerID"].astype(str)
    missing_customer_id_removed = int(before_cid - len(df))

    # Parse InvoiceDate
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    before_date = len(df)
    df = df.dropna(subset=["InvoiceDate"]).copy()
    invalid_dates_removed = int(before_date - len(df))

    if df.empty:
        raise ValueError("No valid rows remain after validating CustomerID and InvoiceDate.")

    # Coerce numerical columns
    if "Quantity" in df.columns:
        df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    else:
        df["Quantity"] = 1.0

    if "UnitPrice" in df.columns:
        df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")

    if "TotalAmount" in df.columns:
        df["TotalAmount"] = pd.to_numeric(df["TotalAmount"], errors="coerce")
    else:
        df["TotalAmount"] = np.nan

    # Compute TotalAmount = Quantity * UnitPrice wherever missing
    computed_total_mask = df["TotalAmount"].isna() & df["Quantity"].notna()
    if "UnitPrice" in df.columns:
        computed_total_mask = computed_total_mask & df["UnitPrice"].notna()
        df.loc[computed_total_mask, "TotalAmount"] = (
            df.loc[computed_total_mask, "Quantity"] * df.loc[computed_total_mask, "UnitPrice"]
        )
    computed_total_amount_rows = int(computed_total_mask.sum())

    if "UnitPrice" not in df.columns:
        df["UnitPrice"] = np.where(
            df["Quantity"] > 0, df["TotalAmount"] / df["Quantity"], df["TotalAmount"]
        )
    else:
        missing_up = df["UnitPrice"].isna() & df["TotalAmount"].notna() & (df["Quantity"] > 0)
        df.loc[missing_up, "UnitPrice"] = df.loc[missing_up, "TotalAmount"] / df.loc[missing_up, "Quantity"]

    # Fill missing Quantity if TotalAmount & UnitPrice exist
    missing_qty = df["Quantity"].isna() & df["TotalAmount"].notna() & (df["UnitPrice"] > 0)
    df.loc[missing_qty, "Quantity"] = df.loc[missing_qty, "TotalAmount"] / df.loc[missing_qty, "UnitPrice"]

    # Filter non-positive / invalid numeric records (returns, cancellations, malformed lines)
    before_pos = len(df)
    valid_numeric = (
        df["TotalAmount"].notna()
        & df["Quantity"].notna()
        & df["UnitPrice"].notna()
        & (df["TotalAmount"] > 0)
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
    )
    df = df.loc[valid_numeric].copy()
    non_positive_rows_removed = int(before_pos - len(df))

    if df.empty:
        raise ValueError(
            "No valid positive-value transactions remain after filtering returns/cancellations and invalid amounts."
        )

    # Ensure InvoiceNo exists and has no missing values
    if "InvoiceNo" not in df.columns:
        df["InvoiceNo"] = (
            df["CustomerID"] + "_" + df["InvoiceDate"].dt.strftime("%Y%m%d")
        )
        warnings.append("InvoiceNo column not provided; synthesized order IDs by CustomerID and InvoiceDate.")
    else:
        missing_inv = df["InvoiceNo"].isna() | (df["InvoiceNo"].astype(str).str.strip() == "")
        if missing_inv.any():
            df.loc[missing_inv, "InvoiceNo"] = (
                df.loc[missing_inv, "CustomerID"]
                + "_"
                + df.loc[missing_inv, "InvoiceDate"].dt.strftime("%Y%m%d")
            )
        df["InvoiceNo"] = df["InvoiceNo"].astype(str)

    # Optional demographic & product columns
    if "CustomerAge" in df.columns:
        df["CustomerAge"] = pd.to_numeric(df["CustomerAge"], errors="coerce")
        valid_age = df["CustomerAge"].where((df["CustomerAge"] >= 13) & (df["CustomerAge"] <= 105))
        median_age = valid_age.median()
        fill_age = float(median_age) if pd.notna(median_age) else 35.0
        df["CustomerAge"] = valid_age.fillna(fill_age).round(0).astype(int)

    if "Gender" in df.columns:
        df["Gender"] = (
            df["Gender"]
            .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
            .fillna("Unknown")
            .astype(str)
        )

    if "ProductCategory" in df.columns:
        df["ProductCategory"] = (
            df["ProductCategory"]
            .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
            .fillna("Uncategorized")
            .astype(str)
        )

    df["TotalAmount"] = df["TotalAmount"].astype(float).round(2)
    df["UnitPrice"] = df["UnitPrice"].astype(float).round(2)
    df = df.sort_values(["InvoiceDate", "CustomerID"]).reset_index(drop=True)

    n_customers = int(df["CustomerID"].nunique())
    date_span_days = int((df["InvoiceDate"].max() - df["InvoiceDate"].min()).days)
    if n_customers < 20:
        warnings.append(
            f"Small customer sample ({n_customers} customers). Probabilistic and ML forecasts may have higher variance."
        )
    if date_span_days < 30:
        warnings.append(
            f"Short transaction date span ({date_span_days} days). Long-horizon CLV extrapolations should be interpreted cautiously."
        )

    report = DataQualityReport(
        raw_rows=raw_rows,
        raw_columns=raw_columns,
        cleaned_rows=int(len(df)),
        cleaned_customers=n_customers,
        duplicate_rows_removed=duplicate_rows_removed,
        missing_customer_id_removed=missing_customer_id_removed,
        invalid_dates_removed=invalid_dates_removed,
        non_positive_rows_removed=non_positive_rows_removed,
        computed_total_amount_rows=computed_total_amount_rows,
        missing_by_column=missing_by_col,
        column_mapping={str(k): str(v) for k, v in column_mapping.items()},
        date_min=df["InvoiceDate"].min().strftime("%Y-%m-%d"),
        date_max=df["InvoiceDate"].max().strftime("%Y-%m-%d"),
        warnings=warnings,
    )
    return df, report
