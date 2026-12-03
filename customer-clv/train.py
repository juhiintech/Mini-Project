"""Standalone training script for Customer Lifetime Value prediction (RandomForestRegressor)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from utils import (
    DATA_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    load_and_clean_data,
    split_chronological_holdout,
)


def build_training_dataset(
    cleaned_df: pd.DataFrame, horizon_days: int = 90
) -> tuple[pd.DataFrame, pd.Series, pd.Timestamp]:
    """Delegate to shared leakage-safe chronological splitter so train and inference match."""
    return split_chronological_holdout(cleaned_df, horizon_days=horizon_days)


def train_and_save_model(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    horizon_days: int = 90,
) -> dict:
    """Preprocess Online Retail II data, train ONLY RandomForestRegressor, evaluate, and save."""
    print(f"[1/4] Loading and cleaning dataset from: {data_path}")
    cleaned_df, data_summary = load_and_clean_data(data_path)
    print(
        f"      Cleaned {data_summary['cleaned_rows']:,} of {data_summary['raw_rows']:,} rows "
        f"({data_summary['total_customers']:,} customers, {data_summary['date_min']} to {data_summary['date_max']})."
    )

    print(f"[2/4] Building leakage-safe features (cutoff = final {horizon_days} days)...")
    features_df, target_y, cutoff_date = build_training_dataset(cleaned_df, horizon_days=horizon_days)

    if len(features_df) < 10:
        raise ValueError(
            f"Only {len(features_df)} customers found in observation window; at least 10 are required."
        )

    X = features_df[FEATURE_COLUMNS].astype(float)
    y = target_y.astype(float)

    # Leakage-safe 80/20 split on customers whose features come strictly from <= cutoff_date
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    print("[3/4] Training RandomForestRegressor...")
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

    test_results_df = pd.DataFrame(
        {
            "Actual": np.round(y_test.values, 2),
            "Predicted": np.round(y_pred, 2),
        }
    )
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

    bundle = {
        "model": model,
        "model_name": "RandomForestRegressor",
        "feature_columns": FEATURE_COLUMNS,
        "horizon_days": int(horizon_days),
        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "metrics": {
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "r2": round(r2, 4),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
        },
        "test_results": test_results_df,
        "feature_importance": importance_df,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }

    print(f"[4/4] Saving trained model bundle to: {model_path}")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    print("\n--- Evaluation Results (20% Holdout) ---")
    print(f"MAE      : {bundle['metrics']['mae']:.2f}")
    print(f"RMSE     : {bundle['metrics']['rmse']:.2f}")
    print(f"R2 Score : {bundle['metrics']['r2']:.4f}")
    print(f"Saved    : {model_path.resolve()}")
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Train RandomForestRegressor for CLV prediction.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to Online Retail II CSV.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Output path for model.pkl.")
    parser.add_argument("--horizon", type=int, default=90, help="Prediction horizon in days (default: 90).")
    args = parser.parse_args()

    try:
        train_and_save_model(data_path=args.data, model_path=args.model, horizon_days=args.horizon)
        return 0
    except FileNotFoundError as exc:
        print(f"\n[Dataset Missing] {exc}", file=sys.stderr)
        print(
            "Instructions:\n"
            "1. Download the Online Retail II CSV dataset.\n"
            f"2. Place it at: {DATA_PATH}\n"
            "3. Ensure columns include: Customer ID, Invoice, InvoiceDate, Quantity, Price, Country\n"
            "4. Run: python train.py",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        print(f"\n[Training Error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
