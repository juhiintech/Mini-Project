"""SQLite persistence layer for datasets, customer profiles, model evaluations, and CLV predictions."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import sqlite3
from typing import Any, Iterator
import pandas as pd


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "clv_analytics.db"


class CLVDatabase:
    """Manages SQLite storage for datasets, customer profiles, predictions, and model metrics."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create required database tables if they do not already exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_name TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    raw_row_count INTEGER NOT NULL,
                    cleaned_row_count INTEGER NOT NULL,
                    customer_count INTEGER NOT NULL,
                    date_min TEXT,
                    date_max TEXT,
                    total_revenue REAL NOT NULL,
                    notes TEXT
                );

                CREATE TABLE IF NOT EXISTS customer_profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER,
                    customer_id TEXT NOT NULL,
                    recency_days REAL,
                    frequency INTEGER,
                    monetary_value REAL,
                    avg_order_value REAL,
                    tenure_days REAL,
                    total_transactions INTEGER,
                    avg_days_between_purchases REAL,
                    customer_age INTEGER,
                    gender TEXT,
                    favorite_category TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER,
                    customer_id TEXT NOT NULL,
                    prediction_type TEXT NOT NULL,
                    p_alive REAL,
                    expected_purchases_30d REAL,
                    expected_purchases_90d REAL,
                    expected_purchases_180d REAL,
                    expected_purchases_365d REAL,
                    predicted_avg_order_value REAL,
                    prob_clv_30d REAL,
                    prob_clv_90d REAL,
                    prob_clv_180d REAL,
                    prob_clv_365d REAL,
                    ml_predicted_clv REAL,
                    best_ml_model TEXT,
                    segment TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
                );

                CREATE TABLE IF NOT EXISTS model_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER,
                    model_name TEXT NOT NULL,
                    model_family TEXT NOT NULL,
                    mae REAL,
                    mse REAL,
                    rmse REAL,
                    r2 REAL,
                    mape REAL,
                    cv_rmse REAL,
                    best_params TEXT,
                    train_size INTEGER,
                    test_size INTEGER,
                    cutoff_date TEXT,
                    evaluated_at TEXT NOT NULL,
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
                );
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def save_dataset_info(
        self,
        dataset_name: str,
        raw_row_count: int,
        cleaned_row_count: int,
        customer_count: int,
        date_min: str,
        date_max: str,
        total_revenue: float,
        notes: str = "",
    ) -> int:
        """Persist metadata for an uploaded or sample dataset and return its ID."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO datasets (
                    dataset_name, uploaded_at, raw_row_count, cleaned_row_count,
                    customer_count, date_min, date_max, total_revenue, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_name,
                    self._now_iso(),
                    int(raw_row_count),
                    int(cleaned_row_count),
                    int(customer_count),
                    date_min,
                    date_max,
                    float(total_revenue),
                    notes,
                ),
            )
            return int(cursor.lastrowid)

    def save_customer_profiles(self, dataset_id: int | None, profiles_df: pd.DataFrame) -> int:
        """Store customer behavioral profiles for a dataset (replaces existing for that dataset_id)."""
        if profiles_df is None or profiles_df.empty:
            return 0
        now = self._now_iso()
        records = []
        for _, row in profiles_df.iterrows():
            records.append(
                (
                    dataset_id,
                    str(row.get("CustomerID", "")),
                    float(row.get("Recency", 0.0)),
                    int(row.get("Frequency", 0)),
                    float(row.get("MonetaryValue", 0.0)),
                    float(row.get("AverageOrderValue", 0.0)),
                    float(row.get("CustomerTenure", 0.0)),
                    int(row.get("TotalTransactions", 0)),
                    float(row.get("AvgDaysBetweenPurchases", 0.0)),
                    int(row["CustomerAge"]) if pd.notna(row.get("CustomerAge")) else None,
                    str(row["Gender"]) if pd.notna(row.get("Gender")) else None,
                    str(row["FavoriteCategory"]) if pd.notna(row.get("FavoriteCategory")) else None,
                    now,
                )
            )
        with self._connect() as conn:
            if dataset_id is not None:
                conn.execute("DELETE FROM customer_profiles WHERE dataset_id = ?", (dataset_id,))
            conn.executemany(
                """
                INSERT INTO customer_profiles (
                    dataset_id, customer_id, recency_days, frequency, monetary_value,
                    avg_order_value, tenure_days, total_transactions,
                    avg_days_between_purchases, customer_age, gender, favorite_category, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
        return len(records)

    def save_batch_predictions(
        self,
        dataset_id: int | None,
        predictions_df: pd.DataFrame,
        best_ml_model: str = "N/A",
    ) -> int:
        """Persist batch CLV prediction results for all customers in a dataset."""
        if predictions_df is None or predictions_df.empty:
            return 0
        now = self._now_iso()
        records = []
        for _, row in predictions_df.iterrows():
            records.append(
                (
                    dataset_id,
                    str(row.get("CustomerID", "")),
                    "batch",
                    float(row.get("P_Alive", 0.0)) if pd.notna(row.get("P_Alive")) else None,
                    float(row.get("Expected_Purchases_30d", 0.0)) if pd.notna(row.get("Expected_Purchases_30d")) else None,
                    float(row.get("Expected_Purchases_90d", 0.0)) if pd.notna(row.get("Expected_Purchases_90d")) else None,
                    float(row.get("Expected_Purchases_180d", 0.0)) if pd.notna(row.get("Expected_Purchases_180d")) else None,
                    float(row.get("Expected_Purchases_365d", 0.0)) if pd.notna(row.get("Expected_Purchases_365d")) else None,
                    float(row.get("Predicted_Avg_Order_Value", 0.0)) if pd.notna(row.get("Predicted_Avg_Order_Value")) else None,
                    float(row.get("Prob_CLV_30d", 0.0)) if pd.notna(row.get("Prob_CLV_30d")) else None,
                    float(row.get("Prob_CLV_90d", 0.0)) if pd.notna(row.get("Prob_CLV_90d")) else None,
                    float(row.get("Prob_CLV_180d", 0.0)) if pd.notna(row.get("Prob_CLV_180d")) else None,
                    float(row.get("Prob_CLV_365d", 0.0)) if pd.notna(row.get("Prob_CLV_365d")) else None,
                    float(row.get("ML_CLV_365d", row.get("ML_Predicted_CLV", 0.0)))
                    if pd.notna(row.get("ML_CLV_365d", row.get("ML_Predicted_CLV")))
                    else None,
                    best_ml_model,
                    str(row.get("Segment", "Unclassified")),
                    now,
                )
            )
        with self._connect() as conn:
            if dataset_id is not None:
                conn.execute(
                    "DELETE FROM predictions WHERE dataset_id = ? AND prediction_type = 'batch'",
                    (dataset_id,),
                )
            conn.executemany(
                """
                INSERT INTO predictions (
                    dataset_id, customer_id, prediction_type, p_alive,
                    expected_purchases_30d, expected_purchases_90d,
                    expected_purchases_180d, expected_purchases_365d,
                    predicted_avg_order_value,
                    prob_clv_30d, prob_clv_90d, prob_clv_180d, prob_clv_365d,
                    ml_predicted_clv, best_ml_model, segment, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
        return len(records)

    def save_single_prediction(self, dataset_id: int | None, prediction: dict[str, Any]) -> int:
        """Store an individual or custom customer CLV prediction in prediction history."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    dataset_id, customer_id, prediction_type, p_alive,
                    expected_purchases_30d, expected_purchases_90d,
                    expected_purchases_180d, expected_purchases_365d,
                    predicted_avg_order_value,
                    prob_clv_30d, prob_clv_90d, prob_clv_180d, prob_clv_365d,
                    ml_predicted_clv, best_ml_model, segment, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    str(prediction.get("customer_id", "Custom")),
                    str(prediction.get("prediction_type", "individual")),
                    prediction.get("p_alive"),
                    prediction.get("expected_purchases_30d"),
                    prediction.get("expected_purchases_90d"),
                    prediction.get("expected_purchases_180d"),
                    prediction.get("expected_purchases_365d"),
                    prediction.get("predicted_avg_order_value"),
                    prediction.get("prob_clv_30d"),
                    prediction.get("prob_clv_90d"),
                    prediction.get("prob_clv_180d"),
                    prediction.get("prob_clv_365d"),
                    prediction.get("ml_predicted_clv"),
                    str(prediction.get("best_ml_model", "N/A")),
                    str(prediction.get("segment", "Unclassified")),
                    self._now_iso(),
                ),
            )
            return int(cursor.lastrowid)

    def save_model_evaluations(
        self,
        dataset_id: int | None,
        eval_df: pd.DataFrame,
        train_size: int = 0,
        test_size: int = 0,
        cutoff_date: str = "",
    ) -> int:
        """Persist model evaluation metrics for ML and probabilistic models."""
        if eval_df is None or eval_df.empty:
            return 0
        now = self._now_iso()
        records = []
        for _, row in eval_df.iterrows():
            params = row.get("Best_Params", {})
            params_str = params if isinstance(params, str) else json.dumps(params or {})
            records.append(
                (
                    dataset_id,
                    str(row.get("Model", "")),
                    str(row.get("Family", "ML")),
                    float(row["MAE"]) if pd.notna(row.get("MAE")) else None,
                    float(row["MSE"]) if pd.notna(row.get("MSE")) else None,
                    float(row["RMSE"]) if pd.notna(row.get("RMSE")) else None,
                    float(row["R2"]) if pd.notna(row.get("R2")) else None,
                    float(row["MAPE"]) if pd.notna(row.get("MAPE")) else None,
                    float(row["CV_RMSE"]) if pd.notna(row.get("CV_RMSE")) else None,
                    params_str,
                    int(train_size),
                    int(test_size),
                    cutoff_date,
                    now,
                )
            )
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO model_evaluations (
                    dataset_id, model_name, model_family, mae, mse, rmse, r2, mape,
                    cv_rmse, best_params, train_size, test_size, cutoff_date, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
        return len(records)

    def get_datasets(self, limit: int = 50) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM datasets ORDER BY id DESC LIMIT ?",
                conn,
                params=(int(limit),),
            )

    def get_predictions(
        self,
        dataset_id: int | None = None,
        prediction_type: str | None = None,
        limit: int = 500,
    ) -> pd.DataFrame:
        clauses: list[str] = []
        params: list[Any] = []
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(int(dataset_id))
        if prediction_type:
            clauses.append("prediction_type = ?")
            params.append(prediction_type)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._connect() as conn:
            return pd.read_sql_query(
                f"SELECT * FROM predictions {where_sql} ORDER BY id DESC LIMIT ?",
                conn,
                params=params,
            )

    def get_model_evaluations(
        self, dataset_id: int | None = None, limit: int = 100
    ) -> pd.DataFrame:
        with self._connect() as conn:
            if dataset_id is not None:
                return pd.read_sql_query(
                    "SELECT * FROM model_evaluations WHERE dataset_id = ? ORDER BY id DESC LIMIT ?",
                    conn,
                    params=(int(dataset_id), int(limit)),
                )
            return pd.read_sql_query(
                "SELECT * FROM model_evaluations ORDER BY id DESC LIMIT ?",
                conn,
                params=(int(limit),),
            )

    def get_customer_profiles(
        self, dataset_id: int | None = None, limit: int = 1000
    ) -> pd.DataFrame:
        with self._connect() as conn:
            if dataset_id is not None:
                return pd.read_sql_query(
                    "SELECT * FROM customer_profiles WHERE dataset_id = ? ORDER BY monetary_value DESC LIMIT ?",
                    conn,
                    params=(int(dataset_id), int(limit)),
                )
            return pd.read_sql_query(
                "SELECT * FROM customer_profiles ORDER BY id DESC LIMIT ?",
                conn,
                params=(int(limit),),
            )

    def clear_history(self) -> None:
        """Clear all persisted records across all tables."""
        with self._connect() as conn:
            conn.executescript(
                """
                DELETE FROM predictions;
                DELETE FROM model_evaluations;
                DELETE FROM customer_profiles;
                DELETE FROM datasets;
                """
            )
