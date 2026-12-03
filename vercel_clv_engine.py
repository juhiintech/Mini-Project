"""Pure-Python CLV analytics and 200-tree Random Forest inference engine for Vercel."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from functools import lru_cache
import io
import json
import math
from pathlib import Path
import random
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
MODEL_JSON_PATH = BASE_DIR / "rf_model_export.json"
SAMPLE_CSV_PATH = BASE_DIR / "CLV_Project" / "data" / "online_retail_sample.csv"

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

DATE_FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%m/%d/%Y %H:%M",
    "%m/%d/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d/%m/%Y %H:%M:%S",
    "%d-%m-%Y %H:%M",
    "%m/%d/%Y",
    "%d/%m/%Y",
]


@lru_cache(maxsize=1)
def load_exported_forest() -> dict[str, Any]:
    """Load the exported 200-tree RandomForestRegressor JSON once per serverless instance."""
    with open(MODEL_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_forest_one(features: list[float], forest: dict[str, Any] | None = None) -> float:
    """Run exact tree-ensemble inference over all 200 exported decision trees."""
    model_data = forest if forest is not None else load_exported_forest()
    trees = model_data["trees"]
    total = 0.0
    for tr in trees:
        idx = 0
        cl = tr["cl"]
        cr = tr["cr"]
        f_idx = tr["f"]
        th = tr["th"]
        val = tr["v"]
        while cl[idx] != -1:
            if features[f_idx[idx]] <= th[idx]:
                idx = cl[idx]
            else:
                idx = cr[idx]
        total += val[idx]
    return max(0.0, total / len(trees))


def _parse_date(raw: str, preferred_fmt: list[str | None]) -> datetime | None:
    text = raw.strip()
    if not text:
        return None
    if preferred_fmt[0] is not None:
        try:
            return datetime.strptime(text, preferred_fmt[0])
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass
    for fmt in DATE_FORMATS:
        try:
            dt = datetime.strptime(text, fmt)
            preferred_fmt[0] = fmt
            return dt
        except ValueError:
            continue
    return None


def _decode_csv_bytes(raw_bytes: bytes) -> str:
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1")


def _build_histogram(values: list[float], bins: int = 16) -> dict[str, Any]:
    if not values:
        return {"labels": [], "counts": []}
    lo = min(values)
    hi = max(values)
    if hi <= lo:
        return {"labels": [f"{lo:.1f}"], "counts": [len(values)]}
    step = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        idx = int((v - lo) / step)
        if idx >= bins:
            idx = bins - 1
        elif idx < 0:
            idx = 0
        counts[idx] += 1
    labels = [f"{lo + i * step:.0f}-{lo + (i + 1) * step:.0f}" for i in range(bins)]
    return {"labels": labels, "counts": counts}


def _compute_rfm_from_rows(
    rows: list[dict[str, Any]], ref_date: datetime
) -> dict[str, dict[str, Any]]:
    """Compute Recency, Frequency, Monetary, AverageOrderValue, TotalQuantity, Tenure per customer."""
    ref_plus_one = ref_date + timedelta(days=1)
    by_cust: dict[str, dict[str, Any]] = {}

    for r in rows:
        cid = r["cid"]
        dt = r["dt"]
        inv = r["inv"]
        qty = r["qty"]
        amt = r["amt"]
        if cid not in by_cust:
            by_cust[cid] = {
                "last": dt,
                "first": dt,
                "invoices": {inv},
                "monetary": amt,
                "qty": qty,
            }
        else:
            c = by_cust[cid]
            if dt > c["last"]:
                c["last"] = dt
            if dt < c["first"]:
                c["first"] = dt
            c["invoices"].add(inv)
            c["monetary"] += amt
            c["qty"] += qty

    out: dict[str, dict[str, Any]] = {}
    for cid, c in by_cust.items():
        recency = float(max(0, (ref_plus_one - c["last"]).days))
        tenure = float(max(1, (ref_plus_one - c["first"]).days))
        freq = len(c["invoices"])
        monetary = round(c["monetary"], 2)
        aov = round(monetary / freq, 2) if freq > 0 else 0.0
        total_qty = round(c["qty"], 2)
        out[cid] = {
            "CustomerID": cid,
            "Recency": recency,
            "Frequency": freq,
            "Monetary": monetary,
            "AverageOrderValue": aov,
            "TotalQuantity": total_qty,
            "Tenure": tenure,
        }
    return out


def analyze_retail_csv_bytes(
    raw_bytes: bytes, dataset_name: str = "online_retail_sample.csv"
) -> dict[str, Any]:
    """
    Parse, clean, engineer RFM features, evaluate the 200-tree Random Forest Regressor
    on the temporal 90-day FutureCLV holdout (20% customer split), and score all customers.
    """
    text = _decode_csv_bytes(raw_bytes)
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("Uploaded CSV file is empty or missing headers.")

    field_map = {str(h).strip(): h for h in reader.fieldnames if h is not None}
    missing = [col for col in REQUIRED_COLUMNS if col not in field_map]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}"
        )

    raw_rows = 0
    missing_customer_removed = 0
    cancelled_removed = 0
    non_positive_qty_removed = 0
    non_positive_price_removed = 0
    invalid_dates_removed = 0

    cleaned_rows: list[dict[str, Any]] = []
    preferred_fmt: list[str | None] = [None]
    unique_invoices: set[str] = set()
    unique_customers: set[str] = set()
    total_revenue = 0.0
    min_dt: datetime | None = None
    max_dt: datetime | None = None

    inv_k = field_map["InvoiceNo"]
    qty_k = field_map["Quantity"]
    dt_k = field_map["InvoiceDate"]
    price_k = field_map["UnitPrice"]
    cid_k = field_map["CustomerID"]

    for row in reader:
        raw_rows += 1
        cid_raw = (row.get(cid_k) or "").strip()
        if not cid_raw or cid_raw.lower() in ("nan", "none", "null"):
            missing_customer_removed += 1
            continue
        if cid_raw.endswith(".0"):
            cid_raw = cid_raw[:-2]

        inv_raw = (row.get(inv_k) or "").strip()
        if not inv_raw or inv_raw.upper().startswith("C"):
            cancelled_removed += 1
            continue

        try:
            qty_val = float((row.get(qty_k) or "").strip())
        except ValueError:
            non_positive_qty_removed += 1
            continue
        if qty_val <= 0:
            non_positive_qty_removed += 1
            continue

        try:
            price_val = float((row.get(price_k) or "").strip())
        except ValueError:
            non_positive_price_removed += 1
            continue
        if price_val <= 0:
            non_positive_price_removed += 1
            continue

        dt_val = _parse_date(row.get(dt_k) or "", preferred_fmt)
        if dt_val is None:
            invalid_dates_removed += 1
            continue

        amt = round(qty_val * price_val, 2)
        cleaned_rows.append(
            {
                "cid": cid_raw,
                "inv": inv_raw,
                "qty": qty_val,
                "price": price_val,
                "dt": dt_val,
                "amt": amt,
            }
        )
        unique_invoices.add(inv_raw)
        unique_customers.add(cid_raw)
        total_revenue += amt
        if min_dt is None or dt_val < min_dt:
            min_dt = dt_val
        if max_dt is None or dt_val > max_dt:
            max_dt = dt_val

    if not cleaned_rows or min_dt is None or max_dt is None:
        raise ValueError("No valid positive transactions remain after preprocessing.")

    forest = load_exported_forest()

    # Full-history RFM & forward 90-day CLV predictions
    full_rfm_map = _compute_rfm_from_rows(cleaned_rows, max_dt)
    customers_list: list[dict[str, Any]] = []
    for cid, feat in full_rfm_map.items():
        vec = [
            feat["Recency"],
            float(feat["Frequency"]),
            feat["Monetary"],
            feat["AverageOrderValue"],
            feat["TotalQuantity"],
            feat["Tenure"],
        ]
        pred_clv = round(predict_forest_one(vec, forest), 2)
        customers_list.append({**feat, "PredictedFutureCLV": pred_clv})

    customers_sorted_spend = sorted(customers_list, key=lambda x: x["Monetary"], reverse=True)
    customers_sorted_clv = sorted(
        customers_list, key=lambda x: x["PredictedFutureCLV"], reverse=True
    )

    n_cust = len(customers_list)
    mean_rec = round(sum(c["Recency"] for c in customers_list) / n_cust, 1)
    mean_freq = round(sum(c["Frequency"] for c in customers_list) / n_cust, 2)
    mean_mon = round(sum(c["Monetary"] for c in customers_list) / n_cust, 2)
    mean_aov = round(sum(c["AverageOrderValue"] for c in customers_list) / n_cust, 2)

    # Temporal evaluation (final 90 days as FutureCLV target)
    span_days = (max_dt - min_dt).days
    temporal_eval: dict[str, Any]
    if span_days > 90:
        cutoff_dt = max_dt - timedelta(days=90)
        obs_rows = [r for r in cleaned_rows if r["dt"] <= cutoff_dt]
        fut_rows = [r for r in cleaned_rows if r["dt"] > cutoff_dt]
        if obs_rows:
            obs_rfm = _compute_rfm_from_rows(obs_rows, cutoff_dt)
            fut_spend: dict[str, float] = {}
            for r in fut_rows:
                fut_spend[r["cid"]] = fut_spend.get(r["cid"], 0.0) + r["amt"]

            obs_cids = sorted(obs_rfm.keys())
            rng = random.Random(42)
            rng.shuffle(obs_cids)
            test_count = max(1, int(round(len(obs_cids) * 0.20)))
            test_cids = obs_cids[:test_count]

            y_true: list[float] = []
            y_pred: list[float] = []
            scatter_points: list[dict[str, float]] = []
            for cid in test_cids:
                feat = obs_rfm[cid]
                vec = [
                    feat["Recency"],
                    float(feat["Frequency"]),
                    feat["Monetary"],
                    feat["AverageOrderValue"],
                    feat["TotalQuantity"],
                    feat["Tenure"],
                ]
                actual = round(fut_spend.get(cid, 0.0), 2)
                pred = round(predict_forest_one(vec, forest), 2)
                y_true.append(actual)
                y_pred.append(pred)
                scatter_points.append({"x": actual, "y": pred})

            mae = sum(abs(a - p) for a, p in zip(y_true, y_pred)) / len(y_true)
            mse = sum((a - p) ** 2 for a, p in zip(y_true, y_pred)) / len(y_true)
            rmse = math.sqrt(mse)
            mean_y = sum(y_true) / len(y_true)
            ss_tot = sum((a - mean_y) ** 2 for a in y_true)
            r2 = (1.0 - sum((a - p) ** 2 for a, p in zip(y_true, y_pred)) / ss_tot) if ss_tot > 0 else 0.0

            temporal_eval = {
                "available": True,
                "cutoff_date": cutoff_dt.strftime("%Y-%m-%d"),
                "train_samples": len(obs_cids) - len(test_cids),
                "test_samples": len(test_cids),
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "r2": round(r2, 4),
                "scatter": scatter_points,
            }
        else:
            temporal_eval = {"available": False, "reason": "Observation window before final 90 days is empty."}
    else:
        temporal_eval = {
            "available": False,
            "reason": f"Dataset spans {span_days} days; > 90 days needed for 90-day FutureCLV holdout evaluation.",
        }

    feat_names = forest["feature_names"]
    feat_imps = forest["feature_importances"]
    imp_list = sorted(
        [
            {"feature": name, "importance_pct": round(imp * 100.0, 2)}
            for name, imp in zip(feat_names, feat_imps)
        ],
        key=lambda x: x["importance_pct"],
        reverse=True,
    )

    return {
        "dataset_name": dataset_name,
        "overview": {
            "raw_rows": raw_rows,
            "cleaned_rows": len(cleaned_rows),
            "total_customers": len(unique_customers),
            "total_transactions": len(unique_invoices),
            "total_revenue": round(total_revenue, 2),
            "date_min": min_dt.strftime("%Y-%m-%d"),
            "date_max": max_dt.strftime("%Y-%m-%d"),
            "missing_customer_removed": missing_customer_removed,
            "cancelled_removed": cancelled_removed,
            "non_positive_qty_removed": non_positive_qty_removed,
            "non_positive_price_removed": non_positive_price_removed,
            "invalid_dates_removed": invalid_dates_removed,
        },
        "analytics": {
            "mean_recency": mean_rec,
            "mean_frequency": mean_freq,
            "mean_monetary": mean_mon,
            "mean_aov": mean_aov,
            "top_10_customers": customers_sorted_spend[:10],
            "frequency_hist": _build_histogram([float(c["Frequency"]) for c in customers_list], bins=15),
            "monetary_hist": _build_histogram([float(c["Monetary"]) for c in customers_list], bins=15),
        },
        "evaluation": temporal_eval,
        "insights": {
            "model_params": forest["params"],
            "feature_importance": imp_list,
        },
        "customers": customers_sorted_clv,
    }


def _compute_eval_from_holdout_records(
    holdout_records: list[dict[str, Any]],
    cutoff_date: str,
    forest: dict[str, Any],
) -> dict[str, Any]:
    """Score chronological holdout records with the 200-tree forest and compute MAE, RMSE, R2."""
    if not holdout_records:
        return {"available": False, "reason": "No holdout customers available."}

    y_true: list[float] = []
    y_pred: list[float] = []
    rows_out: list[dict[str, Any]] = []

    for rec in holdout_records:
        vec = [
            float(rec["Recency"]),
            float(rec["Frequency"]),
            float(rec["Monetary"]),
            float(rec["AverageOrderValue"]),
            float(rec["TotalQuantity"]),
            float(rec["Tenure"]),
        ]
        actual = round(float(rec["Actual_Future_Revenue"]), 2)
        pred = round(predict_forest_one(vec, forest), 2)
        err = round(pred - actual, 2)
        abs_err = round(abs(err), 2)
        y_true.append(actual)
        y_pred.append(pred)
        rows_out.append(
            {
                "CustomerID": str(rec["CustomerID"]),
                "Recency": float(rec["Recency"]),
                "Frequency": int(rec["Frequency"]),
                "Monetary": round(float(rec["Monetary"]), 2),
                "Actual_Future_Revenue": actual,
                "Predicted_Future_Revenue": pred,
                "Error": err,
                "Absolute_Error": abs_err,
            }
        )

    n = len(y_true)
    mae = sum(abs(a - p) for a, p in zip(y_true, y_pred)) / n
    mse = sum((a - p) ** 2 for a, p in zip(y_true, y_pred)) / n
    rmse = math.sqrt(mse)
    mean_y = sum(y_true) / n
    ss_tot = sum((a - mean_y) ** 2 for a in y_true)
    r2 = (1.0 - sum((a - p) ** 2 for a, p in zip(y_true, y_pred)) / ss_tot) if ss_tot > 0 else 0.0

    rows_out.sort(key=lambda r: r["Actual_Future_Revenue"], reverse=True)
    step = max(1, n // 450)
    scatter_points = [{"x": y_true[i], "y": y_pred[i]} for i in range(0, n, step)]

    return {
        "available": True,
        "cutoff_date": cutoff_date,
        "train_samples": "Pre-trained",
        "test_samples": n,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "scatter": scatter_points,
        "holdout_rows": rows_out,
    }


def score_aggregated_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Score pre-aggregated customer RFM summaries (sent from browser streaming parser for
    large 90MB+ CSVs that exceed Vercel's 4.5MB serverless body limit).
    """
    customers_raw = payload.get("customers") or []
    if not customers_raw:
        raise ValueError("No valid customer records found in uploaded dataset.")

    forest = load_exported_forest()
    customers_list: list[dict[str, Any]] = []
    for feat in customers_raw:
        vec = [
            float(feat["Recency"]),
            float(feat["Frequency"]),
            float(feat["Monetary"]),
            float(feat["AverageOrderValue"]),
            float(feat["TotalQuantity"]),
            float(feat["Tenure"]),
        ]
        pred_clv = round(predict_forest_one(vec, forest), 2)
        customers_list.append(
            {
                "CustomerID": str(feat["CustomerID"]),
                "Recency": float(feat["Recency"]),
                "Frequency": int(feat["Frequency"]),
                "Monetary": round(float(feat["Monetary"]), 2),
                "AverageOrderValue": round(float(feat["AverageOrderValue"]), 2),
                "TotalQuantity": round(float(feat["TotalQuantity"]), 2),
                "Tenure": float(feat["Tenure"]),
                "PredictedFutureCLV": pred_clv,
            }
        )

    customers_sorted_spend = sorted(customers_list, key=lambda x: x["Monetary"], reverse=True)
    customers_sorted_clv = sorted(
        customers_list, key=lambda x: x["PredictedFutureCLV"], reverse=True
    )

    n_cust = len(customers_list)
    mean_rec = round(sum(c["Recency"] for c in customers_list) / n_cust, 1)
    mean_freq = round(sum(c["Frequency"] for c in customers_list) / n_cust, 2)
    mean_mon = round(sum(c["Monetary"] for c in customers_list) / n_cust, 2)
    mean_aov = round(sum(c["AverageOrderValue"] for c in customers_list) / n_cust, 2)

    holdout_info = payload.get("holdout") or {}
    if holdout_info.get("customers"):
        temporal_eval = _compute_eval_from_holdout_records(
            holdout_info["customers"],
            cutoff_date=str(holdout_info.get("cutoff_date", "")),
            forest=forest,
        )
    else:
        temporal_eval = {
            "available": False,
            "reason": str(holdout_info.get("reason") or "Dataset span <= 90 days; no holdout ground truth."),
        }

    feat_names = forest["feature_names"]
    feat_imps = forest["feature_importances"]
    imp_list = sorted(
        [
            {"feature": name, "importance_pct": round(imp * 100.0, 2)}
            for name, imp in zip(feat_names, feat_imps)
        ],
        key=lambda x: x["importance_pct"],
        reverse=True,
    )

    return {
        "dataset_name": str(payload.get("dataset_name", "uploaded.csv")),
        "overview": payload.get("overview", {}),
        "analytics": {
            "mean_recency": mean_rec,
            "mean_frequency": mean_freq,
            "mean_monetary": mean_mon,
            "mean_aov": mean_aov,
            "top_10_customers": customers_sorted_spend[:10],
            "frequency_hist": _build_histogram([float(c["Frequency"]) for c in customers_list], bins=15),
            "monetary_hist": _build_histogram([float(c["Monetary"]) for c in customers_list], bins=15),
        },
        "evaluation": temporal_eval,
        "insights": {
            "model_params": forest["params"],
            "feature_importance": imp_list,
        },
        "customers": customers_sorted_clv,
    }


@lru_cache(maxsize=1)
def get_default_analysis() -> dict[str, Any]:
    """Analyze the bundled sample Online Retail dataset once and cache in memory."""
    with open(SAMPLE_CSV_PATH, "rb") as f:
        return analyze_retail_csv_bytes(f.read(), dataset_name=SAMPLE_CSV_PATH.name)
