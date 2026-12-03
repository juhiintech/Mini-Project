"""Vercel-ready Flask WSGI entrypoint for the CLV Prediction System."""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from vercel_clv_engine import (
    analyze_retail_csv_bytes,
    get_default_analysis,
    load_exported_forest,
    predict_forest_one,
    score_aggregated_payload,
)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload


@app.route("/", methods=["GET"])
def index():
    """Render the interactive CLV Prediction Dashboard."""
    initial_data = get_default_analysis()
    return render_template("index.html", initial_data=initial_data)


@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint confirming the 200-tree Random Forest is loaded."""
    forest = load_exported_forest()
    return jsonify(
        {
            "status": "ok",
            "model_type": forest["model_type"],
            "trees": len(forest["trees"]),
            "features": forest["feature_names"],
        }
    )


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """Analyze an uploaded Online Retail CSV and return live accuracy metrics & CLV forecasts."""
    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded under field 'file'."}), 400
    uploaded = request.files["file"]
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Please choose a valid .csv file."}), 400
    if not uploaded.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only .csv files are supported."}), 400

    try:
        raw_bytes = uploaded.read()
        result = analyze_retail_csv_bytes(raw_bytes, dataset_name=uploaded.filename)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed to process CSV: {exc}"}), 500


@app.route("/api/score-aggregated", methods=["POST"])
def api_score_aggregated():
    """Score pre-aggregated customer RFM payloads so 90MB+ CSVs work seamlessly on Vercel."""
    payload = request.get_json(silent=True)
    if not payload or not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400
    try:
        result = score_aggregated_payload(payload)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Scoring error: {exc}"}), 500


@app.route("/api/predict-custom", methods=["POST"])
def api_predict_custom():
    """Predict 90-day FutureCLV from custom behavioral RFM inputs."""
    payload = request.get_json(silent=True) or {}
    try:
        recency = float(payload.get("Recency", 15))
        frequency = float(payload.get("Frequency", 5))
        monetary = float(payload.get("Monetary", 600))
        aov = float(payload.get("AverageOrderValue", monetary / max(frequency, 1.0)))
        total_qty = float(payload.get("TotalQuantity", 80))
        tenure = float(payload.get("Tenure", 240))
    except (TypeError, ValueError):
        return jsonify({"error": "All RFM inputs must be valid numeric values."}), 400

    pred = predict_forest_one([recency, frequency, monetary, aov, total_qty, tenure])
    return jsonify({"predicted_future_clv": round(pred, 2)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
