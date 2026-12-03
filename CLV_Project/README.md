# A Data-Driven Approach to Customer Lifetime Value Prediction Using Probability and Machine Learning Models

A lightweight, beginner-friendly machine learning web application built with **Python**, **Scikit-learn (Random Forest Regressor)**, and **Streamlit** to predict 90-day **Future Customer Lifetime Value (`FutureCLV`)** from historical Online Retail transactions.

---

## Project Structure

```text
CLV_Project/
├── app.py                # Streamlit dashboard (Overview, Analytics, CLV Prediction, Insights)
├── model.py              # Preprocessing, RFM feature engineering, temporal split & Random Forest model
├── requirements.txt      # Minimal Python dependencies
├── README.md             # Project overview and run instructions
└── data/
    └── online_retail_sample.csv  # Sample Kaggle Online Retail format dataset
```

---

## Key Features

1. **Kaggle Online Retail CSV Support**
   - Upload your own Online Retail CSV (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`) or use the built-in sample CSV.
2. **Automated Data Preprocessing**
   - Removes missing `CustomerID` records, cancelled invoices (`InvoiceNo` starting with `C`), and zero/negative `Quantity` or `UnitPrice` rows.
   - Converts `InvoiceDate` to `datetime` and calculates `TotalAmount = Quantity × UnitPrice`.
3. **Leak-Free Temporal RFM Engineering**
   - Splits transactions into an observation period and a final **90-day prediction period** (`FutureCLV`).
   - Engineers `Recency`, `Frequency`, `Monetary`, `AverageOrderValue`, `TotalQuantity`, and `Tenure` strictly from historical data.
4. **Single-Model Machine Learning Pipeline**
   - Trains **RandomForestRegressor** (`n_estimators=200`, `max_depth=10`, `random_state=42`) on an **80% / 20%** customer train-test split.
   - Evaluates **MAE**, **RMSE**, and **R² Score**, visualizes **Actual vs. Predicted CLV** and **Feature Importance**, and saves the trained model via **Joblib** (`best_clv_model.pkl`).

---

## Installation & Run Instructions

```bash
cd CLV_Project
pip install -r requirements.txt
streamlit run app.py
```
