# A Data-Driven Approach to Customer Lifetime Value Prediction Using Probability and Machine Learning Models

A beginner-friendly end-to-end machine learning project that cleans **Online Retail II** transaction data, builds RFM features, computes a transparent probability-inspired CLV estimate, trains a single **`RandomForestRegressor`**, and presents results in a 5-page **Streamlit** dashboard.

---

## Project Structure

```text
customer-clv/
├── app.py                # 5-page Streamlit dashboard (loads model/model.pkl via joblib)
├── train.py              # Standalone training script (trains RandomForestRegressor -> model/model.pkl)
├── utils.py              # Shared preprocessing, column mapping, RFM & probability-based CLV logic
├── data/
│   └── online_retail.csv # Place your Online Retail II CSV here
├── model/
│   └── model.pkl         # Generated when train.py is executed
├── requirements.txt
└── README.md
```

---

## 1. Install Dependencies

```bash
cd customer-clv
pip install -r requirements.txt
```

## 2. Place the Dataset

Download the **Online Retail II** dataset as CSV and place it at:

```text
customer-clv/data/online_retail.csv
```

Expected columns (variations like `CustomerID`, `InvoiceNo`, `UnitPrice` are auto-mapped):
`Customer ID`, `Invoice`, `InvoiceDate`, `Quantity`, `Price`, `Country`

## 3. Train the Model

```bash
python train.py
```

This preprocesses the dataset, builds leakage-safe chronological features (predicting future revenue over the final 90 days), trains `RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)`, prints `MAE`, `RMSE`, and `R² Score`, and saves the trained model bundle to `customer-clv/model/model.pkl`.

## 4. Run the Dashboard

```bash
streamlit run app.py
```
