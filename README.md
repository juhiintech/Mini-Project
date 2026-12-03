# Customer Lifetime Value (CLV) Intelligence Studio

An end-to-end, data-driven **Customer Lifetime Value (CLV)** prediction and customer analytics application combining **statistical probability models (BG/NBD & Gamma-Gamma)** with **leak-free machine learning regression algorithms**, backed by **SQLite** persistence and an interactive **Streamlit + Plotly** business intelligence dashboard.

---

## Project Architecture

```text
├── app.py                     # Streamlit BI dashboard & multi-page UI
├── data_preprocessing.py      # CSV ingestion, schema normalization, cleaning & quality audit
├── eda.py                     # Transactional KPIs, trends, Pareto curve & RFM scoring
├── probability_models.py      # BG/NBD & Gamma-Gamma models, assumptions & holdout checks
├── ml_models.py               # Leak-free temporal split, feature engineering, CV & ML tuning
├── clv_prediction.py          # Unified Probabilistic + ML orchestration & individual/custom API
├── customer_segmentation.py   # High/Medium/Low/At-Risk segmentation & strategy recommendations
├── database.py                # SQLite persistence for datasets, profiles, evaluations & history
├── visualizations.py          # Interactive Plotly & analytical Seaborn/Matplotlib charts
├── data/
│   └── sample_transactions.csv # Bundled 900-customer, 24-month retail transaction dataset
├── tests/
│   └── test_pipeline.py       # Automated end-to-end verification suite
├── requirements.txt
└── README.md
```

---

## Key Capabilities

1. **Dataset Management & Quality Governance**
   - Upload any retail transaction CSV or launch immediately with the bundled `data/sample_transactions.csv`.
   - Automatic schema mapping, duplicate removal, datetime conversion, `TotalAmount = Quantity × UnitPrice` calculation, invalid/non-positive record filtering, and quality audit reporting.
2. **Exploratory Data Analysis (EDA) & RFM**
   - Executive KPIs (Total Customers, Orders, Revenue, AOV, Purchase Frequency, Repeat Rate).
   - Monthly and yearly revenue trends, purchase frequency & spend histograms, Pareto concentration curve, product category & demographic breakdowns, and customer-level RFM scoring.
3. **Probability-Based CLV Models**
   - **BG/NBD (Beta-Geometric / Negative Binomial Distribution):** Estimates `P(Alive)` retention probability and expected future purchases over 30, 90, 180, and 365 days.
   - **Gamma-Gamma Model:** Estimates expected average monetary value per transaction using empirical Bayesian shrinkage, checking mathematical validity (`q > 1`) and the frequency–monetary independence assumption (`|r| < 0.30`).
4. **Leak-Free Machine Learning Pipeline**
   - Splits transaction timelines at a historical cutoff date (`T_cutoff`): behavioral features (`Recency`, `Frequency`, `MonetaryValue`, `AverageOrderValue`, `PurchaseFrequency`, `CustomerTenure`, `TotalTransactions`, `AvgDaysBetweenPurchases`) are strictly computed from `<= T_cutoff`, while the target is actual future revenue generated after `T_cutoff`.
   - Trains, tunes (`RandomizedSearchCV` + K-Fold CV), and compares **Linear Regression**, **Random Forest Regressor**, **Gradient Boosting Regressor**, and **XGBoost Regressor** (automatically included when `xgboost` is installed) using `MAE`, `MSE`, `RMSE`, `R²`, and `MAPE`.
5. **Customer Segmentation & Business Strategy**
   - Classifies customers into **High Value**, **Medium Value**, **Low Value**, and **At-Risk** segments with revenue contribution analysis and actionable marketing/retention playbooks.
6. **Individual & Custom Predictions + SQLite History**
   - Inspect any `CustomerID`'s transaction history and multi-horizon forecast, simulate custom behavioral profiles in real time, and persist/browse all predictions and model benchmarks in SQLite (`clv_analytics.db`).

---

## Installation Instructions

1. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Optional)* To also enable XGBoost in the ML model benchmark:
   ```bash
   pip install xgboost
   ```

---

## Commands to Run the Application

### Launch the Interactive Dashboard
```bash
streamlit run app.py
```

### Run Automated Verification Tests
```bash
python -m unittest discover -s tests -v
```
