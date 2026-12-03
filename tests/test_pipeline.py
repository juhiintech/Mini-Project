"""End-to-end automated tests for all CLV Prediction System modules."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_preprocessing import load_sample_dataset, preprocess_transactions
from eda import (
    compute_category_breakdown,
    compute_demographic_breakdown,
    compute_eda_summary,
    compute_monthly_trends,
    compute_revenue_pareto,
    compute_rfm_table,
    compute_yearly_trends,
)
from clv_prediction import (
    evaluate_trained_models_on_new_data,
    generate_sample_new_test_transactions,
    predict_custom_customer,
    predict_individual_customer,
    run_full_clv_pipeline,
)
from customer_segmentation import get_segment_recommendations
from database import CLVDatabase
import visualizations as viz


class TestCLVSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_sample = load_sample_dataset()
        cls.cleaned_df, cls.report = preprocess_transactions(cls.raw_sample)
        cls.pipeline = run_full_clv_pipeline(
            cls.cleaned_df, holdout_days=90, discount_rate_annual=0.10, enable_ml_tuning=False
        )

    def test_preprocessing_cleans_and_calculates_total_amount(self) -> None:
        self.assertGreater(self.report.duplicate_rows_removed, 0)
        self.assertFalse(self.cleaned_df["CustomerID"].isna().any())
        self.assertFalse(self.cleaned_df["InvoiceDate"].isna().any())
        self.assertTrue((self.cleaned_df["TotalAmount"] > 0).all())

        # Test auto-calculation of TotalAmount when omitted
        mini = pd.DataFrame(
            {
                "customer_id": ["A1", "A1", "A2"],
                "order_date": ["2025-01-01", "2025-02-01", "2025-01-15"],
                "Quantity": [2, 3, -1],
                "UnitPrice": [25.0, 10.0, 50.0],
            }
        )
        cleaned_mini, mini_rep = preprocess_transactions(mini)
        self.assertEqual(len(cleaned_mini), 2)
        self.assertEqual(mini_rep.non_positive_rows_removed, 1)
        self.assertEqual(float(cleaned_mini["TotalAmount"].sum()), 80.0)

    def test_eda_metrics_and_rfm(self) -> None:
        summary = compute_eda_summary(self.cleaned_df)
        self.assertEqual(summary["total_customers"], 900)
        self.assertGreater(summary["total_revenue"], 0.0)
        monthly = compute_monthly_trends(self.cleaned_df)
        yearly = compute_yearly_trends(self.cleaned_df)
        self.assertEqual(len(monthly), 24)
        self.assertEqual(len(yearly), 2)

        rfm = compute_rfm_table(self.cleaned_df)
        self.assertEqual(len(rfm), 900)
        self.assertIn("RFM_Tier", rfm.columns)
        pareto_df, pareto_stats = compute_revenue_pareto(rfm)
        self.assertGreater(pareto_stats["top_20_pct_share"], 20.0)
        self.assertIsNotNone(compute_category_breakdown(self.cleaned_df))
        self.assertIn("gender", compute_demographic_breakdown(self.cleaned_df))

    def test_probabilistic_and_ml_pipeline_outputs(self) -> None:
        master = self.pipeline.master_clv_df
        self.assertEqual(len(master), 900)
        for col in [
            "P_Alive",
            "Expected_Purchases_30d",
            "Expected_Purchases_90d",
            "Expected_Purchases_180d",
            "Expected_Purchases_365d",
            "Prob_CLV_30d",
            "Prob_CLV_90d",
            "Prob_CLV_180d",
            "Prob_CLV_365d",
            "ML_CLV_365d",
            "Predicted_CLV_365d",
            "Segment",
        ]:
            self.assertIn(col, master.columns)
            self.assertFalse(master[col].isna().any(), f"NaN found in {col}")

        self.assertTrue((master["P_Alive"].between(0.0, 1.0)).all())
        self.assertTrue((master["Prob_CLV_365d"] >= 0.0).all())
        self.assertTrue(self.pipeline.prob_result.bgnbd_converged)
        self.assertTrue(self.pipeline.prob_result.gamma_gamma_valid_q)

        # ML model comparison contains Linear, RF, GB (+ BG/NBD holdout)
        comp_models = set(self.pipeline.model_comparison_df["Model"].tolist())
        self.assertIn("Linear Regression", comp_models)
        self.assertIn("Random Forest Regressor", comp_models)
        self.assertIn("Gradient Boosting Regressor", comp_models)
        self.assertIn("BG/NBD + Gamma-Gamma", comp_models)

    def test_individual_and_custom_predictions(self) -> None:
        cid = str(self.pipeline.master_clv_df.iloc[0]["CustomerID"])
        ind = predict_individual_customer(self.pipeline, self.cleaned_df, cid)
        self.assertEqual(ind["customer_id"], cid)
        self.assertGreater(len(ind["history_df"]), 0)
        self.assertGreaterEqual(ind["prob_clv_365d"], 0.0)

        custom = predict_custom_customer(
            self.pipeline,
            recency_days=15.0,
            frequency=8,
            avg_order_value=140.0,
            tenure_days=300.0,
        )
        self.assertIn(
            custom["segment"],
            {
                "High Value Customers",
                "Medium Value Customers",
                "Low Value Customers",
                "At-Risk Customers",
            },
        )
        self.assertGreater(custom["prob_clv_365d"], 0.0)

        recs = get_segment_recommendations(self.pipeline.segment_summary_df)
        self.assertEqual(len(recs), 4)

    def test_small_dataset_graceful_handling(self) -> None:
        tiny = self.cleaned_df[self.cleaned_df["CustomerID"].isin(self.cleaned_df["CustomerID"].unique()[:8])].copy()
        res = run_full_clv_pipeline(tiny, holdout_days=30, enable_ml_tuning=False)
        self.assertEqual(len(res.master_clv_df), 8)
        self.assertFalse(res.master_clv_df["Prob_CLV_365d"].isna().any())

    def test_sqlite_database_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = CLVDatabase(Path(tmpdir) / "test_clv.db")
            ds_id = db.save_dataset_info(
                dataset_name="sample_transactions.csv",
                raw_row_count=self.report.raw_rows,
                cleaned_row_count=self.report.cleaned_rows,
                customer_count=self.report.cleaned_customers,
                date_min=self.report.date_min,
                date_max=self.report.date_max,
                total_revenue=float(self.cleaned_df["TotalAmount"].sum()),
            )
            self.assertGreater(ds_id, 0)
            db.save_customer_profiles(ds_id, self.pipeline.master_clv_df.head(10))
            db.save_batch_predictions(
                ds_id,
                self.pipeline.master_clv_df.head(10),
                best_ml_model=self.pipeline.ml_result.best_model_name,
            )
            db.save_model_evaluations(
                ds_id,
                self.pipeline.model_comparison_df,
                train_size=self.pipeline.ml_result.train_size,
                test_size=self.pipeline.ml_result.test_size,
                cutoff_date=self.pipeline.ml_result.cutoff_date,
            )

            custom = predict_custom_customer(
                self.pipeline, recency_days=20, frequency=4, avg_order_value=95, tenure_days=180
            )
            db.save_single_prediction(ds_id, custom)

            self.assertEqual(len(db.get_datasets()), 1)
            self.assertEqual(len(db.get_customer_profiles(ds_id)), 10)
            self.assertEqual(len(db.get_predictions(ds_id)), 11)
            self.assertGreaterEqual(len(db.get_model_evaluations(ds_id)), 3)

    def test_visualizations_render_cleanly(self) -> None:
        monthly = compute_monthly_trends(self.cleaned_df)
        yearly = compute_yearly_trends(self.cleaned_df)
        pareto_df, _ = compute_revenue_pareto(self.pipeline.master_clv_df)
        cat_df = compute_category_breakdown(self.cleaned_df)

        self.assertIsNotNone(viz.plot_monthly_revenue_trend(monthly))
        self.assertIsNotNone(viz.plot_yearly_revenue_trend(yearly))
        self.assertIsNotNone(viz.plot_purchase_distributions(self.pipeline.master_clv_df))
        self.assertIsNotNone(viz.plot_pareto_revenue(pareto_df))
        self.assertIsNotNone(viz.plot_rfm_scatter(self.pipeline.master_clv_df))
        self.assertIsNotNone(viz.plot_category_revenue(cat_df))
        self.assertIsNotNone(viz.plot_p_alive_matrix(self.pipeline.master_clv_df))
        self.assertIsNotNone(viz.plot_clv_horizons_summary(self.pipeline.master_clv_df))
        self.assertIsNotNone(viz.plot_model_comparison(self.pipeline.model_comparison_df))
        self.assertIsNotNone(viz.plot_segmentation_breakdown(self.pipeline.segment_summary_df))

        mpl_fig = viz.plot_rfm_correlation_heatmap_mpl(self.pipeline.master_clv_df)
        self.assertIsNotNone(mpl_fig)
        plt.close(mpl_fig)

    def test_evaluate_trained_models_on_new_data_modes(self) -> None:
        # Mode 1: Unseen future transactions for trained customers
        future_tx = generate_sample_new_test_transactions(
            self.pipeline, self.cleaned_df, days_forward=90, seed=99
        )
        res_future = evaluate_trained_models_on_new_data(
            self.pipeline, future_tx, trained_transactions_df=self.cleaned_df
        )
        self.assertEqual(res_future["evaluation_mode"], "Unseen Future Period Transaction Test")
        self.assertEqual(res_future["n_evaluated"], 900)
        self.assertGreaterEqual(len(res_future["metrics_df"]), 4)

        # Mode 2: Standalone unseen cohort transaction CSV
        unseen_tx = self.cleaned_df[
            self.cleaned_df["CustomerID"].isin(self.cleaned_df["CustomerID"].unique()[:60])
        ].copy()
        unseen_tx["CustomerID"] = "NEW-" + unseen_tx["CustomerID"].astype(str)
        res_unseen = evaluate_trained_models_on_new_data(
            self.pipeline, unseen_tx, trained_transactions_df=self.cleaned_df, holdout_days=90
        )
        self.assertEqual(res_unseen["evaluation_mode"], "Unseen Cohort Temporal Holdout Test")
        self.assertGreaterEqual(res_unseen["n_evaluated"], 10)

        # Mode 3: Customer-level ground-truth CSV
        gt_df = pd.DataFrame(
            {
                "CustomerID": ["GT-1", "GT-2", "GT-3", "GT-4", "GT-5"],
                "Recency": [10, 45, 120, 5, 250],
                "Frequency": [12, 5, 2, 18, 1],
                "MonetaryValue": [2400.0, 550.0, 140.0, 4100.0, 60.0],
                "CustomerTenure": [360, 220, 180, 400, 260],
                "ActualCLV": [750.0, 220.0, 50.0, 1200.0, 0.0],
            }
        )
        res_gt = evaluate_trained_models_on_new_data(self.pipeline, gt_df)
        self.assertEqual(res_gt["evaluation_mode"], "Customer-Level Ground Truth Test")
        self.assertEqual(res_gt["n_evaluated"], 5)


if __name__ == "__main__":
    unittest.main()
