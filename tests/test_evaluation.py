"""Unit tests for src.evaluation post-prediction analysis suite."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import contract, evaluation


REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_dev(n: int = 2000, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    cfg = contract.load_project_contract(REPO_ROOT / "configs" / "project_contract.json")

    amount = rng.lognormal(mean=4.0, sigma=1.0, size=n)
    age = rng.integers(18, 85, size=n)
    cvv_retry = rng.poisson(0.3, size=n)
    velocity = rng.uniform(0.0, 100.0, size=n)
    is_foreign = rng.binomial(1, 0.15, size=n)
    is_scam = rng.binomial(1, 0.05, size=n)

    logit = (
        -3.8
        + 0.025 * (velocity - 50.0)
        + 0.9 * cvv_retry
        + 1.1 * is_foreign
        + 1.6 * is_scam
        + np.where(age == 70, 2.2, 0.0)
    )
    true_prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, true_prob).astype(np.int64)

    # Base model misses the age==70 spike (under-predicts) + adds noise
    base_logit = -3.8 + 0.02 * (velocity - 50.0) + 0.7 * cvv_retry + 0.9 * is_foreign + rng.normal(0, 0.6, n)
    p_base = 1.0 / (1.0 + np.exp(-base_logit))

    # Better model captures true signal more closely
    new_logit = logit + rng.normal(0, 0.25, n)
    p_new = 1.0 / (1.0 + np.exp(-new_logit))

    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "fold": np.arange(n) % 5,
            "is_fraud": y,
            "amount_usd": amount,
            "hours_since_last_txn": rng.exponential(10.0, n),
            "distance_from_home_km": rng.exponential(20.0, n),
            "account_balance_usd": rng.lognormal(7.5, 1.0, n),
            "velocity_score": velocity,
            "merchant_risk_score": rng.uniform(0, 1, n),
            "txn_count_last_24h": rng.poisson(2.0, n),
            "cvv_retry_count": cvv_retry,
            "prior_disputes": rng.poisson(0.2, n),
            "card_age_months": rng.integers(1, 120, n),
            "customer_age": age,
            "time_of_day_hour": rng.integers(0, 24, n),
            "day_of_week": rng.integers(0, 7, n),
            "merchant_category": rng.choice(["grocery", "electronics", "travel"], size=n),
            "card_type": rng.choice(["visa", "mastercard"], size=n),
            "auth_method": rng.choice(["pin", "3ds", "none"], size=n),
            "channel": rng.choice(["web", "mobile", "pos"], size=n),
            "device_type": rng.choice(["android", "ios", "desktop"], size=n),
            "is_foreign_transaction": is_foreign,
            "is_new_merchant": rng.binomial(1, 0.2, n),
            "used_vpn": rng.binomial(1, 0.1, n),
            "ip_country_mismatch": rng.binomial(1, 0.08, n),
            "billing_shipping_mismatch": rng.binomial(1, 0.05, n),
            "is_ai_generated_scam_attempt": is_scam,
        }
    )
    return df, p_base, p_new, cfg


class EvaluationSuiteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dev_df, self.p_base, self.p_new, self.contract = _make_synthetic_dev()
        self.feature_cols = evaluation.get_feature_columns(self.contract)

    def test_calibration_metrics_bounds(self) -> None:
        y = self.dev_df["is_fraud"].to_numpy()
        cal = evaluation.compute_calibration_metrics(y, self.p_new, n_bins=10)
        self.assertGreaterEqual(cal["brier_score"], 0.0)
        self.assertLessEqual(cal["brier_score"], 1.0)
        self.assertGreaterEqual(cal["ece"], 0.0)
        self.assertLessEqual(cal["ece"], 1.0)

    def test_cost_curve_fixed_and_amount_weighted(self) -> None:
        y = self.dev_df["is_fraud"].to_numpy()
        amt = self.dev_df["amount_usd"].to_numpy()
        cost = evaluation.compute_cost_curve(y, self.p_new, amounts=amt, fn_cost=500.0, fp_cost=5.0)
        self.assertIn("fixed", cost)
        self.assertIn("amount_weighted", cost)
        self.assertLessEqual(cost["fixed"]["min_cost"], cost["fixed"]["no_model_cost"])
        self.assertLessEqual(
            cost["amount_weighted"]["min_cost"], cost["amount_weighted"]["no_model_cost"]
        )
        self.assertEqual(len(cost["fixed"]["thresholds"]), len(cost["fixed"]["costs"]))

    def test_summary_report_and_warnings(self) -> None:
        report = evaluation.build_summary_report(
            self.dev_df, self.p_new, self.contract, train_aucs=[0.99, 0.99, 0.99, 0.99, 0.99]
        )
        overview_df, review_df, deciles_df = evaluation.format_summary_tables(report)
        self.assertGreater(len(overview_df), 5)
        self.assertEqual(len(review_df), 4)
        self.assertEqual(len(deciles_df), 10)
        # Train AUC 0.99 vs lower OOF should trigger train-oof gap warning if gap > 0.02
        if report["train_oof_gap"] > 0.02:
            self.assertTrue(any("Train-OOF" in w for w in report["warnings"]))

    def test_plot_evaluation_overview_returns_3_axes(self) -> None:
        report = evaluation.build_summary_report(self.dev_df, self.p_new, self.contract)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "overview.png"
            fig = evaluation.plot_evaluation_overview(
                self.dev_df["is_fraud"].to_numpy(), self.p_new, report, save_path=out_path
            )
            self.assertEqual(len(fig.axes), 3)
            self.assertTrue(out_path.exists())
            plt.close(fig)

    def test_worst_errors_and_subgroups(self) -> None:
        err = evaluation.inspect_worst_errors(
            self.dev_df, self.p_base, self.feature_cols, top_n=10
        )
        self.assertEqual(len(err["top_fn"]), 10)
        self.assertEqual(len(err["top_fp"]), 10)
        self.assertFalse(err["fn_vs_tp_profile"].empty)
        self.assertFalse(err["fp_vs_tn_profile"].empty)

        slices = evaluation.evaluate_subgroups(
            self.dev_df, self.p_base, min_positives=5
        )
        self.assertFalse(slices.empty)
        self.assertIn("auc", slices.columns)

    def test_residual_analysis_detects_injected_bias(self) -> None:
        # Inject strong under-prediction on channel == "web"
        df = self.dev_df.copy()
        p_biased = np.full(len(df), 0.01, dtype=np.float64)
        web_mask = df["channel"] == "web"
        df.loc[web_mask, "is_fraud"] = 1
        res_df = evaluation.analyze_feature_residuals(
            df, p_biased, ["channel", "customer_age"], min_count=50, z_thresh=2.0
        )
        self.assertFalse(res_df.empty)
        web_row = res_df[(res_df["feature"] == "channel") & (res_df["bin"] == "web")]
        self.assertFalse(web_row.empty)
        self.assertGreater(float(web_row.iloc[0]["z_score"]), 2.0)
        self.assertEqual(web_row.iloc[0]["direction"], "under-predict")

    def test_surrogate_error_tree_fn_and_fp(self) -> None:
        fn_tree = evaluation.fit_surrogate_error_tree(
            self.dev_df, self.p_base, self.feature_cols, error_type="fn", max_depth=3, min_samples_leaf=10
        )
        fp_tree = evaluation.fit_surrogate_error_tree(
            self.dev_df, self.p_base, self.feature_cols, error_type="fp", max_depth=3, min_samples_leaf=20
        )
        self.assertIn("leaf_summary", fn_tree)
        self.assertTrue(len(fn_tree["rules_text"]) > 0)
        self.assertFalse(fp_tree["leaf_summary"].empty)

    def test_compare_oof_models_bootstrap_and_diversity(self) -> None:
        ab = evaluation.compare_oof_models(
            self.dev_df,
            self.p_base,
            self.p_new,
            feature_cols=self.feature_cols,
            n_boot=80,
            seed=42,
        )
        self.assertGreater(ab["bootstrap"]["delta_auc"], 0.0)
        self.assertGreater(ab["bootstrap"]["p_new_better_auc"], 0.95)
        self.assertEqual(len(ab["diff_summary"]), 4)
        self.assertIn("fn_jaccard_at_top2pct", ab["diversity"])


if __name__ == "__main__":
    unittest.main()
