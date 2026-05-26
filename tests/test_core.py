"""Lightweight core function tests for the Stock Behavior Monitoring App."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import clean_validate_ohlcv
from src.features import build_features_and_target, build_time_series_features
from src.model import (
    ModelPipelineError,
    backfill_realized_outcomes,
    build_exponential_recency_weights,
    build_forward_performance_table,
    build_model_ready_frame,
    build_quarter_schedule,
    generate_daily_prediction_table,
    resolve_latest_model_snapshot_asof,
    select_training_window_for_retrain,
    train_and_save_quarterly_models_for_symbol,
    train_baseline_model,
)

try:
    from src.feedback import FeedbackError, save_feedback
    from src import feedback as feedback_module

    FEEDBACK_IMPORT_ERROR = None
except ImportError as exc:  # Python <3.11 for datetime.UTC
    FeedbackError = Exception  # type: ignore[assignment]
    save_feedback = None  # type: ignore[assignment]
    feedback_module = None  # type: ignore[assignment]
    FEEDBACK_IMPORT_ERROR = exc


def _make_synthetic_price_df(n: int = 1200, start: str = "2021-01-01") -> pd.DataFrame:
    dates = pd.date_range(start, periods=n, freq="D")
    close = pd.Series(150 + (pd.Series(range(n)).apply(lambda x: (x % 35) - 17)).cumsum(), dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": close + 0.2,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 2000,
        }
    )


class TestDataCleaning(unittest.TestCase):
    def test_clean_validate_uses_adjusted_close(self) -> None:
        df = pd.DataFrame(
            {
                "date": ["2026-01-01", "2026-01-02"],
                "open": [100, 101],
                "high": [102, 103],
                "low": [99, 100],
                "close": [101, 102],
                "raw_close": [101, 102],
                "adjusted_close": [100.5, 101.5],
                "volume": [1000, 1200],
            }
        )
        out = clean_validate_ohlcv(df)
        self.assertTrue((out["close"] == out["adjusted_close"]).all())


class TestFeatures(unittest.TestCase):
    def test_feature_and_target_pipeline_adds_target_column(self) -> None:
        n = 120
        dates = pd.date_range("2025-01-01", periods=n, freq="D")
        close = pd.Series(range(100, 100 + n), dtype=float)
        df = pd.DataFrame(
            {
                "date": dates,
                "open": close + 0.1,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 1000,
            }
        )

        feat_df = build_time_series_features(df)
        full_df = build_features_and_target(df)

        self.assertGreater(len(feat_df), 0)
        self.assertIn("target_next_5d_positive", full_df.columns)


class TestModelWeights(unittest.TestCase):
    def test_exponential_weights_are_recency_biased(self) -> None:
        w = build_exponential_recency_weights(n_rows=100, half_life_rows=20)
        self.assertEqual(len(w), 100)
        self.assertGreater(w[-1], w[0])
        self.assertAlmostEqual(float(w.mean()), 1.0, places=6)

    def test_train_baseline_model_with_weighting(self) -> None:
        n = 250
        dates = pd.date_range("2025-01-01", periods=n, freq="D")
        close = pd.Series(200 + (pd.Series(range(n)).apply(lambda x: (x % 20) - 10)).cumsum(), dtype=float)
        base_df = pd.DataFrame(
            {
                "date": dates,
                "open": close + 0.2,
                "high": close + 1.1,
                "low": close - 1.2,
                "close": close,
                "volume": 5000,
            }
        )
        model_df = build_features_and_target(base_df)
        bundle = train_baseline_model(
            model_df,
            use_recency_weighting=True,
            half_life_rows=60,
        )
        self.assertIsNotNone(bundle["model"])
        self.assertIsNotNone(bundle["sample_weight_train"])


class TestModelQuarterlyPipeline(unittest.TestCase):
    def test_build_quarter_schedule(self) -> None:
        model_df = build_model_ready_frame(_make_synthetic_price_df(n=800, start="2023-01-01"))
        schedule = build_quarter_schedule(model_df)
        self.assertGreater(len(schedule), 0)
        self.assertTrue({"quarter_id", "retrain_date", "deploy_start", "deploy_end"}.issubset(schedule.columns))
        self.assertEqual(schedule.iloc[0]["quarter_id"], "2023Q1")

    def test_select_training_window_lookback_and_no_leakage(self) -> None:
        model_df = build_model_ready_frame(_make_synthetic_price_df(n=1200, start="2021-01-01"))
        retrain_date = pd.Timestamp("2024-10-01")
        train_df = select_training_window_for_retrain(model_df, retrain_date=retrain_date, lookback_years=5)
        self.assertLess(pd.to_datetime(train_df["date"]).max(), retrain_date)

    def test_select_training_window_raises_when_no_pre_retrain_rows(self) -> None:
        model_df = build_model_ready_frame(_make_synthetic_price_df(n=600, start="2024-01-01"))
        with self.assertRaises(ModelPipelineError):
            select_training_window_for_retrain(model_df, retrain_date="2023-01-01", lookback_years=5)

    def test_resolve_latest_model_snapshot_asof(self) -> None:
        model_df = build_model_ready_frame(_make_synthetic_price_df(n=1200, start="2021-01-01"))
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry_path = Path(tmp_dir) / "registry.csv"
            rows = train_and_save_quarterly_models_for_symbol(
                model_df,
                symbol="AAPL",
                registry_path=registry_path,
            )
            self.assertGreater(len(rows), 0)
            resolved = resolve_latest_model_snapshot_asof(
                symbol="AAPL",
                as_of_date="2024-11-15",
                registry_path=registry_path,
            )
            self.assertIn("model", resolved)
            self.assertIn("quarter_id", resolved)

    def test_phase6_integration_quarterly_train_daily_score_realization(self) -> None:
        model_df = build_model_ready_frame(_make_synthetic_price_df(n=1300, start="2021-01-01"))
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry_path = Path(tmp_dir) / "registry.csv"
            train_and_save_quarterly_models_for_symbol(
                model_df,
                symbol="AAPL",
                registry_path=registry_path,
                use_recency_weighting=True,
                half_life_rows=252,
            )
            pred_df = generate_daily_prediction_table(
                model_df,
                symbol="AAPL",
                registry_path=registry_path,
                start_date="2022-01-01",
                end_date="2024-12-31",
            )
            realized_df = backfill_realized_outcomes(pred_df, model_df)
            perf_df = build_forward_performance_table(realized_df)

            self.assertGreater(len(pred_df), 0)
            self.assertGreater(int(realized_df["outcome_available"].sum()), 0)
            self.assertGreater(len(perf_df), 0)
            self.assertIn("accuracy", perf_df.columns)


class TestFeedback(unittest.TestCase):
    def test_feedback_validation_and_save(self) -> None:
        if FEEDBACK_IMPORT_ERROR is not None:
            self.skipTest(f"Feedback module unavailable in this Python runtime: {FEEDBACK_IMPORT_ERROR}")
        with tempfile.TemporaryDirectory() as tmp_dir:
            original_dir = feedback_module.FEEDBACK_DIR
            original_file = feedback_module.FEEDBACK_FILE
            try:
                feedback_module.FEEDBACK_DIR = Path(tmp_dir)
                feedback_module.FEEDBACK_FILE = Path(tmp_dir) / "feedback_log.csv"

                path = save_feedback("AAPL", "Useful signal", 4)
                self.assertTrue(path.exists())

                with self.assertRaises(FeedbackError):
                    save_feedback("AAPL", "", 4)
                with self.assertRaises(FeedbackError):
                    save_feedback("AAPL", "Text", 10)
            finally:
                feedback_module.FEEDBACK_DIR = original_dir
                feedback_module.FEEDBACK_FILE = original_file


if __name__ == "__main__":
    unittest.main()
