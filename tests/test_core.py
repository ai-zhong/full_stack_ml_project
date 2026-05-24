"""Lightweight core function tests for the Stock Behavior Monitoring App."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import clean_validate_ohlcv
from src.features import build_features_and_target, build_time_series_features
from src.feedback import FeedbackError, save_feedback
from src import feedback as feedback_module
from src.model import build_exponential_recency_weights, train_baseline_model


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


class TestFeedback(unittest.TestCase):
    def test_feedback_validation_and_save(self) -> None:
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
