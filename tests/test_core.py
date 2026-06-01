"""Lightweight core function tests for the Stock Behavior Monitoring App."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd
from src.config import ConfigError, load_settings

from src.data import (
    DataPipelineError,
    clean_validate_ohlcv,
    load_selected_ticker_group,
    prepare_group_data_from_selected_tickers,
)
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
    train_and_save_quarterly_pooled_lightgbm_models,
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


class TestConfig(unittest.TestCase):
    def test_load_settings_valid(self) -> None:
        cfg = load_settings("config/settings.yml")
        self.assertIn("model", cfg)
        self.assertEqual(str(cfg["model"]["algorithm"]).lower(), "lightgbm")

    def test_load_settings_missing_required_section(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "bad.yml"
            path.write_text("model: {}\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_settings(path)


class TestGroupDataPreparation(unittest.TestCase):
    def test_load_selected_ticker_group_requires_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "selected_ticker_group.csv"
            pd.DataFrame({"ticker": ["AAPL"]}).to_csv(path, index=False)
            with self.assertRaises(DataPipelineError):
                load_selected_ticker_group(path)

    def test_selected_ticker_group_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "selected_ticker_group.csv"
            pd.DataFrame(
                {
                    "ticker": [" aapl ", "msft"],
                    "date": ["2026-05-31", "2026-05-31"],
                    "comments": ["SPY500", "SPY500"],
                }
            ).to_csv(path, index=False)
            out = load_selected_ticker_group(path)
            self.assertEqual(sorted(out["ticker"].tolist()), ["AAPL", "MSFT"])

    def test_prepare_group_data_from_selected_tickers(self) -> None:
        from src import data as data_module

        original_fetch = data_module.fetch_and_update_full_history_cache
        try:
            def _fake_fetch(ticker: str, timeout_seconds: int = 20) -> pd.DataFrame:
                base = _make_synthetic_price_df(n=240, start="2010-01-01")
                return base

            data_module.fetch_and_update_full_history_cache = _fake_fetch  # type: ignore[assignment]

            with tempfile.TemporaryDirectory() as tmp_dir:
                csv_path = Path(tmp_dir) / "selected_ticker_group.csv"
                pd.DataFrame(
                    {
                        "ticker": ["AAPL", "MSFT"],
                        "date": ["2010-01-01", "2010-01-01"],
                        "comments": ["SPY500", "SPY500"],
                    }
                ).to_csv(csv_path, index=False)

                out = prepare_group_data_from_selected_tickers(
                    selected_ticker_csv_path=csv_path,
                    start_date="2010-01-01",
                    min_history_rows_per_ticker=120,
                    min_tickers_per_date=1,
                )
                self.assertIn("pooled_model_ready", out)
                pooled = out["pooled_model_ready"]
                self.assertGreater(len(pooled), 0)
                self.assertTrue({"ticker", "target_next_5d_positive", "date"}.issubset(pooled.columns))
                self.assertIn("coverage_by_date", out)
                self.assertIn("dropped_tickers_short_history", out)
        finally:
            data_module.fetch_and_update_full_history_cache = original_fetch  # type: ignore[assignment]

    def test_prepare_group_data_guardrails(self) -> None:
        from src import data as data_module

        original_fetch = data_module.fetch_and_update_full_history_cache
        try:
            def _fake_fetch(ticker: str, timeout_seconds: int = 20) -> pd.DataFrame:
                if ticker == "SHORT":
                    return _make_synthetic_price_df(n=80, start="2010-01-01")
                if ticker == "LATE":
                    return _make_synthetic_price_df(n=260, start="2010-07-01")
                return _make_synthetic_price_df(n=260, start="2010-01-01")

            data_module.fetch_and_update_full_history_cache = _fake_fetch  # type: ignore[assignment]

            with tempfile.TemporaryDirectory() as tmp_dir:
                csv_path = Path(tmp_dir) / "selected_ticker_group.csv"
                pd.DataFrame(
                    {
                        "ticker": ["AAPL", "MSFT", "SHORT", "LATE"],
                        "date": ["2026-05-31", "2026-05-31", "2026-05-31", "2026-05-31"],
                        "comments": ["SPY500", "SPY500", "SPY500", "SPY500"],
                    }
                ).to_csv(csv_path, index=False)

                out = prepare_group_data_from_selected_tickers(
                    selected_ticker_csv_path=csv_path,
                    start_date="2010-01-01",
                    min_history_rows_per_ticker=120,
                    min_tickers_per_date=2,
                )

                # SHORT should be dropped for insufficient history.
                dropped_short = set(out["dropped_tickers_short_history"]["ticker"].tolist())
                self.assertIn("SHORT", dropped_short)

                # Date guardrail should keep only dates where >=3 tickers are present.
                min_cross = out["pooled_model_ready"].groupby("date")["ticker"].nunique().min()
                self.assertGreaterEqual(int(min_cross), 2)
        finally:
            data_module.fetch_and_update_full_history_cache = original_fetch  # type: ignore[assignment]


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

    def test_train_and_save_quarterly_pooled_lightgbm_models(self) -> None:
        model_df = build_model_ready_frame(_make_synthetic_price_df(n=1300, start="2021-01-01"))
        model_df["ticker"] = "AAPL"
        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = load_settings("config/settings.yml")
            cfg["model"]["artifacts"]["model_dir"] = str(Path(tmp_dir) / "models")
            cfg["model"]["artifacts"]["pooled_registry_file"] = str(Path(tmp_dir) / "pooled_registry.csv")
            rows = train_and_save_quarterly_pooled_lightgbm_models(
                pooled_model_df=model_df,
                config=cfg,
            )
            self.assertGreater(len(rows), 0)
            self.assertIn("model_path", rows.columns)
            self.assertTrue(Path(cfg["model"]["artifacts"]["pooled_registry_file"]).exists())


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
