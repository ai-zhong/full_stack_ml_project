"""Lightweight core function tests for the Stock Behavior Monitoring App."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from src.config import ConfigError, load_settings
from src.backtest import (
    build_daily_signal_table_from_pooled_predictions,
    compute_period_returns_from_prices,
    run_weekly_backtest,
    summarize_backtest_metrics,
)
from src.tuning import TuningError, _validation_slice_from_training_window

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
from src.portfolio import (
    PortfolioError,
    build_equal_weight_baseline,
    build_rebalance_weight_table,
    select_top_quantile_scores,
    build_tilted_weights_from_scores,
    build_weekly_rebalance_dates,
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


class TestPortfolioConstruction(unittest.TestCase):
    def test_equal_weight_baseline_sums_to_one(self) -> None:
        out = build_equal_weight_baseline(["AAPL", "MSFT", "NVDA", "AMZN"])
        self.assertEqual(len(out), 4)
        self.assertAlmostEqual(float(out["baseline_weight"].sum()), 1.0, places=8)

    def test_tilted_weights_respect_bounds_and_sum(self) -> None:
        scores = pd.DataFrame(
            {
                "ticker": ["AAPL", "MSFT", "NVDA", "AMZN"],
                "score": [0.9, 0.6, 0.4, 0.1],
            }
        )
        out = build_tilted_weights_from_scores(
            scores,
            min_weight=0.05,
            max_weight=0.50,
            tilt_strength=0.25,
        )
        self.assertAlmostEqual(float(out["suggested_weight"].sum()), 1.0, places=8)
        self.assertTrue((out["suggested_weight"] >= 0.05 - 1e-9).all())
        self.assertTrue((out["suggested_weight"] <= 0.50 + 1e-9).all())

    def test_weekly_rebalance_weight_table(self) -> None:
        dates = pd.to_datetime(
            [
                "2026-01-05",
                "2026-01-06",
                "2026-01-12",
                "2026-01-13",
            ]
        )
        rows = []
        for d in dates:
            rows.extend(
                [
                    {"date": d, "ticker": "AAPL", "score": 0.8},
                    {"date": d, "ticker": "MSFT", "score": 0.6},
                    {"date": d, "ticker": "NVDA", "score": 0.4},
                    {"date": d, "ticker": "AMZN", "score": 0.2},
                ]
            )
        sig = pd.DataFrame(rows)
        cfg = load_settings("config/settings.yml")
        cfg["portfolio"]["min_weight_per_ticker"] = 0.05
        cfg["portfolio"]["max_weight_per_ticker"] = 0.60
        cfg["portfolio"]["tilt_strength"] = 0.20
        out = build_rebalance_weight_table(sig, config=cfg)
        self.assertIn("rebalance_date", out.columns)
        self.assertGreater(len(out), 0)
        for _, g in out.groupby("rebalance_date"):
            self.assertAlmostEqual(float(g["suggested_weight"].sum()), 1.0, places=8)

    def test_weekly_rebalance_dates(self) -> None:
        sig = pd.DataFrame(
            {
                "date": ["2026-01-05", "2026-01-06", "2026-01-12", "2026-01-13"],
                "ticker": ["AAPL", "AAPL", "AAPL", "AAPL"],
                "score": [0.1, 0.2, 0.3, 0.4],
            }
        )
        dates = build_weekly_rebalance_dates(sig)
        self.assertEqual(len(dates), 2)

    def test_infeasible_bounds_raise(self) -> None:
        with self.assertRaises(PortfolioError):
            build_tilted_weights_from_scores(
                pd.DataFrame({"ticker": ["AAPL", "MSFT"], "score": [0.7, 0.3]}),
                min_weight=0.6,
                max_weight=0.8,
            )

    def test_select_top_quantile_scores(self) -> None:
        df = pd.DataFrame(
            {
                "ticker": [f"T{i:03d}" for i in range(100)],
                "score": list(np.linspace(0.0, 1.0, 100)),
            }
        )
        sel = select_top_quantile_scores(df, top_quantile=0.20)
        self.assertEqual(len(sel), 20)
        self.assertGreaterEqual(float(sel["score"].min()), float(df["score"].quantile(0.80)) - 1e-9)

    def test_weekly_rebalance_quantile_activation(self) -> None:
        dates = pd.to_datetime(["2026-01-05", "2026-01-12"])
        rows = []
        for d in dates:
            for i in range(60):
                rows.append({"date": d, "ticker": f"T{i:03d}", "score": float(i) / 60.0})
        sig = pd.DataFrame(rows)
        cfg = load_settings("config/settings.yml")
        cfg["portfolio"]["min_weight_per_ticker"] = 0.0
        cfg["portfolio"]["max_weight_per_ticker"] = 0.2
        cfg["portfolio"]["quantile_selection"]["enabled"] = True
        cfg["portfolio"]["quantile_selection"]["activation_universe_size"] = 50
        cfg["portfolio"]["quantile_selection"]["top_quantile"] = 0.20
        out = build_rebalance_weight_table(sig, config=cfg)
        for _, g in out.groupby("rebalance_date"):
            # Top 20% of 60 => 12 names
            self.assertEqual(len(g), 12)
            self.assertAlmostEqual(float(g["suggested_weight"].sum()), 1.0, places=8)


class TestBacktest(unittest.TestCase):
    def test_compute_period_returns_from_prices(self) -> None:
        px = _make_synthetic_price_df(n=40, start="2026-01-01")
        px["ticker"] = "AAPL"
        # duplicate for second ticker with slight shift
        px2 = px.copy()
        px2["ticker"] = "MSFT"
        px2["close"] = px2["close"] * 1.01
        stacked = pd.concat([px, px2], ignore_index=True)
        dates = sorted(pd.to_datetime(stacked["date"]).drop_duplicates().tolist())
        rb = [dates[5], dates[12], dates[19]]
        out = compute_period_returns_from_prices(stacked, rb)
        self.assertGreater(len(out), 0)
        self.assertIn("period_return", out.columns)

    def test_run_weekly_backtest_and_summary(self) -> None:
        # Build synthetic stacked prices
        dates = pd.date_range("2026-01-01", periods=60, freq="D")
        rows = []
        for t, base in [("AAPL", 100.0), ("MSFT", 120.0), ("NVDA", 80.0), ("AMZN", 90.0)]:
            close = pd.Series(base + np.arange(len(dates)) * 0.2)
            df = pd.DataFrame(
                {
                    "date": dates,
                    "open": close + 0.1,
                    "high": close + 0.4,
                    "low": close - 0.4,
                    "close": close,
                    "volume": 1000,
                    "ticker": t,
                }
            )
            rows.append(df)
        stacked = pd.concat(rows, ignore_index=True)

        # Daily signal table
        sig_rows = []
        for d in dates:
            sig_rows.extend(
                [
                    {"date": d, "ticker": "AAPL", "score": 0.9},
                    {"date": d, "ticker": "MSFT", "score": 0.7},
                    {"date": d, "ticker": "NVDA", "score": 0.4},
                    {"date": d, "ticker": "AMZN", "score": 0.2},
                ]
            )
        signal = pd.DataFrame(sig_rows)
        cfg = load_settings("config/settings.yml")
        cfg["portfolio"]["min_weight_per_ticker"] = 0.0
        cfg["portfolio"]["max_weight_per_ticker"] = 0.8
        cfg["portfolio"]["tilt_strength"] = 0.2
        cfg["backtest"]["transaction_cost_bps"] = 5
        cfg["backtest"]["slippage_bps"] = 0

        period_df, metrics_df = run_weekly_backtest(stacked, signal, config=cfg)
        self.assertGreater(len(period_df), 0)
        self.assertIn("excess_return", period_df.columns)
        self.assertEqual(len(metrics_df), 1)
        self.assertIn("strategy_cumulative_return", metrics_df.columns)

    def test_build_daily_signal_table_from_model(self) -> None:
        n = 300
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
        model_df["ticker"] = "AAPL"
        bundle = train_baseline_model(model_df, use_recency_weighting=True, half_life_rows=60)
        signal = build_daily_signal_table_from_pooled_predictions(
            model_df,
            model=bundle["model"],
            feature_cols=bundle["feature_cols"],
        )
        self.assertGreater(len(signal), 0)
        self.assertTrue({"date", "ticker", "score"}.issubset(signal.columns))


class TestTuning(unittest.TestCase):
    def test_validation_slice_from_training_window(self) -> None:
        dates = pd.date_range("2020-01-01", periods=1200, freq="D")
        df = pd.DataFrame(
            {
                "date": dates,
                "ticker": ["AAPL"] * len(dates),
                "daily_return": np.random.randn(len(dates)),
                "ret_3d": np.random.randn(len(dates)),
                "ret_5d": np.random.randn(len(dates)),
                "ret_10d": np.random.randn(len(dates)),
                "ma_5": np.random.randn(len(dates)),
                "ma_10": np.random.randn(len(dates)),
                "ma_20": np.random.randn(len(dates)),
                "vol_5": np.random.randn(len(dates)),
                "vol_10": np.random.randn(len(dates)),
                "vol_20": np.random.randn(len(dates)),
                "price_to_ma_5": np.random.randn(len(dates)),
                "price_to_ma_10": np.random.randn(len(dates)),
                "price_to_ma_20": np.random.randn(len(dates)),
                "trend_slope_10_20": np.random.randn(len(dates)),
                "drawdown_20": np.random.randn(len(dates)),
                "drawdown_60": np.random.randn(len(dates)),
                "volume_z_20": np.random.randn(len(dates)),
                "pvt_5": np.random.randn(len(dates)),
                "target_next_5d_positive": np.random.randint(0, 2, len(dates)),
            }
        )
        fit, val = _validation_slice_from_training_window(
            df,
            retrain_date=pd.Timestamp("2023-01-01"),
            validation_years=1,
            min_validation_rows=100,
        )
        self.assertGreater(len(fit), 0)
        self.assertGreater(len(val), 0)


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
