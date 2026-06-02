"""V2 Phase-3 runner: weekly backtest vs equal-weight benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.backtest import build_daily_signal_table_from_pooled_predictions, run_weekly_backtest
from src.config import load_settings


def run_phase3_backtest(config_path: str | Path = "config/settings.yml") -> dict[str, object]:
    cfg = load_settings(config_path)
    reg_path = Path(str(cfg["model"]["artifacts"]["pooled_registry_file"]))
    pooled_path = Path("data/processed/pooled_model_ready.csv")
    stacked_path = Path("data/processed/stacked_price.csv")
    if not reg_path.exists():
        raise RuntimeError(f"Pooled registry not found: {reg_path}")
    if not pooled_path.exists() or not stacked_path.exists():
        raise RuntimeError("Expected data/processed pooled_model_ready.csv and stacked_price.csv.")

    reg = pd.read_csv(reg_path)
    reg["retrain_date"] = pd.to_datetime(reg["retrain_date"], errors="coerce")
    latest = reg.sort_values("retrain_date").iloc[-1]
    model = joblib.load(str(latest["model_path"]))
    feature_cols = json.loads(str(latest["feature_cols_json"]))

    pooled = pd.read_csv(pooled_path, parse_dates=["date"])
    stacked = pd.read_csv(stacked_path, parse_dates=["date"])
    signal = build_daily_signal_table_from_pooled_predictions(pooled, model=model, feature_cols=feature_cols)
    period_df, metrics_df = run_weekly_backtest(stacked, signal, config=cfg)

    out_dir = Path("outputs") / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    period_path = out_dir / "weekly_backtest_period_returns.csv"
    metric_path = out_dir / "weekly_backtest_summary.csv"
    signal_path = out_dir / "daily_signal_scores.csv"
    bounds_diag_path = out_dir / "weight_bounds_diagnostics.csv"
    period_df.to_csv(period_path, index=False)
    metrics_df.to_csv(metric_path, index=False)
    signal.to_csv(signal_path, index=False)
    # Recompute weight table once to export per-date bound adjustments.
    from src.portfolio import build_rebalance_weight_table

    wt = build_rebalance_weight_table(signal, config=cfg)
    diag = wt.attrs.get("bounds_diagnostics")
    if isinstance(diag, pd.DataFrame):
        diag.to_csv(bounds_diag_path, index=False)

    return {
        "period_rows": int(len(period_df)),
        "signal_rows": int(len(signal)),
        "summary_path": str(metric_path),
        "period_path": str(period_path),
        "bounds_diag_path": str(bounds_diag_path),
    }


if __name__ == "__main__":
    print(run_phase3_backtest())
