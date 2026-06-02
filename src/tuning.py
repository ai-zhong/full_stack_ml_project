"""Phase 3.5: walk-forward tuning utilities for pooled LightGBM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.backtest import build_daily_signal_table_from_pooled_predictions, run_weekly_backtest
from src.config import load_settings
from src.model import (
    DEFAULT_FEATURE_COLS,
    TARGET_COL,
    ModelPipelineError,
    build_quarter_schedule,
    save_quarterly_pooled_model_snapshot,
    select_training_window_for_retrain,
    train_pooled_lightgbm_for_retrain_date,
)


class TuningError(Exception):
    """Raised when tuning flow fails."""


def _validation_slice_from_training_window(
    train_df: pd.DataFrame,
    retrain_date: pd.Timestamp,
    validation_years: int,
    min_validation_rows: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if validation_years <= 0:
        raise TuningError("validation_years must be > 0.")
    val_start = retrain_date - pd.DateOffset(years=validation_years)
    val_df = train_df[train_df["date"] >= val_start].copy()
    fit_df = train_df[train_df["date"] < val_start].copy()
    if len(val_df) < min_validation_rows or fit_df.empty:
        # fallback: last 20% as validation if calendar split too small
        cut = int(len(train_df) * 0.8)
        fit_df = train_df.iloc[:cut].copy()
        val_df = train_df.iloc[cut:].copy()
    if fit_df.empty or val_df.empty:
        raise TuningError("Unable to create non-empty fit/validation split.")
    return fit_df, val_df


def tune_and_train_quarterly_pooled_models(
    pooled_model_df: pd.DataFrame,
    stacked_price_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    feature_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
    tuned_registry_path: str | Path = "outputs/models/pooled_quarterly_tuned_model_registry.csv",
) -> pd.DataFrame:
    """Tune params/threshold per quarter and save tuned pooled snapshots."""
    cfg = config or load_settings()
    tcfg = cfg["tuning"]
    if not bool(tcfg.get("enabled", True)):
        raise TuningError("tuning.enabled is false.")

    feature_cols = feature_cols or DEFAULT_FEATURE_COLS
    reg_path = Path(tuned_registry_path)
    schedule = build_quarter_schedule(pooled_model_df)
    lookback_years = int(cfg["model"]["train_lookback_years"])
    use_recency = bool(cfg["model"]["recency_weighting"]["enabled"])
    half_life = int(cfg["model"]["recency_weighting"]["half_life_rows"])
    val_years = int(tcfg["validation_years"])
    min_val_rows = int(tcfg["min_validation_rows"])
    objective = str(tcfg["objective"])
    threshold_grid = [float(x) for x in tcfg["threshold_grid"]]
    param_grid = [dict(p) for p in tcfg["param_grid"]]
    if not param_grid or not threshold_grid:
        raise TuningError("tuning grids cannot be empty.")

    saved_rows: list[dict[str, Any]] = []
    for _, q in schedule.iterrows():
        retrain_date = pd.to_datetime(q["retrain_date"])
        try:
            train_df = select_training_window_for_retrain(
                pooled_model_df,
                retrain_date=retrain_date,
                lookback_years=lookback_years,
                feature_cols=feature_cols,
                target_col=target_col,
            )
        except ModelPipelineError:
            continue

        try:
            fit_df, val_df = _validation_slice_from_training_window(
                train_df,
                retrain_date=retrain_date,
                validation_years=val_years,
                min_validation_rows=min_val_rows,
            )
        except TuningError:
            continue

        best_key: tuple[float, float] | None = None
        best_params: dict[str, Any] | None = None
        best_thr: float | None = None
        for params in param_grid:
            for thr in threshold_grid:
                try:
                    bundle = train_pooled_lightgbm_for_retrain_date(
                        fit_df,
                        retrain_date=retrain_date,
                        feature_cols=feature_cols,
                        target_col=target_col,
                        lookback_years=lookback_years,
                        use_recency_weighting=use_recency,
                        half_life_rows=half_life,
                        lightgbm_params=params,
                        fixed_threshold=thr,
                    )
                    model = bundle["model"]
                    signal = build_daily_signal_table_from_pooled_predictions(
                        val_df,
                        model=model,
                        feature_cols=feature_cols,
                    )
                    # same-date universe and no-leakage weekly backtest on validation slice
                    val_prices = stacked_price_df[
                        (pd.to_datetime(stacked_price_df["date"]) >= pd.to_datetime(val_df["date"]).min())
                        & (pd.to_datetime(stacked_price_df["date"]) <= pd.to_datetime(val_df["date"]).max())
                    ].copy()
                    _, m = run_weekly_backtest(val_prices, signal, config=cfg)
                    metric = float(m[objective].iloc[0]) if objective in m.columns else float(m["excess_cumulative_return"].iloc[0])
                    sharpe = float(m["strategy_sharpe"].iloc[0])
                    key = (metric, sharpe)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_params = params
                        best_thr = thr
                except Exception:
                    continue

        if best_params is None or best_thr is None:
            continue

        # retrain on full train window with selected params
        try:
            final_bundle = train_pooled_lightgbm_for_retrain_date(
                train_df,
                retrain_date=retrain_date,
                feature_cols=feature_cols,
                target_col=target_col,
                lookback_years=lookback_years,
                use_recency_weighting=use_recency,
                half_life_rows=half_life,
                lightgbm_params=best_params,
                fixed_threshold=best_thr,
            )
        except Exception:
            continue

        saved = save_quarterly_pooled_model_snapshot(
            quarter_id=str(q["quarter_id"]),
            deploy_start=q["deploy_start"],
            deploy_end=q["deploy_end"],
            bundle=final_bundle,
            registry_path=reg_path,
        )
        saved["tuned_threshold"] = best_thr
        saved["tuned_params_json"] = json.dumps(best_params)
        saved_rows.append(saved)

    if not saved_rows:
        raise TuningError("No tuned quarterly models were produced.")
    return pd.DataFrame(saved_rows)

