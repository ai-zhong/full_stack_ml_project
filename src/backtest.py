"""Backtesting utilities for V2 pooled portfolio strategy."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import load_settings
from src.portfolio import build_rebalance_weight_table


class BacktestError(Exception):
    """Raised when backtest pipeline fails."""


def build_daily_signal_table_from_pooled_predictions(
    pooled_model_df: pd.DataFrame,
    model,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Build per-date per-ticker score table from a trained model."""
    if pooled_model_df is None or pooled_model_df.empty:
        raise BacktestError("pooled_model_df is empty.")
    if model is None:
        raise BacktestError("model is required.")
    needed = set(["date", "ticker"] + feature_cols)
    missing = [c for c in needed if c not in pooled_model_df.columns]
    if missing:
        raise BacktestError(f"pooled_model_df missing required columns: {missing}")
    if not hasattr(model, "predict_proba"):
        raise BacktestError("model must support predict_proba for score generation.")

    df = pooled_model_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    x = df[feature_cols].copy()
    scores = model.predict_proba(x)[:, 1]
    return pd.DataFrame({"date": df["date"], "ticker": df["ticker"].astype(str).str.upper(), "score": scores})


def compute_period_returns_from_prices(
    stacked_price_df: pd.DataFrame,
    rebalance_dates: list[pd.Timestamp],
) -> pd.DataFrame:
    """Compute per-ticker close-to-close returns between rebalance dates."""
    if stacked_price_df is None or stacked_price_df.empty:
        raise BacktestError("stacked_price_df is empty.")
    req = ["date", "ticker", "close"]
    miss = [c for c in req if c not in stacked_price_df.columns]
    if miss:
        raise BacktestError(f"stacked_price_df missing required columns: {miss}")
    if len(rebalance_dates) < 2:
        raise BacktestError("Need at least 2 rebalance dates.")

    px = stacked_price_df.copy()
    px["date"] = pd.to_datetime(px["date"], errors="coerce")
    px["ticker"] = px["ticker"].astype(str).str.upper()
    px = px.dropna(subset=["date", "close"]).sort_values(["ticker", "date"]).reset_index(drop=True)

    out_rows: list[dict[str, Any]] = []
    rb = sorted(pd.to_datetime(pd.Series(rebalance_dates)).dropna().unique())
    for i in range(len(rb) - 1):
        d0 = pd.Timestamp(rb[i])
        d1 = pd.Timestamp(rb[i + 1])
        p0 = px[px["date"] == d0][["ticker", "close"]].rename(columns={"close": "close_start"})
        p1 = px[px["date"] == d1][["ticker", "close"]].rename(columns={"close": "close_end"})
        m = p0.merge(p1, on="ticker", how="inner")
        if m.empty:
            continue
        m["period_return"] = (m["close_end"] / m["close_start"]) - 1.0
        m["rebalance_date"] = d0.date().isoformat()
        m["next_rebalance_date"] = d1.date().isoformat()
        out_rows.extend(m[["rebalance_date", "next_rebalance_date", "ticker", "period_return"]].to_dict("records"))

    if not out_rows:
        raise BacktestError("No period returns generated for rebalance windows.")
    return pd.DataFrame(out_rows)


def _compute_turnover(curr_w: pd.Series, prev_w: pd.Series | None) -> float:
    if prev_w is None:
        return float(curr_w.abs().sum())
    union = sorted(set(curr_w.index).union(set(prev_w.index)))
    c = curr_w.reindex(union).fillna(0.0)
    p = prev_w.reindex(union).fillna(0.0)
    return float((c - p).abs().sum())


def run_weekly_backtest(
    stacked_price_df: pd.DataFrame,
    signal_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run no-leakage weekly backtest vs equal-weight benchmark."""
    cfg = config or load_settings()
    tc_bps = float(cfg["backtest"]["transaction_cost_bps"])
    sl_bps = float(cfg["backtest"]["slippage_bps"])
    total_bps = tc_bps + sl_bps

    weight_table = build_rebalance_weight_table(signal_df, config=cfg)
    rb_dates = sorted(pd.to_datetime(weight_table["rebalance_date"]).drop_duplicates().tolist())
    returns_tbl = compute_period_returns_from_prices(stacked_price_df, rb_dates)

    rows: list[dict[str, Any]] = []
    prev_w: pd.Series | None = None
    for reb_date, wdf in weight_table.groupby("rebalance_date"):
        period = returns_tbl[returns_tbl["rebalance_date"] == str(reb_date)].copy()
        if period.empty:
            continue
        merged = wdf.merge(period[["ticker", "period_return", "next_rebalance_date"]], on="ticker", how="inner")
        if merged.empty:
            continue

        strat_gross = float((merged["suggested_weight"] * merged["period_return"]).sum())
        bench = float((merged["baseline_weight"] * merged["period_return"]).sum())
        curr_w = pd.Series(merged["suggested_weight"].values, index=merged["ticker"].values)
        turnover = _compute_turnover(curr_w, prev_w)
        prev_w = curr_w
        cost = turnover * (total_bps / 10000.0)
        strat_net = strat_gross - cost
        excess = strat_net - bench

        rows.append(
            {
                "rebalance_date": str(reb_date),
                "next_rebalance_date": str(merged["next_rebalance_date"].iloc[0]),
                "n_tickers": int(len(merged)),
                "strategy_gross_return": strat_gross,
                "strategy_net_return": strat_net,
                "benchmark_return": bench,
                "excess_return": excess,
                "turnover": turnover,
                "cost_bps_applied": total_bps,
                "cost_return": cost,
            }
        )

    if not rows:
        raise BacktestError("Backtest produced no rebalance-period rows.")
    period_df = pd.DataFrame(rows).sort_values("rebalance_date").reset_index(drop=True)
    metrics = summarize_backtest_metrics(period_df)
    return period_df, metrics


def summarize_backtest_metrics(period_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize core strategy/benchmark performance metrics."""
    if period_df is None or period_df.empty:
        raise BacktestError("period_df is empty.")
    needed = [
        "strategy_net_return",
        "benchmark_return",
        "excess_return",
        "turnover",
    ]
    miss = [c for c in needed if c not in period_df.columns]
    if miss:
        raise BacktestError(f"period_df missing required columns: {miss}")

    s = period_df["strategy_net_return"].astype(float)
    b = period_df["benchmark_return"].astype(float)
    x = period_df["excess_return"].astype(float)
    turnover = period_df["turnover"].astype(float)
    n = len(period_df)
    annual_factor = 52.0

    def _cumret(r: pd.Series) -> float:
        return float(np.prod(1.0 + r.values) - 1.0)

    def _ann_ret(r: pd.Series) -> float:
        return float((1.0 + _cumret(r)) ** (annual_factor / max(n, 1)) - 1.0)

    def _ann_vol(r: pd.Series) -> float:
        return float(r.std(ddof=0) * np.sqrt(annual_factor))

    def _sharpe(r: pd.Series) -> float:
        vol = _ann_vol(r)
        return float(_ann_ret(r) / vol) if vol > 0 else 0.0

    def _max_dd(r: pd.Series) -> float:
        eq = (1.0 + r).cumprod()
        peak = eq.cummax()
        dd = (eq / peak) - 1.0
        return float(dd.min())

    out = pd.DataFrame(
        [
            {
                "periods": int(n),
                "strategy_cumulative_return": _cumret(s),
                "benchmark_cumulative_return": _cumret(b),
                "excess_cumulative_return": _cumret(x),
                "strategy_annualized_return": _ann_ret(s),
                "benchmark_annualized_return": _ann_ret(b),
                "strategy_annualized_volatility": _ann_vol(s),
                "benchmark_annualized_volatility": _ann_vol(b),
                "strategy_sharpe": _sharpe(s),
                "benchmark_sharpe": _sharpe(b),
                "strategy_max_drawdown": _max_dd(s),
                "benchmark_max_drawdown": _max_dd(b),
                "hit_rate_vs_benchmark": float((x > 0).mean()),
                "avg_turnover": float(turnover.mean()),
                "cumulative_turnover": float(turnover.sum()),
            }
        ]
    )
    return out

