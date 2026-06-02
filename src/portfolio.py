"""Portfolio construction utilities for V2."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import load_settings


class PortfolioError(Exception):
    """Raised when portfolio construction fails."""


def select_top_quantile_scores(
    score_df: pd.DataFrame,
    score_col: str = "score",
    top_quantile: float = 0.20,
) -> pd.DataFrame:
    """Select top quantile rows by score (highest scores retained)."""
    if score_df is None or score_df.empty:
        raise PortfolioError("score_df is empty.")
    if score_col not in score_df.columns:
        raise PortfolioError(f"score_df missing score column: {score_col}")
    if not (0 < top_quantile <= 1):
        raise PortfolioError("top_quantile must be in (0, 1].")

    work = score_df.copy()
    work[score_col] = pd.to_numeric(work[score_col], errors="coerce")
    work = work.dropna(subset=[score_col]).sort_values(score_col, ascending=False).reset_index(drop=True)
    if work.empty:
        raise PortfolioError("No valid rows after score cleaning.")

    n = len(work)
    k = max(1, int(np.ceil(top_quantile * n)))
    return work.head(k).copy()


def _validate_bounds(n_assets: int, min_weight: float, max_weight: float) -> None:
    if n_assets <= 0:
        raise PortfolioError("n_assets must be > 0.")
    if min_weight < 0 or max_weight <= 0:
        raise PortfolioError("min/max weights must be non-negative and max > 0.")
    if min_weight > max_weight:
        raise PortfolioError("min_weight cannot exceed max_weight.")
    if n_assets * min_weight > 1.0 + 1e-12:
        raise PortfolioError("Infeasible bounds: n_assets * min_weight > 1.")
    if n_assets * max_weight < 1.0 - 1e-12:
        raise PortfolioError("Infeasible bounds: n_assets * max_weight < 1.")


def build_equal_weight_baseline(tickers: list[str]) -> pd.DataFrame:
    """Return equal-weight baseline weights for a ticker set."""
    names = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    if not names:
        raise PortfolioError("Tickers are required to build equal-weight baseline.")
    w = 1.0 / float(len(names))
    return pd.DataFrame({"ticker": names, "baseline_weight": w})


def _project_to_bounded_simplex(raw: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Project raw weights to bounds with sum=1 using iterative redistribution."""
    w = np.clip(raw.copy(), lower, upper)
    tol = 1e-12
    for _ in range(100):
        delta = 1.0 - float(w.sum())
        if abs(delta) <= tol:
            break
        if delta > 0:
            slack = upper - w
            free = slack > tol
            if not np.any(free):
                break
            alloc = slack[free]
            alloc = alloc / alloc.sum()
            w[free] = w[free] + delta * alloc
        else:
            slack = w - lower
            free = slack > tol
            if not np.any(free):
                break
            alloc = slack[free]
            alloc = alloc / alloc.sum()
            w[free] = w[free] + delta * alloc  # delta is negative
        w = np.clip(w, lower, upper)
    # Final numerical correction
    if abs(float(w.sum()) - 1.0) > 1e-8:
        residual = 1.0 - float(w.sum())
        idx = int(np.argmax(upper - w)) if residual > 0 else int(np.argmax(w - lower))
        w[idx] = np.clip(w[idx] + residual, lower[idx], upper[idx])
    if abs(float(w.sum()) - 1.0) > 1e-6:
        raise PortfolioError("Failed to satisfy sum-to-1 under bounds.")
    return w


def build_tilted_weights_from_scores(
    score_df: pd.DataFrame,
    score_col: str = "score",
    min_weight: float = 0.05,
    max_weight: float = 0.25,
    tilt_strength: float = 0.20,
) -> pd.DataFrame:
    """Map model scores to bounded long-only portfolio weights."""
    if score_df is None or score_df.empty:
        raise PortfolioError("score_df is empty.")
    if "ticker" not in score_df.columns or score_col not in score_df.columns:
        raise PortfolioError("score_df must include ticker and score columns.")
    if tilt_strength < 0:
        raise PortfolioError("tilt_strength must be >= 0.")

    work = score_df[["ticker", score_col]].copy()
    work["ticker"] = work["ticker"].astype(str).str.strip().str.upper()
    work = work.dropna(subset=[score_col])
    work = work[work["ticker"] != ""].drop_duplicates(subset=["ticker"]).reset_index(drop=True)
    if work.empty:
        raise PortfolioError("No valid score rows after cleaning.")

    n = int(len(work))
    _validate_bounds(n_assets=n, min_weight=min_weight, max_weight=max_weight)

    baseline = np.full(n, 1.0 / n, dtype=float)
    scores = pd.to_numeric(work[score_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    centered = scores - float(np.mean(scores))
    denom = float(np.sum(np.abs(centered)))
    tilt = np.zeros(n, dtype=float) if denom <= 1e-12 else tilt_strength * centered / denom
    raw = baseline + tilt

    lower = np.full(n, min_weight, dtype=float)
    upper = np.full(n, max_weight, dtype=float)
    weights = _project_to_bounded_simplex(raw, lower, upper)

    out = work.copy()
    out["baseline_weight"] = baseline
    out["suggested_weight"] = weights
    out = out.rename(columns={score_col: "score"})
    return out.sort_values("ticker").reset_index(drop=True)


def _feasible_bounds_for_n_assets(n_assets: int, min_weight: float, max_weight: float) -> tuple[float, float]:
    """Return bounds adjusted to be feasible for a given cross-section size."""
    if n_assets <= 0:
        raise PortfolioError("n_assets must be > 0.")
    min_w = max(0.0, float(min_weight))
    max_w = float(max_weight)
    # Keep max >= 1/n so sum-to-1 is achievable.
    max_w = max(max_w, 1.0 / n_assets)
    # Cap min at floor(1/n) feasibility.
    min_w = min(min_w, 1.0 / n_assets)
    return min_w, max_w


def build_weekly_rebalance_dates(signal_df: pd.DataFrame, date_col: str = "date") -> list[pd.Timestamp]:
    """Return first available trading date of each calendar week."""
    if signal_df is None or signal_df.empty:
        raise PortfolioError("signal_df is empty.")
    if date_col not in signal_df.columns:
        raise PortfolioError(f"signal_df missing {date_col}.")

    d = pd.to_datetime(signal_df[date_col], errors="coerce").dropna().sort_values().drop_duplicates()
    if d.empty:
        raise PortfolioError("No valid dates for weekly rebalance schedule.")
    cal = pd.DataFrame({"date": d})
    cal["week"] = cal["date"].dt.to_period("W-SUN")
    reb = cal.groupby("week", as_index=False)["date"].min().sort_values("date")
    return list(pd.to_datetime(reb["date"]))


def build_rebalance_weight_table(
    signal_df: pd.DataFrame,
    score_col: str = "score",
    date_col: str = "date",
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build suggested + baseline weights for each weekly rebalance date."""
    cfg = config or load_settings()
    p = cfg["portfolio"]
    min_w = float(p["min_weight_per_ticker"])
    max_w = float(p["max_weight_per_ticker"])
    tilt_strength = float(p.get("tilt_strength", 0.20))
    qs_cfg = p.get("quantile_selection", {})
    qs_enabled = bool(qs_cfg.get("enabled", False))
    qs_activation_n = int(qs_cfg.get("activation_universe_size", 50))
    qs_top_quantile = float(qs_cfg.get("top_quantile", 0.20))
    cadence = str(p.get("rebalance_cadence", "weekly")).lower()
    long_only = bool(p.get("long_only", True))
    if cadence != "weekly":
        raise PortfolioError("Only weekly rebalance cadence is supported in current Phase 2.")
    if not long_only:
        raise PortfolioError("Current Phase 2 implementation supports long-only only.")

    if signal_df is None or signal_df.empty:
        raise PortfolioError("signal_df is empty.")
    needed = {"ticker", date_col, score_col}
    missing = [c for c in needed if c not in signal_df.columns]
    if missing:
        raise PortfolioError(f"signal_df missing required columns: {missing}")

    work = signal_df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work["ticker"] = work["ticker"].astype(str).str.strip().str.upper()
    work = work.dropna(subset=[date_col, score_col])
    work = work[work["ticker"] != ""].sort_values([date_col, "ticker"]).reset_index(drop=True)
    if work.empty:
        raise PortfolioError("No valid rows for rebalance weighting.")

    rebalance_dates = build_weekly_rebalance_dates(work, date_col=date_col)
    rows: list[pd.DataFrame] = []
    diag_rows: list[dict[str, Any]] = []
    for reb_date in rebalance_dates:
        day_scores = work[work[date_col] == reb_date][["ticker", score_col]].copy()
        if day_scores.empty:
            continue
        n_before = int(day_scores["ticker"].nunique())
        quantile_applied = False
        if qs_enabled and n_before > qs_activation_n:
            day_scores = select_top_quantile_scores(day_scores, score_col=score_col, top_quantile=qs_top_quantile)
            quantile_applied = True

        n_assets = int(day_scores["ticker"].nunique())
        day_min_w, day_max_w = _feasible_bounds_for_n_assets(n_assets, min_w, max_w)
        day_w = build_tilted_weights_from_scores(
            day_scores,
            score_col=score_col,
            min_weight=day_min_w,
            max_weight=day_max_w,
            tilt_strength=tilt_strength,
        )
        day_w["rebalance_date"] = pd.Timestamp(reb_date).date().isoformat()
        day_w["min_weight_used"] = day_min_w
        day_w["max_weight_used"] = day_max_w
        rows.append(day_w[["rebalance_date", "ticker", "score", "baseline_weight", "suggested_weight"]])
        diag_rows.append(
            {
                "rebalance_date": pd.Timestamp(reb_date).date().isoformat(),
                "n_assets_before_selection": n_before,
                "n_assets": n_assets,
                "quantile_applied": quantile_applied,
                "top_quantile": qs_top_quantile if quantile_applied else None,
                "configured_min_weight": min_w,
                "configured_max_weight": max_w,
                "min_weight_used": day_min_w,
                "max_weight_used": day_max_w,
            }
        )

    if not rows:
        raise PortfolioError("No rebalance weight rows generated.")
    out = pd.concat(rows, ignore_index=True)
    out = out.sort_values(["rebalance_date", "ticker"]).reset_index(drop=True)
    out.attrs["bounds_diagnostics"] = pd.DataFrame(diag_rows)
    return out
