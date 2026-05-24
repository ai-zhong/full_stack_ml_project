"""Feature engineering for time-series stock data.

Phase 2 implementation goals:
- create baseline time-series features
- handle NaN rows introduced by rolling windows
- define next-5-day positive return target
"""

from __future__ import annotations

import pandas as pd

REQUIRED_FEATURE_INPUT_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


class FeatureEngineeringError(Exception):
    """Raised when feature/target creation fails."""


def _validate_base_input(df: pd.DataFrame) -> pd.DataFrame:
    """Validate input frame shape and required columns.

    Returns a safe copy sorted by date.
    """
    if df is None or df.empty:
        raise FeatureEngineeringError("Input dataframe is empty.")

    missing = [col for col in REQUIRED_FEATURE_INPUT_COLUMNS if col not in df.columns]
    if missing:
        raise FeatureEngineeringError(f"Missing required columns: {missing}")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    if out.empty:
        raise FeatureEngineeringError("No rows left after date parsing.")

    return out


def build_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create baseline time-series features.

    Features added:
    - daily_return: close-to-close percentage return
    - ma_5: 5-day moving average of close
    - ma_10: 10-day moving average of close
    - vol_10: 10-day rolling std of daily_return
    - price_to_ma_5: close / ma_5
    - price_to_ma_10: close / ma_10

    NaN handling:
    - Rows with NaN values created by pct_change/rolling windows are dropped.

    Args:
        df: Clean OHLCV dataframe.

    Returns:
        DataFrame containing original columns + engineered feature columns.
    """
    features_df = _validate_base_input(df)

    # Core return and rolling statistics.
    features_df["daily_return"] = features_df["close"].pct_change()
    features_df["ma_5"] = features_df["close"].rolling(window=5).mean()
    features_df["ma_10"] = features_df["close"].rolling(window=10).mean()
    features_df["vol_10"] = features_df["daily_return"].rolling(window=10).std()

    # Simple relative price features.
    features_df["price_to_ma_5"] = features_df["close"] / features_df["ma_5"]
    features_df["price_to_ma_10"] = features_df["close"] / features_df["ma_10"]

    feature_cols = [
        "daily_return",
        "ma_5",
        "ma_10",
        "vol_10",
        "price_to_ma_5",
        "price_to_ma_10",
    ]

    # Drop rows where rolling/pct_change produced NaN.
    features_df = features_df.dropna(subset=feature_cols).reset_index(drop=True)

    if features_df.empty:
        raise FeatureEngineeringError(
            "No rows left after feature generation. Need more historical rows."
        )

    return features_df


def build_target_next_5d_positive(df: pd.DataFrame) -> pd.DataFrame:
    """Create binary target for next 5-day return positivity.

    Target logic:
    - forward_return_5d = (close[t+5] / close[t]) - 1
    - target_next_5d_positive = 1 if forward_return_5d > 0 else 0

    NaN handling:
    - Rows near the end where t+5 does not exist are removed.

    Args:
        df: Dataframe containing at least `date` and `close`
            (can already include engineered features).

    Returns:
        Dataframe with added target columns.
    """
    if df is None or df.empty:
        raise FeatureEngineeringError("Input dataframe is empty.")

    if "date" not in df.columns or "close" not in df.columns:
        raise FeatureEngineeringError("Input dataframe must include 'date' and 'close'.")

    target_df = df.copy()
    target_df["date"] = pd.to_datetime(target_df["date"], errors="coerce")
    target_df = target_df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    target_df["forward_close_5d"] = target_df["close"].shift(-5)
    target_df["forward_return_5d"] = (target_df["forward_close_5d"] / target_df["close"]) - 1.0
    target_df["target_next_5d_positive"] = (target_df["forward_return_5d"] > 0).astype(int)

    # Last 5 rows cannot have a forward 5-day target.
    target_df = target_df.dropna(subset=["forward_return_5d"]).reset_index(drop=True)

    if target_df.empty:
        raise FeatureEngineeringError(
            "No rows left after target creation. Need more historical rows."
        )

    return target_df


def build_features_and_target(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience wrapper: generate features then target in one call."""
    feature_df = build_time_series_features(df)
    return build_target_next_5d_positive(feature_df)
