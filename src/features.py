"""Feature engineering for time-series market data.

Expanded feature set includes:
- lag returns
- trend slope features
- multi-window volatility
- drawdown features
- equity-only volume-aware features (safely neutralized for metals)
"""

from __future__ import annotations

import numpy as np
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
    """Create baseline + expanded time-series features.

    Returns dataframe with original fields and engineered columns.
    """
    features_df = _validate_base_input(df)

    close = features_df["close"]

    # Core returns
    features_df["daily_return"] = close.pct_change()
    features_df["ret_3d"] = close.pct_change(3)
    features_df["ret_5d"] = close.pct_change(5)
    features_df["ret_10d"] = close.pct_change(10)

    # Trend levels
    features_df["ma_5"] = close.rolling(window=5).mean()
    features_df["ma_10"] = close.rolling(window=10).mean()
    features_df["ma_20"] = close.rolling(window=20).mean()

    # Volatility regimes
    features_df["vol_5"] = features_df["daily_return"].rolling(window=5).std()
    features_df["vol_10"] = features_df["daily_return"].rolling(window=10).std()
    features_df["vol_20"] = features_df["daily_return"].rolling(window=20).std()

    # Relative trend positioning
    features_df["price_to_ma_5"] = close / features_df["ma_5"]
    features_df["price_to_ma_10"] = close / features_df["ma_10"]
    features_df["price_to_ma_20"] = close / features_df["ma_20"]

    # Trend slope proxy
    features_df["trend_slope_10_20"] = (features_df["ma_10"] - features_df["ma_20"]) / close

    # Drawdown features
    roll_max_20 = close.rolling(window=20).max()
    roll_max_60 = close.rolling(window=60).max()
    features_df["drawdown_20"] = (close / roll_max_20) - 1.0
    features_df["drawdown_60"] = (close / roll_max_60) - 1.0

    # Equity-only volume features; neutralized for metals (constant/zero volume).
    vol = features_df["volume"]
    volume_is_informative = bool(vol.nunique() > 1 and float(vol.std()) > 0)

    if volume_is_informative:
        vol_mean_20 = vol.rolling(window=20).mean()
        vol_std_20 = vol.rolling(window=20).std().replace(0, np.nan)
        features_df["volume_z_20"] = (vol - vol_mean_20) / vol_std_20
        features_df["volume_z_20"] = features_df["volume_z_20"].fillna(0.0)

        # Simple price-volume trend proxy.
        features_df["pvt_5"] = (features_df["daily_return"] * vol).rolling(window=5).mean()
    else:
        features_df["volume_z_20"] = 0.0
        features_df["pvt_5"] = 0.0

    feature_cols = [
        "daily_return",
        "ret_3d",
        "ret_5d",
        "ret_10d",
        "ma_5",
        "ma_10",
        "ma_20",
        "vol_5",
        "vol_10",
        "vol_20",
        "price_to_ma_5",
        "price_to_ma_10",
        "price_to_ma_20",
        "trend_slope_10_20",
        "drawdown_20",
        "drawdown_60",
        "volume_z_20",
        "pvt_5",
    ]

    features_df = features_df.dropna(subset=feature_cols).reset_index(drop=True)

    if features_df.empty:
        raise FeatureEngineeringError(
            "No rows left after feature generation. Need more historical rows."
        )

    return features_df


def build_target_next_5d_positive(df: pd.DataFrame) -> pd.DataFrame:
    """Create binary target for next 5-day return positivity."""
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
