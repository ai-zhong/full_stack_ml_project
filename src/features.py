"""Feature engineering for time-series stock data.

This module will transform clean OHLCV data into baseline model features.
"""

from __future__ import annotations

import pandas as pd


def build_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create baseline time-series features.

    TODO:
    - Add daily returns.
    - Add moving averages (e.g., 5-day, 10-day).
    - Add rolling volatility.
    - Drop rows with feature-induced NaN values.
    """
    features_df = df.copy()
    return features_df


def build_target_next_5d_positive(df: pd.DataFrame) -> pd.DataFrame:
    """Create binary target for next 5-day return positivity.

    TODO:
    - Compute forward 5-day return from close price.
    - Target = 1 if return > 0 else 0.
    - Remove rows near the end where target is undefined.
    """
    target_df = df.copy()
    return target_df
