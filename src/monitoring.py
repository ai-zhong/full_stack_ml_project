"""Monitoring/status logic for trend and volatility.

This module will compute lightweight market behavior indicators.
"""

from __future__ import annotations

import pandas as pd


def recent_trend_status(df: pd.DataFrame) -> str:
    """Return a simple recent trend status string.

    TODO:
    - Use short rolling metrics (e.g., close vs moving average).
    - Return one of: "Uptrend", "Sideways", "Downtrend".
    """
    return "Placeholder"


def volatility_status(df: pd.DataFrame) -> str:
    """Return a simple volatility status string.

    TODO:
    - Compute rolling standard deviation of returns.
    - Bucket into: "Low", "Medium", "High" volatility.
    """
    return "Placeholder"
