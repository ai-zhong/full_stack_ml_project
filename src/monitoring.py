"""Monitoring/status logic for trend and volatility.

This module computes lightweight market behavior indicators.
"""

from __future__ import annotations

import pandas as pd


class MonitoringError(Exception):
    """Raised when monitoring inputs are invalid."""


def recent_trend_status(df: pd.DataFrame) -> str:
    """Return a simple recent trend status string.

    Logic:
    - Compare latest close with 20-day moving average.
    - Use a small threshold band to classify sideways movement.
    """
    if df is None or df.empty or "close" not in df.columns:
        raise MonitoringError("Dataframe must contain a non-empty 'close' column.")

    data = df.copy()
    data["ma_20"] = data["close"].rolling(window=20).mean()
    data = data.dropna(subset=["ma_20"])

    if data.empty:
        return "Not enough data"

    latest_close = float(data["close"].iloc[-1])
    latest_ma = float(data["ma_20"].iloc[-1])

    # +/-1% band around moving average as sideways zone.
    deviation = (latest_close / latest_ma) - 1.0
    if deviation > 0.01:
        return "Uptrend"
    if deviation < -0.01:
        return "Downtrend"
    return "Sideways"


def volatility_status(df: pd.DataFrame) -> str:
    """Return a simple volatility status string.

    Logic:
    - Compute daily returns.
    - Compute 20-day rolling std.
    - Bucket into Low/Medium/High based on absolute thresholds.
    """
    if df is None or df.empty or "close" not in df.columns:
        raise MonitoringError("Dataframe must contain a non-empty 'close' column.")

    data = df.copy()
    data["daily_return"] = data["close"].pct_change()
    data["vol_20"] = data["daily_return"].rolling(window=20).std()
    data = data.dropna(subset=["vol_20"])

    if data.empty:
        return "Not enough data"

    latest_vol = float(data["vol_20"].iloc[-1])

    if latest_vol < 0.012:
        return "Low"
    if latest_vol < 0.025:
        return "Medium"
    return "High"
