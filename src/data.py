"""Data ingestion and validation utilities.

This module will eventually:
- fetch historical OHLCV data from Alpha Vantage
- validate and clean the raw response
- return a clean pandas DataFrame for downstream steps
"""

from __future__ import annotations

import pandas as pd


def fetch_stock_data(ticker: str) -> pd.DataFrame:
    """Fetch historical stock data for a ticker.

    TODO:
    - Read API key from environment variable (e.g., ALPHAVANTAGE_API_KEY).
    - Call Alpha Vantage endpoint for daily adjusted data.
    - Parse response into DataFrame with columns:
      [date, open, high, low, close, volume].
    - Convert dtypes and sort by date ascending.
    """
    # Placeholder empty frame with expected columns.
    return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])


def clean_validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate OHLCV data.

    TODO:
    - Ensure required columns exist.
    - Drop duplicate dates.
    - Handle missing/null values.
    - Confirm numeric columns are valid and non-negative where applicable.
    - Return cleaned DataFrame.
    """
    # Placeholder: return as-is for now.
    return df.copy()
