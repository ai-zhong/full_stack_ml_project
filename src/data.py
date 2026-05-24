"""Data ingestion and validation utilities.

Phase 1 implementation goals:
- fetch historical OHLCV data from Alpha Vantage
- validate and clean the raw response
- optionally cache clean data as CSV for faster local iteration

Note:
- `close` is standardized to adjusted close for downstream modeling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import requests

ALPHAVANTAGE_BASE_URL = "https://www.alphavantage.co/query"
REQUIRED_OHLCV_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
CACHE_DIR = Path("data") / "cache"


class DataPipelineError(Exception):
    """Raised when stock data fetch/clean steps fail."""


def load_api_key() -> str:
    """Load Alpha Vantage API key from local secrets file."""
    try:
        from data.loader.secrete_api import paid_api
    except Exception as exc:
        raise DataPipelineError(
            "Could not import paid_api from data/loader/secrete_api.py."
        ) from exc

    api_key = str(paid_api).strip()
    if not api_key:
        raise DataPipelineError("paid_api in data/loader/secrete_api.py is empty.")
    return api_key


def _build_daily_adjusted_params(ticker: str, api_key: str, outputsize: str) -> dict[str, str]:
    """Build query parameters for Alpha Vantage TIME_SERIES_DAILY_ADJUSTED."""
    return {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": ticker.upper(),
        "outputsize": outputsize,
        "apikey": api_key,
    }


def _parse_alpha_vantage_ohlcv(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse Alpha Vantage JSON into a raw OHLCV DataFrame.

    Adds both:
    - raw_close from `4. close`
    - adjusted_close from `5. adjusted close`

    Downstream, `clean_validate_ohlcv` sets `close = adjusted_close`.
    """
    series_key = "Time Series (Daily)"
    if series_key not in payload:
        if "Note" in payload:
            raise DataPipelineError(
                "Alpha Vantage rate/usage message received. Try again later."
            )
        if "Error Message" in payload:
            raise DataPipelineError(f"Alpha Vantage error: {payload['Error Message']}")
        raise DataPipelineError("Unexpected API response format from Alpha Vantage.")

    rows: list[dict[str, Any]] = []
    for date_str, values in payload[series_key].items():
        rows.append(
            {
                "date": date_str,
                "open": values.get("1. open"),
                "high": values.get("2. high"),
                "low": values.get("3. low"),
                "raw_close": values.get("4. close"),
                "adjusted_close": values.get("5. adjusted close"),
                "close": values.get("5. adjusted close"),
                "volume": values.get("6. volume"),
            }
        )

    return pd.DataFrame(rows)


def _cache_path_for_ticker(ticker: str, outputsize: str) -> Path:
    """Return local CSV cache path for ticker + outputsize."""
    return CACHE_DIR / f"{ticker.upper()}_{outputsize}_daily.csv"


def _load_from_cache(cache_path: Path) -> pd.DataFrame:
    """Load OHLCV data from local cache file and re-validate it."""
    cached_df = pd.read_csv(cache_path)
    return clean_validate_ohlcv(cached_df)


def _save_to_cache(df: pd.DataFrame, cache_path: Path) -> None:
    """Save cleaned OHLCV data to local cache CSV file."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)


def fetch_stock_data(
    ticker: str,
    outputsize: str = "compact",
    use_cache: bool = False,
    save_cache: bool = False,
    timeout_seconds: int = 20,
) -> pd.DataFrame:
    """Fetch historical stock data for a ticker from Alpha Vantage."""
    ticker = ticker.strip().upper()
    if not ticker:
        raise DataPipelineError("Ticker is required.")

    if outputsize not in {"compact", "full"}:
        raise DataPipelineError("outputsize must be 'compact' or 'full'.")

    cache_path = _cache_path_for_ticker(ticker, outputsize)
    if use_cache and cache_path.exists():
        return _load_from_cache(cache_path)

    api_key = load_api_key()
    params = _build_daily_adjusted_params(ticker=ticker, api_key=api_key, outputsize=outputsize)

    try:
        response = requests.get(ALPHAVANTAGE_BASE_URL, params=params, timeout=timeout_seconds)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise DataPipelineError(f"Request to Alpha Vantage failed: {exc}") from exc
    except ValueError as exc:
        raise DataPipelineError("Failed to parse JSON response from Alpha Vantage.") from exc

    raw_df = _parse_alpha_vantage_ohlcv(payload)
    clean_df = clean_validate_ohlcv(raw_df)

    if save_cache:
        _save_to_cache(clean_df, cache_path)

    return clean_df


def clean_validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate OHLCV data.

    Rules:
    - If `adjusted_close` is present, use it as canonical `close`.
    - Keep `raw_close` for reference when available.
    """
    if df is None or df.empty:
        raise DataPipelineError("Input OHLCV dataframe is empty.")

    working = df.copy()

    # Standardize to adjusted close for downstream modeling.
    if "adjusted_close" in working.columns:
        working["close"] = working["adjusted_close"]

    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in working.columns]
    if missing:
        raise DataPipelineError(f"Missing required OHLCV columns: {missing}")

    keep_cols = REQUIRED_OHLCV_COLUMNS.copy()
    if "raw_close" in working.columns:
        keep_cols.append("raw_close")
    if "adjusted_close" in working.columns:
        keep_cols.append("adjusted_close")

    cleaned = working[keep_cols].copy()

    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")

    numeric_cols = [col for col in cleaned.columns if col != "date"]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.dropna(subset=REQUIRED_OHLCV_COLUMNS)
    cleaned = cleaned.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    if (cleaned[["open", "high", "low", "close"]] <= 0).any().any():
        raise DataPipelineError("Price columns must be positive.")

    if (cleaned["volume"] < 0).any():
        raise DataPipelineError("Volume cannot be negative.")

    if (cleaned["high"] < cleaned["low"]).any():
        raise DataPipelineError("Found rows where high < low.")

    if cleaned.empty:
        raise DataPipelineError("No valid OHLCV rows remain after cleaning.")

    return cleaned
