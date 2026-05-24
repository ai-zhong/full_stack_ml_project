"""Data ingestion and validation utilities.

Supports:
- Equities via TIME_SERIES_DAILY_ADJUSTED (e.g., AAPL)
- Gold/Silver via GOLD_SILVER_HISTORY (e.g., GOLD, SILVER, XAU, XAG)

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
METAL_SYMBOLS = {"GOLD", "XAU", "SILVER", "XAG"}


class DataPipelineError(Exception):
    """Raised when data fetch/clean steps fail."""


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


def _normalize_symbol(symbol: str) -> str:
    """Normalize input ticker/symbol."""
    normalized = (symbol or "").strip().upper()
    if not normalized:
        raise DataPipelineError("Ticker/symbol is required.")
    return normalized


def _is_metal_symbol(symbol: str) -> bool:
    """Return whether symbol should use gold/silver API."""
    return symbol in METAL_SYMBOLS


def _build_daily_adjusted_params(symbol: str, api_key: str, outputsize: str) -> dict[str, str]:
    """Build query parameters for equities."""
    return {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": symbol,
        "outputsize": outputsize,
        "apikey": api_key,
    }


def _build_gold_silver_params(symbol: str, api_key: str) -> dict[str, str]:
    """Build query parameters for gold/silver history endpoint."""
    canonical = "GOLD" if symbol in {"GOLD", "XAU"} else "SILVER"
    return {
        "function": "GOLD_SILVER_HISTORY",
        "symbol": canonical,
        "interval": "daily",
        "apikey": api_key,
    }


def _parse_equity_ohlcv(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse TIME_SERIES_DAILY_ADJUSTED JSON into raw OHLCV DataFrame."""
    series_key = "Time Series (Daily)"
    if series_key not in payload:
        if "Note" in payload:
            raise DataPipelineError(
                "Alpha Vantage rate/usage message received. Try again later."
            )
        if "Error Message" in payload:
            raise DataPipelineError(f"Alpha Vantage error: {payload['Error Message']}")
        raise DataPipelineError("Unexpected equity response format from Alpha Vantage.")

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


def _parse_gold_silver_history(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse GOLD_SILVER_HISTORY response into OHLCV-like structure.

    Endpoint returns daily close `price` only. For compatibility with downstream
    OHLCV pipeline, we mirror `price` to open/high/low/close and set volume=0.
    """
    if "data" not in payload or not isinstance(payload["data"], list):
        if "Note" in payload:
            raise DataPipelineError(
                "Alpha Vantage rate/usage message received. Try again later."
            )
        if "Error Message" in payload:
            raise DataPipelineError(f"Alpha Vantage error: {payload['Error Message']}")
        raise DataPipelineError("Unexpected gold/silver response format from Alpha Vantage.")

    rows: list[dict[str, Any]] = []
    for item in payload["data"]:
        price = item.get("price")
        date_str = item.get("date")
        rows.append(
            {
                "date": date_str,
                "open": price,
                "high": price,
                "low": price,
                "raw_close": price,
                "adjusted_close": price,
                "close": price,
                "volume": 0,
            }
        )

    return pd.DataFrame(rows)


def _cache_path_for_symbol(symbol: str, outputsize: str) -> Path:
    """Return local CSV cache path for symbol + outputsize."""
    return CACHE_DIR / f"{symbol}_{outputsize}_daily.csv"


def _load_from_cache(cache_path: Path) -> pd.DataFrame:
    """Load OHLCV data from local cache and re-validate it."""
    cached_df = pd.read_csv(cache_path)
    return clean_validate_ohlcv(cached_df)


def _save_to_cache(df: pd.DataFrame, cache_path: Path) -> None:
    """Save cleaned OHLCV data to local cache CSV file."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)


def _apply_outputsize(df: pd.DataFrame, outputsize: str) -> pd.DataFrame:
    """Apply compact/full logic after cleaning.

    For endpoints without outputsize support (e.g., GOLD_SILVER_HISTORY), we
    emulate compact by keeping the most recent ~100 rows.
    """
    if outputsize == "compact":
        return df.tail(100).reset_index(drop=True)
    return df


def fetch_stock_data(
    ticker: str,
    outputsize: str = "compact",
    use_cache: bool = False,
    save_cache: bool = False,
    timeout_seconds: int = 20,
) -> pd.DataFrame:
    """Fetch historical data for equities or gold/silver symbols."""
    symbol = _normalize_symbol(ticker)

    if outputsize not in {"compact", "full"}:
        raise DataPipelineError("outputsize must be 'compact' or 'full'.")

    cache_path = _cache_path_for_symbol(symbol, outputsize)
    if use_cache and cache_path.exists():
        return _load_from_cache(cache_path)

    api_key = load_api_key()

    if _is_metal_symbol(symbol):
        params = _build_gold_silver_params(symbol=symbol, api_key=api_key)
    else:
        params = _build_daily_adjusted_params(symbol=symbol, api_key=api_key, outputsize=outputsize)

    try:
        response = requests.get(ALPHAVANTAGE_BASE_URL, params=params, timeout=timeout_seconds)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise DataPipelineError(f"Request to Alpha Vantage failed: {exc}") from exc
    except ValueError as exc:
        raise DataPipelineError("Failed to parse JSON response from Alpha Vantage.") from exc

    if _is_metal_symbol(symbol):
        raw_df = _parse_gold_silver_history(payload)
    else:
        raw_df = _parse_equity_ohlcv(payload)

    clean_df = clean_validate_ohlcv(raw_df)
    clean_df = _apply_outputsize(clean_df, outputsize)

    if save_cache:
        _save_to_cache(clean_df, cache_path)

    return clean_df


def clean_validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate OHLCV-like data.

    Rules:
    - If `adjusted_close` is present, use it as canonical `close`.
    - Keep `raw_close` for reference when available.
    """
    if df is None or df.empty:
        raise DataPipelineError("Input OHLCV dataframe is empty.")

    working = df.copy()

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
