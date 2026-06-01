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
from src.features import build_features_and_target

ALPHAVANTAGE_BASE_URL = "https://www.alphavantage.co/query"
REQUIRED_OHLCV_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
CACHE_DIR = Path("data") / "cache"
METAL_SYMBOLS = {"GOLD", "XAU", "SILVER", "XAG"}
SELECTED_TICKER_REQUIRED_COLUMNS = ["ticker", "date"]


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


def _full_history_cache_path_for_symbol(symbol: str) -> Path:
    """Return canonical full-history cache path for a symbol."""
    return _cache_path_for_symbol(symbol=symbol, outputsize="full")


def _load_from_cache(cache_path: Path) -> pd.DataFrame:
    """Load OHLCV data from local cache and re-validate it."""
    cached_df = pd.read_csv(cache_path)
    return clean_validate_ohlcv(cached_df)


def _save_to_cache(df: pd.DataFrame, cache_path: Path) -> None:
    """Save cleaned OHLCV data to local cache CSV file."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)


def load_selected_ticker_group(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate selected ticker input CSV.

    Required columns:
    - ticker
    - date
    Optional:
    - comments
    """
    path = Path(csv_path)
    if not path.exists():
        raise DataPipelineError(f"Selected ticker CSV not found: {path}")

    df = pd.read_csv(path)
    missing = [c for c in SELECTED_TICKER_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataPipelineError(f"Selected ticker CSV missing required columns: {missing}")

    out = df.copy()
    if "comments" not in out.columns:
        out["comments"] = ""

    out["ticker"] = out["ticker"].astype(str).str.strip().str.upper()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["comments"] = out["comments"].astype(str).fillna("")
    out = out.dropna(subset=["date"])
    out = out[out["ticker"] != ""].copy()

    if out.empty:
        raise DataPipelineError("Selected ticker CSV has no valid rows after parsing ticker/date.")

    out = out[["ticker", "date", "comments"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    return out


def fetch_and_update_full_history_cache(
    ticker: str,
    timeout_seconds: int = 20,
) -> pd.DataFrame:
    """Pull full history and merge with local full-history cache.

    Behavior:
    - new ticker: creates full-history cache
    - existing ticker: appends missing rows up to latest available date, then dedupe/sort
    """
    symbol = _normalize_symbol(ticker)
    cache_path = _full_history_cache_path_for_symbol(symbol)
    latest_df = fetch_stock_data(
        ticker=symbol,
        outputsize="full",
        use_cache=False,
        save_cache=False,
        timeout_seconds=timeout_seconds,
    )

    if cache_path.exists():
        cached_df = _load_from_cache(cache_path)
        merged = pd.concat([cached_df, latest_df], ignore_index=True)
        merged = clean_validate_ohlcv(merged)
    else:
        merged = clean_validate_ohlcv(latest_df)

    _save_to_cache(merged, cache_path)
    return merged


def prepare_group_data_from_selected_tickers(
    selected_ticker_csv_path: str | Path,
    start_date: str = "2010-01-01",
    min_history_rows_per_ticker: int = 252,
    min_tickers_per_date: int = 1,
    timeout_seconds: int = 20,
    config: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Phase-1 data preparation for pooled modeling (no model training)."""
    prefer_cache_only = False
    if config is not None:
        cfg = config
        start_date = str(cfg["data"]["pull"]["start_date"])
        min_history_rows_per_ticker = int(cfg["data"]["guardrails"]["min_history_rows_per_ticker"])
        min_tickers_per_date = int(cfg["data"]["guardrails"]["min_tickers_per_date"])
        prefer_cache_only = bool(cfg["data"]["pull"].get("prefer_cache_only", False))

    if min_history_rows_per_ticker <= 0:
        raise DataPipelineError("min_history_rows_per_ticker must be > 0.")
    if min_tickers_per_date <= 0:
        raise DataPipelineError("min_tickers_per_date must be > 0.")

    selected_df = load_selected_ticker_group(selected_ticker_csv_path)
    cutoff = pd.to_datetime(start_date, errors="coerce")
    if pd.isna(cutoff):
        raise DataPipelineError("start_date is invalid.")

    # Simplified universe policy: use the latest selected universe snapshot as-is.
    eligible = sorted(selected_df["ticker"].astype(str).str.upper().unique().tolist())
    if not eligible:
        raise DataPipelineError("No tickers found in selected universe CSV.")

    price_frames: list[pd.DataFrame] = []
    pooled_frames: list[pd.DataFrame] = []
    dropped_tickers_short_history: list[str] = []
    dropped_tickers_feature_failure: list[dict[str, str]] = []

    for ticker in eligible:
        full_cache_path = _full_history_cache_path_for_symbol(ticker)
        if prefer_cache_only and full_cache_path.exists():
            raw_df = _load_from_cache(full_cache_path)
        else:
            raw_df = fetch_and_update_full_history_cache(ticker=ticker, timeout_seconds=timeout_seconds)
        raw_df = raw_df[raw_df["date"] >= cutoff].copy()
        if raw_df.empty:
            dropped_tickers_short_history.append(ticker)
            continue

        if len(raw_df) < min_history_rows_per_ticker:
            dropped_tickers_short_history.append(ticker)
            continue

        try:
            raw_df["ticker"] = ticker
            price_frames.append(raw_df.copy())
            feature_target_df = build_features_and_target(raw_df)
            feature_target_df["ticker"] = ticker
            pooled_frames.append(feature_target_df)
        except Exception as exc:
            dropped_tickers_feature_failure.append({"ticker": ticker, "error": str(exc)})

    if not pooled_frames:
        raise DataPipelineError("No pooled rows were produced after data prep and filters.")

    pooled_df = pd.concat(pooled_frames, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
    stacked_price_df = pd.concat(price_frames, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)

    # Cross-sectional coverage guardrail: keep dates with enough tickers.
    ticker_count_by_date = (
        pooled_df.groupby("date")["ticker"].nunique().rename("ticker_count").reset_index()
    )
    keep_dates = ticker_count_by_date[ticker_count_by_date["ticker_count"] >= min_tickers_per_date]["date"]
    dropped_dates = ticker_count_by_date[ticker_count_by_date["ticker_count"] < min_tickers_per_date].copy()

    pooled_df = pooled_df[pooled_df["date"].isin(keep_dates)].reset_index(drop=True)
    stacked_price_df = stacked_price_df[stacked_price_df["date"].isin(keep_dates)].reset_index(drop=True)
    if pooled_df.empty:
        raise DataPipelineError(
            "All pooled rows were removed by min_tickers_per_date guardrail."
        )

    final_eligible = sorted(pooled_df["ticker"].astype(str).str.upper().unique().tolist())
    return {
        "selected_tickers": selected_df,
        "eligible_tickers": pd.DataFrame({"ticker": final_eligible}),
        "stacked_price": stacked_price_df,
        "pooled_model_ready": pooled_df,
        "coverage_by_date": ticker_count_by_date.sort_values("date").reset_index(drop=True),
        "dropped_dates_low_coverage": dropped_dates.sort_values("date").reset_index(drop=True),
        "dropped_tickers_short_history": pd.DataFrame({"ticker": sorted(set(dropped_tickers_short_history))}),
        "dropped_tickers_feature_failure": pd.DataFrame(dropped_tickers_feature_failure),
    }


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
