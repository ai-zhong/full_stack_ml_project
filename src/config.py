"""Centralized YAML configuration loader and validator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigError(Exception):
    """Raised when YAML config is missing/invalid."""


DEFAULT_CONFIG_PATH = Path("config") / "settings.yml"


def _required(path: str, cfg: dict[str, Any]) -> Any:
    cur: Any = cfg
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise ConfigError(f"Missing required config key: {path}")
        cur = cur[part]
    return cur


def load_settings(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigError(f"Failed to parse YAML config at {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError("Top-level YAML config must be a mapping/object.")

    # Required top-level sections
    for section in ["model", "data", "portfolio", "backtest"]:
        if section not in data or not isinstance(data[section], dict):
            raise ConfigError(f"Missing or invalid top-level section: {section}")

    # Required keys used by current phase-1 implementation.
    _required("model.algorithm", data)
    _required("model.train_lookback_years", data)
    _required("model.retrain_cadence", data)
    _required("model.recency_weighting.enabled", data)
    _required("model.recency_weighting.half_life_rows", data)
    _required("model.fixed_threshold", data)
    _required("model.artifacts.model_dir", data)
    _required("model.artifacts.pooled_registry_file", data)
    _required("data.pull.start_date", data)
    _required("data.pull.new_ticker_mode", data)
    _required("data.pull.existing_ticker_mode", data)
    _required("data.pull.prefer_cache_only", data)
    _required("data.guardrails.min_history_rows_per_ticker", data)
    _required("data.guardrails.min_tickers_per_date", data)

    # Basic type/range checks
    if str(data["model"]["algorithm"]).strip().lower() != "lightgbm":
        raise ConfigError("model.algorithm must be 'lightgbm' for V2 Phase 1.")
    if int(data["model"]["train_lookback_years"]) <= 0:
        raise ConfigError("model.train_lookback_years must be > 0.")
    if int(data["model"]["recency_weighting"]["half_life_rows"]) <= 0:
        raise ConfigError("model.recency_weighting.half_life_rows must be > 0.")
    if not (0.0 <= float(data["model"]["fixed_threshold"]) <= 1.0):
        raise ConfigError("model.fixed_threshold must be in [0, 1].")
    if int(data["data"]["guardrails"]["min_history_rows_per_ticker"]) <= 0:
        raise ConfigError("data.guardrails.min_history_rows_per_ticker must be > 0.")
    if int(data["data"]["guardrails"]["min_tickers_per_date"]) <= 0:
        raise ConfigError("data.guardrails.min_tickers_per_date must be > 0.")

    return data
