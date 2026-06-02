"""Phase 3.5 runner: walk-forward tuning for pooled LightGBM."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_settings
from src.tuning import tune_and_train_quarterly_pooled_models


def run_phase35_tuning(config_path: str | Path = "config/settings.yml") -> dict[str, object]:
    cfg = load_settings(config_path)
    pooled = pd.read_csv("data/processed/pooled_model_ready.csv", parse_dates=["date"])
    stacked = pd.read_csv("data/processed/stacked_price.csv", parse_dates=["date"])
    out = tune_and_train_quarterly_pooled_models(
        pooled_model_df=pooled,
        stacked_price_df=stacked,
        config=cfg,
        tuned_registry_path="outputs/models/pooled_quarterly_tuned_model_registry.csv",
    )
    out_dir = Path("outputs") / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "quarterly_tuning_selection.csv"
    out.to_csv(out_path, index=False)
    return {"tuned_quarters": int(len(out)), "selection_path": str(out_path)}


if __name__ == "__main__":
    print(run_phase35_tuning())

