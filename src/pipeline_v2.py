"""V2 phase-1 runner: pooled dataset prep + quarterly pooled LightGBM training."""

from __future__ import annotations

from pathlib import Path

from src.config import load_settings
from src.data import prepare_group_data_from_selected_tickers
from src.model import train_and_save_quarterly_pooled_lightgbm_models


def run_phase1(config_path: str | Path = "config/settings.yml") -> dict[str, object]:
    cfg = load_settings(config_path)
    selected_csv = str(cfg["data"]["selected_ticker_csv"])
    prep = prepare_group_data_from_selected_tickers(
        selected_ticker_csv_path=selected_csv,
        config=cfg,
    )
    registry_df = train_and_save_quarterly_pooled_lightgbm_models(
        pooled_model_df=prep["pooled_model_ready"],
        config=cfg,
    )

    out_dir = Path("data") / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    prep["stacked_price"].to_csv(out_dir / "stacked_price.csv", index=False)
    prep["pooled_model_ready"].to_csv(out_dir / "pooled_model_ready.csv", index=False)
    prep["coverage_by_date"].to_csv(out_dir / "coverage_by_date.csv", index=False)
    prep["dropped_dates_low_coverage"].to_csv(out_dir / "dropped_dates_low_coverage.csv", index=False)
    prep["dropped_tickers_short_history"].to_csv(out_dir / "dropped_tickers_short_history.csv", index=False)
    prep["dropped_tickers_feature_failure"].to_csv(out_dir / "dropped_tickers_feature_failure.csv", index=False)

    return {
        "prepared_rows": int(len(prep["pooled_model_ready"])),
        "prepared_tickers": int(prep["pooled_model_ready"]["ticker"].nunique()),
        "quarterly_models_saved": int(len(registry_df)),
    }


if __name__ == "__main__":
    result = run_phase1()
    print(result)

