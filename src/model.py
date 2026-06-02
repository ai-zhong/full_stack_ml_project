"""Model training and evaluation utilities aligned to the current policy.

Policy defaults:
- per-symbol modeling
- trailing 5-year training lookback (fallback to all available history)
- quarterly retrain cadence (scheduling handled outside this module)
- frozen in-quarter model and threshold
- fixed threshold 0.5
- optional exponential recency-decay weighting
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from src.config import load_settings
from src.features import build_features_and_target

TARGET_COL = "target_next_5d_positive"
DEFAULT_FEATURE_COLS = [
    "daily_return",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ma_5",
    "ma_10",
    "ma_20",
    "vol_5",
    "vol_10",
    "vol_20",
    "price_to_ma_5",
    "price_to_ma_10",
    "price_to_ma_20",
    "trend_slope_10_20",
    "drawdown_20",
    "drawdown_60",
    "volume_z_20",
    "pvt_5",
]



class ModelPipelineError(Exception):
    """Raised when train/evaluate/save/load steps fail."""


def _policy_from_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = config or load_settings()
    model_cfg = cfg["model"]
    return {
        "modeling_scope": "per_symbol",
        "train_lookback_years": int(model_cfg["train_lookback_years"]),
        "retrain_cadence": str(model_cfg["retrain_cadence"]),
        "in_quarter_policy": str(model_cfg["in_quarter_policy"]),
        "fixed_threshold": float(model_cfg["fixed_threshold"]),
        "use_recency_weighting": bool(model_cfg["recency_weighting"]["enabled"]),
        "half_life_rows": int(model_cfg["recency_weighting"]["half_life_rows"]),
    }


def _artifact_paths_from_config(config: dict[str, Any] | None = None) -> dict[str, Path]:
    cfg = config or load_settings()
    model_dir = Path(str(cfg["model"]["artifacts"]["model_dir"]))
    pooled_registry = Path(str(cfg["model"]["artifacts"]["pooled_registry_file"]))
    per_symbol_registry = model_dir / "quarterly_model_registry.csv"
    return {
        "model_dir": model_dir,
        "pooled_registry_file": pooled_registry,
        "per_symbol_registry_file": per_symbol_registry,
    }


def get_default_training_policy() -> dict[str, Any]:
    """Return repository-level modeling policy from centralized config."""
    return _policy_from_config()


def get_v2_training_policy(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return V2 pooled-model policy from centralized config."""
    cfg = config or load_settings()
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    return {
        "modeling_scope": "pooled_group",
        "algorithm": str(model_cfg["algorithm"]).lower(),
        "train_lookback_years": int(model_cfg["train_lookback_years"]),
        "retrain_cadence": str(model_cfg["retrain_cadence"]),
        "in_quarter_policy": str(model_cfg["in_quarter_policy"]),
        "fixed_threshold": float(model_cfg["fixed_threshold"]),
        "use_recency_weighting": bool(model_cfg["recency_weighting"]["enabled"]),
        "half_life_rows": int(model_cfg["recency_weighting"]["half_life_rows"]),
        "lightgbm_params": dict(model_cfg.get("lightgbm_params", {})),
        "selected_ticker_csv": str(data_cfg.get("selected_ticker_csv", "")),
    }


def build_model_ready_frame(price_df: pd.DataFrame) -> pd.DataFrame:
    """Build model-ready frame with date, engineered features, and target."""
    model_df = build_features_and_target(price_df)
    required = ["date"] + DEFAULT_FEATURE_COLS + [TARGET_COL]
    missing = [c for c in required if c not in model_df.columns]
    if missing:
        raise ModelPipelineError(f"Model-ready frame is missing required columns: {missing}")
    return model_df[required].copy()


def _validate_training_input(df: pd.DataFrame, feature_cols: list[str], target_col: str) -> pd.DataFrame:
    if df is None or df.empty:
        raise ModelPipelineError("Training dataframe is empty.")

    missing = [col for col in feature_cols + [target_col] if col not in df.columns]
    if missing:
        raise ModelPipelineError(f"Missing columns required for modeling: {missing}")

    if "date" not in df.columns:
        raise ModelPipelineError("Modeling dataframe must include a 'date' column.")

    cleaned = df.copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned = cleaned.dropna(subset=["date"]).sort_values("date")
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)

    if cleaned.empty:
        raise ModelPipelineError("No rows left after dropping NaN modeling rows.")
    if cleaned[target_col].nunique() < 2:
        raise ModelPipelineError("Target column must contain at least 2 classes.")

    return cleaned


def _quarter_start(ts: pd.Timestamp) -> pd.Timestamp:
    month = ((int(ts.month) - 1) // 3) * 3 + 1
    return pd.Timestamp(year=int(ts.year), month=month, day=1)


def build_quarter_schedule(df: pd.DataFrame) -> pd.DataFrame:
    """Build quarter deployment schedule from available dataset dates.

    Returns columns:
    - quarter_id (YYYYQn)
    - retrain_date (calendar quarter start)
    - deploy_start (first available row date in quarter)
    - deploy_end (last available row date before next quarter)
    """
    if df is None or df.empty or "date" not in df.columns:
        raise ModelPipelineError("Input must be a non-empty dataframe with a 'date' column.")

    date_ser = pd.to_datetime(df["date"], errors="coerce").dropna().sort_values().drop_duplicates()
    if date_ser.empty:
        raise ModelPipelineError("No valid dates available for quarter scheduling.")

    first_date = pd.Timestamp(date_ser.iloc[0])
    last_date = pd.Timestamp(date_ser.iloc[-1])
    q_start = _quarter_start(first_date)

    rows: list[dict[str, Any]] = []
    while q_start <= last_date:
        next_q = q_start + pd.DateOffset(months=3)
        in_quarter = date_ser[(date_ser >= q_start) & (date_ser < next_q)]
        if not in_quarter.empty:
            q_num = ((int(q_start.month) - 1) // 3) + 1
            rows.append(
                {
                    "quarter_id": f"{int(q_start.year)}Q{q_num}",
                    "retrain_date": q_start,
                    "deploy_start": pd.Timestamp(in_quarter.iloc[0]),
                    "deploy_end": pd.Timestamp(in_quarter.iloc[-1]),
                }
            )
        q_start = next_q

    if not rows:
        raise ModelPipelineError("No quarter schedule rows could be created.")

    return pd.DataFrame(rows)


def select_training_window_for_retrain(
    df: pd.DataFrame,
    retrain_date: str | pd.Timestamp,
    lookback_years: int | None = None,
    feature_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Select trailing lookback training rows strictly before retrain_date."""
    feature_cols = feature_cols or DEFAULT_FEATURE_COLS
    clean_df = _validate_training_input(df, feature_cols, target_col)

    if lookback_years is None:
        lookback_years = int(_policy_from_config()["train_lookback_years"])
    if lookback_years <= 0:
        raise ModelPipelineError("lookback_years must be > 0.")

    cutoff = pd.to_datetime(retrain_date, errors="coerce")
    if pd.isna(cutoff):
        raise ModelPipelineError("retrain_date must be a valid date.")

    pre_retrain = clean_df[clean_df["date"] < cutoff].copy()
    if pre_retrain.empty:
        raise ModelPipelineError("No rows available strictly before retrain_date.")

    min_allowed = cutoff - pd.DateOffset(years=lookback_years)
    train_df = pre_retrain[pre_retrain["date"] >= min_allowed].copy()
    if train_df.empty:
        raise ModelPipelineError("No rows left after applying trailing lookback.")

    max_train_date = pd.to_datetime(train_df["date"]).max()
    if max_train_date >= cutoff:
        raise ModelPipelineError("No-leakage rule violated: training rows must be before retrain_date.")

    return train_df.reset_index(drop=True)


def build_exponential_recency_weights(
    n_rows: int,
    half_life_rows: int | None = None,
) -> np.ndarray:
    if n_rows <= 0:
        raise ModelPipelineError("n_rows must be > 0 for weight creation.")
    if half_life_rows is None:
        half_life_rows = int(_policy_from_config()["half_life_rows"])
    if half_life_rows <= 0:
        raise ModelPipelineError("half_life_rows must be > 0.")

    idx = np.arange(n_rows)
    age = (n_rows - 1) - idx
    weights = 0.5 ** (age / float(half_life_rows))
    return weights / weights.mean()


def train_baseline_model(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
    lookback_years: int | None = None,
    use_recency_weighting: bool | None = None,
    half_life_rows: int | None = None,
) -> dict[str, Any]:
    pol = _policy_from_config()
    if lookback_years is None:
        lookback_years = int(pol["train_lookback_years"])
    if use_recency_weighting is None:
        use_recency_weighting = bool(pol["use_recency_weighting"])
    if half_life_rows is None:
        half_life_rows = int(pol["half_life_rows"])
    feature_cols = feature_cols or DEFAULT_FEATURE_COLS
    clean_df = _validate_training_input(df, feature_cols, target_col)
    latest_date = pd.to_datetime(clean_df["date"]).max() + pd.Timedelta(days=1)
    train_df = select_training_window_for_retrain(
        clean_df,
        retrain_date=latest_date,
        lookback_years=lookback_years,
        feature_cols=feature_cols,
        target_col=target_col,
    )

    x_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].astype(int).copy()

    if len(x_train) == 0 or y_train.nunique() < 2:
        raise ModelPipelineError("Training window is invalid for classification.")

    model = LogisticRegression(max_iter=1000)
    sample_weight_train = None
    if use_recency_weighting:
        sample_weight_train = build_exponential_recency_weights(
            n_rows=len(x_train),
            half_life_rows=half_life_rows,
        )
        model.fit(x_train, y_train, sample_weight=sample_weight_train)
    else:
        model.fit(x_train, y_train)

    return {
        "model": model,
        "clean_df": clean_df,
        "train_df": train_df,
        "x_train": x_train,
        "y_train": y_train,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "lookback_years": lookback_years,
        "use_recency_weighting": use_recency_weighting,
        "half_life_rows": half_life_rows,
        "sample_weight_train": sample_weight_train,
        "fixed_threshold": float(pol["fixed_threshold"]),
    }


def _quarterly_model_filename(symbol: str, quarter_id: str) -> str:
    safe_symbol = symbol.strip().upper().replace(" ", "_")
    safe_quarter = quarter_id.strip().upper()
    if not safe_symbol or not safe_quarter:
        raise ModelPipelineError("Both symbol and quarter_id are required.")
    return f"{safe_symbol}_{safe_quarter}_baseline_logistic_regression.joblib"


def _quarterly_pooled_model_filename(quarter_id: str) -> str:
    safe_quarter = quarter_id.strip().upper()
    if not safe_quarter:
        raise ModelPipelineError("quarter_id is required.")
    return f"POOLED_{safe_quarter}_lightgbm.joblib"


def train_model_for_retrain_date(
    model_df: pd.DataFrame,
    retrain_date: str | pd.Timestamp,
    feature_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
    lookback_years: int | None = None,
    use_recency_weighting: bool | None = None,
    half_life_rows: int | None = None,
) -> dict[str, Any]:
    """Train one model snapshot using rows before retrain_date."""
    pol = _policy_from_config()
    if lookback_years is None:
        lookback_years = int(pol["train_lookback_years"])
    if use_recency_weighting is None:
        use_recency_weighting = bool(pol["use_recency_weighting"])
    if half_life_rows is None:
        half_life_rows = int(pol["half_life_rows"])
    feature_cols = feature_cols or DEFAULT_FEATURE_COLS
    train_df = select_training_window_for_retrain(
        model_df,
        retrain_date=retrain_date,
        lookback_years=lookback_years,
        feature_cols=feature_cols,
        target_col=target_col,
    )

    x_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].astype(int).copy()
    if len(x_train) == 0 or y_train.nunique() < 2:
        raise ModelPipelineError("Training window is invalid for classification.")

    model = LogisticRegression(max_iter=1000)
    sample_weight_train = None
    if use_recency_weighting:
        sample_weight_train = build_exponential_recency_weights(
            n_rows=len(x_train),
            half_life_rows=half_life_rows,
        )
        model.fit(x_train, y_train, sample_weight=sample_weight_train)
    else:
        model.fit(x_train, y_train)

    return {
        "model": model,
        "train_df": train_df,
        "x_train": x_train,
        "y_train": y_train,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "retrain_date": pd.to_datetime(retrain_date),
        "lookback_years": lookback_years,
        "use_recency_weighting": use_recency_weighting,
        "half_life_rows": half_life_rows,
        "sample_weight_train": sample_weight_train,
        "fixed_threshold": float(pol["fixed_threshold"]),
    }


def train_pooled_lightgbm_for_retrain_date(
    model_df: pd.DataFrame,
    retrain_date: str | pd.Timestamp,
    feature_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
    lookback_years: int | None = None,
    use_recency_weighting: bool | None = None,
    half_life_rows: int | None = None,
    lightgbm_params: dict[str, Any] | None = None,
    fixed_threshold: float | None = None,
) -> dict[str, Any]:
    """Train one pooled LightGBM model snapshot using rows before retrain_date."""
    pol = _policy_from_config()
    if lookback_years is None:
        lookback_years = int(pol["train_lookback_years"])
    if use_recency_weighting is None:
        use_recency_weighting = bool(pol["use_recency_weighting"])
    if half_life_rows is None:
        half_life_rows = int(pol["half_life_rows"])
    if fixed_threshold is None:
        fixed_threshold = float(pol["fixed_threshold"])
    feature_cols = feature_cols or DEFAULT_FEATURE_COLS
    train_df = select_training_window_for_retrain(
        model_df,
        retrain_date=retrain_date,
        lookback_years=lookback_years,
        feature_cols=feature_cols,
        target_col=target_col,
    )

    x_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].astype(int).copy()
    if len(x_train) == 0 or y_train.nunique() < 2:
        raise ModelPipelineError("Training window is invalid for pooled LightGBM classification.")

    params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
    }
    if lightgbm_params:
        params.update(lightgbm_params)
    model = LGBMClassifier(**params)

    sample_weight_train = None
    if use_recency_weighting:
        sample_weight_train = build_exponential_recency_weights(
            n_rows=len(x_train),
            half_life_rows=half_life_rows,
        )
        model.fit(x_train, y_train, sample_weight=sample_weight_train)
    else:
        model.fit(x_train, y_train)

    return {
        "model": model,
        "train_df": train_df,
        "x_train": x_train,
        "y_train": y_train,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "retrain_date": pd.to_datetime(retrain_date),
        "lookback_years": lookback_years,
        "use_recency_weighting": use_recency_weighting,
        "half_life_rows": half_life_rows,
        "sample_weight_train": sample_weight_train,
        "fixed_threshold": float(fixed_threshold),
        "model_name": "lightgbm",
        "model_params_json": json.dumps(params),
    }


def save_quarterly_model_snapshot(
    symbol: str,
    quarter_id: str,
    deploy_start: str | pd.Timestamp,
    deploy_end: str | pd.Timestamp,
    bundle: dict[str, Any],
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Persist model artifact + metadata row for one quarterly snapshot."""
    if "model" not in bundle or bundle["model"] is None:
        raise ModelPipelineError("Bundle must include a trained model.")

    art = _artifact_paths_from_config()
    model_dir = art["model_dir"]
    registry_path = registry_path or art["per_symbol_registry_file"]
    model_dir.mkdir(parents=True, exist_ok=True)
    model_filename = _quarterly_model_filename(symbol=symbol, quarter_id=quarter_id)
    model_path = model_dir / model_filename
    joblib.dump(bundle["model"], model_path)

    train_df = bundle["train_df"]
    train_start = pd.to_datetime(train_df["date"]).min()
    train_end = pd.to_datetime(train_df["date"]).max()
    w = bundle.get("sample_weight_train")
    weight_min = float(np.min(w)) if w is not None and len(w) > 0 else None
    weight_max = float(np.max(w)) if w is not None and len(w) > 0 else None

    row = {
        "symbol": symbol.strip().upper(),
        "quarter_id": quarter_id,
        "retrain_date": pd.to_datetime(bundle["retrain_date"]).date().isoformat(),
        "deploy_start": pd.to_datetime(deploy_start).date().isoformat(),
        "deploy_end": pd.to_datetime(deploy_end).date().isoformat(),
        "model_path": str(model_path),
        "train_start": train_start.date().isoformat(),
        "train_end": train_end.date().isoformat(),
        "train_rows": int(len(train_df)),
        "feature_cols_json": json.dumps(bundle["feature_cols"]),
        "target_col": bundle["target_col"],
        "fixed_threshold": float(bundle["fixed_threshold"]),
        "use_recency_weighting": bool(bundle["use_recency_weighting"]),
        "half_life_rows": int(bundle["half_life_rows"]),
        "weight_min": weight_min,
        "weight_max": weight_max,
    }

    if registry_path.exists():
        reg = pd.read_csv(registry_path)
    else:
        reg = pd.DataFrame(columns=list(row.keys()))

    if not reg.empty:
        reg = reg[~((reg["symbol"] == row["symbol"]) & (reg["quarter_id"] == row["quarter_id"]))].copy()
        reg = pd.concat([reg, pd.DataFrame([row])], ignore_index=True)
    else:
        reg = pd.DataFrame([row], columns=list(row.keys()))
    reg["retrain_date"] = pd.to_datetime(reg["retrain_date"], errors="coerce")
    reg = reg.sort_values(["symbol", "retrain_date"]).reset_index(drop=True)
    reg["retrain_date"] = reg["retrain_date"].dt.date.astype(str)
    reg.to_csv(registry_path, index=False)

    return row


def save_quarterly_pooled_model_snapshot(
    quarter_id: str,
    deploy_start: str | pd.Timestamp,
    deploy_end: str | pd.Timestamp,
    bundle: dict[str, Any],
    registry_path: Path | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Persist pooled quarterly model artifact + metadata row."""
    if "model" not in bundle or bundle["model"] is None:
        raise ModelPipelineError("Bundle must include a trained pooled model.")

    art = _artifact_paths_from_config()
    registry_path = registry_path or art["pooled_registry_file"]
    model_dir = model_dir or art["model_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    model_filename = _quarterly_pooled_model_filename(quarter_id=quarter_id)
    model_path = model_dir / model_filename
    joblib.dump(bundle["model"], model_path)

    train_df = bundle["train_df"]
    train_start = pd.to_datetime(train_df["date"]).min()
    train_end = pd.to_datetime(train_df["date"]).max()
    w = bundle.get("sample_weight_train")
    weight_min = float(np.min(w)) if w is not None and len(w) > 0 else None
    weight_max = float(np.max(w)) if w is not None and len(w) > 0 else None

    row = {
        "scope": "pooled_group",
        "quarter_id": quarter_id,
        "retrain_date": pd.to_datetime(bundle["retrain_date"]).date().isoformat(),
        "deploy_start": pd.to_datetime(deploy_start).date().isoformat(),
        "deploy_end": pd.to_datetime(deploy_end).date().isoformat(),
        "model_name": bundle.get("model_name", "lightgbm"),
        "model_params_json": bundle.get("model_params_json", "{}"),
        "model_path": str(model_path),
        "train_start": train_start.date().isoformat(),
        "train_end": train_end.date().isoformat(),
        "train_rows": int(len(train_df)),
        "train_unique_tickers": int(train_df["ticker"].nunique()) if "ticker" in train_df.columns else None,
        "feature_cols_json": json.dumps(bundle["feature_cols"]),
        "target_col": bundle["target_col"],
        "fixed_threshold": float(bundle["fixed_threshold"]),
        "use_recency_weighting": bool(bundle["use_recency_weighting"]),
        "half_life_rows": int(bundle["half_life_rows"]),
        "weight_min": weight_min,
        "weight_max": weight_max,
    }

    if registry_path.exists():
        reg = pd.read_csv(registry_path)
    else:
        reg = pd.DataFrame(columns=list(row.keys()))

    if not reg.empty:
        reg = reg[~(reg["quarter_id"] == row["quarter_id"])].copy()
        reg = pd.concat([reg, pd.DataFrame([row])], ignore_index=True)
    else:
        reg = pd.DataFrame([row], columns=list(row.keys()))
    reg["retrain_date"] = pd.to_datetime(reg["retrain_date"], errors="coerce")
    reg = reg.sort_values(["retrain_date"]).reset_index(drop=True)
    reg["retrain_date"] = reg["retrain_date"].dt.date.astype(str)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    reg.to_csv(registry_path, index=False)

    return row


def train_and_save_quarterly_models_for_symbol(
    model_df: pd.DataFrame,
    symbol: str,
    feature_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
    lookback_years: int | None = None,
    use_recency_weighting: bool | None = None,
    half_life_rows: int | None = None,
    registry_path: Path | None = None,
) -> pd.DataFrame:
    """Train and persist one model per quarter for a symbol."""
    pol = _policy_from_config()
    if lookback_years is None:
        lookback_years = int(pol["train_lookback_years"])
    if use_recency_weighting is None:
        use_recency_weighting = bool(pol["use_recency_weighting"])
    if half_life_rows is None:
        half_life_rows = int(pol["half_life_rows"])
    registry_path = registry_path or _artifact_paths_from_config()["per_symbol_registry_file"]
    feature_cols = feature_cols or DEFAULT_FEATURE_COLS
    clean_df = _validate_training_input(model_df, feature_cols, target_col)
    schedule = build_quarter_schedule(clean_df)

    saved_rows: list[dict[str, Any]] = []
    for _, q in schedule.iterrows():
        retrain_date = pd.to_datetime(q["retrain_date"])
        try:
            bundle = train_model_for_retrain_date(
                clean_df,
                retrain_date=retrain_date,
                feature_cols=feature_cols,
                target_col=target_col,
                lookback_years=lookback_years,
                use_recency_weighting=use_recency_weighting,
                half_life_rows=half_life_rows,
            )
        except ModelPipelineError:
            # Early quarters may not have enough class diversity/history yet.
            continue

        saved = save_quarterly_model_snapshot(
            symbol=symbol,
            quarter_id=str(q["quarter_id"]),
            deploy_start=q["deploy_start"],
            deploy_end=q["deploy_end"],
            bundle=bundle,
            registry_path=registry_path,
        )
        saved_rows.append(saved)

    if not saved_rows:
        raise ModelPipelineError("No quarterly model snapshots were created for this symbol.")

    return pd.DataFrame(saved_rows)


def train_and_save_quarterly_pooled_lightgbm_models(
    pooled_model_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    feature_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
    registry_path: Path | None = None,
) -> pd.DataFrame:
    """Train and persist one pooled LightGBM model per quarter."""
    cfg = config or load_settings()
    policy = get_v2_training_policy(cfg)
    feature_cols = feature_cols or DEFAULT_FEATURE_COLS

    clean_df = _validate_training_input(pooled_model_df, feature_cols, target_col)
    schedule = build_quarter_schedule(clean_df)
    lookback_years = int(policy["train_lookback_years"])
    use_recency_weighting = bool(policy["use_recency_weighting"])
    half_life_rows = int(policy["half_life_rows"])
    fixed_threshold = float(policy["fixed_threshold"])
    lightgbm_params = dict(policy.get("lightgbm_params", {}))
    model_dir = Path(str(cfg["model"]["artifacts"]["model_dir"]))
    reg_path = registry_path or Path(str(cfg["model"]["artifacts"]["pooled_registry_file"]))

    saved_rows: list[dict[str, Any]] = []
    for _, q in schedule.iterrows():
        retrain_date = pd.to_datetime(q["retrain_date"])
        try:
            bundle = train_pooled_lightgbm_for_retrain_date(
                clean_df,
                retrain_date=retrain_date,
                feature_cols=feature_cols,
                target_col=target_col,
                lookback_years=lookback_years,
                use_recency_weighting=use_recency_weighting,
                half_life_rows=half_life_rows,
                lightgbm_params=lightgbm_params,
                fixed_threshold=fixed_threshold,
            )
        except ModelPipelineError:
            # Early quarters can fail due to insufficient history/class diversity.
            continue

        saved = save_quarterly_pooled_model_snapshot(
            quarter_id=str(q["quarter_id"]),
            deploy_start=q["deploy_start"],
            deploy_end=q["deploy_end"],
            bundle=bundle,
            registry_path=reg_path,
            model_dir=model_dir,
        )
        saved_rows.append(saved)

    if not saved_rows:
        raise ModelPipelineError("No pooled quarterly model snapshots were created.")

    return pd.DataFrame(saved_rows)


def resolve_latest_model_snapshot_asof(
    symbol: str,
    as_of_date: str | pd.Timestamp,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Return latest available model snapshot metadata/model as-of a date."""
    registry_path = registry_path or _artifact_paths_from_config()["per_symbol_registry_file"]
    if not registry_path.exists():
        raise ModelPipelineError(f"Quarterly model registry not found: {registry_path}")

    symbol_norm = symbol.strip().upper()
    as_of_ts = pd.to_datetime(as_of_date, errors="coerce")
    if pd.isna(as_of_ts):
        raise ModelPipelineError("as_of_date must be a valid date.")

    reg = pd.read_csv(registry_path)
    if reg.empty:
        raise ModelPipelineError("Quarterly model registry is empty.")

    reg = reg[reg["symbol"].astype(str).str.upper() == symbol_norm].copy()
    if reg.empty:
        raise ModelPipelineError(f"No registry entries found for symbol: {symbol_norm}")

    reg["retrain_date"] = pd.to_datetime(reg["retrain_date"], errors="coerce")
    eligible = reg[reg["retrain_date"] <= as_of_ts].copy()
    if eligible.empty:
        raise ModelPipelineError(
            f"No model snapshot for symbol={symbol_norm} with retrain_date <= {as_of_ts.date()}."
        )

    latest = eligible.sort_values("retrain_date").iloc[-1].to_dict()
    model_path = Path(str(latest["model_path"]))
    if not model_path.exists():
        raise ModelPipelineError(f"Resolved model file does not exist: {model_path}")

    latest["model"] = joblib.load(model_path)
    if "feature_cols_json" in latest and isinstance(latest["feature_cols_json"], str):
        latest["feature_cols"] = json.loads(latest["feature_cols_json"])
    return latest


def generate_daily_prediction_table(
    model_df: pd.DataFrame,
    symbol: str,
    registry_path: Path | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Generate daily predictions using latest available quarterly snapshot as-of each day."""
    registry_path = registry_path or _artifact_paths_from_config()["per_symbol_registry_file"]
    clean_df = _validate_training_input(model_df, DEFAULT_FEATURE_COLS, TARGET_COL)

    if start_date is not None:
        start_ts = pd.to_datetime(start_date, errors="coerce")
        if pd.isna(start_ts):
            raise ModelPipelineError("start_date must be a valid date.")
        clean_df = clean_df[clean_df["date"] >= start_ts].copy()
    if end_date is not None:
        end_ts = pd.to_datetime(end_date, errors="coerce")
        if pd.isna(end_ts):
            raise ModelPipelineError("end_date must be a valid date.")
        clean_df = clean_df[clean_df["date"] <= end_ts].copy()

    if clean_df.empty:
        raise ModelPipelineError("No rows available for daily prediction generation.")

    out_rows: list[dict[str, Any]] = []
    for _, row in clean_df.iterrows():
        pred_date = pd.to_datetime(row["date"])
        try:
            snapshot = resolve_latest_model_snapshot_asof(
                symbol=symbol,
                as_of_date=pred_date,
                registry_path=registry_path,
            )
        except ModelPipelineError:
            # No snapshot exists yet for this date; skip until first retrain snapshot is available.
            continue
        feature_cols = snapshot.get("feature_cols", DEFAULT_FEATURE_COLS)
        missing = [c for c in feature_cols if c not in clean_df.columns]
        if missing:
            raise ModelPipelineError(f"Missing feature columns for prediction: {missing}")

        x_row = pd.DataFrame([row[feature_cols].to_dict()], columns=feature_cols)
        model = snapshot["model"]
        if not hasattr(model, "predict_proba"):
            raise ModelPipelineError("Loaded model does not support predict_proba.")

        prob = float(model.predict_proba(x_row)[0][1])
        threshold = float(snapshot.get("fixed_threshold", _policy_from_config()["fixed_threshold"]))
        pred_val = int(prob >= threshold)
        out_rows.append(
            {
                "symbol": symbol.strip().upper(),
                "prediction_date": pred_date.date().isoformat(),
                "model_quarter_id": str(snapshot["quarter_id"]),
                "model_retrain_date": pd.to_datetime(snapshot["retrain_date"]).date().isoformat(),
                "fixed_threshold": threshold,
                "probability_positive": prob,
                "predicted_label": "Positive" if pred_val == 1 else "Negative",
                "predicted_class": pred_val,
            }
        )

    return pd.DataFrame(out_rows)


def backfill_realized_outcomes(
    prediction_df: pd.DataFrame,
    model_df: pd.DataFrame,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """Attach realized target outcomes for predictions where target is available."""
    if prediction_df is None or prediction_df.empty:
        raise ModelPipelineError("prediction_df is empty.")
    if model_df is None or model_df.empty:
        raise ModelPipelineError("model_df is empty.")
    if "prediction_date" not in prediction_df.columns:
        raise ModelPipelineError("prediction_df must include prediction_date.")
    if "date" not in model_df.columns or target_col not in model_df.columns:
        raise ModelPipelineError("model_df must include date and target columns.")

    pred = prediction_df.copy()
    pred["prediction_date"] = pd.to_datetime(pred["prediction_date"], errors="coerce")
    if pred["prediction_date"].isna().any():
        raise ModelPipelineError("prediction_df contains invalid prediction_date values.")

    realized = model_df[["date", target_col]].copy()
    realized["date"] = pd.to_datetime(realized["date"], errors="coerce")
    realized = realized.dropna(subset=["date"]).rename(columns={"date": "prediction_date", target_col: "realized_target"})

    merged = pred.merge(realized, on="prediction_date", how="left")
    merged["outcome_available"] = merged["realized_target"].notna()
    merged["prediction_date"] = merged["prediction_date"].dt.date.astype(str)
    return merged


def build_forward_performance_table(
    realized_prediction_df: pd.DataFrame,
    group_col: str = "model_quarter_id",
) -> pd.DataFrame:
    """Build forward performance metrics using only matured (available) outcomes."""
    if realized_prediction_df is None or realized_prediction_df.empty:
        raise ModelPipelineError("realized_prediction_df is empty.")
    required = ["predicted_class", "realized_target", group_col, "outcome_available"]
    missing = [c for c in required if c not in realized_prediction_df.columns]
    if missing:
        raise ModelPipelineError(f"Missing required columns for forward performance: {missing}")

    matured = realized_prediction_df[realized_prediction_df["outcome_available"]].copy()
    matured = matured.dropna(subset=["predicted_class", "realized_target"])
    if matured.empty:
        raise ModelPipelineError("No matured predictions with realized outcomes are available.")

    matured["predicted_class"] = matured["predicted_class"].astype(int)
    matured["realized_target"] = matured["realized_target"].astype(int)

    rows: list[dict[str, Any]] = []
    for key, g in matured.groupby(group_col):
        y_true = g["realized_target"]
        y_pred = g["predicted_class"]
        rows.append(
            {
                group_col: key,
                "rows": int(len(g)),
                "positive_rate": float(y_true.mean()),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            }
        )

    out = pd.DataFrame(rows).sort_values(group_col).reset_index(drop=True)
    return out


def evaluate_model(model: Any, x_eval: pd.DataFrame, y_eval: pd.Series) -> dict[str, float]:
    if model is None:
        raise ModelPipelineError("Model is None. Train or load a model first.")
    if x_eval is None or y_eval is None or len(x_eval) == 0:
        raise ModelPipelineError("x_eval/y_eval cannot be empty.")

    y_pred = model.predict(x_eval)
    return {
        "accuracy": float(accuracy_score(y_eval, y_pred)),
        "precision": float(precision_score(y_eval, y_pred, zero_division=0)),
        "recall": float(recall_score(y_eval, y_pred, zero_division=0)),
    }


def _model_filename_for_ticker(ticker: str, suffix: str = "baseline_logistic_regression.joblib") -> str:
    safe_ticker = ticker.strip().upper().replace(" ", "_")
    if not safe_ticker:
        raise ModelPipelineError("Ticker is required for ticker-based model filename.")
    return f"{safe_ticker}_{suffix}"


def save_model(model: Any, ticker: str = "AAPL", filename: str | None = None) -> Path:
    if model is None:
        raise ModelPipelineError("Cannot save None model.")

    model_dir = _artifact_paths_from_config()["model_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    final_filename = filename or _model_filename_for_ticker(ticker)
    path = model_dir / final_filename
    joblib.dump(model, path)
    return path


def load_model(ticker: str = "AAPL", filename: str | None = None) -> Any:
    final_filename = filename or _model_filename_for_ticker(ticker)
    model_dir = _artifact_paths_from_config()["model_dir"]
    path = model_dir / final_filename
    if not path.exists():
        raise ModelPipelineError(f"Model file not found: {path}")
    return joblib.load(path)
