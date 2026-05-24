"""Model training and evaluation utilities.

Phase 3+ implementation goals:
- implement time-aware train/test split
- train a baseline classifier
- support recency-weighted training
- save/load model artifact from local disk
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score

TARGET_COL = "target_next_5d_positive"
DEFAULT_FEATURE_COLS = [
    "daily_return",
    "ma_5",
    "ma_10",
    "vol_10",
    "price_to_ma_5",
    "price_to_ma_10",
]
MODEL_DIR = Path("outputs") / "models"


class ModelPipelineError(Exception):
    """Raised when train/evaluate/save/load steps fail."""


def _validate_training_input(df: pd.DataFrame, feature_cols: list[str], target_col: str) -> pd.DataFrame:
    """Validate dataset for modeling and return a clean copy."""
    if df is None or df.empty:
        raise ModelPipelineError("Training dataframe is empty.")

    missing = [col for col in feature_cols + [target_col] if col not in df.columns]
    if missing:
        raise ModelPipelineError(f"Missing columns required for modeling: {missing}")

    cleaned = df.copy()
    if "date" in cleaned.columns:
        cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
        cleaned = cleaned.dropna(subset=["date"]).sort_values("date")

    cleaned = cleaned.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)

    if cleaned.empty:
        raise ModelPipelineError("No rows left after dropping NaN modeling rows.")

    if cleaned[target_col].nunique() < 2:
        raise ModelPipelineError("Target column must contain at least 2 classes.")

    return cleaned


def build_exponential_recency_weights(n_rows: int, half_life_rows: int = 252) -> np.ndarray:
    """Build exponential recency weights for chronological samples.

    Newest sample gets weight 1.0, older samples decay exponentially by half-life.
    Example: with half_life_rows=252, weight halves roughly every 252 rows.
    """
    if n_rows <= 0:
        raise ModelPipelineError("n_rows must be > 0 for weight creation.")

    if half_life_rows <= 0:
        raise ModelPipelineError("half_life_rows must be > 0.")

    idx = np.arange(n_rows)
    age = (n_rows - 1) - idx
    weights = 0.5 ** (age / float(half_life_rows))

    # Normalize for stable optimization scale.
    weights = weights / weights.mean()
    return weights


def time_aware_train_test_split(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Split data in chronological order (no shuffling).

    Oldest rows are used for train; newest rows for test.
    Returns cleaned df as last output for date/metadata tracing.
    """
    feature_cols = feature_cols or DEFAULT_FEATURE_COLS
    clean_df = _validate_training_input(df, feature_cols, target_col)

    if not 0 < test_size < 1:
        raise ModelPipelineError("test_size must be between 0 and 1.")

    split_idx = int(len(clean_df) * (1 - test_size))
    if split_idx <= 0 or split_idx >= len(clean_df):
        raise ModelPipelineError("Invalid split index. Check dataset size and test_size.")

    x = clean_df[feature_cols]
    y = clean_df[target_col].astype(int)

    x_train = x.iloc[:split_idx].copy()
    x_test = x.iloc[split_idx:].copy()
    y_train = y.iloc[:split_idx].copy()
    y_test = y.iloc[split_idx:].copy()

    return x_train, x_test, y_train, y_test, clean_df


def train_baseline_model(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    target_col: str = TARGET_COL,
    test_size: float = 0.2,
    use_recency_weighting: bool = True,
    half_life_rows: int = 252,
) -> dict[str, Any]:
    """Train baseline logistic regression model.

    If recency weighting is enabled, older rows get lower sample weights.
    """
    feature_cols = feature_cols or DEFAULT_FEATURE_COLS

    x_train, x_test, y_train, y_test, clean_df = time_aware_train_test_split(
        df=df,
        feature_cols=feature_cols,
        target_col=target_col,
        test_size=test_size,
    )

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
        "feature_cols": feature_cols,
        "target_col": target_col,
        "test_size": test_size,
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "clean_df": clean_df,
        "use_recency_weighting": use_recency_weighting,
        "half_life_rows": half_life_rows,
        "sample_weight_train": sample_weight_train,
    }


def evaluate_model(
    model: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Evaluate classifier performance on holdout set."""
    if model is None:
        raise ModelPipelineError("Model is None. Train or load a model first.")

    if x_test is None or y_test is None or len(x_test) == 0:
        raise ModelPipelineError("x_test/y_test cannot be empty.")

    y_pred = model.predict(x_test)

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    }


def _model_filename_for_ticker(ticker: str, suffix: str = "baseline_logistic_regression.joblib") -> str:
    """Build a safe model filename like `AAPL_baseline_logistic_regression.joblib`."""
    safe_ticker = ticker.strip().upper().replace(" ", "_")
    if not safe_ticker:
        raise ModelPipelineError("Ticker is required for ticker-based model filename.")
    return f"{safe_ticker}_{suffix}"


def save_model(
    model: Any,
    ticker: str = "AAPL",
    filename: str | None = None,
) -> Path:
    """Save trained model to local outputs/models directory."""
    if model is None:
        raise ModelPipelineError("Cannot save None model.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    final_filename = filename or _model_filename_for_ticker(ticker)
    path = MODEL_DIR / final_filename
    joblib.dump(model, path)
    return path


def load_model(ticker: str = "AAPL", filename: str | None = None) -> Any:
    """Load model artifact from local outputs/models directory."""
    final_filename = filename or _model_filename_for_ticker(ticker)
    path = MODEL_DIR / final_filename
    if not path.exists():
        raise ModelPipelineError(f"Model file not found: {path}")
    return joblib.load(path)
