"""Prediction/inference helpers.

This module provides a simple interface for making latest predictions.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.model import DEFAULT_FEATURE_COLS


class PredictionError(Exception):
    """Raised when inference cannot be completed."""


def predict_next_5d_direction(
    model: Any,
    latest_features: pd.DataFrame,
    feature_cols: list[str] | None = None,
    positive_threshold: float = 0.5,
) -> dict:
    """Predict whether next 5-day return is positive.

    Args:
        model: Trained classifier that supports predict/predict_proba.
        latest_features: DataFrame containing at least one row of feature columns.
        feature_cols: Optional override for model feature columns.
        positive_threshold: Probability cutoff for positive class.

    Returns:
        User-friendly prediction payload.
    """
    if model is None:
        raise PredictionError("Model is None. Train or load a model first.")

    if latest_features is None or latest_features.empty:
        raise PredictionError("latest_features is empty.")

    if not 0 <= positive_threshold <= 1:
        raise PredictionError("positive_threshold must be between 0 and 1.")

    feature_cols = feature_cols or DEFAULT_FEATURE_COLS
    missing = [col for col in feature_cols if col not in latest_features.columns]
    if missing:
        raise PredictionError(f"Missing feature columns for prediction: {missing}")

    x_latest = latest_features[feature_cols].tail(1)

    confidence = None
    probability_positive = None

    if hasattr(model, "predict_proba"):
        probability_positive = float(model.predict_proba(x_latest)[0][1])
        pred_value = 1 if probability_positive >= positive_threshold else 0
        confidence = probability_positive if pred_value == 1 else (1 - probability_positive)
    else:
        pred_value = int(model.predict(x_latest)[0])

    pred_label = "Positive" if pred_value == 1 else "Negative"

    return {
        "prediction_label": pred_label,
        "prediction_value": pred_value,
        "confidence": confidence,
        "probability_positive": probability_positive,
        "threshold_used": positive_threshold,
    }
