"""Prediction/inference helpers.

This module will provide a simple interface for making latest predictions.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def predict_next_5d_direction(model: Any, latest_features: pd.DataFrame) -> dict:
    """Predict whether next 5-day return is positive.

    TODO:
    - Validate that model is trained and features are present.
    - Run `model.predict` and optional probability.
    - Return user-friendly prediction payload.
    """
    return {
        "prediction_label": "Placeholder",
        "prediction_value": None,
        "confidence": None,
    }
