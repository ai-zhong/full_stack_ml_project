"""Model training and evaluation utilities.

This module will hold a simple baseline classifier workflow.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def train_baseline_model(df: pd.DataFrame) -> Any:
    """Train a baseline model.

    TODO:
    - Select feature columns and target column.
    - Split train/test using a time-aware strategy.
    - Train a simple baseline classifier (e.g., logistic regression).
    - Return trained model object.
    """
    # Placeholder model object.
    model = None
    return model


def evaluate_model(model: Any, df: pd.DataFrame) -> dict:
    """Evaluate baseline model performance.

    TODO:
    - Generate predictions on holdout data.
    - Compute basic metrics (accuracy, precision, recall).
    - Return a small metrics dictionary.
    """
    return {
        "accuracy": None,
        "precision": None,
        "recall": None,
    }
