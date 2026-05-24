"""Streamlit app for Stock Behavior Monitoring App.

Phase 4+ implementation:
- real data fetch and chart
- monitoring status cards
- model inference card
- precision-recall curve + threshold tuning for F1
- recency-decay weighted training
- local feedback capture
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import f1_score, precision_recall_curve

# Make `src` importable when running `streamlit run app/streamlit_app.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data import DataPipelineError, fetch_stock_data
from src.features import FeatureEngineeringError, build_features_and_target
from src.feedback import FeedbackError, save_feedback
from src.model import ModelPipelineError, evaluate_model, save_model, train_baseline_model
from src.monitoring import MonitoringError, recent_trend_status, volatility_status
from src.predict import PredictionError, predict_next_5d_direction


def _best_f1_threshold(y_true: pd.Series, y_prob: pd.Series) -> tuple[float, float, pd.DataFrame]:
    """Find threshold with best F1 using precision-recall curve points."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

    pr_table = pd.DataFrame(
        {
            "threshold": thresholds,
            "precision": precision[:-1],
            "recall": recall[:-1],
        }
    )

    pr_table["f1"] = (
        2 * pr_table["precision"] * pr_table["recall"]
    ) / (pr_table["precision"] + pr_table["recall"])
    pr_table["f1"] = pr_table["f1"].fillna(0.0)

    best_row = pr_table.loc[pr_table["f1"].idxmax()]
    best_threshold = float(best_row["threshold"])
    best_f1 = float(best_row["f1"])

    return best_threshold, best_f1, pr_table


def _render_error(stage: str, exc: Exception) -> None:
    """Render user-friendly actionable error messages."""
    st.error(f"{stage} failed")
    st.caption(str(exc))
    st.info(
        "Try this: verify ticker symbol, refresh cache, or switch chart history size. "
        "If issue persists, rerun after a few seconds in case of API/rate limits."
    )


def _build_chart_frame(price_df: pd.DataFrame) -> pd.DataFrame:
    """Build a small chart dataset with moving average context."""
    chart_df = price_df[["date", "close"]].copy()
    chart_df["ma_20"] = chart_df["close"].rolling(20).mean()
    chart_df["ma_50"] = chart_df["close"].rolling(50).mean()
    return chart_df.set_index("date")


def main() -> None:
    """Render app layout and core flows."""
    st.set_page_config(page_title="Stock Behavior Monitoring App", layout="wide")

    st.title("Stock Behavior Monitoring App")
    st.caption("MVP v1: adjusted-close pipeline, recency-weighted baseline model, and monitoring dashboard")
    st.caption("Supported symbols include equities (e.g., AAPL) and metals (GOLD/SILVER or XAU/XAG).")

    with st.sidebar:
        st.header("Inputs")
        ticker = st.text_input("Ticker / Symbol", value="AAPL", help="Examples: AAPL, GOLD, SILVER, XAU, XAG").strip().upper()
        outputsize = st.selectbox("History Size (Chart)", options=["compact", "full"], index=0)
        use_cache = st.checkbox("Use Local Cache", value=True)
        save_cache = st.checkbox("Save to Local Cache", value=True)

        st.header("Recency Weighting")
        use_recency_weighting = st.checkbox("Use Exponential Decay Weights", value=True)
        half_life_rows = st.slider(
            "Half-Life (rows)",
            min_value=30,
            max_value=1000,
            value=252,
            step=10,
            disabled=not use_recency_weighting,
        )

    if not ticker:
        st.warning("Enter a ticker (example: AAPL) to run the dashboard.")
        return

    try:
        # Display dataset (driven by user-selected history size).
        price_df = fetch_stock_data(
            ticker=ticker,
            outputsize=outputsize,
            use_cache=use_cache,
            save_cache=save_cache,
        )
    except DataPipelineError as exc:
        _render_error("Data fetch", exc)
        return

    try:
        # Model training/evaluation dataset (always full-history for stable model behavior).
        full_price_df = fetch_stock_data(
            ticker=ticker,
            outputsize="full",
            use_cache=True,
            save_cache=True,
        )
        full_model_df = build_features_and_target(full_price_df)

        bundle = train_baseline_model(
            full_model_df,
            test_size=0.2,
            use_recency_weighting=use_recency_weighting,
            half_life_rows=half_life_rows,
        )
        model = bundle["model"]
        metrics = evaluate_model(model, bundle["x_test"], bundle["y_test"])

        # Persist updated model artifact for this ticker.
        model_path = save_model(model, ticker=ticker)
    except (DataPipelineError, FeatureEngineeringError, ModelPipelineError) as exc:
        _render_error("Model pipeline", exc)
        return

    try:
        pred_model_df = build_features_and_target(price_df)
    except FeatureEngineeringError as exc:
        _render_error("Prediction feature pipeline", exc)
        return

    if not hasattr(model, "predict_proba"):
        _render_error("Model inference", RuntimeError("Model does not support probability prediction."))
        return

    y_prob = model.predict_proba(bundle["x_test"])[:, 1]
    best_threshold, best_f1, pr_table = _best_f1_threshold(bundle["y_test"], y_prob)

    with st.sidebar:
        st.header("Threshold")
        threshold = st.slider(
            "Positive Class Threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(round(best_threshold, 3)),
            step=0.001,
        )
        st.caption(f"Best F1 threshold (holdout): {best_threshold:.3f}")
        st.caption(f"Best holdout F1: {best_f1:.3f}")

    st.subheader("Price Trend")
    chart_df = _build_chart_frame(price_df)
    st.line_chart(chart_df[["close", "ma_20", "ma_50"]])
    st.caption(
        f"Using adjusted close as canonical close | rows={len(price_df)} | "
        f"range: {price_df['date'].min().date()} to {price_df['date'].max().date()}"
    )
    if ticker in {"GOLD", "SILVER", "XAU", "XAG"}:
        st.caption("Note: gold/silver history API provides close-only prices; open/high/low are mirrored from close for pipeline compatibility.")

    overview_tab, model_tab = st.tabs(["Overview", "Model Details"])

    with overview_tab:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Recent Trend")
            try:
                trend = recent_trend_status(price_df)
                st.metric("Status", trend)
            except MonitoringError as exc:
                st.metric("Status", "Unavailable")
                st.caption(str(exc))

        with col2:
            st.subheader("Volatility")
            try:
                vol = volatility_status(price_df)
                st.metric("Status", vol)
            except MonitoringError as exc:
                st.metric("Status", "Unavailable")
                st.caption(str(exc))

        with col3:
            st.subheader("Next 5-Day Signal")
            try:
                pred = predict_next_5d_direction(
                    model=model,
                    latest_features=pred_model_df,
                    positive_threshold=threshold,
                )
                label = pred["prediction_label"]
                conf = pred["confidence"]
                prob = pred["probability_positive"]
                conf_text = f"{conf:.2%}" if conf is not None else "N/A"
                prob_text = f"{prob:.2%}" if prob is not None else "N/A"
                st.metric("Direction", label)
                st.caption(f"P(Positive): {prob_text}")
                st.caption(f"Confidence: {conf_text}")
                st.caption(f"Threshold used: {threshold:.3f}")
            except PredictionError as exc:
                st.metric("Direction", "Unavailable")
                st.caption(str(exc))

    with model_tab:
        st.subheader("Model Snapshot")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        m2.metric("Precision", f"{metrics['precision']:.3f}")
        m3.metric("Recall", f"{metrics['recall']:.3f}")

        y_pred_at_best = (y_prob >= best_threshold).astype(int)
        holdout_f1 = f1_score(bundle["y_test"], y_pred_at_best, zero_division=0)
        m4.metric("F1 @ Best Threshold", f"{holdout_f1:.3f}")

        train_rows = len(bundle["x_train"])
        test_rows = len(bundle["x_test"])
        split_idx = train_rows

        train_df = bundle["clean_df"]
        train_start = train_df.iloc[0]["date"]
        train_end = train_df.iloc[train_rows - 1]["date"]
        holdout_start = train_df.iloc[split_idx]["date"]
        holdout_end = train_df.iloc[-1]["date"]

        st.caption(
            f"Training data: full history for {ticker} | total={len(train_df)} | "
            f"train={train_rows} | holdout={test_rows}"
        )
        st.caption(
            f"Train period: {pd.to_datetime(train_start).date()} to {pd.to_datetime(train_end).date()} | "
            f"Holdout period: {pd.to_datetime(holdout_start).date()} to {pd.to_datetime(holdout_end).date()}"
        )

        if bundle["use_recency_weighting"] and bundle["sample_weight_train"] is not None:
            w = bundle["sample_weight_train"]
            st.caption(
                f"Recency weighting: ON (half-life={bundle['half_life_rows']} rows) | "
                f"train weight min={w.min():.4f}, median={pd.Series(w).median():.4f}, max={w.max():.4f}"
            )
        else:
            st.caption("Recency weighting: OFF (all training rows weight=1)")

        st.caption(f"Model artifact updated: {model_path}")

        st.subheader("Precision-Recall Curve (Holdout)")
        pr_plot = pr_table[["recall", "precision"]].sort_values("recall")
        st.line_chart(pr_plot.set_index("recall")["precision"])
        st.caption("X-axis: recall, Y-axis: precision")

    st.divider()
    st.subheader("Feedback")
    st.caption("Tell us whether the signal was useful. Feedback is saved locally to CSV.")
    with st.form("feedback_form", clear_on_submit=True):
        feedback_text = st.text_area("Share feedback about this prediction/dashboard")
        rating = st.slider("Rating", min_value=1, max_value=5, value=3)
        submitted = st.form_submit_button("Save Feedback")

        if submitted:
            try:
                path = save_feedback(ticker=ticker, feedback_text=feedback_text, rating=rating)
                st.success(f"Feedback saved to: {path}")
            except FeedbackError as exc:
                st.warning(str(exc))


if __name__ == "__main__":
    main()
