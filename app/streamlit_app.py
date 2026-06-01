"""Streamlit app for Stock Behavior Monitoring App."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make `src` importable when running `streamlit run app/streamlit_app.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data import DataPipelineError, fetch_stock_data
from src.config import load_settings
from src.features import FeatureEngineeringError
from src.feedback import FeedbackError, save_feedback
from src.model import (
    DEFAULT_FIXED_CLASSIFICATION_THRESHOLD,
    DEFAULT_RECENCY_HALF_LIFE_ROWS,
    build_forward_performance_table,
    build_model_ready_frame,
    backfill_realized_outcomes,
    generate_daily_prediction_table,
    resolve_latest_model_snapshot_asof,
    train_and_save_quarterly_models_for_symbol,
)
from src.monitoring import MonitoringError, recent_trend_status, volatility_status
from src.predict import PredictionError, predict_next_5d_direction


METAL_SYMBOLS = {"GOLD", "SILVER", "XAU", "XAG"}


def _render_error(stage: str, exc: Exception) -> None:
    st.error(f"{stage} failed")
    st.caption(str(exc))
    st.info(
        "Try this: verify ticker symbol, refresh cache, or switch chart history size. "
        "If issue persists, rerun after a few seconds in case of API/rate limits."
    )


def _build_chart_frame(price_df: pd.DataFrame) -> pd.DataFrame:
    chart_df = price_df[["date", "close"]].copy()
    chart_df["ma_20"] = chart_df["close"].rolling(20).mean()
    chart_df["ma_50"] = chart_df["close"].rolling(50).mean()
    return chart_df.set_index("date")


def _feature_importance_from_model(model, feature_names: list[str]) -> pd.DataFrame:
    if not hasattr(model, "coef_"):
        return pd.DataFrame(columns=["feature", "coefficient", "importance"])

    coefs = model.coef_
    if coefs is None or len(coefs) == 0:
        return pd.DataFrame(columns=["feature", "coefficient", "importance"])

    coef_vec = coefs[0]
    if len(coef_vec) != len(feature_names):
        return pd.DataFrame(columns=["feature", "coefficient", "importance"])

    fi = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coef_vec,
            "importance": abs(coef_vec),
        }
    ).sort_values("importance", ascending=False)
    return fi


def main() -> None:
    cfg = load_settings("config/settings.yml")
    v1_threshold = float(cfg["model"]["fixed_threshold"])
    v1_half_life = int(cfg["model"]["recency_weighting"]["half_life_rows"])

    st.set_page_config(page_title="Stock Behavior Monitoring App", layout="wide")
    st.title("Stock Behavior Monitoring App")
    st.caption(
        "Current policy: per-symbol 5Y trailing training, quarterly retrain, "
        f"fixed threshold {v1_threshold:.2f} (from config/settings.yml)."
    )

    with st.sidebar:
        st.header("Inputs")
        ticker = st.selectbox(
            "Ticker / Symbol",
            options=["AAPL", "GOLD", "SILVER", "XAU", "XAG"],
            index=0,
            help="Select one of the currently supported symbols.",
        )
        outputsize = st.selectbox("History Size (Chart)", options=["compact", "full"], index=0)
        use_cache = st.checkbox("Use Local Cache", value=True)
        save_cache = st.checkbox("Save to Local Cache", value=True)
        use_recency_weighting = st.checkbox("Use Exponential Decay Weights", value=True)
        half_life_rows = st.slider(
            "Half-Life (rows)",
            min_value=30,
            max_value=1000,
            value=v1_half_life if v1_half_life >= 30 else DEFAULT_RECENCY_HALF_LIFE_ROWS,
            step=10,
            disabled=not use_recency_weighting,
        )

    if not ticker:
        st.warning("Enter a ticker (example: AAPL) to run the dashboard.")
        return

    try:
        price_df = fetch_stock_data(
            ticker=ticker,
            outputsize=outputsize,
            use_cache=use_cache,
            save_cache=save_cache,
        )
        full_price_df = fetch_stock_data(
            ticker=ticker,
            outputsize="full",
            use_cache=True,
            save_cache=True,
        )
        full_model_df = build_model_ready_frame(full_price_df)
    except (DataPipelineError, FeatureEngineeringError) as exc:
        _render_error("Data/feature pipeline", exc)
        return

    try:
        snapshot_registry = train_and_save_quarterly_models_for_symbol(
            full_model_df,
            symbol=ticker,
            use_recency_weighting=use_recency_weighting,
            half_life_rows=half_life_rows,
        )
        latest_pred_date = pd.to_datetime(full_model_df["date"]).max()
        latest_snapshot = resolve_latest_model_snapshot_asof(
            symbol=ticker,
            as_of_date=latest_pred_date,
        )
        model = latest_snapshot["model"]
    except Exception as exc:  # noqa: BLE001
        _render_error("Quarterly model snapshot pipeline", exc)
        return

    try:
        pred_model_df = build_model_ready_frame(price_df)
    except FeatureEngineeringError as exc:
        _render_error("Prediction feature pipeline", exc)
        return

    st.subheader("Price Trend")
    chart_df = _build_chart_frame(price_df)
    st.line_chart(chart_df[["close", "ma_20", "ma_50"]])
    st.caption(
        f"Using adjusted close as canonical close | rows={len(price_df)} | "
        f"range: {price_df['date'].min().date()} to {price_df['date'].max().date()}"
    )
    if ticker in METAL_SYMBOLS:
        st.caption(
            "Note: gold/silver history API provides close-only prices; "
            "open/high/low are mirrored from close for pipeline compatibility."
        )

    overview_tab, model_tab = st.tabs(["Overview", "Model Details"])

    with overview_tab:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Recent Trend")
            try:
                st.metric("Status", recent_trend_status(price_df))
            except MonitoringError as exc:
                st.metric("Status", "Unavailable")
                st.caption(str(exc))

        with col2:
            st.subheader("Volatility")
            try:
                st.metric("Status", volatility_status(price_df))
            except MonitoringError as exc:
                st.metric("Status", "Unavailable")
                st.caption(str(exc))

        with col3:
            st.subheader("Next 5-Day Signal")
            try:
                pred = predict_next_5d_direction(
                    model=model,
                    latest_features=pred_model_df,
                    positive_threshold=DEFAULT_FIXED_CLASSIFICATION_THRESHOLD,
                )
                label = pred["prediction_label"]
                conf = pred["confidence"]
                prob = pred["probability_positive"]
                st.metric("Direction", label)
                st.caption(f"P(Positive): {prob:.2%}" if prob is not None else "P(Positive): N/A")
                st.caption(f"Confidence: {conf:.2%}" if conf is not None else "Confidence: N/A")
                st.caption(f"Threshold used: {DEFAULT_FIXED_CLASSIFICATION_THRESHOLD:.3f} (fixed policy)")
            except PredictionError as exc:
                st.metric("Direction", "Unavailable")
                st.caption(str(exc))

        st.subheader("Recent Trend Output Guide")
        st.caption("Recent trend compares latest close vs 20-day moving average with a +/-1% sideways band.")
        trend_guide = pd.DataFrame(
            [
                {
                    "Output": "Uptrend",
                    "Meaning": "Latest close is more than 1% above the 20-day moving average.",
                },
                {
                    "Output": "Downtrend",
                    "Meaning": "Latest close is more than 1% below the 20-day moving average.",
                },
                {
                    "Output": "Sideways",
                    "Meaning": "Latest close is within +/-1% of the 20-day moving average.",
                },
                {
                    "Output": "Not enough data",
                    "Meaning": "Fewer than ~20 usable rows are available for the trend calculation.",
                },
                {
                    "Output": "Unavailable",
                    "Meaning": "Input data is invalid or missing required fields.",
                },
            ]
        )
        st.dataframe(trend_guide, use_container_width=True, hide_index=True)

    with model_tab:
        st.subheader("Quarterly Snapshot Diagnostics")
        st.caption("No validation/OOT split tuning. Evaluation uses forward realized outcomes only.")

        snapshot_registry_sorted = snapshot_registry.sort_values("retrain_date", ascending=False).reset_index(
            drop=True
        )
        snapshot_registry_latest5 = snapshot_registry_sorted.head(5)

        st.dataframe(
            snapshot_registry_latest5[
                [
                    "quarter_id",
                    "retrain_date",
                    "deploy_start",
                    "deploy_end",
                    "train_start",
                    "train_end",
                    "train_rows",
                    "use_recency_weighting",
                    "half_life_rows",
                    "weight_min",
                    "weight_max",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        try:
            pred_table = generate_daily_prediction_table(full_model_df, symbol=ticker)
            realized_table = backfill_realized_outcomes(pred_table, full_model_df)
            forward_perf = build_forward_performance_table(realized_table)
        except Exception as exc:  # noqa: BLE001
            _render_error("Forward evaluation pipeline", exc)
            return

        matured_rows = int(realized_table["outcome_available"].sum())
        total_rows = int(len(realized_table))
        st.caption(
            f"Forward-eval coverage: matured={matured_rows} / total_predictions={total_rows} | "
            f"fixed threshold={DEFAULT_FIXED_CLASSIFICATION_THRESHOLD:.3f}"
        )

        st.subheader("Forward Performance by Model Quarter")
        forward_perf_sorted = forward_perf.sort_values("model_quarter_id", ascending=False).reset_index(drop=True)
        forward_perf_latest5 = forward_perf_sorted.head(5)
        st.dataframe(
            forward_perf_latest5.assign(
                positive_rate=lambda d: (d["positive_rate"] * 100).round(2),
                accuracy=lambda d: d["accuracy"].round(4),
                precision=lambda d: d["precision"].round(4),
                recall=lambda d: d["recall"].round(4),
                f1=lambda d: d["f1"].round(4),
            ),
            use_container_width=True,
            hide_index=True,
        )

        latest_snapshot_row = snapshot_registry_sorted.iloc[0]
        st.caption(
            f"Latest active snapshot: quarter={latest_snapshot_row['quarter_id']} | "
            f"retrain_date={latest_snapshot_row['retrain_date']} | "
            f"deploy={latest_snapshot_row['deploy_start']} to {latest_snapshot_row['deploy_end']}"
        )

        st.subheader("Feature Importance (Latest Active Snapshot)")
        feature_cols = latest_snapshot.get("feature_cols", [])
        fi_df = _feature_importance_from_model(model, feature_cols)
        if fi_df.empty:
            st.caption("Feature importance unavailable for this model type.")
        else:
            st.bar_chart(fi_df.set_index("feature")["importance"])
            st.dataframe(
                fi_df[["feature", "coefficient", "importance"]].round(4),
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Importance uses absolute logistic coefficients; coefficient sign indicates direction.")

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
