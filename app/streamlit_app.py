"""Streamlit app skeleton for Stock Behavior Monitoring App.

This is a layout-first MVP file with placeholder sections.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Make `src` importable when running `streamlit run app/streamlit_app.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.feedback import save_feedback
from src.monitoring import recent_trend_status, volatility_status


def _placeholder_price_data() -> pd.DataFrame:
    """Generate placeholder price data for the chart section."""
    dates = pd.date_range(end=pd.Timestamp.today(), periods=60)
    values = 100 + np.cumsum(np.random.normal(0, 1, size=60))
    return pd.DataFrame({"date": dates, "close": values})


def main() -> None:
    """Render app layout and placeholder sections."""
    st.set_page_config(page_title="Stock Behavior Monitoring App", layout="wide")

    st.title("Stock Behavior Monitoring App")
    st.caption("MVP v1 skeleton: layout and module structure only")

    with st.sidebar:
        st.header("Inputs")
        ticker = st.text_input("Ticker", value="AAPL").strip().upper()

        # Optional key visibility to remind where config will live.
        api_key_set = bool(os.getenv("ALPHAVANTAGE_API_KEY"))
        st.write(f"Alpha Vantage API key detected: {'Yes' if api_key_set else 'No'}")

        st.info("TODO: wire real fetch from Alpha Vantage in src/data.py")

    st.subheader("Price Trend")
    chart_df = _placeholder_price_data()
    st.line_chart(chart_df.set_index("date")["close"])

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Recent Trend Status")
        # TODO: replace placeholder input with cleaned real data.
        st.metric("Status", recent_trend_status(chart_df))

    with col2:
        st.subheader("Volatility Status")
        # TODO: replace placeholder input with cleaned real data.
        st.metric("Status", volatility_status(chart_df))

    with col3:
        st.subheader("Model Prediction")
        st.metric("Next 5-day Direction", "Placeholder")
        st.caption("TODO: connect trained model inference from src/predict.py")

    st.divider()
    st.subheader("Feedback")
    feedback_text = st.text_area("Share feedback about this prediction/dashboard")
    rating = st.slider("Rating", min_value=1, max_value=5, value=3)

    if st.button("Save Feedback"):
        if feedback_text.strip():
            path = save_feedback(ticker=ticker, feedback_text=feedback_text.strip(), rating=rating)
            st.success(f"Feedback saved to: {path}")
        else:
            st.warning("Please enter feedback text before saving.")

    st.caption("TODO: add model training/evaluation summaries in later phases")


if __name__ == "__main__":
    main()
