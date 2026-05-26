# Stock Behavior Monitoring App (MVP v1)

A Streamlit-based machine learning portfolio project for monitoring short-horizon market behavior and generating a baseline direction signal for the next 5-day return.

## Current State

This repository currently includes a working MVP baseline with:
- multi-asset ingestion from Alpha Vantage:
  - equities (example: `AAPL`)
  - metals (`GOLD`, `SILVER`, `XAU`, `XAG`)
- adjusted-close canonicalization (`close` standardized to adjusted close)
- baseline time-series features and binary target construction
- recency-weighted logistic regression baseline model
- model artifact save/load by ticker/symbol
- Streamlit dashboard with:
  - input controls and trend chart
  - monitoring status blocks
  - threshold-aware prediction output
  - PR diagnostics and feature importance display
  - local feedback capture to CSV

## Quick Start

```bash
conda activate ticker_ead_py311
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

If the environment does not exist yet:

```bash
conda create -y -n ticker_ead_py311 python=3.11
conda activate ticker_ead_py311
pip install -r requirements.txt scikit-learn==1.8.0
```

## Project Structure

```text
.
├── app/
│   └── streamlit_app.py
├── src/
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   ├── predict.py
│   ├── monitoring.py
│   └── feedback.py
├── tests/
│   └── test_core.py
├── data/                 # local caches + feedback CSV
├── outputs/              # model artifacts + plots
├── logs/
├── README.md
├── PROJECT_SPEC.md
├── TASKS.md
├── requirements.txt
└── .gitignore
```

## Modeling Policy (Current Target)

- modeling scope: per-symbol
- target: next 5-day return direction (positive vs negative)
- training lookback: trailing 5 years (fallback to all available if <5 years)
- retrain cadence: quarterly
- in-quarter behavior: freeze model and threshold until next quarter
- threshold policy: fixed `0.5` (no validation split for threshold tuning in current design)
- recency policy: time-based decay weighting enabled, configurable half-life

## Notes

- API key is loaded from local secrets file (`data/loader/secrete_api.py`) and should stay gitignored.
- For gold/silver history endpoint, source data is close-only; OHLC compatibility fields are mirrored for pipeline consistency.
