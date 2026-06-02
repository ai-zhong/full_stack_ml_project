# Stock Behavior Monitoring App (MVP v1 + V2 Workflow Plan)

A Streamlit-based machine learning portfolio project for monitoring short-horizon market behavior and generating baseline predictive signals.

## Current State

This repository currently includes a working MVP v1 baseline with:
- multi-asset ingestion from Alpha Vantage:
  - equities (example: `AAPL`)
  - metals (`GOLD`, `SILVER`, `XAU`, `XAG`)
- adjusted-close canonicalization (`close` standardized to adjusted close)
- baseline time-series features and binary target construction
- recency-weighted logistic regression baseline model
- quarterly model snapshot pipeline and as-of model resolver
- Streamlit dashboard with:
  - input controls and trend chart
  - monitoring status blocks
  - threshold-aware prediction output
  - diagnostics and feature importance display
  - local feedback capture to CSV

## V2 Workflow Direction (Planned)

V2 moves from per-symbol modeling to a group-ticker portfolio workflow:
- train one pooled model across a selected ticker group
- produce weekly adjusted portfolio weights from model scores
- evaluate against a passive equal-weight benchmark of the same ticker universe

Locked vanilla V2 assumptions:
- rebalance cadence: weekly
- benchmark: equal-weight same-universe portfolio
- weight construction: tilt from equal weight
- constraints: long-only, per-ticker weight bounds `5%` to `25%`, total weight = `100%`

Validation requirement for V2:
- outperformance claims require a cost-adjusted, strict no-leakage backtest

Detailed V2 checklist is tracked in `TASKS_v2.md`.
Next-iteration signal-alignment roadmap is tracked in `TASKS_v3_signal_alignment.md`.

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
├── TASKS_v1.md
├── TASKS_v2.md
├── TASKS_v3_signal_alignment.md
├── requirements.txt
└── .gitignore
```

## Modeling Policy (Current v1)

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
