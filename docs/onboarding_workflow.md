# Onboarding: Project Workflow (MVP v1)

This document gives a fast, end-to-end view of how the project works so a data scientist can ramp up quickly.

## 1) What This App Does

The app predicts whether the **next 5-day return** for a selected symbol is positive, and monitors recent market behavior.

Current modeling policy:
- per-symbol models
- trailing 5-year training window (fallback to all available if shorter)
- quarterly retrain snapshots
- frozen in-quarter model and threshold
- fixed classification threshold = `0.5`
- optional exponential recency weighting

## 2) End-to-End Workflow (Step-by-Step)

1. User selects symbol and runtime options in Streamlit (`AAPL`, `GOLD`, `SILVER`, `XAU`, `XAG`).
2. App fetches price history from Alpha Vantage (equity endpoint or metal endpoint), with optional local cache usage.
3. Data pipeline validates and standardizes OHLCV-like fields. Canonical `close` uses adjusted close when available.
4. Feature pipeline generates time-series features (returns, MA levels, volatility, drawdown, trend, volume proxies).
5. Target pipeline builds `target_next_5d_positive` from forward 5-day return.
6. Model-ready frame is built with `date + feature columns + target`.
7. Quarterly schedule is generated from available dates (`quarter_id`, retrain/deploy boundaries).
8. For each quarter, training rows are selected from trailing 5 years strictly before retrain date (no leakage).
9. Logistic regression baseline is trained per quarter snapshot (with optional recency sample weights).
10. Snapshot artifact + metadata are saved in `outputs/models/` and registry CSV.
11. For inference, app resolves the latest eligible snapshot as-of prediction date and scores probability/class.
12. Forward evaluation is computed only on matured predictions (where realized target becomes available).
13. Dashboard shows chart, monitoring status, prediction, quarterly diagnostics, forward metrics, and feature importance.
14. User feedback is validated and appended to `data/feedback_log.csv`.

## 3) Flow Diagram

```mermaid
flowchart TD
    A[Streamlit Inputs\nsymbol, cache, weighting] --> B[Fetch Data\nAlpha Vantage + Cache]
    B --> C[Clean & Validate OHLCV\ncanonical close]
    C --> D[Build Features\n+ 5d Forward Target]
    D --> E[Model-Ready Frame]

    E --> F[Build Quarter Schedule]
    F --> G[Select 5Y Train Window\nbefore each retrain date]
    G --> H[Train Logistic Model\noptional recency weights]
    H --> I[Save Snapshot + Registry\nper symbol per quarter]

    E --> J[Resolve Latest Snapshot\nas-of prediction date]
    I --> J
    J --> K[Predict Probability + Label\nthreshold=0.5]

    E --> L[Generate Daily Predictions]
    I --> L
    L --> M[Backfill Realized Outcomes\nwhen t+5 available]
    M --> N[Forward Performance by Quarter\naccuracy/precision/recall/f1]

    K --> O[Dashboard Display\nsignal + diagnostics]
    N --> O
    C --> P[Monitoring Blocks\ntrend/volatility]
    P --> O
    O --> Q[User Feedback -> CSV]
```

## 4) Key Modules (Where to Look)

- `app/streamlit_app.py`: UI orchestration and end-to-end app flow
- `src/data.py`: ingestion, endpoint handling, cache, cleaning/validation
- `src/features.py`: feature engineering + target generation
- `src/model.py`: quarterly training, snapshot registry, inference resolver, forward evaluation
- `src/predict.py`: single-latest prediction helper
- `src/monitoring.py`: trend/volatility status logic
- `src/feedback.py`: feedback validation + CSV persistence
- `tests/test_core.py`: unit/integration sanity coverage for core pipeline

## 5) Typical Runtime Sequence in App

1. Load chart-size data (`compact/full`) and full history for modeling.
2. Build full model-ready frame from full history.
3. Train/save quarterly snapshots for selected symbol.
4. Resolve latest snapshot and run current prediction.
5. Build forward-performance tables from daily predictions + matured outcomes.
6. Render UI (overview + model details + feedback).

## 6) Notes for Data Scientists

- The framework currently prioritizes a transparent baseline over aggressive tuning.
- Threshold tuning via validation/OOT split is intentionally not active in current policy.
- Metals endpoint is close-only; OHLC compatibility fields are mirrored for shared pipeline.
- Forward metrics should be interpreted only from matured rows (`outcome_available = True`).
