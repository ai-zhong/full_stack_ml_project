# TASKS: MVP Build Checklist

## Phase 0: Scaffold (Done)
- [x] Create folders and placeholder modules
- [x] Create runnable Streamlit layout
- [x] Add docs and requirements

## Phase 1: Data Pipeline
- [x] Implement Alpha Vantage client in `src/data.py`
- [x] Add API key loading from environment variable
- [x] Implement OHLCV cleaning/validation
- [x] Add simple local CSV cache (optional)

## Phase 2: Features
- [x] Implement baseline time-series features in `src/features.py`
- [x] Handle NaN rows introduced by rolling windows
- [x] Define target: next 5-day return positive/negative

## Phase 3: Modeling
- [x] Implement train/evaluate split strategy
- [x] Train baseline classifier in `src/model.py`
- [x] Save/load model artifact (simple file-based)
- [x] Add ticker-specific model artifact naming
- [x] Add recency-decay sample weighting for long-history training
- [x] Add configurable half-life parameter for decay weighting
- [x] Compare weighted vs unweighted holdout performance
- [x] Add PR-curve diagnostics for holdout set
- [x] Tune classification threshold using best F1 on holdout set
- [x] Surface training period and holdout period in model snapshot

## Phase 4: Prediction + Monitoring
- [x] Implement inference flow in `src/predict.py`
- [x] Implement trend/volatility status in `src/monitoring.py`
- [x] Connect outputs to Streamlit dashboard cards

## Phase 5: Feedback
- [x] Implement local feedback append in `src/feedback.py`
- [x] Add basic validation and timestamping

## Phase 6: Polish
- [x] Improve charts and UI copy
- [x] Add error handling and user-friendly messages
- [x] Add lightweight tests for core functions
