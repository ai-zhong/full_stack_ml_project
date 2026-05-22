# PROJECT_SPEC: Stock Behavior Monitoring App (MVP v1)

## 1) Objective
Build a simple full-stack ML app that helps monitor short-term stock behavior and gives a baseline prediction for whether the next 5-day return is positive.

## 2) MVP Scope (Current Phase)
This phase is scaffolding only:
- project layout
- placeholder modules
- runnable Streamlit UI layout
- docs + task list

## 3) Planned End-to-End Flow
1. User enters ticker in Streamlit.
2. App fetches historical OHLCV from Alpha Vantage.
3. Data is cleaned and validated.
4. Time-series features are generated.
5. Baseline model predicts if next 5-day return > 0.
6. Dashboard displays charts and status blocks.
7. User feedback is saved locally.

## 4) Functional Requirements (Future Implementation)
- Data fetch from Alpha Vantage API.
- OHLCV validation checks (nulls, duplicates, date order, numeric columns).
- Baseline features (returns, moving averages, rolling volatility).
- Baseline binary classifier.
- Prediction output and confidence placeholder.
- Monitoring signals:
  - recent trend status
  - volatility status
- Feedback capture with local persistence.

## 5) Non-Functional Requirements
- beginner-friendly code
- clear module boundaries
- minimal dependencies
- easy local run with Streamlit

## 6) Out of Scope for v1 Skeleton
- advanced feature sets
- hyperparameter tuning
- production deployment
- cloud database
- authentication/authorization
