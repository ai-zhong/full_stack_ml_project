# PROJECT_SPEC: Stock Behavior Monitoring App (MVP v1)

## 1) Objective
Build a full-stack ML app that helps monitor short-term market behavior and predicts whether the next 5-day return is positive.

## 2) Scope (Implemented MVP + Improvement Roadmap)
The current project includes a functional MVP baseline with end-to-end flow:
- data ingestion from Alpha Vantage
- data cleaning/validation
- baseline feature engineering
- baseline model training and inference
- Streamlit dashboard visualization and monitoring
- local feedback persistence

The project also tracks review-driven improvements in `TASKS.md` for incremental iteration (no full rewrite required).

## 3) End-to-End Flow
1. User enters ticker/symbol in Streamlit.
2. App fetches historical data from Alpha Vantage (equity or gold/silver endpoint).
3. Data is cleaned and standardized to canonical `close` (adjusted close for equities).
4. Baseline time-series features and target are generated.
5. Baseline classifier trains and predicts next 5-day direction.
6. Dashboard displays trend chart, status blocks, prediction, diagnostics, and feedback UI.
7. Feedback is saved locally in structured CSV format.

## 4) Evaluation Protocol (Policy Direction)
Current baseline uses chronological holdout diagnostics.

Planned upgrade (agreed policy):
- use chronological `train/validation/OOT` split (`70/15/15`)
- tune threshold and related decisions on `validation` only
- reserve `OOT` strictly for final performance comparison

This policy is intended to avoid OOT leakage into model-selection decisions.

## 5) Metals-Specific Data + Modeling Notes
Alpha Vantage metals history endpoint differs from equity endpoint:
- gold/silver API returns close-only daily prices (`price`)
- pipeline maps this into OHLC-compatible structure for shared downstream processing

Balancing objective for metals (next iteration):
- threshold strategy should prioritize recall floor first (target recall >= 0.70),
- then maximize precision subject to that recall floor.

## 6) Non-Functional Requirements
- beginner-friendly code organization
- clear module boundaries and readable docstrings
- lightweight dependencies and local reproducibility
- practical diagnostics in dashboard for model behavior review

## 7) Out of Scope (Current)
- advanced model families and large-scale hyperparameter search
- production deployment/infrastructure hardening
- external data warehouse or cloud database
- auth/permission systems
