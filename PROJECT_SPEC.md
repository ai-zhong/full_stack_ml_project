# PROJECT_SPEC: Stock Behavior Monitoring App (MVP v1 + V2 Portfolio Workflow)

## 1) Objective
Build a full-stack ML app that helps monitor short-term market behavior and supports portfolio decisions over a selected ticker group.

- v1 objective: predict whether the next 5-day return is positive for a single symbol.
- v2 objective: train one pooled model for a selected ticker group and suggest adjusted portfolio weights.

## 2) Scope (Implemented MVP + V2 Roadmap)
The current project includes a functional MVP v1 baseline with end-to-end flow:
- data ingestion from Alpha Vantage
- data cleaning/validation
- baseline feature engineering
- baseline model training and inference
- Streamlit dashboard visualization and monitoring
- local feedback persistence

V2 roadmap extends the system from per-symbol prediction to a portfolio workflow:
- pooled model training across selected tickers
- weekly constrained weight suggestions
- benchmark-aware backtesting and outperformance evaluation

## 3) End-to-End Flow
1. User selects ticker universe in Streamlit.
2. App fetches historical data from Alpha Vantage for each selected ticker.
3. Data is cleaned and standardized to canonical `close`.
4. Feature and target pipeline builds model-ready rows per ticker.
5. Rows are pooled into one training dataset and one shared model is trained per retrain date.
6. Model scores map to adjusted weekly weights from equal-weight baseline under constraints.
7. Dashboard displays trend/diagnostics, suggested weights, and strategy-vs-benchmark results.
8. Feedback is saved locally in structured CSV format.

## 4) Evaluation Protocol (V2 Vanilla Policy)
Primary comparison target:
- benchmark is a passive equal-weight portfolio of the same selected ticker universe.

Outperformance definition:
- strategy excess return versus benchmark over matched tradable dates.
- report both gross and cost-adjusted returns.

Minimum required metrics:
- cumulative return
- annualized return
- annualized volatility
- Sharpe ratio
- max drawdown
- turnover
- hit rate versus benchmark periods
- cumulative excess return

Validation requirements:
- strict no-leakage training and scoring (use only information available at rebalance time)
- backtest and benchmark must use identical rebalance calendar and tradable dates

## 5) Portfolio Construction Policy (V2 Vanilla)
- start from equal-weight baseline across selected tickers
- apply model-driven tilt from equal weight
- rebalance cadence: weekly
- constraints:
  - long-only
  - per-ticker bounds: 5% to 25%
  - full investment: weights sum to 100%

## 6) Risk Controls and Critical Guardrails
- apply transaction cost/slippage assumptions in performance reporting
- monitor and report turnover to prevent unrealistic trading behavior
- enforce no-leakage checks in data splits, model resolution, and forward return realization
- maintain stable ticker-universe handling to reduce survivorship/selection bias

## 7) Non-Functional Requirements
- beginner-friendly code organization
- clear module boundaries and readable docstrings
- lightweight dependencies and local reproducibility
- practical diagnostics in dashboard for model behavior review

## 8) Out of Scope (Current)
- advanced model families and large-scale hyperparameter search
- production deployment/infrastructure hardening
- external data warehouse or cloud database
- auth/permission systems
