# TASKS_v2: Group-Ticker Portfolio Model (Vanilla)

## V2 Objective
Move from per-symbol model training to one pooled model trained on a selected group of tickers, then generate adjusted portfolio weights and evaluate whether the strategy can outperform a passive baseline in the near future.

## Locked Assumptions (V2 Vanilla)
- benchmark: equal-weight portfolio of the same selected ticker universe
- rebalance cadence: weekly
- weight mapping: tilt from equal weight using model conviction
- constraints: long-only, per-ticker weight bounds 5% to 25%, total weights sum to 100%
- retrain cadence: quarterly (carry forward current cadence)
- primary pooled-model algorithm: LightGBM
- config policy: all runtime-tunable settings are sourced from one central YAML file

## Data Pull Policy (V2)
- for a new ticker: always pull full history and create initial cached CSV
- for an existing ticker: update cached CSV incrementally by appending missing rows up to latest available date
- cached CSV must remain deduplicated and date-sorted after updates

## Selected Ticker Input Schema (V2)
- input file: `selected_ticker_group.csv`
- required columns:
  - `ticker` (string, normalized symbol used for data pull)
  - `date` (date, snapshot date for the selected ticker universe)
  - `comments` (optional text, e.g. `SPY500`, `personal selection`)
- parser must fail-fast if required columns are missing or `date` is invalid

## Universe Policy (V2)
- keep project scope simple: use latest selected universe snapshot from `selected_ticker_group.csv` (no point-in-time membership timeline in V2)
- SPY500 list is treated as static input snapshot for each run
- ticker eligibility is the unique ticker set in the CSV at run time

## Config Management Policy (V2)
- single source of truth: `config/settings.yml`
- centralized namespaced sections:
  - `model.*` (algorithm, LightGBM params, retrain cadence, lookback, recency settings, thresholds, artifact paths)
  - `data.*` (cache paths, full-vs-incremental pull behavior)
  - `portfolio.*` (rebalance cadence, bounds, weight mapping policy)
  - `backtest.*` (cost/slippage assumptions, benchmark mode)
- one shared config loader utility validates required keys/types and applies safe defaults
- loader is fail-fast with explicit error messages on missing/invalid config

## Phase 1: Data + Model Foundation
- [x] Load selected ticker universe from CSV input (`selected_ticker_group.csv`) as the pipeline entrypoint
- [x] Validate CSV schema (`ticker`, `date`, optional `comments`) and normalize ticker/date types
- [x] Use latest selected ticker snapshot directly as eligible universe (no point-in-time membership setup)
- [x] Pull and update price data for eligible tickers only (new ticker: full history, existing ticker: incremental append to latest date)
- [x] Download latest SPY500 snapshot and refresh cache with skip-if-exists behavior
- [x] Build pooled model-ready dataset by stacking selected tickers with ticker id and aligned dates
- [x] Reuse existing feature and target pipeline for each ticker (next 5-day direction target)
- [x] Train one shared LightGBM model snapshot per retrain date (instead of per-symbol model snapshots)
- [x] Preserve strict no-leakage policy (training rows strictly before retrain/prediction date)
- [x] Save pooled model artifacts + registry metadata for reproducible as-of resolution
- [x] Create `config/settings.yml` for V2 and seed model/data/portfolio/backtest sections
- [x] Build shared config loader utility with schema/required-key validation and safe defaults
- [x] Migrate `src/model.py` runtime constants (lookback, cadence, weighting, thresholds/model params, artifact paths) into YAML-backed config
- [x] Update model/data loader contract so `model.py` and `data.py` accept config dict/object instead of relying on module globals
- [x] Extend YAML-backed config usage pattern to related modules (`data`, `backtest`, `app`) via namespaced sections in the same file

## Phase 2: Portfolio Construction
- [x] Add equal-weight baseline constructor for selected ticker group
- [x] Implement score-to-weight tilt logic from equal weight
- [x] Enforce constraints: long-only, 5%-25% per ticker, weights sum to 1.0
- [x] Add weekly rebalance scheduler and as-of weight generation
- [x] Record suggested weights and baseline weights by rebalance date

## Phase 3: Backtesting + Benchmarking
- [x] Implement no-leakage portfolio backtest loop with weekly rebalancing
- [x] Compute benchmark returns using passive equal-weight same-universe portfolio
- [x] Add turnover calculation per rebalance and cumulative turnover diagnostics
- [x] Add transaction cost and slippage assumptions to produce cost-adjusted returns
- [x] Evaluate outperformance as excess return over equal-weight benchmark
- [x] Ensure benchmark and strategy use the same selected ticker universe on each date

## Phase 3.5: Walk-Forward Tuning
- [ ] Add time-aware quarterly walk-forward tuning pipeline (no random CV)
- [ ] Tune LightGBM parameter grid per retrain date using validation slice before deployment
- [ ] Tune decision threshold grid jointly with model params
- [ ] Select best config by portfolio objective (default: excess cumulative return; tie-break by strategy Sharpe)
- [ ] Retrain final quarterly model on full pre-retrain window using chosen config
- [ ] Save tuned registry + tuned parameter/threshold selection artifacts
- [ ] Add tests for tuning split logic and pipeline sanity

## Phase 4: App + Reporting
- [ ] Add group ticker selection input to app UI
- [ ] Add portfolio policy display (weekly rebalance, bounds, benchmark)
- [ ] Show latest suggested weights vs equal-weight baseline
- [ ] Add backtest summary panel with excess-return diagnostics
- [ ] Keep V1 per-symbol view available and label V2 as next workflow

## Phase 5: Tests + Quality Gates
- [ ] Unit test pooled dataset builder chronology and no-leakage constraints
- [ ] Unit test weight construction constraints and normalization
- [ ] Unit test weekly rebalance schedule and forward return alignment
- [ ] Integration test quarterly retrain + weekly reweight + benchmark evaluation flow
- [ ] Regression test as-of model resolution using pooled registry
- [ ] Unit test config loader: valid YAML loads correctly
- [ ] Unit test config loader: missing required keys raises explicit error
- [ ] Unit test config loader: invalid value types/ranges are rejected
- [ ] Integration test config-driven behavior change (e.g., lookback/rebalance change via YAML with no code edits)
- [ ] Data pull integration test: new ticker uses full history; existing ticker uses incremental append + dedupe/sort

## Acceptance Criteria
- [ ] One pooled model can be trained and resolved as-of date for selected ticker group
- [ ] Weekly constrained weights are generated for every eligible rebalance date
- [ ] Backtest compares model portfolio vs same-universe equal-weight benchmark on identical tradable dates
- [ ] Cost-adjusted strategy metrics are produced and reproducible from saved artifacts
- [ ] Documentation (README + PROJECT_SPEC + TASKS_v2) is internally consistent on scope, target, benchmark, and constraints
- [ ] Pipeline runs with no hardcoded strategy constants in `model.py` (except immutable code-level constants such as column names)
- [ ] One central YAML drives model/data/backtest behavior consistently across CLI/app usage
- [ ] Config-load failures are explicit and fail fast

## Definition of Done
- [ ] Branch contains TASKS_v2 plan and updated V2 documentation
- [ ] V2 pipeline modules are implemented with tests passing locally
- [ ] Strategy report includes gross and net (cost-adjusted) performance vs benchmark
- [ ] No-leakage checks and turnover/cost assumptions are explicitly logged in outputs
