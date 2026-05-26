# TASKS: Rolling 5Y + Quarterly Retrain

## Current Baseline (Done)
- [x] App scaffold, docs, and requirements
- [x] Data ingestion, cleaning, and local cache
- [x] Feature engineering and 5-day binary target
- [x] Baseline model training/inference utilities
- [x] Monitoring and feedback modules
- [x] Lightweight tests and error handling

## Phase 1: Policy Shift
- [x] Set modeling policy to per-symbol training
- [x] Set training window policy to trailing 5 years (or all available if <5 years)
- [x] Set retrain cadence to quarter start only
- [x] Set in-quarter policy to freeze model and threshold
- [x] Set threshold policy to fixed `0.5` (no validation split for now)
- [x] Set recency policy to time-based decay weighting (configurable half-life)

## Phase 2: Data Preparation Structure
- [x] Build quarter schedule table: retrain date, deploy start, deploy end
- [x] Build training window selector for each retrain date
- [x] Enforce no-leakage rule: train end date is strictly before prediction date
- [x] Build model-ready frame with `date`, features, and `target_next_5d_positive`

## Phase 3: Model Snapshot Pipeline
- [x] Train one model per symbol per quarter using the selected 5-year window
- [x] Apply exponential time-decay sample weights during training
- [x] Save model artifact with metadata (symbol, quarter id, train range, feature list, threshold)
- [x] Save weighting metadata (weighting on/off, half-life, min/max weight)
- [x] Build resolver to load the latest available model as-of any prediction date

## Phase 4: Daily Prediction and Forward Evaluation
- [x] Generate daily prediction table using frozen in-quarter model
- [x] Store `prediction_date`, `model_quarter_id`, probability, and predicted label
- [x] Backfill realized outcome only when `t+5` label is available
- [x] Build forward performance table from matured predictions only

## Phase 5: Dashboard and Reporting Alignment
- [x] Remove train/validation/OOT split dependencies from model flow
- [x] Remove OOT-specific tuning/selection messaging
- [x] Add quarterly model snapshot diagnostics and forward performance summaries
- [x] Keep chronological evaluation language focused on forward realized results

## Phase 6: Tests
- [x] Unit test quarter schedule generation and quarter boundary handling
- [x] Unit test trailing 5-year window selection for retrain dates
- [x] Unit test latest-model resolver behavior across dates
- [x] Unit test no-leakage guardrails
- [x] Unit test decay-weight generation and monotonic recency behavior
- [x] Integration test quarterly retrain + daily scoring + `t+5` realization flow
