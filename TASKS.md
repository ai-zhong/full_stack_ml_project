# TASKS: MVP Build Checklist

## Phase 0: Scaffold (Done)
- [x] Create folders and placeholder modules
- [x] Create runnable Streamlit layout
- [x] Add docs and requirements

## Phase 1: Data Pipeline
- [ ] Implement Alpha Vantage client in `src/data.py`
- [ ] Add API key loading from environment variable
- [ ] Implement OHLCV cleaning/validation
- [ ] Add simple local CSV cache (optional)

## Phase 2: Features
- [ ] Implement baseline time-series features in `src/features.py`
- [ ] Handle NaN rows introduced by rolling windows
- [ ] Define target: next 5-day return positive/negative

## Phase 3: Modeling
- [ ] Implement train/evaluate split strategy
- [ ] Train baseline classifier in `src/model.py`
- [ ] Save/load model artifact (simple file-based)

## Phase 4: Prediction + Monitoring
- [ ] Implement inference flow in `src/predict.py`
- [ ] Implement trend/volatility status in `src/monitoring.py`
- [ ] Connect outputs to Streamlit dashboard cards

## Phase 5: Feedback
- [ ] Implement local feedback append in `src/feedback.py`
- [ ] Add basic validation and timestamping

## Phase 6: Polish
- [ ] Improve charts and UI copy
- [ ] Add error handling and user-friendly messages
- [ ] Add lightweight tests for core functions
