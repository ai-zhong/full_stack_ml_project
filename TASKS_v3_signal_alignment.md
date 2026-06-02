# TASKS_v3: Signal Alignment and Net-Performance Upgrade

## V3 Objective
Improve live-trading relevance by aligning model target, ranking policy, and tuning objective to portfolio net performance (after transaction/slippage costs), rather than only binary direction accuracy.

## Why V3
Current V2 shows modest classification signal but weak portfolio excess return versus benchmark after costs. V3 focuses on converting predictive signal into robust, tradable alpha.

## Locked Assumptions (V3)
- universe policy: latest selected ticker snapshot from `selected_ticker_group.csv`
- benchmark: equal-weight same-universe portfolio
- rebalance cadence default: weekly (sensitivity tests include biweekly)
- long-only portfolio construction
- central config remains `config/settings.yml`

## Phase 1: Target Redesign
- [ ] Add regression target pipeline for `forward_return_5d` (magnitude target)
- [ ] Keep binary target as optional fallback for comparison
- [ ] Add target-quality diagnostics (distribution, tails, regime slices)
- [ ] Add leakage guardrail checks specific to return target creation

## Phase 2: Ranking and Selection Policy
- [ ] Build rank-based scoring path using predicted return (or expected uplift proxy)
- [ ] Add confidence band filter (e.g., neutral zone around weak scores)
- [ ] Add configurable top-quantile / top-K selection fallback logic
- [ ] Add turnover-aware smoothing rule to reduce unnecessary weight churn

## Phase 3: Cost-Aware Backtest Objective
- [ ] Expand backtest metrics to emphasize net excess return and net Sharpe
- [ ] Add objective scorer for tuning: primary `net_excess_cumulative_return`, tie-break `net_sharpe`
- [ ] Add turnover penalty option in objective ranking
- [ ] Add sensitivity table for cost assumptions (e.g., 5/10/20 bps)

## Phase 3.5: Walk-Forward Tuning Upgrade
- [ ] Tune model params and portfolio decision params jointly (threshold/quantile/tilt)
- [ ] Use quarter-by-quarter walk-forward validation only (no random CV)
- [ ] Save per-quarter chosen config + objective score trace
- [ ] Compare tuned-vs-baseline model and tuned-vs-baseline portfolio in one report

## Phase 4: Risk and Stability Controls
- [ ] Add optional sector/industry concentration diagnostics
- [ ] Add optional beta-exposure diagnostic vs benchmark
- [ ] Add regime breakdown report (bull/bear/high-vol windows)
- [ ] Add stability checks for signal decile monotonicity over time

## Phase 5: Reporting and Decision Gate
- [ ] Add V3 summary report artifact with go/no-go criteria
- [ ] Require improvement on both:
  - net excess return
  - net Sharpe
- [ ] Document residual risks and assumptions before promotion

## Acceptance Criteria
- [ ] V3 tuned strategy outperforms V2 baseline on net excess return in walk-forward evaluation
- [ ] V3 tuned strategy improves or matches benchmark-adjusted Sharpe net of costs
- [ ] Turnover is controlled within predefined limits
- [ ] All artifacts are reproducible from config + saved registries

## Definition of Done
- [ ] `TASKS_v3_signal_alignment.md` tasks implemented and validated
- [ ] Versioned outputs saved under `outputs/backtest/` and `outputs/tuning/`
- [ ] Final comparison report (V2 vs V3) generated and reviewed
