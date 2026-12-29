# Results Guide

Use this guide when deciding what can be quoted publicly in the README, a PR, or
a GitHub release note.

## Canonical Performance Claims

Canonical source files, generated locally and ignored by git:

- `backtests/observed_calendar_top700/current/strict_bias_audit_summary.csv`
- Use `execution_mode == next_close`.
- The promoted strategy is `rotate3_score`.

Convenience summary, generated locally:

- `backtests/observed_calendar_top700/current/strict_selected_strategy_sharpe_table.csv`

Robustness checks, generated locally:

- Same-calendar PIT500: `backtests/pit500_actual_calendar/current/pit500_actual_calendar_strict_summary.csv`
- Monthly PIT500 2014-2026: `backtests/pit500_monthly_2014/current/pit2014_strict_strategy_summary.csv`

The monthly PIT500 2014-2026 run does not use the same rebalance calendar as
the observed-calendar headline. Treat it as a durability check, not a direct
headline replacement.

## Live Signals

Live signal refresh command:

```bash
python3 -m scripts.live.refresh_signals --skip-cache-refresh
```

Explicit-date refresh:

```bash
python3 -m scripts.live.refresh_signals --skip-cache-refresh --live-date YYYY-MM-DD
```

Primary live outputs are written under the ignored local artifact directory
`backtests/observed_calendar_top700/current/`:

- `live_candidate_snapshot_<date>.parquet`
- `live_signal_<date>_all_strategies.csv`
- `live_signal_<date>_all_strategies_summary.csv`
- `live_signal_<date>_coverage.csv`
- `live_signal_<date>_top3.csv`

The dashboard also writes operational refresh history to the ignored SQLite
journal in `data/live/`. That journal is for monitoring and audit trails; do not
use it as the source for canonical backtest claims.

## Research-Only Outputs

Research-only:

- `backtests/observed_calendar_top700/current/persistence_experiment_summary.csv`
- `backtests/observed_calendar_top700/current/weighting_experiment_summary.csv`
- `backtests/observed_calendar_top700/current/consensus_strategy_summary.csv`
- `reports/pattern_mining/`
- `reports/pattern_mining_extended/`

Deprecated exploratory artifacts were moved to `archive/legacy_experiment_outputs/observed_calendar_top700/`.

## Claim Hygiene

- Quote `next_close` strict results for production baseline comparisons.
- Label `same_close`, `next_open`, overlay, consensus, and weighting variants as
  research unless promoted in the README.
- Do not compare observed top-700 proxy results directly against PIT500 monthly
  results without stating the universe and calendar difference.
- Mention that costs are modeled, but taxes, market impact, execution slippage,
  and rejected orders are not.
- The live dashboard is read-only monitoring. It is not evidence of placed
  trades or broker fills.
