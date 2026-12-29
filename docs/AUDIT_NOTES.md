# Audit Notes

These fixes were made during the production cleanup:

- Removed a future-return availability leak from `validate_universe_rules.py`; basket selection now uses signal-date features only.
- Strict daily metrics now include initial entry costs from the Rs 500,000 starting capital.
- Strict/PIT daily ledgers now charge final liquidation costs.
- Execution-price checks no longer treat forward-filled stale closes as valid buy prices.
- Weighted overlay tests no longer renormalize missing execution-price sleeves into the remaining positions; missing sleeves stay in cash.
- Weight cap/floor normalization now uses a bounded projection so extreme raw scores cannot exceed the 5-15 percent sleeve cap after final normalization.
- PIT target builders now carry forward only actually executable holdings into the next signal state.
- PIT500 fallback filling now uses the shared trend-gated `fill_to_ten` helper.

Remaining engineering work:

- Extract one shared backtester module under `src/momentum_live/` so strict, PIT, consensus, and weighting ledgers cannot drift.
- Add cache manifests for candidate snapshots and close matrices.
- Add deeper unit tests for execution-date snapping, transaction costs, missing-price cash sleeves, and final liquidation.
