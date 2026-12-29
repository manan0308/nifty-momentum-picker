# Conviction Rotation 7/3

Code id: `rotate3_score`

Status: production baseline for paper/live tracking.

Rule:

1. Build the signal-date candidate universe.
2. Filter to `trend_gate` names.
3. Rank by `controlled_score`.
4. Keep the best 7 prior holdings that are still valid in the current rank list.
5. Fill the remaining 3 slots with the highest-ranked fresh candidates.
6. Hold 10 equal sleeves.
7. Execute at the next trading-day close.
8. If a selected symbol has no execution close, leave that sleeve in cash.

Why it is promoted: it is simple, lower turnover than fresh top 10, and survives the strict next-close audit better than the more heavily tuned variants.
