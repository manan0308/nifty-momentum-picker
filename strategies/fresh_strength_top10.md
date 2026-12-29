# Fresh Strength Top 10

Code id: `baseline_score_top10`

Status: benchmark, not production.

Rule: every rebalance fully refreshes the portfolio into the top 10 `trend_gate` candidates by `controlled_score`.

Use: baseline comparator for how much turnover the rotation rule saves. It is intentionally simple but churns too much and had weak 2025 behavior.
