# Breadth-Adaptive Rotation

Code id: `adaptive_breadth`

Status: research-only.

Rule:

1. Measure breadth on the signal-date candidate set.
2. If `trend_gate` breadth is below 48 percent or median 63-day return is below 0, switch to a fresh basket ranked by `actual_like_score`.
3. Otherwise use Conviction Rotation 7/3.

Why it is not promoted: the regime switch was found after studying the strategy behavior, so it is treated as post-hoc until it earns a forward window.
