# Winner Trail Variants

Code ids: `winner_trail_10_cap2`, `winner_trail_40_cap1`

Status: overfit probe / research-only.

Rule family:

1. Start from Conviction Rotation 7/3.
2. Before normal replacement, allow prior winners to stay if they remain trend-valid, above the 20DEMA, and above the 200DEMA.
3. `winner_trail_10_cap2` can keep up to two prior winners that gained at least 10 percent in the last holding window.
4. `winner_trail_40_cap1` can keep one exceptional breakout that gained at least 40 percent.

Why it is not promoted: it directly targets sell-too-early examples and therefore carries higher overfit risk.
