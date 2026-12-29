# Weighting Overlays

Status: research-only, with inverse-volatility as a paper-track candidate.

Overlays tested:

- `equal`: 10 equal sleeves. Production default.
- `rank_tilt_5_15`: larger weights for higher-ranked names, bounded around 5-15 percent.
- `score_tilt_5_15`: larger weights for higher `controlled_score`, bounded around 5-15 percent.
- `inv_vol_5_15`: larger weights for lower 21-day realized volatility, bounded around 5-15 percent.
- `score_inv_vol_5_15`: combined score and inverse-volatility tilt.

Important accounting rule: if a selected symbol has no execution price, its target weight remains cash. The remaining names are not renormalized to 100 percent.
