# Core-Satellite Anti-Chase

Code id: `core6_score_sat4_anti`

Status: research-only.

Rule:

1. Build 6 core slots using `controlled_score`.
2. Keep 4 prior core names and rotate 2 core names.
3. Fill 4 satellite slots using `anti_chase_score`.
4. Hold 10 equal sleeves and evaluate with the strict daily backtester.

Why it is not promoted: it has more moving parts than the baseline and was designed after inspecting observed failure modes.
