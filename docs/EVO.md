# Evo Integration

This repo is Evo-ready for autonomous strategy research, but the benchmark is deliberately conservative: it rewards durable net performance and penalizes overfit-shaped results.

## What Evo Should Optimize

Primary target:

```bash
scripts/backtests/run_sector_asset_overlay_experiment.py
```

That file contains the newest sector/asset overlay logic. The Evo score compares all current deployable and research strategies using:

- full 2020-2026 CAGR and Sharpe
- post-2024 holdout CAGR and Sharpe
- 2025 stress-year CAGR
- max drawdown
- average turnover
- missing execution-close count

The score is in `[0, 1]`, where higher is better. It is not a raw CAGR target.

## Local Benchmark Commands

Fast score from existing artifacts:

```bash
make evo-score
```

Refresh the strict and overlay outputs, then score:

```bash
make evo-score-refresh
```

Run tests plus the minimum score gate:

```bash
make evo-gate
```

## One-Time Evo Setup

Install the Evo CLI:

```bash
uv tool install evo-hq-cli
```

Add the Codex plugin marketplace:

```bash
codex plugin marketplace add evo-hq/evo --sparse plugins/evo
```

Evo uses git worktrees. If this folder is not a git repo yet, initialize it before `evo init` and commit the files/data that the benchmark needs. Do not commit `data/secrets/`, Dhan tokens, or large personal caches.

## Suggested Evo Init

Use inline instrumentation because the benchmark has no extra runtime dependency:

```bash
evo init \
  --target scripts/backtests/run_sector_asset_overlay_experiment.py \
  --benchmark "python3 '{worktree}/scripts/evo/benchmark_strategy_research.py' --target '{target}' --worktree '{worktree}' --refresh" \
  --metric max \
  --host codex \
  --instrumentation-mode inline \
  --gate "python3 '{worktree}/scripts/evo/gate_strategy_research.py' --target '{target}' --worktree '{worktree}'"
```

Then create and run the baseline:

```bash
evo new --parent root -m "baseline: durable strategy benchmark"
evo run exp_0000
```

Watch the dashboard URL printed by `evo init`.

## Guardrails

- Do not optimize for full-period CAGR alone.
- Treat the 2025 slice as a stress gate, not an afterthought.
- Prefer changes that improve holdout/post-2024 without increasing turnover materially.
- If a branch improves score by pushing missing prices or cash artifacts around, discard it.
- Keep new ideas as separate strategy variants until they beat the durability score and the tests.
