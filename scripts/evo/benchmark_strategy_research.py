#!/usr/bin/env python3
"""Evo benchmark for durable strategy research.

The score intentionally rewards robustness rather than pure in-sample CAGR:
full-period performance matters, but holdout/post-2024, 2025 stress behavior,
drawdown, turnover, and missing-price hygiene all affect the final score.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


_TRACES_DIR = Path(os.environ["EVO_TRACES_DIR"]) if os.environ.get("EVO_TRACES_DIR") else None
_EXPERIMENT_ID = os.environ.get("EVO_EXPERIMENT_ID", "local")
_RESULT_PATH = os.environ.get("EVO_RESULT_PATH")
_SCORES: dict[str, float] = {}
_STARTED_AT = datetime.now(timezone.utc).isoformat(timespec="seconds")

if _TRACES_DIR:
    _TRACES_DIR.mkdir(parents=True, exist_ok=True)


def log_task(
    task_id: str,
    score: float,
    *,
    summary: str | None = None,
    failure_reason: str | None = None,
    **extra: Any,
) -> None:
    task_id = str(task_id)
    score = float(max(0.0, min(1.0, score)))
    _SCORES[task_id] = score
    if not _TRACES_DIR:
        return
    trace: dict[str, Any] = {
        "experiment_id": _EXPERIMENT_ID,
        "task_id": task_id,
        "status": "passed" if score >= 0.55 else "failed",
        "score": score,
        "ended_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if summary is not None:
        trace["summary"] = summary
    if failure_reason is not None:
        trace["failure_reason"] = failure_reason
    trace.update(extra)
    (_TRACES_DIR / f"task_{task_id}.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")


def write_result(score: float | None = None, **extra: Any) -> float:
    if score is None:
        score = max(_SCORES.values()) if _SCORES else 0.0
    score = round(float(max(0.0, min(1.0, score))), 4)
    result: dict[str, Any] = {
        "score": score,
        "tasks": dict(_SCORES),
        "started_at": _STARTED_AT,
        "ended_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    result.update(extra)
    payload = json.dumps(result, indent=2)
    if _RESULT_PATH:
        target = Path(_RESULT_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            raise RuntimeError(f"{target} already exists; only one write_result() per attempt") from None
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, target)
    else:
        print(payload)
    return score


SUMMARY_FILES = [
    Path("backtests/observed_calendar_top700/current/strict_bias_audit_summary.csv"),
    Path("backtests/observed_calendar_top700/current/sector_asset_overlay/sector_asset_overlay_summary.csv"),
]


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if not math.isfinite(value):
        return low
    return max(low, min(high, value))


def bounded(value: float | None, target: float) -> float:
    if value is None or not math.isfinite(float(value)):
        return 0.0
    return clamp(0.5 + 0.5 * math.tanh(float(value) / target))


def low_is_good(value: float | None, good: float, bad: float) -> float:
    if value is None or not math.isfinite(float(value)):
        return 0.0
    return clamp((bad - float(value)) / (bad - good))


def high_is_good(value: float | None, good: float, bad: float) -> float:
    if value is None or not math.isfinite(float(value)):
        return 0.0
    return clamp((float(value) - bad) / (good - bad))


def as_float(row: pd.Series | None, column: str) -> float | None:
    if row is None or column not in row:
        return None
    try:
        value = float(row[column])
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def load_summaries(worktree: Path) -> pd.DataFrame:
    frames = []
    missing = []
    for rel in SUMMARY_FILES:
        path = worktree / rel
        if not path.exists():
            missing.append(str(rel))
            continue
        frames.append(pd.read_csv(path))
    if missing:
        raise FileNotFoundError("missing benchmark summary files: " + ", ".join(missing))
    out = pd.concat(frames, ignore_index=True)
    out = out[out["execution_mode"].eq("next_close")].copy()
    return out


def row_for(group: pd.DataFrame, slice_name: str) -> pd.Series | None:
    rows = group[group["slice"].eq(slice_name)]
    if rows.empty:
        return None
    return rows.iloc[0]


def strategy_score(strategy: str, group: pd.DataFrame) -> tuple[float, dict[str, Any]]:
    full = row_for(group, "full_2020_2026")
    holdout = row_for(group, "holdout_post_2024")
    stress = row_for(group, "2025")
    if full is None or holdout is None or stress is None:
        return 0.0, {"failure_reason": "missing_required_slices"}

    full_cagr = as_float(full, "cagr_pct")
    holdout_cagr = as_float(holdout, "cagr_pct")
    stress_cagr = as_float(stress, "cagr_pct")
    full_sharpe = as_float(full, "sharpe")
    holdout_sharpe = as_float(holdout, "sharpe")
    full_dd = abs(as_float(full, "max_drawdown_pct") or 0.0)
    holdout_dd = abs(as_float(holdout, "max_drawdown_pct") or 0.0)
    turnover = as_float(full, "avg_turnover_pct")
    missing = sum(as_float(row, "missing_execution_closes") or 0.0 for row in [full, holdout, stress])

    components = {
        "full_cagr": bounded(full_cagr, 45.0),
        "holdout_cagr": bounded(holdout_cagr, 28.0),
        "stress_2025_cagr": bounded(stress_cagr, 18.0),
        "full_sharpe": bounded(full_sharpe, 1.8),
        "holdout_sharpe": bounded(holdout_sharpe, 1.1),
        "drawdown": 0.55 * low_is_good(full_dd, good=12.0, bad=35.0) + 0.45 * low_is_good(holdout_dd, good=12.0, bad=35.0),
        "turnover": low_is_good(turnover, good=65.0, bad=190.0),
    }
    raw = (
        0.22 * components["full_cagr"]
        + 0.24 * components["holdout_cagr"]
        + 0.20 * components["stress_2025_cagr"]
        + 0.12 * components["full_sharpe"]
        + 0.10 * components["holdout_sharpe"]
        + 0.08 * components["drawdown"]
        + 0.04 * components["turnover"]
    )

    overfit_gap = max(0.0, (full_cagr or 0.0) - (holdout_cagr or 0.0) - 25.0)
    stress_gap = max(0.0, 5.0 - (stress_cagr or 0.0))
    penalty = 0.12 * clamp(overfit_gap / 35.0) + 0.08 * clamp(stress_gap / 20.0)
    if missing > 0:
        penalty += 0.20

    score = clamp(raw - penalty)
    details = {
        "strategy": strategy,
        "score": score,
        "components": components,
        "metrics": {
            "full_cagr_pct": full_cagr,
            "holdout_cagr_pct": holdout_cagr,
            "stress_2025_cagr_pct": stress_cagr,
            "full_sharpe": full_sharpe,
            "holdout_sharpe": holdout_sharpe,
            "full_max_drawdown_pct": -full_dd,
            "holdout_max_drawdown_pct": -holdout_dd,
            "avg_turnover_pct": turnover,
            "missing_execution_closes": missing,
        },
        "penalty": penalty,
    }
    return score, details


def run_refresh(worktree: Path) -> None:
    commands = [
        [sys.executable, "scripts/backtests/run_strict_bias_audit.py"],
        [sys.executable, "scripts/backtests/run_sector_asset_overlay_experiment.py"],
    ]
    for command in commands:
        subprocess.run(command, cwd=worktree, check=True)


def score_all(worktree: Path) -> tuple[float, str, dict[str, Any]]:
    summary = load_summaries(worktree)
    results: dict[str, Any] = {}
    best_score = 0.0
    best_strategy = ""

    def fmt(value: Any) -> str:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return "nan"
        return f"{number:.2f}" if math.isfinite(number) else "nan"

    for strategy, group in summary.groupby("strategy", sort=True):
        score, details = strategy_score(str(strategy), group)
        results[str(strategy)] = details
        metrics = details.get("metrics", {})
        failure = details.get("failure_reason")
        summary_text = (
            f"full={fmt(metrics.get('full_cagr_pct'))}% "
            f"holdout={fmt(metrics.get('holdout_cagr_pct'))}% "
            f"2025={fmt(metrics.get('stress_2025_cagr_pct'))}% "
            f"sharpe={fmt(metrics.get('full_sharpe'))} "
            f"dd={fmt(metrics.get('full_max_drawdown_pct'))}% "
            f"turnover={fmt(metrics.get('avg_turnover_pct'))}%"
            if metrics
            else failure or "missing metrics"
        )
        log_task(str(strategy), score, summary=summary_text, failure_reason=failure, details=details)
        if score > best_score:
            best_score = score
            best_strategy = str(strategy)
    log_task("portfolio_best", best_score, summary=f"best_strategy={best_strategy}", best_strategy=best_strategy)
    return best_score, best_strategy, results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="", help="Evo target path inside the worktree.")
    parser.add_argument("--worktree", default=".", help="Experiment worktree root.")
    parser.add_argument("--refresh", action="store_true", help="Regenerate strict and overlay summaries before scoring.")
    parser.add_argument("--min-score", type=float, default=None, help="Exit non-zero if the final score is below this.")
    args = parser.parse_args()

    worktree = Path(args.worktree).resolve()
    if args.target and not Path(args.target).exists():
        print(f"target does not exist: {args.target}", file=sys.stderr)
        return 2
    if args.refresh:
        run_refresh(worktree)

    score, best_strategy, details = score_all(worktree)
    write_result(score, best_strategy=best_strategy, strategies=details)
    if args.min_score is not None and score < args.min_score:
        print(f"score {score:.4f} below minimum {args.min_score:.4f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
