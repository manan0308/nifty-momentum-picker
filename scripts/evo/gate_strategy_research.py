#!/usr/bin/env python3
"""Gate command for Evo strategy experiments."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="")
    parser.add_argument("--worktree", default=".")
    parser.add_argument("--min-score", type=float, default=0.55)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    worktree = Path(args.worktree).resolve()
    if not args.skip_tests:
        tests = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=worktree)
        if tests.returncode != 0:
            return tests.returncode

    command = [
        sys.executable,
        "scripts/evo/benchmark_strategy_research.py",
        "--worktree",
        str(worktree),
        "--min-score",
        str(args.min_score),
    ]
    if args.target:
        command.extend(["--target", args.target])
    if args.refresh:
        command.append("--refresh")
    benchmark = subprocess.run(command, cwd=worktree)
    return benchmark.returncode


if __name__ == "__main__":
    raise SystemExit(main())

