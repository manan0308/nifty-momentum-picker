#!/usr/bin/env python3
"""One-shot scheduled refresh for Dhan cache, live signals, overlay signals, and journal."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from scripts.live.journal import record_signal_refresh


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "backtests/observed_calendar_top700/current"
DEFAULT_PRICE_DIR = Path(os.environ.get("MOMENTUM_PRICE_DIR", str(PROJECT_ROOT / "data/cache/dhan_ohlcv/daily")))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-date", default=None, help="Signal date, YYYY-MM-DD. Defaults to latest cache date.")
    parser.add_argument("--price-dir", type=Path, default=DEFAULT_PRICE_DIR)
    parser.add_argument("--skip-cache-refresh", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def latest_cache_date(price_dir: Path) -> str:
    for symbol in ["HDFCBANK", "RELIANCE", "ICICIBANK", "INFY"]:
        path = price_dir / f"{symbol}.parquet"
        if path.exists():
            df = pd.read_parquet(path, columns=["date"])
            date = pd.to_datetime(df["date"], errors="coerce").max()
            if pd.notna(date):
                return str(pd.Timestamp(date).date())
    raise RuntimeError(f"Could not infer latest cache date from {price_dir}")


def run_command(command: list[str], env: dict[str, str] | None = None, dry_run: bool = False) -> tuple[int, str, str]:
    printable = " ".join(command)
    print(f"$ {printable}", flush=True)
    if dry_run:
        return 0, "", ""
    proc = subprocess.run(command, cwd=PROJECT_ROOT, env=env, text=True, capture_output=True, check=False)
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    return proc.returncode, proc.stdout, proc.stderr


def main() -> int:
    args = parse_args()
    started_at = pd.Timestamp.now(tz="Asia/Kolkata").isoformat()
    live_date = args.live_date
    logs: list[str] = []
    errors: list[str] = []
    status = "ok"

    try:
        if not args.skip_cache_refresh:
            code, stdout, stderr = run_command(
                [
                    sys.executable,
                    "scripts/data/update_dhan_daily_cache.py",
                    "--cache-dir",
                    str(args.price_dir),
                    "--to-date",
                    pd.Timestamp.now(tz="Asia/Kolkata").date().isoformat(),
                    "--workers",
                    str(args.workers),
                ],
                dry_run=args.dry_run,
            )
            logs.append(stdout)
            errors.append(stderr)
            if code:
                raise RuntimeError(f"Dhan cache refresh failed with exit code {code}")

        live_date = live_date or latest_cache_date(args.price_dir)
        code, stdout, stderr = run_command(
            [
                sys.executable,
                "scripts/live/generate_live_signals.py",
                "--live-date",
                live_date,
                "--price-dir",
                str(args.price_dir),
            ],
            dry_run=args.dry_run,
        )
        logs.append(stdout)
        errors.append(stderr)
        if code:
            raise RuntimeError(f"Live signal generation failed with exit code {code}")

        env = os.environ.copy()
        env["MOMENTUM_LIVE_DATE"] = live_date
        code, stdout, stderr = run_command(
            [sys.executable, "scripts/backtests/run_sector_asset_overlay_experiment.py"],
            env=env,
            dry_run=args.dry_run,
        )
        logs.append(stdout)
        errors.append(stderr)
        if code:
            raise RuntimeError(f"Sector/asset overlay refresh failed with exit code {code}")
    except Exception as exc:
        status = "failed"
        errors.append(str(exc))
        print(f"ERROR: {exc}", file=sys.stderr)
    finally:
        finished_at = pd.Timestamp.now(tz="Asia/Kolkata").isoformat()
        if not args.dry_run:
            record_signal_refresh(
                started_at=started_at,
                finished_at=finished_at,
                live_date=live_date,
                status=status,
                command="scripts/live/refresh_signals.py",
                stdout="\n".join(logs)[-20000:],
                stderr="\n".join(errors)[-20000:],
                error="\n".join(error for error in errors if error)[-4000:],
            )
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
