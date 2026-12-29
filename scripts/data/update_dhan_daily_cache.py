#!/usr/bin/env python3
"""Incrementally refresh the local Dhan daily OHLCV parquet cache.

This is intentionally separate from the full historical downloader. It only
requests a small trailing window for symbols already present in the cache, then
merges the response into each symbol parquet.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import os
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = Path(os.environ.get("MOMENTUM_PRICE_DIR", str(PROJECT_ROOT / "data/cache/dhan_ohlcv/daily")))
DEFAULT_TOKEN_FILE = PROJECT_ROOT / "data/secrets/token.txt"
DEFAULT_MASTER_CACHE = PROJECT_ROOT / "data/cache/dhan_instrument_master.csv"
DHAN_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
DHAN_HISTORICAL_URL = "https://api.dhan.co/v2/charts/historical"


@dataclass(frozen=True)
class Task:
    symbol: str
    security_id: str
    instrument: str
    path: Path
    from_date: pd.Timestamp
    to_date: pd.Timestamp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Incrementally refresh Dhan daily OHLCV parquet cache.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--token-file", type=Path, default=DEFAULT_TOKEN_FILE)
    parser.add_argument("--master-cache", type=Path, default=DEFAULT_MASTER_CACHE)
    parser.add_argument("--from-date", default=None, help="Optional fixed fetch start date, YYYY-MM-DD.")
    parser.add_argument("--to-date", default=date.today().isoformat(), help="Desired final market date, YYYY-MM-DD.")
    parser.add_argument("--lookback-days", type=int, default=10, help="Trailing calendar days to refetch per symbol.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--symbols", default=None, help="Comma-separated symbol subset.")
    parser.add_argument("--symbols-file", type=Path, default=None, help="Optional CSV/TXT file with symbol/ticker values.")
    parser.add_argument("--refresh-master", action="store_true")
    return parser.parse_args()


def read_token(token_file: Path) -> str:
    token = os.environ.get("DHAN_ACCESS_TOKEN", "").strip()
    if token:
        return token
    if token_file.exists():
        token = token_file.read_text(encoding="utf-8").strip()
    if not token:
        raise RuntimeError("Dhan token missing. Set DHAN_ACCESS_TOKEN or write ignored data/secrets/token.txt.")
    return token


def load_master(path: Path, refresh: bool = False) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not refresh:
        return pd.read_csv(path, low_memory=False)
    response = requests.get(DHAN_MASTER_URL, timeout=60)
    response.raise_for_status()
    path.write_bytes(response.content)
    return pd.read_csv(path, low_memory=False)


def build_symbol_map(master: pd.DataFrame) -> dict[str, dict[str, Any]]:
    equity = master[
        (master["SEM_EXM_EXCH_ID"].astype(str).str.upper() == "NSE")
        & (master["SEM_SEGMENT"].astype(str).str.upper() == "E")
    ].copy()
    equity["symbol"] = equity["SEM_TRADING_SYMBOL"].astype(str).str.upper().str.strip()
    equity["series_rank"] = equity["SEM_SERIES"].astype(str).str.upper().map({"EQ": 0}).fillna(1)
    equity["instrument_rank"] = equity["SEM_INSTRUMENT_NAME"].astype(str).str.upper().map({"EQUITY": 0}).fillna(1)
    equity = equity.sort_values(["symbol", "series_rank", "instrument_rank"])
    rows = equity.drop_duplicates("symbol", keep="first")
    return {row["symbol"]: row.to_dict() for _, row in rows.iterrows()}


def normalize_existing(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    out = frame.copy()
    if "date" not in out.columns:
        out = out.reset_index().rename(columns={"index": "date"})
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out = out.dropna(subset=["date", "close"]).copy()
    out["ticker"] = out.get("ticker", symbol)
    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["turnover"] = pd.to_numeric(out.get("turnover", out["close"] * out["volume"]), errors="coerce")
    return out[["date", "ticker", "open", "high", "low", "close", "volume", "turnover"]]


def parse_dhan_payload(payload: dict[str, Any], symbol: str) -> pd.DataFrame:
    timestamps = payload.get("timestamp") or []
    if not timestamps:
        return pd.DataFrame(columns=["date", "ticker", "open", "high", "low", "close", "volume", "turnover"])
    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("Asia/Kolkata").tz_localize(None).normalize()
    frame = pd.DataFrame(
        {
            "date": dates,
            "ticker": symbol,
            "open": payload.get("open", []),
            "high": payload.get("high", []),
            "low": payload.get("low", []),
            "close": payload.get("close", []),
            "volume": payload.get("volume", []),
        }
    )
    for col in ["open", "high", "low", "close", "volume"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["turnover"] = frame["close"] * frame["volume"]
    return frame.dropna(subset=["date", "close"])


def fetch_task(task: Task, token: str, retries: int = 3) -> dict[str, Any]:
    payload = {
        "securityId": str(task.security_id),
        "exchangeSegment": "NSE_EQ",
        "instrument": task.instrument or "EQUITY",
        "expiryCode": 0,
        "oi": False,
        "fromDate": task.from_date.strftime("%Y-%m-%d"),
        "toDate": (task.to_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    }
    headers = {"Accept": "application/json", "Content-Type": "application/json", "access-token": token}
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            response = requests.post(DHAN_HISTORICAL_URL, json=payload, headers=headers, timeout=45)
            if response.status_code == 401:
                return {"symbol": task.symbol, "status": "auth_error", "rows": 0, "latest": "", "error": "auth_error"}
            if response.status_code in {429, 500, 502, 503, 504}:
                last_error = f"HTTP {response.status_code}: {response.text[:120]}"
                time.sleep(min(20, attempt * 3))
                continue
            response.raise_for_status()
            fresh = parse_dhan_payload(response.json(), task.symbol)
            if task.path.exists():
                old = normalize_existing(pd.read_parquet(task.path), task.symbol)
                merged = pd.concat([old, fresh], ignore_index=True)
            else:
                merged = fresh
            if merged.empty:
                return {"symbol": task.symbol, "status": "empty", "rows": 0, "latest": "", "error": ""}
            merged = merged.sort_values("date").drop_duplicates("date", keep="last")
            task.path.parent.mkdir(parents=True, exist_ok=True)
            merged.to_parquet(task.path, index=False)
            latest = pd.to_datetime(merged["date"]).max().strftime("%Y-%m-%d")
            fresh_rows = int(pd.to_datetime(fresh["date"]).nunique()) if not fresh.empty else 0
            return {"symbol": task.symbol, "status": "ok", "rows": len(merged), "fresh_rows": fresh_rows, "latest": latest, "error": ""}
        except Exception as exc:  # noqa: BLE001 - API/cache refresh should report and continue.
            last_error = str(exc)
            time.sleep(min(20, attempt * 3))
    return {"symbol": task.symbol, "status": "failed", "rows": 0, "latest": "", "error": last_error}


def build_tasks(args: argparse.Namespace, symbol_map: dict[str, dict[str, Any]]) -> list[Task]:
    to_date = pd.Timestamp(args.to_date).normalize()
    requested: set[str] | None = None
    if args.symbols:
        requested = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
    if args.symbols_file:
        symbol_frame = pd.read_csv(args.symbols_file) if args.symbols_file.suffix.lower() == ".csv" else pd.read_csv(args.symbols_file, header=None, names=["symbol"])
        column = "symbol" if "symbol" in symbol_frame.columns else "ticker" if "ticker" in symbol_frame.columns else symbol_frame.columns[0]
        file_symbols = {str(s).strip().upper() for s in symbol_frame[column].dropna() if str(s).strip()}
        requested = file_symbols if requested is None else requested | file_symbols
    paths = sorted(args.cache_dir.glob("*.parquet"))
    if requested is not None:
        paths = [args.cache_dir / f"{symbol}.parquet" for symbol in sorted(requested)]
    if args.limit:
        paths = paths[: args.limit]

    tasks: list[Task] = []
    for path in paths:
        symbol = path.stem.upper()
        meta = symbol_map.get(symbol)
        if not meta:
            continue
        if args.from_date:
            from_date = pd.Timestamp(args.from_date).normalize()
        elif path.exists():
            frame = pd.read_parquet(path, columns=["date"])
            latest = pd.to_datetime(frame["date"], errors="coerce").max()
            from_date = (pd.Timestamp(latest).normalize() - pd.Timedelta(days=args.lookback_days))
        else:
            from_date = to_date - pd.Timedelta(days=args.lookback_days)
        if from_date > to_date:
            from_date = to_date
        security_id = str(meta["SEM_SMST_SECURITY_ID"])
        if security_id.endswith(".0"):
            security_id = security_id[:-2]
        instrument = str(meta.get("SEM_INSTRUMENT_NAME") or "EQUITY")
        tasks.append(Task(symbol=symbol, security_id=security_id, instrument=instrument, path=path, from_date=from_date, to_date=to_date))
    return tasks


def main() -> int:
    args = parse_args()
    token = read_token(args.token_file)
    master = load_master(args.master_cache, refresh=args.refresh_master)
    symbol_map = build_symbol_map(master)
    tasks = build_tasks(args, symbol_map)
    print(f"Cache dir: {args.cache_dir}", flush=True)
    print(f"Symbols to refresh: {len(tasks)}", flush=True)
    print(f"Target date: {pd.Timestamp(args.to_date).date()}", flush=True)
    if not tasks:
        return 0

    results: list[dict[str, Any]] = []
    auth_error = False
    with futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {pool.submit(fetch_task, task, token): task for task in tasks}
        for i, future in enumerate(futures.as_completed(future_map), 1):
            result = future.result()
            results.append(result)
            if i == 1 or i % 100 == 0 or result["status"] != "ok":
                print(f"[{i}/{len(tasks)}] {result['symbol']}: {result['status']} latest={result.get('latest', '')}", flush=True)
            if result["status"] == "auth_error":
                auth_error = True
                break

    out = PROJECT_ROOT / "data/cache/dhan_incremental_refresh_manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out, index=False)
    frame = pd.DataFrame(results)
    if not frame.empty:
        print(frame["status"].value_counts().to_string(), flush=True)
        print(f"Latest cache date: {frame['latest'].replace('', pd.NA).dropna().max() if 'latest' in frame else ''}", flush=True)
        print(f"Wrote {out}", flush=True)
    return 2 if auth_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
