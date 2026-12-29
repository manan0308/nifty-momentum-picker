#!/usr/bin/env python3
"""Generate current-date live strategy files from the local OHLCV cache."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKTEST_DIR = PROJECT_ROOT / "scripts/backtests"
if str(BACKTEST_DIR) not in sys.path:
    sys.path.insert(0, str(BACKTEST_DIR))

from run_consensus_strategy_experiment import consensus_symbols  # noqa: E402
from run_persistence_experiments import (  # noqa: E402
    Strategy,
    adaptive_breadth,
    core_satellite,
    fill_to_ten,
    fresh,
    ranked,
    rotate_worst,
    winner_trailing_hold,
)
from validate_universe_rules import (  # noqa: E402
    DEFAULT_OUT_DIR,
    DEFAULT_PRICE_DIR,
    Period,
    add_rule_flags,
    build_candidate_snapshots,
)


BASE_DIR = PROJECT_ROOT / "backtests/observed_calendar_top700/current"
SLOTS = 10


@dataclass(frozen=True)
class LiveConfig:
    name: str
    chooser: Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-date", required=True, help="Signal date to score, YYYY-MM-DD.")
    parser.add_argument("--price-dir", type=Path, default=Path(DEFAULT_PRICE_DIR))
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    parser.add_argument("--top-n-universe", type=int, default=700)
    parser.add_argument("--min-price-rows", type=int, default=260)
    return parser.parse_args()


def add_secondary_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["liq_rank"] = out["xrank_dollar_volume_20d_cr"].fillna(0.0) / 100.0
    out["ret126_rank"] = out["xrank_ret_126d_pct"].fillna(0.0) / 100.0
    out["ret63_rank"] = out["xrank_ret_63d_pct"].fillna(0.0) / 100.0
    mid_ret126 = (1.0 - ((out["xrank_ret_126d_pct"].fillna(0.0) - 80.0).abs() / 80.0)).clip(0.0, 1.0)
    out["actual_like_score"] = (
        out["trend_gate"].astype(float) * 2.5
        + out["controlled_score"].fillna(0.0) * 0.45
        + out["liq_rank"] * 1.5
        + mid_ret126 * 1.5
        + out["ret63_rank"] * 0.5
        + out["volume_pctile_252d"].le(75).astype(float) * 0.6
        + out["weekly_rsi14"].between(45, 75).astype(float) * 0.4
    )
    out["anti_chase_score"] = (
        out["controlled_score"].fillna(0.0)
        + out["volume_pctile_252d"].le(70).astype(float)
        + out["xrank_ret_126d_pct"].between(40, 90).astype(float)
        + out["price_vs_20dema_pct"].between(0, 12).astype(float) * 0.6
        - out["xrank_ret_126d_pct"].gt(95).astype(float)
    )
    return out


def build_live_snapshot(args: argparse.Namespace) -> pd.DataFrame:
    live_date = pd.Timestamp(args.live_date).normalize()
    period = Period(
        period_id=9999,
        label=f"live_{live_date.date()}_close",
        start=live_date,
        end=live_date,
        entry_date=live_date,
        exit_date=live_date,
    )
    raw, _ = build_candidate_snapshots(args.price_dir, [period], args.min_price_rows)
    if raw.empty:
        raise RuntimeError(f"No live candidate snapshot could be built for {live_date.date()}")
    scored = add_rule_flags(raw, args.top_n_universe)
    scored = add_secondary_scores(scored)
    out_path = args.out_dir / f"live_candidate_snapshot_{live_date.date()}.parquet"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(out_path, index=False)
    return scored


def parse_symbols(value: Any) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip().upper() for part in str(value).split(",") if part.strip()]


def latest_period_symbols(strategy_name: str, out_dir: Path) -> list[str]:
    paths = [
        out_dir / f"persistence_{strategy_name}_periods.csv",
        out_dir / f"{strategy_name}_periods.csv",
    ]
    path = next((candidate for candidate in paths if candidate.exists()), None)
    if path is None:
        return []
    df = pd.read_csv(path)
    if df.empty or "symbols" not in df:
        return []
    return parse_symbols(df.sort_values("period_id").iloc[-1]["symbols"])


def previous_return_state(symbols: list[str], out_dir: Path) -> dict[str, float]:
    path = out_dir / "candidate_snapshot_scores.parquet"
    if not path.exists() or not symbols:
        return {}
    scored = pd.read_parquet(path, columns=["period_id", "symbol", "forward_return_pct"])
    if scored.empty:
        return {}
    last_pid = scored["period_id"].max()
    prev = scored[scored["period_id"].eq(last_pid) & scored["symbol"].isin(symbols)]
    return {
        str(row.symbol).upper(): float(row.forward_return_pct)
        for row in prev.itertuples(index=False)
        if pd.notna(row.forward_return_pct)
    }


def live_strategy_configs() -> list[LiveConfig]:
    anti_chase_mask = lambda group: group["trend_gate"].fillna(False) & group["volume_pctile_252d"].le(70).fillna(False)
    return [
        LiveConfig("baseline_score_top10", fresh("controlled_score")),
        LiveConfig("rotate3_score", rotate_worst("controlled_score", 3)),
        LiveConfig("anti_chase_fresh", fresh("anti_chase_score", anti_chase_mask)),
        LiveConfig("core6_score_sat4_anti", core_satellite("controlled_score", "anti_chase_score", 6, 2)),
        LiveConfig("adaptive_breadth", adaptive_breadth),
        LiveConfig("winner_trail_10_cap2", winner_trailing_hold(winner_threshold_pct=10.0, max_winners=2)),
        LiveConfig("winner_trail_40_cap1", winner_trailing_hold(winner_threshold_pct=40.0, max_winners=1)),
    ]


def company_map(out_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for path in sorted(out_dir.glob("live_signal_*_all_strategies.csv")):
        try:
            df = pd.read_csv(path, usecols=["symbol", "company_name"])
        except Exception:
            continue
        for row in df.dropna(subset=["symbol"]).itertuples(index=False):
            if pd.notna(row.company_name):
                mapping[str(row.symbol).upper()] = str(row.company_name)
    trade_path = PROJECT_ROOT / "data/processed/trade_log_enriched.csv"
    if trade_path.exists():
        try:
            df = pd.read_csv(trade_path, usecols=["Ticker", "Stock Name"])
            for row in df.dropna(subset=["Ticker"]).itertuples(index=False):
                mapping.setdefault(str(row.Ticker).upper(), str(getattr(row, "_1", "")) or str(row.Ticker).upper())
        except Exception:
            pass
    return mapping


def choose_standard(scored: pd.DataFrame, out_dir: Path) -> dict[str, list[str]]:
    picks: dict[str, list[str]] = {}
    for config in live_strategy_configs():
        holdings = latest_period_symbols(config.name, out_dir)
        state = {"last_returns": previous_return_state(holdings, out_dir)}
        picks[config.name] = fill_to_ten(scored, config.chooser(scored, holdings, state))
    return picks


def choose_consensus(base_picks: dict[str, list[str]]) -> dict[str, list[str]]:
    base_names = ["rotate3_score", "adaptive_breadth", "core6_score_sat4_anti", "anti_chase_fresh", "winner_trail_10_cap2"]
    base_rows = {
        name: pd.Series({"symbol_list": base_picks.get(name, [])})
        for name in base_names
    }
    configs = {
        "consensus5_votes_top10": (1, None),
        "consensus5_min2_fill": (2, None),
        "consensus5_min3_fill": (3, None),
        "consensus5_top3each": (1, 3),
    }
    out: dict[str, list[str]] = {}
    for name, (min_votes, top_k_each) in configs.items():
        symbols, _ = consensus_symbols(base_rows, min_votes=min_votes, top_k_each=top_k_each)
        out[name] = symbols
    return out


def build_live_signal(
    scored: pd.DataFrame, out_dir: Path, live_date: str, *, names: dict[str, str] | None = None
) -> pd.DataFrame:
    by_symbol = scored.set_index("symbol")
    if names is None:
        names = company_map(out_dir)
    picks = choose_standard(scored, out_dir)
    picks.update(choose_consensus(picks))
    rows: list[dict[str, Any]] = []
    for strategy, symbols in picks.items():
        previous = set(latest_period_symbols(strategy, out_dir))
        chosen = list(dict.fromkeys(symbols))[:SLOTS]
        for rank, symbol in enumerate(chosen, start=1):
            row = by_symbol.loc[symbol] if symbol in by_symbol.index else pd.Series(dtype=object)
            rows.append(
                {
                    "signal_date": live_date,
                    "strategy": strategy,
                    "rank": rank,
                    "symbol": symbol,
                    "company_name": names.get(symbol, symbol),
                    "action": "KEEP" if symbol in previous else "BUY",
                    "prev_held": symbol in previous,
                    "close": row.get("close", np.nan),
                    "turnover_rank": row.get("turnover_rank", np.nan),
                    "controlled_score": row.get("controlled_score", np.nan),
                    "score_percentile": row.get("score_percentile", np.nan),
                    "trend_gate": row.get("trend_gate", np.nan),
                    "ret_63d_pct": row.get("ret_63d_pct", np.nan),
                    "ret_126d_pct": row.get("ret_126d_pct", np.nan),
                }
            )
        for symbol in sorted(previous - set(chosen)):
            rows.append(
                {
                    "signal_date": live_date,
                    "strategy": strategy,
                    "rank": np.nan,
                    "symbol": symbol,
                    "company_name": names.get(symbol, symbol),
                    "action": "SELL",
                    "prev_held": True,
                    "close": np.nan,
                    "turnover_rank": np.nan,
                    "controlled_score": np.nan,
                    "score_percentile": np.nan,
                    "trend_gate": np.nan,
                    "ret_63d_pct": np.nan,
                    "ret_126d_pct": np.nan,
                }
            )
    live = pd.DataFrame(rows)
    live.to_csv(out_dir / f"live_signal_{live_date}_all_strategies.csv", index=False)
    summary = live[live["action"].ne("SELL")].groupby("strategy").size().reset_index(name="active_positions")
    summary.to_csv(out_dir / f"live_signal_{live_date}_all_strategies_summary.csv", index=False)
    return live


def main() -> int:
    args = parse_args()
    live_date = str(pd.Timestamp(args.live_date).date())
    scored = build_live_snapshot(args)
    live = build_live_signal(scored, args.out_dir, live_date)
    print(f"Wrote {args.out_dir / f'live_candidate_snapshot_{live_date}.parquet'}")
    print(f"Wrote {args.out_dir / f'live_signal_{live_date}_all_strategies.csv'}")
    print(f"Rows: {len(live)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
