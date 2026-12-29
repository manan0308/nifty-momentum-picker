#!/usr/bin/env python3
"""Consensus baskets across existing mined strategies.

The point is to test overlap robustness without inventing another technical
indicator. Each period's basket is built only from names already selected by
the existing strategy variants, then evaluated with the strict next-close daily
ledger from `run_strict_bias_audit.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from run_strict_bias_audit import BASE_DIR, run_daily_backtest, summarize


BASE_STRATEGIES = {
    "rotate3_score": BASE_DIR / "persistence_rotate3_score_periods.csv",
    "adaptive_breadth": BASE_DIR / "persistence_adaptive_breadth_periods.csv",
    "core6_score_sat4_anti": BASE_DIR / "persistence_core6_score_sat4_anti_periods.csv",
    "anti_chase_fresh": BASE_DIR / "persistence_anti_chase_fresh_periods.csv",
    "winner_trail_10_cap2": BASE_DIR / "persistence_winner_trail_10_cap2_periods.csv",
}


def parse_symbols(value: str) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip().upper() for part in str(value).split(",") if part.strip()]


def load_base() -> dict[str, pd.DataFrame]:
    out = {}
    for name, path in BASE_STRATEGIES.items():
        df = pd.read_csv(path, parse_dates=["entry_date", "exit_date"])
        df["symbol_list"] = df["symbols"].map(parse_symbols)
        out[name] = df
    return out


def consensus_symbols(base_rows: dict[str, pd.Series], min_votes: int = 1, top_k_each: int | None = None) -> tuple[list[str], pd.DataFrame]:
    records = []
    for strategy, row in base_rows.items():
        symbols = list(row["symbol_list"])
        if top_k_each is not None:
            symbols = symbols[:top_k_each]
        for rank, symbol in enumerate(symbols, start=1):
            records.append({"symbol": symbol, "source_strategy": strategy, "rank": rank})
    votes = pd.DataFrame(records)
    if votes.empty:
        return [], votes
    agg = (
        votes.groupby("symbol")
        .agg(votes=("source_strategy", "nunique"), avg_rank=("rank", "mean"), best_rank=("rank", "min"))
        .reset_index()
    )
    qualified = agg[agg["votes"].ge(min_votes)].copy()
    if len(qualified) < 10 and min_votes > 1:
        fallback = agg[~agg["symbol"].isin(qualified["symbol"])].copy()
        qualified = pd.concat([qualified, fallback], ignore_index=True)
    qualified = qualified.sort_values(["votes", "avg_rank", "best_rank", "symbol"], ascending=[False, True, True, True])
    return qualified["symbol"].head(10).tolist(), qualified


def build_consensus_periods(base: dict[str, pd.DataFrame], name: str, min_votes: int, top_k_each: int | None = None) -> pd.DataFrame:
    reference = next(iter(base.values()))[
        ["period_id", "period_label", "entry_date", "exit_date"]
    ].copy()
    rows = []
    for _, ref in reference.iterrows():
        pid = int(ref["period_id"])
        base_rows = {
            strategy: df[df["period_id"].eq(pid)].iloc[0]
            for strategy, df in base.items()
            if not df[df["period_id"].eq(pid)].empty
        }
        symbols, detail = consensus_symbols(base_rows, min_votes=min_votes, top_k_each=top_k_each)
        vote_counts = detail.set_index("symbol")["votes"].to_dict() if not detail.empty else {}
        rows.append(
            {
                "strategy": name,
                "period_id": pid,
                "period_label": ref["period_label"],
                "entry_date": ref["entry_date"],
                "exit_date": ref["exit_date"],
                "symbols": ",".join(symbols),
                "avg_votes_selected": np.mean([vote_counts.get(symbol, 0) for symbol in symbols]) if symbols else np.nan,
                "min_votes_selected": min([vote_counts.get(symbol, 0) for symbol in symbols]) if symbols else np.nan,
                "max_votes_selected": max([vote_counts.get(symbol, 0) for symbol in symbols]) if symbols else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    base = load_base()
    configs = [
        ("consensus5_votes_top10", 1, None),
        ("consensus5_min2_fill", 2, None),
        ("consensus5_min3_fill", 3, None),
        ("consensus5_top3each", 1, 3),
    ]

    all_periods = []
    all_summary = []
    all_curves = []
    all_trades = []
    all_missing = []
    for name, min_votes, top_k_each in configs:
        periods = build_consensus_periods(base, name, min_votes=min_votes, top_k_each=top_k_each)
        periods.to_csv(BASE_DIR / f"{name}_periods.csv", index=False)
        curve, trades, missing = run_daily_backtest(periods, "next_close")
        curve.insert(0, "strategy", name)
        trades.insert(0, "strategy", name)
        missing.insert(0, "strategy", name)
        metrics = summarize(name, "consensus", "next_close", curve, trades)
        all_periods.append(periods)
        all_summary.append(metrics)
        all_curves.append(curve)
        all_trades.append(trades)
        all_missing.append(missing)

    summary = pd.concat(all_summary, ignore_index=True)
    curves = pd.concat(all_curves, ignore_index=True)
    trades = pd.concat(all_trades, ignore_index=True)
    missing = pd.concat(all_missing, ignore_index=True) if any(not m.empty for m in all_missing) else pd.DataFrame()
    periods_all = pd.concat(all_periods, ignore_index=True)

    summary.to_csv(BASE_DIR / "consensus_strategy_summary.csv", index=False)
    curves.to_csv(BASE_DIR / "consensus_strategy_daily_curves.csv", index=False)
    trades.to_csv(BASE_DIR / "consensus_strategy_trade_ledger.csv", index=False)
    missing.to_csv(BASE_DIR / "consensus_strategy_missing_prices.csv", index=False)
    periods_all.to_csv(BASE_DIR / "consensus_strategy_periods_all.csv", index=False)

    view = summary[summary["slice"].isin(["full_2020_2026", "holdout_post_2024", "2025"])].sort_values(["slice", "sharpe"], ascending=[True, False])
    print(view.to_string(index=False))
    print(f"\nWrote {BASE_DIR / 'consensus_strategy_summary.csv'}")


if __name__ == "__main__":
    main()
