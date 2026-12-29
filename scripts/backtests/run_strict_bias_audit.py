#!/usr/bin/env python3
"""Strict no-lookahead audit for the mined universe strategies.

The earlier persistence experiments are useful for idea generation, but they
compound precomputed forward period returns and approximate Sharpe by smoothing
period returns across days. This script rebuilds the ledger from actual daily
closes:

* selections are read from signal-date basket files;
* strict mode executes at the next trading-day close after the signal date;
* missing buy prices become cash sleeves instead of being filtered in advance;
* NAV is marked daily from close prices;
* turnover and Groww-style delivery costs are charged at each rebalance.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "backtests/observed_calendar_top700/current"
PRICE_DIR = Path(os.environ.get("MOMENTUM_PRICE_DIR", str(PROJECT_ROOT / "data/cache/dhan_ohlcv/daily")))
START_CAPITAL = 500_000.0
SLOTS = 10


@dataclass(frozen=True)
class StrategyFile:
    name: str
    filename: str
    family: str


STRATEGIES = [
    StrategyFile("baseline_score_top10", "persistence_baseline_score_top10_periods.csv", "simple"),
    StrategyFile("rotate3_score", "persistence_rotate3_score_periods.csv", "simple"),
    StrategyFile("anti_chase_fresh", "persistence_anti_chase_fresh_periods.csv", "posthoc"),
    StrategyFile("core6_score_sat4_anti", "persistence_core6_score_sat4_anti_periods.csv", "posthoc"),
    StrategyFile("adaptive_breadth", "persistence_adaptive_breadth_periods.csv", "posthoc"),
    StrategyFile("winner_trail_40_cap1", "persistence_winner_trail_40_cap1_periods.csv", "posthoc_exception"),
    StrategyFile("winner_trail_10_cap2", "persistence_winner_trail_10_cap2_periods.csv", "overfit_probe"),
]


def groww_delivery_cost(value: float, side: str) -> float:
    if value <= 1e-9:
        return 0.0
    brokerage = max(min(0.001 * value, 20.0), 5.0)
    stt = 0.001 * value
    stamp = 0.00015 * value if side == "buy" else 0.0
    exchange = 0.0000297 * value
    sebi = 0.000001 * value
    ipft = 0.000001 * value
    dp = 20.0 if side == "sell" and value >= 100.0 else 0.0
    gst = 0.18 * (brokerage + exchange + sebi + ipft + dp)
    return brokerage + stt + stamp + exchange + sebi + ipft + dp + gst


def parse_symbols(value: str) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip().upper() for part in str(value).split(",") if part.strip()]


def load_market_dates(price_dir: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    for symbol in ["HDFCBANK", "RELIANCE", "ICICIBANK", "INFY", "TCS"]:
        path = price_dir / f"{symbol}.parquet"
        if path.exists():
            dates = pd.to_datetime(pd.read_parquet(path, columns=["date"])["date"])
            dates = pd.DatetimeIndex(sorted(dates.dropna().unique()))
            dates = dates[(dates >= start) & (dates <= end)]
            if len(dates):
                return dates

    all_dates: set[pd.Timestamp] = set()
    for path in price_dir.glob("*.parquet"):
        dates = pd.to_datetime(pd.read_parquet(path, columns=["date"])["date"])
        all_dates.update(pd.Timestamp(d) for d in dates.dropna())
    dates = pd.DatetimeIndex(sorted(all_dates))
    return dates[(dates >= start) & (dates <= end)]


def load_close_series(symbols: Iterable[str], market_dates: pd.DatetimeIndex) -> dict[str, pd.Series]:
    close: dict[str, pd.Series] = {}
    for symbol in sorted(set(symbols)):
        path = PRICE_DIR / f"{symbol}.parquet"
        if not path.exists():
            close[symbol] = pd.Series(index=market_dates, dtype=float)
            continue
        df = pd.read_parquet(path, columns=["date", "close"])
        df["date"] = pd.to_datetime(df["date"])
        s = (
            df.dropna(subset=["date"])
            .sort_values("date")
            .drop_duplicates("date", keep="last")
            .set_index("date")["close"]
            .astype(float)
        )
        # Keep raw execution-day availability intact. Daily mark-to-market can
        # fall back to last known prices, but buys must not execute on ffilled
        # stale closes.
        close[symbol] = s.reindex(market_dates)
    return close


def execution_date(market_dates: pd.DatetimeIndex, signal_date: pd.Timestamp, mode: str) -> pd.Timestamp | None:
    side = "right" if mode == "next_close" else "left"
    idx = market_dates.searchsorted(signal_date, side=side)
    if idx >= len(market_dates):
        return None
    return pd.Timestamp(market_dates[idx])


def value_holdings(
    shares: dict[str, float],
    close: dict[str, pd.Series],
    date: pd.Timestamp,
    last_prices: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    values: dict[str, float] = {}
    for symbol, qty in shares.items():
        price = close.get(symbol, pd.Series(dtype=float)).get(date, np.nan)
        if not np.isfinite(price) or price <= 0:
            price = last_prices.get(symbol, np.nan)
        if np.isfinite(price) and price > 0:
            last_prices[symbol] = float(price)
            values[symbol] = float(qty * price)
        else:
            values[symbol] = 0.0
    return values, last_prices


def run_daily_backtest(periods: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = periods.copy()
    rows["entry_date"] = pd.to_datetime(rows["entry_date"])
    rows["exit_date"] = pd.to_datetime(rows["exit_date"])
    rows["symbol_list"] = rows["symbols"].map(parse_symbols)

    start = rows["entry_date"].min() - pd.Timedelta(days=10)
    end = max(rows["exit_date"].max(), pd.Timestamp("2026-04-30")) + pd.Timedelta(days=5)
    market_dates = load_market_dates(PRICE_DIR, start, end)
    rows["execution_date"] = rows["entry_date"].map(lambda d: execution_date(market_dates, d, mode))
    rows = rows.dropna(subset=["execution_date"]).sort_values("execution_date").reset_index(drop=True)
    if rows.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    selected_symbols = sorted({symbol for symbols in rows["symbol_list"] for symbol in symbols})
    close = load_close_series(selected_symbols, market_dates)
    rebalance_by_date = {pd.Timestamp(row.execution_date): row for row in rows.itertuples(index=False)}
    first_date = pd.Timestamp(rows["execution_date"].min())
    last_exit = pd.Timestamp(rows["exit_date"].max())
    last_idx = market_dates.searchsorted(last_exit, side="right") - 1
    if last_idx < 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    last_date = pd.Timestamp(market_dates[last_idx])
    sim_dates = market_dates[(market_dates >= first_date) & (market_dates <= last_date)]

    cash = START_CAPITAL
    shares: dict[str, float] = {}
    holdings: list[str] = []
    last_prices: dict[str, float] = {}
    nav_prev = START_CAPITAL
    nav_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    missing_rows: list[dict[str, object]] = []

    for date in sim_dates:
        holding_values, last_prices = value_holdings(shares, close, pd.Timestamp(date), last_prices)
        nav_before = cash + sum(holding_values.values())
        cost = 0.0
        buy_value = 0.0
        sell_value = 0.0
        missing_symbols: list[str] = []

        if pd.Timestamp(date) in rebalance_by_date:
            row = rebalance_by_date[pd.Timestamp(date)]
            chosen = list(row.symbol_list)
            previous_holdings = set(holdings)
            valid_symbols = []
            for symbol in chosen:
                price = close.get(symbol, pd.Series(dtype=float)).get(pd.Timestamp(date), np.nan)
                if np.isfinite(price) and price > 0:
                    valid_symbols.append(symbol)
                else:
                    missing_symbols.append(symbol)

            pre_cost_target = {symbol: nav_before / SLOTS for symbol in valid_symbols}
            all_symbols = set(holding_values) | set(pre_cost_target)
            buys = {
                symbol: max(pre_cost_target.get(symbol, 0.0) - holding_values.get(symbol, 0.0), 0.0)
                for symbol in all_symbols
            }
            sells = {
                symbol: max(holding_values.get(symbol, 0.0) - pre_cost_target.get(symbol, 0.0), 0.0)
                for symbol in all_symbols
            }
            buy_value = float(sum(buys.values()))
            sell_value = float(sum(sells.values()))
            cost = float(
                sum(groww_delivery_cost(v, "buy") for v in buys.values())
                + sum(groww_delivery_cost(v, "sell") for v in sells.values())
            )

            invest_nav = max(nav_before - cost, 0.0)
            target_values = {symbol: invest_nav / SLOTS for symbol in valid_symbols}
            new_shares: dict[str, float] = {}
            for symbol, value in target_values.items():
                price = float(close[symbol].get(pd.Timestamp(date)))
                new_shares[symbol] = value / price if price > 0 else 0.0
                last_prices[symbol] = price
            shares = new_shares
            holdings = valid_symbols
            cash = invest_nav - sum(target_values.values())
            nav_after = cash + sum(target_values.values())

            trade_rows.append(
                {
                    "date": pd.Timestamp(date),
                    "period_id": int(row.period_id),
                    "period_label": row.period_label,
                    "signal_date": pd.Timestamp(row.entry_date),
                    "execution_date": pd.Timestamp(date),
                    "chosen_count": len(chosen),
                    "valid_count": len(valid_symbols),
                    "missing_count": len(missing_symbols),
                    "kept_count": len(previous_holdings & set(valid_symbols)),
                    "buy_value": buy_value,
                    "sell_value": sell_value,
                    "turnover_pct_nav": (buy_value + sell_value) / nav_before * 100.0 if nav_before else np.nan,
                    "cost": cost,
                    "cost_bps_nav": cost / nav_before * 10000.0 if nav_before else np.nan,
                    "cash_after_rebalance": cash,
                    "nav_after_rebalance": nav_after,
                    "symbols": ",".join(valid_symbols),
                    "missing_symbols": ",".join(missing_symbols),
                }
            )
            for symbol in missing_symbols:
                missing_rows.append(
                    {
                        "date": pd.Timestamp(date),
                        "period_id": int(row.period_id),
                        "signal_date": pd.Timestamp(row.entry_date),
                        "symbol": symbol,
                        "reason": "missing execution close",
                    }
                )
        else:
            nav_after = nav_before

        if pd.Timestamp(date) == last_date and shares:
            final_values, last_prices = value_holdings(shares, close, pd.Timestamp(date), last_prices)
            final_sell_value = float(sum(final_values.values()))
            final_cost = float(sum(groww_delivery_cost(v, "sell") for v in final_values.values()))
            cash = cash + final_sell_value - final_cost
            shares = {}
            holdings = []
            sell_value += final_sell_value
            cost += final_cost
            nav_after = cash
            trade_rows.append(
                {
                    "date": pd.Timestamp(date),
                    "period_id": -1,
                    "period_label": "final_liquidation",
                    "signal_date": pd.NaT,
                    "execution_date": pd.Timestamp(date),
                    "chosen_count": 0,
                    "valid_count": 0,
                    "missing_count": 0,
                    "kept_count": 0,
                    "buy_value": 0.0,
                    "sell_value": final_sell_value,
                    "turnover_pct_nav": final_sell_value / nav_before * 100.0 if nav_before else np.nan,
                    "cost": final_cost,
                    "cost_bps_nav": final_cost / nav_before * 10000.0 if nav_before else np.nan,
                    "cash_after_rebalance": cash,
                    "nav_after_rebalance": nav_after,
                    "symbols": "",
                    "missing_symbols": "",
                    "is_final_liquidation": True,
                }
            )

        daily_return = nav_after / nav_prev - 1.0 if nav_prev else np.nan
        nav_rows.append(
            {
                "date": pd.Timestamp(date),
                "nav": nav_after,
                "cash": cash,
                "daily_return": daily_return,
                "holdings_count": len(holdings),
                "cost": cost,
                "buy_value": buy_value,
                "sell_value": sell_value,
                "missing_count": len(missing_symbols),
            }
        )
        nav_prev = nav_after

    return pd.DataFrame(nav_rows), pd.DataFrame(trade_rows), pd.DataFrame(missing_rows)


def metric_slice(
    strategy: str,
    family: str,
    mode: str,
    curve: pd.DataFrame,
    trades: pd.DataFrame,
    slice_name: str,
    start: str | None,
    end: str | None,
) -> dict[str, object]:
    view = curve.copy()
    if start:
        view = view[view["date"] >= pd.Timestamp(start)]
    if end:
        view = view[view["date"] <= pd.Timestamp(end)]
    trade_view = trades.copy()
    if start:
        trade_view = trade_view[trade_view["date"] >= pd.Timestamp(start)]
    if end:
        trade_view = trade_view[trade_view["date"] <= pd.Timestamp(end)]
    non_final_trade_view = (
        trade_view[~trade_view["is_final_liquidation"].eq(True)]
        if "is_final_liquidation" in trade_view
        else trade_view
    )
    if len(view) < 2:
        return {
            "strategy": strategy,
            "family": family,
            "execution_mode": mode,
            "slice": slice_name,
            "days": len(view),
            "total_return_pct": np.nan,
            "cagr_pct": np.nan,
            "sharpe": np.nan,
            "ann_vol_pct": np.nan,
            "max_drawdown_pct": np.nan,
            "avg_turnover_pct": np.nan,
            "total_cost": trade_view["cost"].sum() if "cost" in trade_view else 0.0,
            "missing_execution_closes": trade_view["missing_count"].sum() if "missing_count" in trade_view else 0,
        }

    start_nav = START_CAPITAL if start is None else float(view["nav"].iloc[0])
    end_nav = float(view["nav"].iloc[-1])
    total_return = end_nav / start_nav - 1.0 if start_nav > 0 else np.nan
    calendar_days = max((view["date"].iloc[-1] - view["date"].iloc[0]).days, 1)
    cagr = (end_nav / start_nav) ** (365.25 / calendar_days) - 1.0 if start_nav > 0 else np.nan
    if start is None and "daily_return" in view:
        rets = view["daily_return"].replace([np.inf, -np.inf], np.nan).dropna()
    else:
        rets = view["nav"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if len(rets) > 2 and rets.std(ddof=1) > 0:
        sharpe = rets.mean() / rets.std(ddof=1) * np.sqrt(252)
        ann_vol = rets.std(ddof=1) * np.sqrt(252)
    else:
        sharpe = np.nan
        ann_vol = np.nan
    drawdown = view["nav"] / view["nav"].cummax() - 1.0

    return {
        "strategy": strategy,
        "family": family,
        "execution_mode": mode,
        "slice": slice_name,
        "days": int(len(view)),
        "start_nav": start_nav,
        "end_nav": end_nav,
        "total_return_pct": total_return * 100.0,
        "cagr_pct": cagr * 100.0,
        "sharpe": sharpe,
        "ann_vol_pct": ann_vol * 100.0 if np.isfinite(ann_vol) else np.nan,
        "max_drawdown_pct": drawdown.min() * 100.0,
        "avg_turnover_pct": non_final_trade_view["turnover_pct_nav"].mean() if "turnover_pct_nav" in non_final_trade_view else np.nan,
        "total_cost": trade_view["cost"].sum() if "cost" in trade_view else 0.0,
        "missing_execution_closes": int(trade_view["missing_count"].sum()) if "missing_count" in trade_view else 0,
    }


def summarize(strategy: str, family: str, mode: str, curve: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    slices = [
        ("full_2020_2026", None, None),
        ("train_pre_2024", None, "2023-12-31"),
        ("holdout_post_2024", "2024-01-01", None),
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
        ("2026", "2026-01-01", None),
    ]
    return pd.DataFrame([metric_slice(strategy, family, mode, curve, trades, *s) for s in slices])


def md_table(frame: pd.DataFrame, digits: int = 2) -> str:
    if frame.empty:
        return "_No rows._"
    lines = [
        "| " + " | ".join(frame.columns) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
    ]
    for _, row in frame.iterrows():
        vals = []
        for value in row.tolist():
            if pd.isna(value):
                vals.append("")
            elif isinstance(value, (float, np.floating)):
                vals.append(f"{float(value):.{digits}f}")
            else:
                vals.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_report(summary: pd.DataFrame, timing: pd.DataFrame) -> None:
    strict = summary[summary["execution_mode"].eq("next_close")]
    full = strict[strict["slice"].eq("full_2020_2026")].sort_values("cagr_pct", ascending=False)
    post = strict[strict["slice"].eq("holdout_post_2024")].sort_values("total_return_pct", ascending=False)
    y2025 = strict[strict["slice"].eq("2025")].sort_values("total_return_pct", ascending=False)
    timing_view = timing.sort_values("timing_total_return_delta_pp")

    cols = [
        "strategy",
        "family",
        "total_return_pct",
        "cagr_pct",
        "sharpe",
        "ann_vol_pct",
        "max_drawdown_pct",
        "avg_turnover_pct",
        "total_cost",
        "missing_execution_closes",
    ]
    timing_cols = [
        "strategy",
        "same_close_total_return_pct",
        "next_close_total_return_pct",
        "timing_total_return_delta_pp",
        "same_close_sharpe",
        "next_close_sharpe",
    ]
    lines = [
        "# Strict Bias Audit",
        "",
        "This replaces the period-return research ledger with a daily mark-to-market ledger. Strict mode treats each basket as a signal at the rebalance-date close and executes at the next trading-day close, so it does not assume you knew the final close before placing the trade.",
        "",
        "## Fixes Applied",
        "",
        "- Removed the future-return availability filter from `run_persistence_experiments.py::ranked`; selections no longer depend on whether a later sell price exists.",
        "- Missing execution prices are left as cash sleeves and logged instead of being silently removed before ranking.",
        "- Sharpe is now computed from real daily NAV changes, not smoothed holding-period returns.",
        "- Post-hoc variants are labelled by family so they are not promoted just because they fit 2024-2026 better.",
        "",
        "## Strict Full Period",
        md_table(full[cols], digits=2),
        "",
        "## Strict Holdout Post-2024",
        md_table(post[cols], digits=2),
        "",
        "## Strict 2025 Stress",
        md_table(y2025[cols], digits=2),
        "",
        "## Signal Timing Sensitivity",
        "",
        "Negative delta means the old same-close assumption was flattering the result.",
        md_table(timing_view[timing_cols], digits=2),
        "",
        "## Promotion Gate",
        "",
        "Promote only `rotate3_score` as the clean baseline for further live/paper tracking. Treat `adaptive_breadth`, `anti_chase_fresh`, `core6_score_sat4_anti`, and all winner-trail variants as research-only until they pass a predeclared forward window. `winner_trail_40_cap1` is the least-bad exception idea, but it is still post-hoc because it was inspired by MTAR-style sell-too-early analysis.",
    ]
    (BASE_DIR / "strict_bias_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    all_summaries: list[pd.DataFrame] = []
    timing_rows: list[dict[str, object]] = []

    for strat in STRATEGIES:
        path = BASE_DIR / strat.filename
        if not path.exists():
            print(f"SKIP missing {path}")
            continue
        periods = pd.read_csv(path)
        mode_metrics: dict[str, pd.DataFrame] = {}
        for mode in ["same_close", "next_close"]:
            curve, trades, missing = run_daily_backtest(periods, mode)
            if curve.empty:
                continue
            curve.insert(0, "strategy", strat.name)
            curve.insert(1, "execution_mode", mode)
            trades.insert(0, "strategy", strat.name)
            trades.insert(1, "execution_mode", mode)
            missing.insert(0, "strategy", strat.name)
            missing.insert(1, "execution_mode", mode)

            curve.to_csv(BASE_DIR / f"strict_daily_curve_{strat.name}_{mode}.csv", index=False)
            trades.to_csv(BASE_DIR / f"strict_trade_ledger_{strat.name}_{mode}.csv", index=False)
            missing.to_csv(BASE_DIR / f"strict_missing_prices_{strat.name}_{mode}.csv", index=False)

            metrics = summarize(strat.name, strat.family, mode, curve, trades)
            mode_metrics[mode] = metrics
            all_summaries.append(metrics)

        if {"same_close", "next_close"}.issubset(mode_metrics):
            same = mode_metrics["same_close"].query("slice == 'full_2020_2026'").iloc[0]
            nxt = mode_metrics["next_close"].query("slice == 'full_2020_2026'").iloc[0]
            timing_rows.append(
                {
                    "strategy": strat.name,
                    "same_close_total_return_pct": same["total_return_pct"],
                    "next_close_total_return_pct": nxt["total_return_pct"],
                    "timing_total_return_delta_pp": nxt["total_return_pct"] - same["total_return_pct"],
                    "same_close_sharpe": same["sharpe"],
                    "next_close_sharpe": nxt["sharpe"],
                }
            )

    summary = pd.concat(all_summaries, ignore_index=True)
    timing = pd.DataFrame(timing_rows)
    summary.to_csv(BASE_DIR / "strict_bias_audit_summary.csv", index=False)
    timing.to_csv(BASE_DIR / "strict_signal_timing_sensitivity.csv", index=False)
    write_report(summary, timing)

    view = summary[
        summary["execution_mode"].eq("next_close")
        & summary["slice"].isin(["full_2020_2026", "holdout_post_2024", "2025", "2026"])
    ].sort_values(["slice", "cagr_pct"], ascending=[True, False])
    print(view.to_string(index=False))
    print(f"\nWrote {BASE_DIR / 'strict_bias_audit_summary.csv'}")
    print(f"Wrote {BASE_DIR / 'strict_bias_audit_report.md'}")


if __name__ == "__main__":
    main()
