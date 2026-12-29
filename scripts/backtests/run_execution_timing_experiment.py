#!/usr/bin/env python3
"""Compare next-close, next-open, and split open/close execution.

The canonical strict audit uses next trading-day close fills. This experiment
keeps the same signal baskets and changes only the execution assumption so we
can decide whether live Monday-open execution is worth the added gap/slippage
risk.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from run_strict_bias_audit import (
    BASE_DIR,
    PRICE_DIR,
    SLOTS,
    START_CAPITAL,
    STRATEGIES,
    StrategyFile,
    groww_delivery_cost,
    parse_symbols,
    summarize,
)


CONSENSUS_STRATEGIES = [
    StrategyFile("consensus5_votes_top10", "consensus5_votes_top10_periods.csv", "consensus"),
    StrategyFile("consensus5_min2_fill", "consensus5_min2_fill_periods.csv", "consensus"),
    StrategyFile("consensus5_min3_fill", "consensus5_min3_fill_periods.csv", "consensus"),
    StrategyFile("consensus5_top3each", "consensus5_top3each_periods.csv", "consensus"),
]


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


def execution_date(market_dates: pd.DatetimeIndex, signal_date: pd.Timestamp) -> pd.Timestamp | None:
    idx = market_dates.searchsorted(signal_date, side="right")
    if idx >= len(market_dates):
        return None
    return pd.Timestamp(market_dates[idx])


def load_price_series(symbols: Iterable[str], market_dates: pd.DatetimeIndex) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    opens: dict[str, pd.Series] = {}
    closes: dict[str, pd.Series] = {}
    for symbol in sorted(set(symbols)):
        path = PRICE_DIR / f"{symbol}.parquet"
        if not path.exists():
            opens[symbol] = pd.Series(index=market_dates, dtype=float)
            closes[symbol] = pd.Series(index=market_dates, dtype=float)
            continue
        df = pd.read_parquet(path, columns=["date", "open", "close"])
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")
        opens[symbol] = df.set_index("date")["open"].astype(float).reindex(market_dates)
        closes[symbol] = df.set_index("date")["close"].astype(float).reindex(market_dates)
    return opens, closes


def value_holdings(
    shares: dict[str, float],
    prices: dict[str, pd.Series],
    date: pd.Timestamp,
    last_prices: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    values: dict[str, float] = {}
    for symbol, qty in shares.items():
        price = prices.get(symbol, pd.Series(dtype=float)).get(date, np.nan)
        if not np.isfinite(price) or price <= 0:
            price = last_prices.get(symbol, np.nan)
        if np.isfinite(price) and price > 0:
            last_prices[symbol] = float(price)
            values[symbol] = float(qty * price)
        else:
            values[symbol] = 0.0
    return values, last_prices


def apply_rebalance(
    *,
    shares: dict[str, float],
    cash: float,
    chosen: list[str],
    prices: dict[str, pd.Series],
    date: pd.Timestamp,
    fraction: float,
    last_prices: dict[str, float],
) -> tuple[dict[str, float], float, dict[str, float], float, float, float, list[str]]:
    holding_values, last_prices = value_holdings(shares, prices, date, last_prices)
    nav_before = cash + sum(holding_values.values())
    valid_symbols = []
    missing_symbols = []
    for symbol in chosen:
        price = prices.get(symbol, pd.Series(dtype=float)).get(date, np.nan)
        if np.isfinite(price) and price > 0:
            valid_symbols.append(symbol)
        else:
            missing_symbols.append(symbol)

    target = {symbol: nav_before / SLOTS for symbol in valid_symbols}
    all_symbols = set(holding_values) | set(target)
    desired_trade = {symbol: target.get(symbol, 0.0) - holding_values.get(symbol, 0.0) for symbol in all_symbols}
    trade = {symbol: delta * fraction for symbol, delta in desired_trade.items()}
    buy_value = float(sum(max(delta, 0.0) for delta in trade.values()))
    sell_value = float(sum(max(-delta, 0.0) for delta in trade.values()))
    cost = float(
        sum(groww_delivery_cost(max(delta, 0.0), "buy") for delta in trade.values())
        + sum(groww_delivery_cost(max(-delta, 0.0), "sell") for delta in trade.values())
    )

    new_shares = dict(shares)
    cash_after = cash - buy_value + sell_value - cost
    for symbol, delta_value in trade.items():
        price = prices.get(symbol, pd.Series(dtype=float)).get(date, np.nan)
        if not np.isfinite(price) or price <= 0:
            continue
        qty_delta = delta_value / float(price)
        new_qty = new_shares.get(symbol, 0.0) + qty_delta
        if abs(new_qty) < 1e-10:
            new_shares.pop(symbol, None)
        else:
            new_shares[symbol] = new_qty
        last_prices[symbol] = float(price)
    return new_shares, cash_after, last_prices, buy_value, sell_value, cost, missing_symbols


def run_timing_backtest(periods: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = periods.copy()
    rows["entry_date"] = pd.to_datetime(rows["entry_date"])
    rows["exit_date"] = pd.to_datetime(rows["exit_date"])
    rows["symbol_list"] = rows["symbols"].map(parse_symbols)
    start = rows["entry_date"].min() - pd.Timedelta(days=10)
    end = max(rows["exit_date"].max(), pd.Timestamp("2026-04-30")) + pd.Timedelta(days=5)
    market_dates = load_market_dates(PRICE_DIR, start, end)
    rows["execution_date"] = rows["entry_date"].map(lambda d: execution_date(market_dates, d))
    rows = rows.dropna(subset=["execution_date"]).sort_values("execution_date").reset_index(drop=True)
    if rows.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    selected_symbols = sorted({symbol for symbols in rows["symbol_list"] for symbol in symbols})
    opens, closes = load_price_series(selected_symbols, market_dates)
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
        date = pd.Timestamp(date)
        holding_values_close, last_prices = value_holdings(shares, closes, date, last_prices)
        nav_before_close = cash + sum(holding_values_close.values())
        buy_value = sell_value = cost = 0.0
        missing_symbols: list[str] = []

        if date in rebalance_by_date:
            row = rebalance_by_date[date]
            chosen = list(row.symbol_list)
            previous_holdings = set(holdings)
            if mode == "next_close":
                shares, cash, last_prices, buy_value, sell_value, cost, missing_symbols = apply_rebalance(
                    shares=shares,
                    cash=cash,
                    chosen=chosen,
                    prices=closes,
                    date=date,
                    fraction=1.0,
                    last_prices=last_prices,
                )
            elif mode == "next_open":
                shares, cash, last_prices, buy_value, sell_value, cost, missing_symbols = apply_rebalance(
                    shares=shares,
                    cash=cash,
                    chosen=chosen,
                    prices=opens,
                    date=date,
                    fraction=1.0,
                    last_prices=last_prices,
                )
            elif mode == "split_open_close":
                shares, cash, last_prices, buy1, sell1, cost1, missing1 = apply_rebalance(
                    shares=shares,
                    cash=cash,
                    chosen=chosen,
                    prices=opens,
                    date=date,
                    fraction=0.5,
                    last_prices=last_prices,
                )
                shares, cash, last_prices, buy2, sell2, cost2, missing2 = apply_rebalance(
                    shares=shares,
                    cash=cash,
                    chosen=chosen,
                    prices=closes,
                    date=date,
                    fraction=1.0,
                    last_prices=last_prices,
                )
                buy_value = buy1 + buy2
                sell_value = sell1 + sell2
                cost = cost1 + cost2
                missing_symbols = sorted(set(missing1) | set(missing2))
            else:
                raise ValueError(f"Unknown mode: {mode}")

            holdings = sorted(shares)
            values_after, last_prices = value_holdings(shares, closes, date, last_prices)
            nav_after_trade = cash + sum(values_after.values())
            trade_rows.append(
                {
                    "date": date,
                    "period_id": int(row.period_id),
                    "period_label": row.period_label,
                    "signal_date": pd.Timestamp(row.entry_date),
                    "execution_date": date,
                    "chosen_count": len(chosen),
                    "valid_count": len(chosen) - len(missing_symbols),
                    "missing_count": len(missing_symbols),
                    "kept_count": len(previous_holdings & set(holdings)),
                    "buy_value": buy_value,
                    "sell_value": sell_value,
                    "turnover_pct_nav": (buy_value + sell_value) / nav_before_close * 100.0 if nav_before_close else np.nan,
                    "cost": cost,
                    "cost_bps_nav": cost / nav_before_close * 10000.0 if nav_before_close else np.nan,
                    "cash_after_rebalance": cash,
                    "nav_after_rebalance": nav_after_trade,
                    "symbols": ",".join(chosen),
                    "missing_symbols": ",".join(missing_symbols),
                }
            )
            for symbol in missing_symbols:
                missing_rows.append({"date": date, "period_id": int(row.period_id), "signal_date": pd.Timestamp(row.entry_date), "symbol": symbol})

        values_close, last_prices = value_holdings(shares, closes, date, last_prices)
        nav_after = cash + sum(values_close.values())
        if date == last_date and shares:
            final_sell_value = float(sum(values_close.values()))
            final_cost = float(sum(groww_delivery_cost(v, "sell") for v in values_close.values()))
            cash = cash + final_sell_value - final_cost
            shares = {}
            holdings = []
            sell_value += final_sell_value
            cost += final_cost
            nav_after = cash
            trade_rows.append(
                {
                    "date": date,
                    "period_id": -1,
                    "period_label": "final_liquidation",
                    "signal_date": pd.NaT,
                    "execution_date": date,
                    "chosen_count": 0,
                    "valid_count": 0,
                    "missing_count": 0,
                    "kept_count": 0,
                    "buy_value": 0.0,
                    "sell_value": final_sell_value,
                    "turnover_pct_nav": final_sell_value / max(nav_before_close, 1e-9) * 100.0,
                    "cost": final_cost,
                    "cost_bps_nav": final_cost / max(nav_before_close, 1e-9) * 10000.0,
                    "cash_after_rebalance": cash,
                    "nav_after_rebalance": nav_after,
                    "symbols": "",
                    "missing_symbols": "",
                    "is_final_liquidation": True,
                }
            )

        nav_rows.append(
            {
                "date": date,
                "nav": nav_after,
                "cash": cash,
                "daily_return": nav_after / nav_prev - 1.0 if nav_prev else np.nan,
                "holdings_count": len(holdings),
                "cost": cost,
                "buy_value": buy_value,
                "sell_value": sell_value,
                "missing_count": len(missing_symbols),
            }
        )
        nav_prev = nav_after

    return pd.DataFrame(nav_rows), pd.DataFrame(trade_rows), pd.DataFrame(missing_rows)


def main() -> None:
    modes = ["next_close", "next_open", "split_open_close"]
    all_strategy_files = list(STRATEGIES) + [s for s in CONSENSUS_STRATEGIES if (BASE_DIR / s.filename).exists()]
    summaries: list[pd.DataFrame] = []
    trade_frames: list[pd.DataFrame] = []
    for strat in all_strategy_files:
        periods = pd.read_csv(BASE_DIR / strat.filename)
        for mode in modes:
            curve, trades, missing = run_timing_backtest(periods, mode)
            if curve.empty:
                continue
            curve.insert(0, "strategy", strat.name)
            curve.insert(1, "execution_mode", mode)
            trades.insert(0, "strategy", strat.name)
            trades.insert(1, "execution_mode", mode)
            curve.to_csv(BASE_DIR / f"execution_timing_daily_curve_{strat.name}_{mode}.csv", index=False)
            trades.to_csv(BASE_DIR / f"execution_timing_trade_ledger_{strat.name}_{mode}.csv", index=False)
            missing.to_csv(BASE_DIR / f"execution_timing_missing_{strat.name}_{mode}.csv", index=False)
            summaries.append(summarize(strat.name, strat.family, mode, curve, trades))
            trade_frames.append(trades)

    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(BASE_DIR / "execution_timing_summary.csv", index=False)
    pd.concat(trade_frames, ignore_index=True).to_csv(BASE_DIR / "execution_timing_trade_ledger_all.csv", index=False)

    view = summary[
        summary["strategy"].isin(["rotate3_score", "adaptive_breadth", "core6_score_sat4_anti", "consensus5_votes_top10"])
        & summary["slice"].isin(["full_2020_2026", "holdout_post_2024", "2025"])
    ].sort_values(["strategy", "slice", "execution_mode"])
    print(view[["strategy", "execution_mode", "slice", "total_return_pct", "cagr_pct", "sharpe", "max_drawdown_pct", "avg_turnover_pct"]].to_string(index=False))
    print(f"\nWrote {BASE_DIR / 'execution_timing_summary.csv'}")


if __name__ == "__main__":
    main()
