#!/usr/bin/env python3
"""No-lookahead weighting overlays for the mined observed-calendar baskets.

This keeps the selected symbols fixed for each strategy and only changes
position sizing. Weights are computed from signal-date features, then executed
at the next trading-day close and marked daily with Groww-style costs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from run_strict_bias_audit import (
    BASE_DIR,
    PRICE_DIR,
    START_CAPITAL,
    groww_delivery_cost,
    load_market_dates,
    load_close_series,
    parse_symbols,
    execution_date,
)


SNAPSHOT_PATH = BASE_DIR / "candidate_snapshot_scores.parquet"
OUT_DIR = BASE_DIR


@dataclass(frozen=True)
class StrategyFile:
    name: str
    filename: str


STRATEGIES = [
    StrategyFile("old_fresh_score_top10", "persistence_baseline_score_top10_periods.csv"),
    StrategyFile("rotate3_score", "persistence_rotate3_score_periods.csv"),
    StrategyFile("adaptive_breadth", "persistence_adaptive_breadth_periods.csv"),
    StrategyFile("core6_score_sat4_anti", "persistence_core6_score_sat4_anti_periods.csv"),
    StrategyFile("anti_chase_fresh", "persistence_anti_chase_fresh_periods.csv"),
    StrategyFile("winner_trail_10_cap2", "persistence_winner_trail_10_cap2_periods.csv"),
]


def cap_and_normalize(raw: pd.Series, floor: float = 0.05, cap: float = 0.15) -> dict[str, float]:
    w = raw.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if w.sum() <= 0:
        w[:] = 1.0
    w = w / w.sum()
    if w.empty:
        return {}

    n = len(w)
    if floor * n > 1.0 or cap * n < 1.0:
        weights = pd.Series(1.0 / n, index=w.index, dtype=float)
        return weights.to_dict()

    low = 0.0
    high = 1.0
    while (w * high).clip(lower=floor, upper=cap).sum() < 1.0:
        high *= 2.0

    weights = w.copy()
    for _ in range(80):
        mid = (low + high) / 2.0
        candidate = (w * mid).clip(lower=floor, upper=cap)
        if candidate.sum() < 1.0:
            low = mid
        else:
            high = mid
        weights = candidate

    total = weights.sum()
    if total > 0:
        weights = weights / total
    return weights.to_dict()


def equal_weight(features: pd.DataFrame) -> dict[str, float]:
    symbols = features["symbol"].tolist()
    return {s: 1.0 / len(symbols) for s in symbols} if symbols else {}


def rank_tilt(features: pd.DataFrame) -> dict[str, float]:
    f = features.copy().reset_index(drop=True)
    n = len(f)
    if n == 0:
        return {}
    # Top selected name gets 1.45x the equal sleeve, bottom gets 0.55x before capping.
    raw = pd.Series(np.linspace(1.45, 0.55, n), index=f["symbol"])
    return cap_and_normalize(raw)


def score_tilt(features: pd.DataFrame) -> dict[str, float]:
    raw = features.set_index("symbol")["controlled_score"].fillna(0.0).clip(lower=0.0)
    return cap_and_normalize(raw)


def inverse_vol(features: pd.DataFrame) -> dict[str, float]:
    vol = features.set_index("symbol")["realized_vol_21d_pct"].replace(0, np.nan)
    raw = 1.0 / vol
    return cap_and_normalize(raw)


def score_inverse_vol(features: pd.DataFrame) -> dict[str, float]:
    f = features.set_index("symbol")
    score = f["controlled_score"].fillna(0.0).clip(lower=0.0)
    vol = f["realized_vol_21d_pct"].replace(0, np.nan)
    raw = score / vol
    return cap_and_normalize(raw)


WEIGHTERS: dict[str, Callable[[pd.DataFrame], dict[str, float]]] = {
    "equal": equal_weight,
    "rank_tilt_5_15": rank_tilt,
    "score_tilt_5_15": score_tilt,
    "inv_vol_5_15": inverse_vol,
    "score_inv_vol_5_15": score_inverse_vol,
}


def load_feature_lookup() -> dict[tuple[pd.Timestamp, str], dict[str, float]]:
    cols = [
        "entry_date",
        "symbol",
        "controlled_score",
        "score_percentile",
        "realized_vol_21d_pct",
        "xrank_ret_126d_pct",
        "xrank_ret_63d_pct",
    ]
    snap = pd.read_parquet(SNAPSHOT_PATH, columns=cols)
    snap["entry_date"] = pd.to_datetime(snap["entry_date"])
    out = {}
    for row in snap.itertuples(index=False):
        out[(pd.Timestamp(row.entry_date), str(row.symbol))] = {
            "symbol": str(row.symbol),
            "controlled_score": float(row.controlled_score) if pd.notna(row.controlled_score) else np.nan,
            "score_percentile": float(row.score_percentile) if pd.notna(row.score_percentile) else np.nan,
            "realized_vol_21d_pct": float(row.realized_vol_21d_pct) if pd.notna(row.realized_vol_21d_pct) else np.nan,
            "xrank_ret_126d_pct": float(row.xrank_ret_126d_pct) if pd.notna(row.xrank_ret_126d_pct) else np.nan,
            "xrank_ret_63d_pct": float(row.xrank_ret_63d_pct) if pd.notna(row.xrank_ret_63d_pct) else np.nan,
        }
    return out


def build_weighted_periods(periods: pd.DataFrame, feature_lookup: dict[tuple[pd.Timestamp, str], dict[str, float]], weighting: str) -> pd.DataFrame:
    rows = periods.copy()
    rows["entry_date"] = pd.to_datetime(rows["entry_date"])
    rows["exit_date"] = pd.to_datetime(rows["exit_date"])
    rows["symbol_list"] = rows["symbols"].map(parse_symbols)
    weights = []
    for row in rows.itertuples(index=False):
        features = []
        for symbol in row.symbol_list:
            item = feature_lookup.get((pd.Timestamp(row.entry_date), symbol))
            if item is None:
                item = {
                    "symbol": symbol,
                    "controlled_score": np.nan,
                    "score_percentile": np.nan,
                    "realized_vol_21d_pct": np.nan,
                    "xrank_ret_126d_pct": np.nan,
                    "xrank_ret_63d_pct": np.nan,
                }
            features.append(item)
        feat = pd.DataFrame(features)
        weight_map = WEIGHTERS[weighting](feat)
        weights.append(",".join(f"{symbol}:{weight_map.get(symbol, 0.0):.10f}" for symbol in row.symbol_list))
    rows["weights"] = weights
    return rows


def parse_weights(value: str) -> dict[str, float]:
    out = {}
    if pd.isna(value):
        return out
    for part in str(value).split(","):
        if not part or ":" not in part:
            continue
        symbol, weight = part.split(":", 1)
        try:
            out[symbol.strip().upper()] = float(weight)
        except ValueError:
            continue
    total = sum(out.values())
    return {k: v / total for k, v in out.items()} if total > 0 else out


def run_weighted_backtest(periods: pd.DataFrame, weighting: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = periods.copy()
    rows["entry_date"] = pd.to_datetime(rows["entry_date"])
    rows["exit_date"] = pd.to_datetime(rows["exit_date"])
    rows["symbol_list"] = rows["symbols"].map(parse_symbols)
    rows["weight_map"] = rows["weights"].map(parse_weights)

    start = rows["entry_date"].min() - pd.Timedelta(days=10)
    end = max(rows["exit_date"].max(), pd.Timestamp("2026-04-30")) + pd.Timedelta(days=5)
    market_dates = load_market_dates(PRICE_DIR, start, end)
    rows["execution_date"] = rows["entry_date"].map(lambda d: execution_date(market_dates, d, "next_close"))
    rows = rows.dropna(subset=["execution_date"]).sort_values("execution_date").reset_index(drop=True)

    selected_symbols = sorted({symbol for symbols in rows["symbol_list"] for symbol in symbols})
    close = load_close_series(selected_symbols, market_dates)
    rebalance_by_date = {pd.Timestamp(row.execution_date): row for row in rows.itertuples(index=False)}
    last_exit = pd.Timestamp(rows["exit_date"].max())
    last_idx = market_dates.searchsorted(last_exit, side="right") - 1
    if last_idx < 0:
        return pd.DataFrame(), pd.DataFrame()
    last_date = pd.Timestamp(market_dates[last_idx])
    sim_dates = market_dates[(market_dates >= pd.Timestamp(rows["execution_date"].min())) & (market_dates <= last_date)]

    cash = START_CAPITAL
    shares: dict[str, float] = {}
    holdings: list[str] = []
    last_prices: dict[str, float] = {}
    nav_prev = START_CAPITAL
    nav_rows = []
    trade_rows = []

    for date in sim_dates:
        holding_values = {}
        for symbol, qty in shares.items():
            price = close.get(symbol, pd.Series(dtype=float)).get(pd.Timestamp(date), np.nan)
            if not np.isfinite(price) or price <= 0:
                price = last_prices.get(symbol, np.nan)
            if np.isfinite(price) and price > 0:
                last_prices[symbol] = float(price)
                holding_values[symbol] = float(qty * price)
            else:
                holding_values[symbol] = 0.0

        nav_before = cash + sum(holding_values.values())
        buy_value = sell_value = cost = 0.0
        missing_symbols: list[str] = []

        if pd.Timestamp(date) in rebalance_by_date:
            row = rebalance_by_date[pd.Timestamp(date)]
            chosen = list(row.symbol_list)
            target_weights = dict(row.weight_map)
            valid_symbols = []
            for symbol in chosen:
                price = close.get(symbol, pd.Series(dtype=float)).get(pd.Timestamp(date), np.nan)
                if np.isfinite(price) and price > 0:
                    valid_symbols.append(symbol)
                else:
                    missing_symbols.append(symbol)
            target_weights = {symbol: target_weights.get(symbol, 0.0) for symbol in valid_symbols}

            pre_cost_target = {symbol: nav_before * target_weights.get(symbol, 0.0) for symbol in valid_symbols}
            all_symbols = set(holding_values) | set(pre_cost_target)
            buys = {symbol: max(pre_cost_target.get(symbol, 0.0) - holding_values.get(symbol, 0.0), 0.0) for symbol in all_symbols}
            sells = {symbol: max(holding_values.get(symbol, 0.0) - pre_cost_target.get(symbol, 0.0), 0.0) for symbol in all_symbols}
            buy_value = float(sum(buys.values()))
            sell_value = float(sum(sells.values()))
            cost = float(sum(groww_delivery_cost(v, "buy") for v in buys.values()) + sum(groww_delivery_cost(v, "sell") for v in sells.values()))

            invest_nav = max(nav_before - cost, 0.0)
            target_values = {symbol: invest_nav * target_weights.get(symbol, 0.0) for symbol in valid_symbols}
            shares = {}
            for symbol, value in target_values.items():
                price = float(close[symbol].get(pd.Timestamp(date)))
                shares[symbol] = value / price if price > 0 else 0.0
                last_prices[symbol] = price
            holdings = valid_symbols
            cash = invest_nav - sum(target_values.values())
            nav_after = cash + sum(target_values.values())
            trade_rows.append(
                {
                    "date": pd.Timestamp(date),
                    "period_id": int(row.period_id),
                    "period_label": row.period_label,
                    "signal_date": pd.Timestamp(row.entry_date),
                    "weighting": weighting,
                    "buy_value": buy_value,
                    "sell_value": sell_value,
                    "turnover_pct_nav": (buy_value + sell_value) / nav_before * 100.0 if nav_before else np.nan,
                    "cost": cost,
                    "cost_bps_nav": cost / nav_before * 10000.0 if nav_before else np.nan,
                    "nav_after_rebalance": nav_after,
                    "missing_count": len(missing_symbols),
                    "symbols": ",".join(valid_symbols),
                    "weights": ",".join(f"{symbol}:{target_weights.get(symbol, 0.0):.6f}" for symbol in valid_symbols),
                }
            )
        else:
            nav_after = nav_before

        if pd.Timestamp(date) == last_date and shares:
            final_values = {}
            for symbol, qty in shares.items():
                price = close.get(symbol, pd.Series(dtype=float)).get(pd.Timestamp(date), np.nan)
                if not np.isfinite(price) or price <= 0:
                    price = last_prices.get(symbol, np.nan)
                final_values[symbol] = float(qty * price) if np.isfinite(price) and price > 0 else 0.0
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
                    "weighting": weighting,
                    "buy_value": 0.0,
                    "sell_value": final_sell_value,
                    "turnover_pct_nav": final_sell_value / nav_before * 100.0 if nav_before else np.nan,
                    "cost": final_cost,
                    "cost_bps_nav": final_cost / nav_before * 10000.0 if nav_before else np.nan,
                    "nav_after_rebalance": nav_after,
                    "missing_count": 0,
                    "symbols": "",
                    "weights": "",
                    "is_final_liquidation": True,
                }
            )

        nav_rows.append(
            {
                "date": pd.Timestamp(date),
                "nav": nav_after,
                "daily_return": nav_after / nav_prev - 1.0 if nav_prev else np.nan,
                "cash": cash,
                "holdings_count": len(holdings),
                "cost": cost,
            }
        )
        nav_prev = nav_after

    return pd.DataFrame(nav_rows), pd.DataFrame(trade_rows)


def metric_slice(strategy: str, weighting: str, curve: pd.DataFrame, trades: pd.DataFrame, slice_name: str, start: str | None, end: str | None = None) -> dict[str, object]:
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
        return {"strategy": strategy, "weighting": weighting, "slice": slice_name, "days": len(view)}
    start_nav = START_CAPITAL if start is None else float(view["nav"].iloc[0])
    end_nav = float(view["nav"].iloc[-1])
    years = max((view["date"].iloc[-1] - view["date"].iloc[0]).days / 365.25, 1e-9)
    if start is None and "daily_return" in view:
        rets = view["daily_return"].replace([np.inf, -np.inf], np.nan).dropna()
    else:
        rets = view["nav"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    dd = view["nav"] / view["nav"].cummax() - 1.0
    return {
        "strategy": strategy,
        "weighting": weighting,
        "slice": slice_name,
        "days": int(len(view)),
        "rebalances": int(len(trade_view)),
        "total_return_pct": (end_nav / start_nav - 1.0) * 100.0,
        "cagr_pct": ((end_nav / start_nav) ** (1.0 / years) - 1.0) * 100.0,
        "sharpe": rets.mean() / rets.std(ddof=1) * np.sqrt(252) if len(rets) > 2 and rets.std(ddof=1) > 0 else np.nan,
        "ann_vol_pct": rets.std(ddof=1) * np.sqrt(252) * 100.0 if len(rets) > 2 else np.nan,
        "max_drawdown_pct": dd.min() * 100.0,
        "avg_turnover_pct": non_final_trade_view["turnover_pct_nav"].mean() if "turnover_pct_nav" in non_final_trade_view else np.nan,
        "total_cost": trade_view["cost"].sum() if "cost" in trade_view else 0.0,
    }


def summarize(strategy: str, weighting: str, curve: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    slices = [
        ("full_2020_2026", None, None),
        ("post_2024", "2024-01-01", None),
        ("2025", "2025-01-01", "2025-12-31"),
    ]
    return pd.DataFrame([metric_slice(strategy, weighting, curve, trades, *sl) for sl in slices])


def main() -> None:
    feature_lookup = load_feature_lookup()
    summaries = []
    curve_frames = []
    trade_frames = []
    for strat in STRATEGIES:
        periods = pd.read_csv(BASE_DIR / strat.filename)
        for weighting in WEIGHTERS:
            weighted_periods = build_weighted_periods(periods, feature_lookup, weighting)
            curve, trades = run_weighted_backtest(weighted_periods, weighting)
            curve.insert(0, "strategy", strat.name)
            curve.insert(1, "weighting", weighting)
            trades.insert(0, "strategy", strat.name)
            summaries.append(summarize(strat.name, weighting, curve, trades))
            curve_frames.append(curve)
            trade_frames.append(trades)

    summary = pd.concat(summaries, ignore_index=True)
    curves = pd.concat(curve_frames, ignore_index=True)
    trades = pd.concat(trade_frames, ignore_index=True)
    summary.to_csv(OUT_DIR / "weighting_experiment_summary.csv", index=False)
    curves.to_csv(OUT_DIR / "weighting_experiment_daily_curves.csv", index=False)
    trades.to_csv(OUT_DIR / "weighting_experiment_trade_ledger.csv", index=False)

    full = summary[summary["slice"].eq("full_2020_2026")].copy()
    best = full.sort_values(["strategy", "sharpe"], ascending=[True, False]).groupby("strategy").head(3)
    print(best.sort_values(["strategy", "sharpe"], ascending=[True, False]).to_string(index=False))
    print(f"\nWrote {OUT_DIR / 'weighting_experiment_summary.csv'}")


if __name__ == "__main__":
    main()
