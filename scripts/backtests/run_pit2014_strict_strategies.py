#!/usr/bin/env python3
"""Strict 2014-2026 PIT Nifty 500 validation for mined Momentum strategies.

This is the long-horizon companion to `run_strict_bias_audit.py`.

Rules:
* Universe is the reconstructed daily PIT Nifty 500 membership file.
* Signals are generated on each month's last available PIT membership/trading date.
* Trades execute at the next trading-day close after the signal date.
* Daily NAV is marked from real closes.
* Missing execution prices become cash sleeves and are logged.
* Metrics are net of Groww-style transaction costs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
from tqdm import tqdm

from validate_universe_rules import compute_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOMENTUM_ROOT = Path(os.environ.get("MOMENTUM_EXTERNAL_ROOT", str(PROJECT_ROOT / "external/momentum")))
PRICE_DIR = Path(os.environ.get("MOMENTUM_PIT500_PRICE_DIR", str(MOMENTUM_ROOT / "backtest data/prices/dhan")))
MEMBERSHIP_PATH = Path(
    os.environ.get("MOMENTUM_PIT500_MEMBERSHIP_CSV", str(MOMENTUM_ROOT / "backtest data/universe/reference/nifty500_daily_membership.csv"))
)
OUT_DIR = PROJECT_ROOT / "backtests/pit500_monthly_2014/current"
START_CAPITAL = 500_000.0
SLOTS = 10
START_DATE = pd.Timestamp("2014-01-31")
END_DATE = pd.Timestamp("2026-05-01")


@dataclass(frozen=True)
class Strategy:
    name: str
    family: str
    description: str
    chooser: Callable[[pd.DataFrame, list[str], dict[str, Any]], list[str]]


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


def load_membership() -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    membership = pd.read_csv(MEMBERSHIP_PATH, usecols=["date", "symbol"])
    membership["date"] = pd.to_datetime(membership["date"])
    membership["symbol"] = membership["symbol"].astype(str).str.upper().str.strip()
    membership = membership[(membership["date"] >= START_DATE) & (membership["date"] <= END_DATE)].copy()
    month_end_dates = (
        membership[["date"]]
        .drop_duplicates()
        .sort_values("date")
        .assign(month=lambda x: x["date"].dt.to_period("M"))
        .groupby("month")["date"]
        .max()
    )
    signal_dates = pd.DatetimeIndex(month_end_dates.tolist())
    return membership, signal_dates


def load_price_file(symbol: str) -> pd.DataFrame | None:
    path = PRICE_DIR / f"{symbol}.csv"
    if not path.exists():
        return None
    try:
        prices = pd.read_csv(path)
    except Exception:
        return None
    needed = {"date", "open", "high", "low", "close", "volume"}
    if not needed.issubset(prices.columns):
        return None
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    prices = prices.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")
    for col in ["open", "high", "low", "close", "volume"]:
        prices[col] = pd.to_numeric(prices[col], errors="coerce")
    prices = prices[prices["close"].notna()].copy()
    prices["turnover"] = prices["close"] * prices["volume"]
    return prices


def load_market_dates(symbols: Iterable[str]) -> pd.DatetimeIndex:
    dates: set[pd.Timestamp] = set()
    anchors = ["HDFCBANK", "RELIANCE", "ICICIBANK", "INFY", "TCS", "SBIN"]
    for symbol in anchors:
        prices = load_price_file(symbol)
        if prices is not None:
            dates.update(pd.Timestamp(d) for d in prices["date"] if START_DATE <= pd.Timestamp(d) <= END_DATE)
    if not dates:
        for symbol in tqdm(list(symbols), desc="Building market calendar"):
            prices = load_price_file(symbol)
            if prices is not None:
                dates.update(pd.Timestamp(d) for d in prices["date"] if START_DATE <= pd.Timestamp(d) <= END_DATE)
    return pd.DatetimeIndex(sorted(dates))


def execution_date(market_dates: pd.DatetimeIndex, signal_date: pd.Timestamp) -> pd.Timestamp | None:
    idx = market_dates.searchsorted(signal_date, side="right")
    if idx >= len(market_dates):
        return None
    return pd.Timestamp(market_dates[idx])


def build_candidate_snapshots(
    membership: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scored_path = OUT_DIR / "pit2014_candidate_snapshot_scores.parquet"
    close_path = OUT_DIR / "pit2014_close_matrix.parquet"
    if scored_path.exists() and close_path.exists() and not refresh:
        scored = pd.read_parquet(scored_path)
        scored["date"] = pd.to_datetime(scored["date"])
        close_matrix = pd.read_parquet(close_path)
        close_matrix.index = pd.to_datetime(close_matrix.index)
        close_series = {col: close_matrix[col].dropna() for col in close_matrix.columns}
        return scored, close_series

    signal_set = set(pd.Timestamp(d) for d in signal_dates)
    members_at_signal = membership[membership["date"].isin(signal_dates)][["date", "symbol"]].drop_duplicates()
    all_symbols = sorted(membership["symbol"].unique())

    feature_frames: list[pd.DataFrame] = []
    close_series: dict[str, pd.Series] = {}
    coverage_rows: list[dict[str, object]] = []

    for symbol in tqdm(all_symbols, desc="Computing PIT features"):
        prices = load_price_file(symbol)
        if prices is None or prices.empty:
            coverage_rows.append({"symbol": symbol, "status": "missing_price_file", "rows": 0})
            continue
        close_series[symbol] = prices.set_index("date")["close"].astype(float)
        if len(prices) < 260:
            coverage_rows.append({"symbol": symbol, "status": "lt_260_rows", "rows": len(prices)})
            continue
        try:
            feat = compute_features(prices)
        except Exception as exc:
            coverage_rows.append({"symbol": symbol, "status": f"feature_error:{type(exc).__name__}", "rows": len(prices)})
            continue
        feat = feat[feat["date"].map(lambda d: pd.Timestamp(d) in signal_set)].copy()
        if feat.empty:
            coverage_rows.append({"symbol": symbol, "status": "no_signal_rows", "rows": len(prices)})
            continue
        feat["symbol"] = symbol
        feature_frames.append(feat)
        coverage_rows.append({"symbol": symbol, "status": "ok", "rows": len(prices), "signal_rows": len(feat)})

    if not feature_frames:
        raise RuntimeError("No feature snapshots were built.")

    features = pd.concat(feature_frames, ignore_index=True)
    scored = members_at_signal.merge(features, on=["date", "symbol"], how="left")
    scored = scored[scored["close"].notna()].copy()
    scored = add_rule_flags(scored)

    close_matrix = pd.concat(close_series, axis=1).sort_index()
    close_matrix.to_parquet(close_path)
    scored.to_parquet(scored_path, index=False)
    pd.DataFrame(coverage_rows).to_csv(OUT_DIR / "pit2014_feature_coverage.csv", index=False)
    scored.head(2000).to_csv(OUT_DIR / "pit2014_candidate_snapshot_scores_sample.csv", index=False)
    return scored, close_series


def add_rule_flags(universe: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for date, group in universe.groupby("date", sort=True):
        g = group.copy()
        g["xrank_dollar_volume_20d_cr"] = g["dollar_volume_20d_cr"].rank(pct=True) * 100.0
        g["xrank_ret_126d_pct"] = g["ret_126d_pct"].rank(pct=True) * 100.0
        g["xrank_ret_63d_pct"] = g["ret_63d_pct"].rank(pct=True) * 100.0
        g["trend_gate"] = (
            g["price_vs_200dema_pct"].ge(0)
            & g["ret_126d_pct"].ge(0)
            & g["close_vs_prior_252d_high_pct"].ge(-30)
        )
        g["weekly_rsi_50_70"] = g["weekly_rsi14"].between(50, 70, inclusive="both")
        g["controlled_score"] = (
            g["trend_gate"].astype(float) * 3.0
            + g["realized_vol_21d_pct"].le(58.5877).astype(float)
            + g["atr14_pctile_126d"].le(80).astype(float)
            + g["bb_width_vs_126d_median"].le(1.60743).astype(float)
            + g["slope_20dema_21d_pct"].le(15.5573).astype(float)
            + g["xrank_dollar_volume_20d_cr"].le(80).astype(float)
            + g["upper_wick_pct"].le(0.869223).astype(float)
            + g["price_vs_20dema_pct"].le(5).astype(float)
            + g["weekly_rsi_50_70"].astype(float)
            + g["xrank_ret_126d_pct"].fillna(0.0) / 100.0
            + g["xrank_ret_63d_pct"].fillna(0.0) / 200.0
        )
        g["score_percentile"] = g["controlled_score"].rank(pct=True) * 100.0

        liq_rank = g["xrank_dollar_volume_20d_cr"].fillna(0.0) / 100.0
        ret63_rank = g["xrank_ret_63d_pct"].fillna(0.0) / 100.0
        mid_ret126 = (1.0 - ((g["xrank_ret_126d_pct"].fillna(0.0) - 80.0).abs() / 80.0)).clip(0.0, 1.0)
        g["actual_like_score"] = (
            g["trend_gate"].astype(float) * 2.5
            + g["controlled_score"].fillna(0.0) * 0.45
            + liq_rank * 1.5
            + mid_ret126 * 1.5
            + ret63_rank * 0.5
            + g["volume_pctile_252d"].le(75).astype(float) * 0.6
            + g["weekly_rsi14"].between(45, 75).astype(float) * 0.4
        )
        g["anti_chase_score"] = (
            g["controlled_score"].fillna(0.0)
            + g["volume_pctile_252d"].le(70).astype(float)
            + g["xrank_ret_126d_pct"].between(40, 90).astype(float)
            + g["price_vs_20dema_pct"].between(0, 12).astype(float) * 0.6
            - g["xrank_ret_126d_pct"].gt(95).astype(float)
        )
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def ranked(group: pd.DataFrame, score_col: str, mask: pd.Series | None = None) -> pd.DataFrame:
    if mask is None:
        mask = group["trend_gate"].fillna(False)
    out = group[mask].copy()
    return out.sort_values([score_col, "score_percentile", "symbol"], ascending=[False, False, True])


def fresh(score_col: str, mask_fn: Callable[[pd.DataFrame], pd.Series] | None = None) -> Callable[[pd.DataFrame, list[str], dict[str, Any]], list[str]]:
    def choose(group: pd.DataFrame, holdings: list[str], state: dict[str, Any]) -> list[str]:
        mask = mask_fn(group) if mask_fn else None
        return ranked(group, score_col, mask)["symbol"].head(SLOTS).tolist()

    return choose


def rotate_worst(score_col: str, rotate_n: int) -> Callable[[pd.DataFrame, list[str], dict[str, Any]], list[str]]:
    def choose(group: pd.DataFrame, holdings: list[str], state: dict[str, Any]) -> list[str]:
        candidates = ranked(group, score_col)
        symbols = candidates["symbol"].tolist()
        rank = {symbol: idx for idx, symbol in enumerate(symbols)}
        valid = [symbol for symbol in holdings if symbol in rank]
        kept = sorted(valid, key=lambda symbol: rank[symbol])[: max(0, SLOTS - rotate_n)]
        chosen = kept[:]
        for symbol in symbols:
            if len(chosen) >= SLOTS:
                break
            if symbol not in chosen:
                chosen.append(symbol)
        return chosen

    return choose


def core_satellite(core_score: str, satellite_score: str, core_slots: int, rotate_core_n: int) -> Callable[[pd.DataFrame, list[str], dict[str, Any]], list[str]]:
    def choose(group: pd.DataFrame, holdings: list[str], state: dict[str, Any]) -> list[str]:
        core = ranked(group, core_score)
        satellite = ranked(group, satellite_score)
        core_symbols = core["symbol"].tolist()
        core_rank = {symbol: idx for idx, symbol in enumerate(core_symbols)}
        valid_core = [symbol for symbol in holdings if symbol in core_rank]
        chosen = sorted(valid_core, key=lambda symbol: core_rank[symbol])[: max(0, core_slots - rotate_core_n)]
        for symbol in core_symbols:
            if len(chosen) >= core_slots:
                break
            if symbol not in chosen:
                chosen.append(symbol)
        for symbol in satellite["symbol"].tolist():
            if len(chosen) >= SLOTS:
                break
            if symbol not in chosen:
                chosen.append(symbol)
        return chosen

    return choose


def adaptive_breadth(group: pd.DataFrame, holdings: list[str], state: dict[str, Any]) -> list[str]:
    weak_breadth = group["trend_gate"].mean() * 100.0 < 48.0
    weak_medium_momentum = group["ret_63d_pct"].median() < 0.0
    if weak_breadth or weak_medium_momentum:
        return fresh("actual_like_score")(group, holdings, state)
    return rotate_worst("controlled_score", 3)(group, holdings, state)


def winner_trailing_hold_40_cap1(group: pd.DataFrame, holdings: list[str], state: dict[str, Any]) -> list[str]:
    last_returns: dict[str, float] = state.get("last_returns", {})
    candidates = ranked(group, "controlled_score")
    symbols = candidates["symbol"].tolist()
    rank = {symbol: idx for idx, symbol in enumerate(symbols)}
    by_symbol = group.set_index("symbol")
    winner_keeps = []
    for symbol in holdings:
        if symbol not in by_symbol.index:
            continue
        row = by_symbol.loc[symbol]
        if not bool(row.get("trend_gate", False)):
            continue
        if float(row.get("price_vs_20dema_pct", np.nan)) < 0.0:
            continue
        if float(row.get("price_vs_200dema_pct", np.nan)) < 0.0:
            continue
        if float(last_returns.get(symbol, -999.0)) >= 40.0:
            winner_keeps.append(symbol)
    winner_keeps = sorted(winner_keeps, key=lambda symbol: last_returns.get(symbol, 0.0), reverse=True)[:1]

    desired_kept = SLOTS - 3
    chosen = winner_keeps[:]
    normal_keeps = sorted([symbol for symbol in holdings if symbol not in chosen and symbol in rank], key=lambda symbol: rank[symbol])
    for symbol in normal_keeps:
        if len(chosen) >= desired_kept:
            break
        chosen.append(symbol)
    for symbol in symbols:
        if len(chosen) >= SLOTS:
            break
        if symbol not in chosen:
            chosen.append(symbol)
    return chosen


def fill_to_ten(group: pd.DataFrame, chosen: list[str]) -> list[str]:
    out = list(dict.fromkeys(chosen))
    if len(out) >= SLOTS:
        return out[:SLOTS]
    for symbol in ranked(group, "controlled_score")["symbol"].tolist():
        if len(out) >= SLOTS:
            break
        if symbol not in out:
            out.append(symbol)
    return out


def strategy_list() -> list[Strategy]:
    anti_chase_mask = lambda group: group["trend_gate"].fillna(False) & group["volume_pctile_252d"].le(70).fillna(False)
    return [
        Strategy("baseline_score_top10", "simple", "Fresh top 10 by controlled score.", fresh("controlled_score")),
        Strategy("rotate3_score", "simple", "Keep best 7 old names by current controlled score, replace 3.", rotate_worst("controlled_score", 3)),
        Strategy("anti_chase_fresh", "posthoc", "Fresh anti-chase top 10 with volume percentile <= 70.", fresh("anti_chase_score", anti_chase_mask)),
        Strategy("core6_score_sat4_anti", "posthoc", "Six controlled-score core plus four anti-chase satellite names.", core_satellite("controlled_score", "anti_chase_score", 6, 2)),
        Strategy("adaptive_breadth", "posthoc", "Actual-like fresh in weak breadth/medium momentum, otherwise rotate3.", adaptive_breadth),
        Strategy("winner_trail_40_cap1", "posthoc_exception", "Rotate3 plus one prior 40%+ winner trail exception.", winner_trailing_hold_40_cap1),
    ]


def build_targets(
    scored: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    market_dates: pd.DatetimeIndex,
    close_series: dict[str, pd.Series],
    strategy: Strategy,
) -> pd.DataFrame:
    holdings: list[str] = []
    entry_prices: dict[str, float] = {}
    state: dict[str, Any] = {"last_returns": {}}
    rows: list[dict[str, object]] = []
    scored_by_date = {pd.Timestamp(date): group.copy() for date, group in scored.groupby("date", sort=True)}
    for signal_date in signal_dates:
        group = scored_by_date.get(pd.Timestamp(signal_date))
        if group is None or group.empty:
            continue
        last_returns: dict[str, float] = {}
        for symbol in holdings:
            entry = entry_prices.get(symbol, np.nan)
            signal_close = close_series.get(symbol, pd.Series(dtype=float)).get(pd.Timestamp(signal_date), np.nan)
            if np.isfinite(entry) and entry > 0 and np.isfinite(signal_close) and signal_close > 0:
                last_returns[symbol] = (float(signal_close) / float(entry) - 1.0) * 100.0
        state["last_returns"] = last_returns

        chosen = fill_to_ten(group, strategy.chooser(group, holdings, state))
        exec_date = execution_date(market_dates, pd.Timestamp(signal_date))
        if exec_date is None:
            continue
        rows.append(
            {
                "strategy": strategy.name,
                "family": strategy.family,
                "signal_date": pd.Timestamp(signal_date),
                "execution_date": exec_date,
                "symbols": ",".join(chosen),
                "candidate_count": int(len(group)),
                "trend_gate_count": int(group["trend_gate"].sum()),
                "kept_count": len(set(holdings) & set(chosen)),
            }
        )
        executed_symbols = []
        entry_prices = {}
        for symbol in chosen:
            price = close_series.get(symbol, pd.Series(dtype=float)).get(exec_date, np.nan)
            if np.isfinite(price) and price > 0:
                executed_symbols.append(symbol)
                entry_prices[symbol] = float(price)
        holdings = executed_symbols
    return pd.DataFrame(rows)


def parse_symbols(value: str) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip().upper() for part in str(value).split(",") if part.strip()]


def run_daily_backtest(targets: pd.DataFrame, market_dates: pd.DatetimeIndex, close_series: dict[str, pd.Series], strategy: Strategy) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if targets.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    rebalance_by_date = {pd.Timestamp(row.execution_date): row for row in targets.itertuples(index=False)}
    first_date = pd.Timestamp(targets["execution_date"].min())
    last_date = max(d for d in market_dates if d <= END_DATE)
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
        holding_values = {}
        for symbol, qty in shares.items():
            price = close_series.get(symbol, pd.Series(dtype=float)).get(pd.Timestamp(date), np.nan)
            if not np.isfinite(price) or price <= 0:
                price = last_prices.get(symbol, np.nan)
            if np.isfinite(price) and price > 0:
                last_prices[symbol] = float(price)
                holding_values[symbol] = float(qty * price)
            else:
                holding_values[symbol] = 0.0
        nav_before = cash + sum(holding_values.values())
        buy_value = 0.0
        sell_value = 0.0
        cost = 0.0
        missing_symbols: list[str] = []

        if pd.Timestamp(date) in rebalance_by_date:
            row = rebalance_by_date[pd.Timestamp(date)]
            chosen = parse_symbols(row.symbols)
            previous_holdings = set(holdings)
            valid_symbols = []
            for symbol in chosen:
                price = close_series.get(symbol, pd.Series(dtype=float)).get(pd.Timestamp(date), np.nan)
                if np.isfinite(price) and price > 0:
                    valid_symbols.append(symbol)
                else:
                    missing_symbols.append(symbol)
            pre_cost_target = {symbol: nav_before / SLOTS for symbol in valid_symbols}
            all_symbols = set(holding_values) | set(pre_cost_target)
            buys = {symbol: max(pre_cost_target.get(symbol, 0.0) - holding_values.get(symbol, 0.0), 0.0) for symbol in all_symbols}
            sells = {symbol: max(holding_values.get(symbol, 0.0) - pre_cost_target.get(symbol, 0.0), 0.0) for symbol in all_symbols}
            buy_value = float(sum(buys.values()))
            sell_value = float(sum(sells.values()))
            cost = float(sum(groww_delivery_cost(v, "buy") for v in buys.values()) + sum(groww_delivery_cost(v, "sell") for v in sells.values()))
            invest_nav = max(nav_before - cost, 0.0)
            target_values = {symbol: invest_nav / SLOTS for symbol in valid_symbols}
            shares = {}
            for symbol, value in target_values.items():
                price = float(close_series[symbol].get(pd.Timestamp(date)))
                shares[symbol] = value / price if price > 0 else 0.0
                last_prices[symbol] = price
            holdings = valid_symbols
            cash = invest_nav - sum(target_values.values())
            nav_after = cash + sum(target_values.values())
            trade_rows.append(
                {
                    "strategy": strategy.name,
                    "date": pd.Timestamp(date),
                    "signal_date": pd.Timestamp(row.signal_date),
                    "chosen_count": len(chosen),
                    "valid_count": len(valid_symbols),
                    "missing_count": len(missing_symbols),
                    "kept_count": len(previous_holdings & set(valid_symbols)),
                    "buy_value": buy_value,
                    "sell_value": sell_value,
                    "turnover_pct_nav": (buy_value + sell_value) / nav_before * 100.0 if nav_before else np.nan,
                    "cost": cost,
                    "cost_bps_nav": cost / nav_before * 10000.0 if nav_before else np.nan,
                    "nav_after_rebalance": nav_after,
                    "cash_after_rebalance": cash,
                    "symbols": ",".join(valid_symbols),
                    "missing_symbols": ",".join(missing_symbols),
                }
            )
            for symbol in missing_symbols:
                missing_rows.append({"strategy": strategy.name, "date": pd.Timestamp(date), "signal_date": pd.Timestamp(row.signal_date), "symbol": symbol})
        else:
            nav_after = nav_before

        if pd.Timestamp(date) == last_date and shares:
            final_values = {}
            for symbol, qty in shares.items():
                price = close_series.get(symbol, pd.Series(dtype=float)).get(pd.Timestamp(date), np.nan)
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
                    "strategy": strategy.name,
                    "date": pd.Timestamp(date),
                    "signal_date": pd.NaT,
                    "chosen_count": 0,
                    "valid_count": 0,
                    "missing_count": 0,
                    "kept_count": 0,
                    "buy_value": 0.0,
                    "sell_value": final_sell_value,
                    "turnover_pct_nav": final_sell_value / nav_before * 100.0 if nav_before else np.nan,
                    "cost": final_cost,
                    "cost_bps_nav": final_cost / nav_before * 10000.0 if nav_before else np.nan,
                    "nav_after_rebalance": nav_after,
                    "cash_after_rebalance": cash,
                    "symbols": "",
                    "missing_symbols": "",
                    "is_final_liquidation": True,
                }
            )

        nav_rows.append(
            {
                "strategy": strategy.name,
                "date": pd.Timestamp(date),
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


def metric_slice(strategy: Strategy, curve: pd.DataFrame, trades: pd.DataFrame, slice_name: str, start: str | None, end: str | None) -> dict[str, object]:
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
        return {"strategy": strategy.name, "family": strategy.family, "slice": slice_name, "days": len(view)}

    start_nav = START_CAPITAL if slice_name == "2014_2026" else float(view["nav"].iloc[0])
    end_nav = float(view["nav"].iloc[-1])
    total = end_nav / start_nav - 1.0 if start_nav > 0 else np.nan
    years = max((view["date"].iloc[-1] - view["date"].iloc[0]).days / 365.25, 1e-9)
    cagr = (end_nav / start_nav) ** (1.0 / years) - 1.0 if start_nav > 0 else np.nan
    rets = view["daily_return"].replace([np.inf, -np.inf], np.nan).dropna()
    if slice_name != "2014_2026":
        rets = view["nav"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    sharpe = rets.mean() / rets.std(ddof=1) * np.sqrt(252) if len(rets) > 2 and rets.std(ddof=1) > 0 else np.nan
    ann_vol = rets.std(ddof=1) * np.sqrt(252) if len(rets) > 2 else np.nan
    drawdown = view["nav"] / view["nav"].cummax() - 1.0
    avg_turnover = non_final_trade_view["turnover_pct_nav"].mean() if "turnover_pct_nav" in non_final_trade_view else np.nan
    annualized_turnover = (trade_view["turnover_pct_nav"].sum() / 100.0 / years) if years > 0 and "turnover_pct_nav" in trade_view else np.nan
    return {
        "strategy": strategy.name,
        "family": strategy.family,
        "slice": slice_name,
        "days": int(len(view)),
        "rebalances": int(len(trade_view)),
        "start_nav": start_nav,
        "end_nav": end_nav,
        "total_return_pct": total * 100.0,
        "cagr_pct": cagr * 100.0,
        "sharpe": sharpe,
        "ann_vol_pct": ann_vol * 100.0 if np.isfinite(ann_vol) else np.nan,
        "max_drawdown_pct": drawdown.min() * 100.0,
        "avg_rebalance_turnover_pct": avg_turnover,
        "annualized_turnover_x": annualized_turnover,
        "total_cost": trade_view["cost"].sum() if "cost" in trade_view else 0.0,
        "avg_cost_bps": trade_view["cost_bps_nav"].mean() if "cost_bps_nav" in trade_view else np.nan,
        "missing_execution_closes": int(trade_view["missing_count"].sum()) if "missing_count" in trade_view else 0,
    }


def summarize(strategy: Strategy, curve: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    slices = [
        ("2014_2026", None, None),
        ("2020_2026", "2020-01-01", None),
        ("2024_2026", "2024-01-01", None),
    ]
    return pd.DataFrame([metric_slice(strategy, curve, trades, *sl) for sl in slices])


def md_table(frame: pd.DataFrame, digits: int = 2) -> str:
    if frame.empty:
        return "_No rows._"
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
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


def write_report(summary: pd.DataFrame, scored: pd.DataFrame) -> None:
    cols = [
        "strategy",
        "family",
        "cagr_pct",
        "sharpe",
        "total_return_pct",
        "max_drawdown_pct",
        "avg_rebalance_turnover_pct",
        "annualized_turnover_x",
        "total_cost",
        "missing_execution_closes",
    ]
    coverage = (
        scored.groupby("date")
        .agg(candidate_count=("symbol", "count"), trend_gate_count=("trend_gate", "sum"))
        .describe()
        .reset_index()
        .rename(columns={"index": "metric"})
    )
    lines = [
        "# PIT 2014 Strict Strategy Audit",
        "",
        "Universe: reconstructed daily PIT Nifty 500 membership from the Desktop momentum dataset.",
        "Calendar: monthly signal on the last available PIT membership date; execution at the next trading-day close.",
        "Accounting: daily mark-to-market NAV, Groww-style delivery transaction costs, missing execution prices held as cash sleeves.",
        "",
        "## 2014-2026 Net Metrics",
        md_table(summary[summary["slice"].eq("2014_2026")].sort_values("cagr_pct", ascending=False)[cols], digits=2),
        "",
        "## 2020-2026 Net Metrics",
        md_table(summary[summary["slice"].eq("2020_2026")].sort_values("cagr_pct", ascending=False)[cols], digits=2),
        "",
        "## 2024-2026 Net Metrics",
        md_table(summary[summary["slice"].eq("2024_2026")].sort_values("cagr_pct", ascending=False)[cols], digits=2),
        "",
        "## Candidate Coverage",
        md_table(coverage, digits=2),
        "",
        "## Bias Controls",
        "",
        "- Candidate universe is PIT Nifty 500 membership on the signal date.",
        "- Features use only price/volume data up to and including signal close.",
        "- Trades execute after the signal, at next trading-day close.",
        "- Ranking never uses future returns or future price availability.",
        "- Strategy variants labelled `posthoc` remain research-only despite being reported here.",
    ]
    (OUT_DIR / "pit2014_strict_strategy_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    membership, signal_dates = load_membership()
    market_dates = load_market_dates(membership["symbol"].unique())
    signal_dates = pd.DatetimeIndex([d for d in signal_dates if execution_date(market_dates, d) is not None])
    scored, close_series = build_candidate_snapshots(membership, signal_dates)

    all_summary = []
    target_frames = []
    curve_frames = []
    trade_frames = []
    missing_frames = []
    for strategy in strategy_list():
        targets = build_targets(scored, signal_dates, market_dates, close_series, strategy)
        curve, trades, missing = run_daily_backtest(targets, market_dates, close_series, strategy)
        all_summary.append(summarize(strategy, curve, trades))
        target_frames.append(targets)
        curve_frames.append(curve)
        trade_frames.append(trades)
        missing_frames.append(missing)

    summary = pd.concat(all_summary, ignore_index=True)
    targets_all = pd.concat(target_frames, ignore_index=True)
    curves_all = pd.concat(curve_frames, ignore_index=True)
    trades_all = pd.concat(trade_frames, ignore_index=True)
    missing_all = pd.concat(missing_frames, ignore_index=True) if any(not m.empty for m in missing_frames) else pd.DataFrame()

    summary.to_csv(OUT_DIR / "pit2014_strict_strategy_summary.csv", index=False)
    targets_all.to_csv(OUT_DIR / "pit2014_strict_targets.csv", index=False)
    curves_all.to_csv(OUT_DIR / "pit2014_strict_daily_curves.csv", index=False)
    trades_all.to_csv(OUT_DIR / "pit2014_strict_trade_ledger.csv", index=False)
    missing_all.to_csv(OUT_DIR / "pit2014_strict_missing_prices.csv", index=False)
    write_report(summary, scored)

    print(summary.sort_values(["slice", "cagr_pct"], ascending=[True, False]).to_string(index=False))
    print(f"\nWrote {OUT_DIR / 'pit2014_strict_strategy_summary.csv'}")
    print(f"Wrote {OUT_DIR / 'pit2014_strict_strategy_audit_report.md'}")


if __name__ == "__main__":
    main()
