#!/usr/bin/env python3
"""Sector and defensive-asset overlay experiments.

This is a research sleeve over the existing observed-calendar top-700 setup.
It keeps the signal calendar and next-close execution assumption, but allows
weighted baskets so Liquid/Gold/Silver sleeves can be tested without abusing
the old equal-10-stock ledger.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except Exception:  # pragma: no cover - import guard for clearer runtime errors
    yf = None

from run_strict_bias_audit import (
    BASE_DIR,
    PRICE_DIR,
    START_CAPITAL,
    groww_delivery_cost,
    load_market_dates,
    metric_slice,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_PATH = BASE_DIR / "candidate_snapshot_scores.parquet"
LIVE_DATE = pd.Timestamp(os.environ.get("MOMENTUM_LIVE_DATE", "2026-04-30")).normalize()
LIVE_DATE_STR = LIVE_DATE.date().isoformat()
LIVE_SNAPSHOT_PATH = BASE_DIR / f"live_candidate_snapshot_{LIVE_DATE_STR}.parquet"
ASSET_CACHE_DIR = PROJECT_ROOT / "data/cache/yfinance_assets/daily"
OUT_DIR = BASE_DIR / "sector_asset_overlay"
UNIVERSE_PATH = Path(os.environ.get("MOMENTUM_UNIVERSE_CSV", str(PROJECT_ROOT / "data/input/universe.csv")))

sys.path.append(str(PROJECT_ROOT / "scripts/mining"))
from mine_sector_asset_patterns import SECTOR_OVERRIDES, sector_for_symbol  # noqa: E402


ASSETS = {
    "GOLDBEES": "GOLDBEES.NS",
    "SILVERBEES": "SILVERBEES.NS",
    "LIQUIDBEES": "LIQUIDBEES.NS",
    "HNGSNGBEES": "HNGSNGBEES.NS",
}
DEFENSIVE_ASSETS = set(ASSETS)
SLOTS = 10


@dataclass(frozen=True)
class OverlayStrategy:
    name: str
    description: str
    use_sector: bool
    use_assets: bool
    defensive_mode: str


STRATEGIES = [
    OverlayStrategy(
        "sector_overlay_rotate3",
        "Rotate3 stock sleeve constrained toward the strongest 2-3 sectors; no defensive assets.",
        use_sector=True,
        use_assets=False,
        defensive_mode="none",
    ),
    OverlayStrategy(
        "asset_overlay_rotate3",
        "Plain rotate3 stock sleeve plus breadth/trend-driven Liquid/Gold/Silver/Hang Seng sleeve.",
        use_sector=False,
        use_assets=True,
        defensive_mode="balanced",
    ),
    OverlayStrategy(
        "sector_asset_overlay_balanced",
        "Sector-constrained rotate3 stock sleeve plus balanced defensive asset sleeve.",
        use_sector=True,
        use_assets=True,
        defensive_mode="balanced",
    ),
    OverlayStrategy(
        "sector_asset_overlay_defensive",
        "Sector-constrained rotate3 stock sleeve plus more aggressive defensive asset sleeve.",
        use_sector=True,
        use_assets=True,
        defensive_mode="defensive",
    ),
]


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


def load_sector_map() -> dict[str, str]:
    universe = pd.read_csv(UNIVERSE_PATH)
    sector_map = {
        str(row.ticker).upper().strip(): str(row.sector).strip()
        for row in universe.itertuples(index=False)
        if pd.notna(row.ticker) and pd.notna(row.sector)
    }
    sector_map.update(SECTOR_OVERRIDES)
    return sector_map


def add_sector(frame: pd.DataFrame, sector_map: dict[str, str]) -> pd.DataFrame:
    out = frame.copy()
    out["sector"] = out["symbol"].map(lambda value: sector_for_symbol(str(value), sector_map))
    return out


def load_scored() -> pd.DataFrame:
    df = pd.read_parquet(SNAPSHOT_PATH)
    df["entry_date"] = pd.to_datetime(df["entry_date"])
    df["exit_date"] = pd.to_datetime(df["exit_date"])
    for col in ["trend_gate", "controlled_score", "score_percentile"]:
        if col not in df:
            raise ValueError(f"Missing expected scored column: {col}")
    return add_sector(df, load_sector_map())


def flatten_yfinance_columns(frame: pd.DataFrame, yf_symbol: str) -> pd.DataFrame:
    if isinstance(frame.columns, pd.MultiIndex):
        frame = frame.copy()
        frame.columns = [str(col[0]).lower().replace(" ", "_") for col in frame.columns]
    else:
        frame = frame.rename(columns={col: str(col).lower().replace(" ", "_") for col in frame.columns})
    out = frame.reset_index().rename(columns={"Date": "date", "index": "date"})
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    required = ["open", "high", "low", "close", "volume"]
    missing = [col for col in required if col not in out.columns]
    if missing:
        raise ValueError(f"{yf_symbol} missing yfinance columns: {missing}")
    out = out[["date", "open", "high", "low", "close", "volume"]].dropna(subset=["date", "close"])
    return out.sort_values("date").drop_duplicates("date", keep="last")


def ensure_asset_cache(start: str = "2019-01-01", end: str = "2026-05-02") -> None:
    if yf is None:
        raise RuntimeError("yfinance is required for ETF asset sleeve prices")
    ASSET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for symbol, yf_symbol in ASSETS.items():
        path = ASSET_CACHE_DIR / f"{symbol}.parquet"
        needs_fetch = True
        if path.exists():
            try:
                cached = pd.read_parquet(path, columns=["date"])
                max_date = pd.to_datetime(cached["date"]).max()
                needs_fetch = pd.isna(max_date) or max_date < LIVE_DATE
            except Exception:
                needs_fetch = True
        if not needs_fetch:
            continue
        raw = yf.download(yf_symbol, start=start, end=end, auto_adjust=True, progress=False, threads=False)
        if raw.empty:
            raise RuntimeError(f"No yfinance data returned for {yf_symbol}")
        flatten_yfinance_columns(raw, yf_symbol).to_parquet(path, index=False)


def read_price_series(symbol: str, market_dates: pd.DatetimeIndex) -> pd.Series:
    asset_path = ASSET_CACHE_DIR / f"{symbol}.parquet"
    stock_path = PRICE_DIR / f"{symbol}.parquet"
    path = asset_path if asset_path.exists() else stock_path
    if not path.exists():
        return pd.Series(index=market_dates, dtype=float)
    df = pd.read_parquet(path, columns=["date", "close"])
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    series = (
        df.dropna(subset=["date"])
        .sort_values("date")
        .drop_duplicates("date", keep="last")
        .set_index("date")["close"]
        .astype(float)
    )
    return series.reindex(market_dates)


def load_price_series(symbols: Iterable[str], market_dates: pd.DatetimeIndex) -> dict[str, pd.Series]:
    return {symbol: read_price_series(symbol, market_dates) for symbol in sorted(set(symbols))}


def asset_feature_table(signal_date: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for symbol in ASSETS:
        path = ASSET_CACHE_DIR / f"{symbol}.parquet"
        if not path.exists():
            rows.append({"symbol": symbol, "close": np.nan, "ret_63d_pct": np.nan, "ret_126d_pct": np.nan, "above_200d": False, "asset_score": -999.0})
            continue
        df = pd.read_parquet(path, columns=["date", "close"])
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df[df["date"].le(signal_date)].sort_values("date")
        if df.empty:
            rows.append({"symbol": symbol, "close": np.nan, "ret_63d_pct": np.nan, "ret_126d_pct": np.nan, "above_200d": False, "asset_score": -999.0})
            continue
        close = df["close"].astype(float)
        last = close.iloc[-1]
        ret63 = last / close.iloc[-64] - 1.0 if len(close) >= 64 and close.iloc[-64] > 0 else np.nan
        ret126 = last / close.iloc[-127] - 1.0 if len(close) >= 127 and close.iloc[-127] > 0 else np.nan
        ma200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else np.nan
        above_200d = bool(np.isfinite(ma200) and last > ma200)
        score = (ret63 if np.isfinite(ret63) else -1.0) + 0.5 * (ret126 if np.isfinite(ret126) else -1.0)
        rows.append(
            {
                "symbol": symbol,
                "close": last,
                "ret_63d_pct": ret63 * 100.0 if np.isfinite(ret63) else np.nan,
                "ret_126d_pct": ret126 * 100.0 if np.isfinite(ret126) else np.nan,
                "above_200d": above_200d,
                "asset_score": score,
            }
        )
    return pd.DataFrame(rows)


def ranked(group: pd.DataFrame, score_col: str = "controlled_score") -> pd.DataFrame:
    mask = group["trend_gate"].fillna(False)
    out = group[mask].copy()
    out = out[out["price_vs_200dema_pct"].fillna(-999.0).gt(0.0)]
    return out.sort_values([score_col, "score_percentile", "symbol"], ascending=[False, False, True])


def sector_scores(group: pd.DataFrame) -> pd.DataFrame:
    rows = []
    clean = group[group["sector"].ne("Unknown")].copy()
    for sector, sector_frame in clean.groupby("sector"):
        eligible = ranked(sector_frame)
        if len(sector_frame) < 5 or len(eligible) < 3:
            continue
        top = eligible.head(5)
        breadth = float(sector_frame["trend_gate"].fillna(False).mean())
        score = (
            float(top["controlled_score"].mean())
            + 0.020 * float(top["xrank_ret_63d_pct"].fillna(0.0).mean())
            + 0.015 * float(top["xrank_ret_126d_pct"].fillna(0.0).mean())
            + 2.0 * breadth
            + 0.03 * float(np.log1p(top["dollar_volume_20d_cr"].fillna(0.0)).mean())
        )
        rows.append(
            {
                "sector": sector,
                "sector_score": score,
                "sector_breadth_pct": breadth * 100.0,
                "eligible_count": len(eligible),
                "total_count": len(sector_frame),
                "top_symbols": ",".join(top["symbol"].head(5).tolist()),
            }
        )
    return pd.DataFrame(rows).sort_values("sector_score", ascending=False)


def defensive_weight(group: pd.DataFrame, mode: str, assets: pd.DataFrame) -> float:
    if mode == "none":
        return 0.0
    breadth = float(group["trend_gate"].fillna(False).mean() * 100.0)
    median_ret63 = float(group["ret_63d_pct"].median())
    strong_asset = bool(
        assets[
            assets["symbol"].isin(["GOLDBEES", "SILVERBEES", "HNGSNGBEES"])
            & assets["above_200d"].eq(True)
            & assets["ret_63d_pct"].gt(0.0)
        ].shape[0]
    )
    if mode == "defensive":
        if breadth < 30.0:
            return 0.60
        if breadth < 45.0 or median_ret63 < 0.0:
            return 0.40
        if breadth < 55.0 and strong_asset:
            return 0.20
        return 0.0
    if breadth < 30.0:
        return 0.50
    if breadth < 45.0 or median_ret63 < 0.0:
        return 0.30
    if breadth < 55.0 and strong_asset:
        return 0.20
    return 0.0


def defensive_asset_weights(group: pd.DataFrame, mode: str, signal_date: pd.Timestamp) -> dict[str, float]:
    assets = asset_feature_table(signal_date)
    weight = defensive_weight(group, mode, assets)
    if weight <= 0:
        return {}

    breadth = float(group["trend_gate"].fillna(False).mean() * 100.0)
    out: dict[str, float] = {}
    remaining = weight
    if breadth < 30.0:
        liquid_weight = min(remaining, 0.30 if mode == "defensive" else 0.25)
        out["LIQUIDBEES"] = liquid_weight
        remaining -= liquid_weight

    strong = assets[
        assets["symbol"].isin(["GOLDBEES", "SILVERBEES", "HNGSNGBEES"])
        & assets["above_200d"].eq(True)
        & assets["ret_63d_pct"].gt(0.0)
    ].sort_values("asset_score", ascending=False)
    for row in strong.itertuples(index=False):
        if remaining <= 1e-9:
            break
        cap = 0.12 if row.symbol in {"GOLDBEES", "SILVERBEES"} else 0.10
        alloc = min(cap, remaining)
        out[row.symbol] = out.get(row.symbol, 0.0) + alloc
        remaining -= alloc

    if remaining > 1e-9:
        out["LIQUIDBEES"] = out.get("LIQUIDBEES", 0.0) + remaining
    return {symbol: weight for symbol, weight in out.items() if weight > 1e-9}


def choose_base_rotate3(group: pd.DataFrame, holdings: list[str], rotate_n: int = 3) -> list[str]:
    candidates = ranked(group)
    symbols = candidates["symbol"].tolist()
    rank = {symbol: idx for idx, symbol in enumerate(symbols)}
    kept = sorted([symbol for symbol in holdings if symbol in rank], key=lambda symbol: rank[symbol])[: max(0, SLOTS - rotate_n)]
    chosen = kept[:]
    for symbol in symbols:
        if len(chosen) >= SLOTS:
            break
        if symbol not in chosen:
            chosen.append(symbol)
    return chosen


def choose_sector_rotate3(group: pd.DataFrame, holdings: list[str], rotate_n: int = 3) -> tuple[list[str], str]:
    scores = sector_scores(group)
    top_sectors = scores["sector"].head(3).tolist()
    if not top_sectors:
        return choose_base_rotate3(group, holdings, rotate_n), ""

    sector_bonus = {sector: (len(top_sectors) - idx) * 0.25 for idx, sector in enumerate(top_sectors)}
    candidates = ranked(group[group["sector"].isin(top_sectors)]).copy()
    candidates["overlay_score"] = candidates["controlled_score"] + candidates["sector"].map(sector_bonus).fillna(0.0)
    candidates = candidates.sort_values(["overlay_score", "score_percentile", "symbol"], ascending=[False, False, True])
    symbols = candidates["symbol"].tolist()
    rank = {symbol: idx for idx, symbol in enumerate(symbols)}
    sector_by_symbol = dict(zip(candidates["symbol"], candidates["sector"]))

    chosen: list[str] = []
    sector_counts: dict[str, int] = {}
    for symbol in sorted([symbol for symbol in holdings if symbol in rank], key=lambda sym: rank[sym]):
        sector = sector_by_symbol.get(symbol, "Unknown")
        if sector_counts.get(sector, 0) >= 4:
            continue
        chosen.append(symbol)
        sector_counts[sector] = sector_counts.get(sector, 0) + 1
        if len(chosen) >= max(0, SLOTS - rotate_n):
            break

    for symbol in symbols:
        if len(chosen) >= SLOTS:
            break
        if symbol in chosen:
            continue
        sector = sector_by_symbol.get(symbol, "Unknown")
        if sector_counts.get(sector, 0) >= 4:
            continue
        chosen.append(symbol)
        sector_counts[sector] = sector_counts.get(sector, 0) + 1

    if len(chosen) < SLOTS:
        for symbol in choose_base_rotate3(group, holdings, rotate_n=0):
            if len(chosen) >= SLOTS:
                break
            if symbol not in chosen:
                chosen.append(symbol)
    return chosen, ",".join(top_sectors)


def choose_weights(
    group: pd.DataFrame,
    strategy: OverlayStrategy,
    stock_holdings: list[str],
    signal_date: pd.Timestamp,
) -> tuple[dict[str, float], list[str], str]:
    if strategy.use_sector:
        stocks, top_sectors = choose_sector_rotate3(group, stock_holdings)
    else:
        stocks = choose_base_rotate3(group, stock_holdings)
        top_sectors = ""

    asset_weights = defensive_asset_weights(group, strategy.defensive_mode, signal_date) if strategy.use_assets else {}
    stock_weight = max(0.0, 1.0 - sum(asset_weights.values()))
    weights: dict[str, float] = {}
    if stocks and stock_weight > 0:
        per_stock = stock_weight / len(stocks)
        weights.update({symbol: per_stock for symbol in stocks})
    weights.update(asset_weights)
    return weights, stocks, top_sectors


def build_period_weights(scored: pd.DataFrame, strategy: OverlayStrategy) -> pd.DataFrame:
    rows = []
    holdings: list[str] = []
    group_cols = ["period_id", "period_label", "entry_date", "exit_date"]
    for (period_id, label, entry_date, exit_date), group in scored.groupby(group_cols, sort=True):
        signal_date = pd.Timestamp(entry_date)
        weights, stocks, top_sectors = choose_weights(group, strategy, holdings, signal_date)
        asset_weight = sum(weight for symbol, weight in weights.items() if symbol in DEFENSIVE_ASSETS)
        rows.append(
            {
                "strategy": strategy.name,
                "period_id": int(period_id),
                "period_label": label,
                "entry_date": signal_date,
                "exit_date": pd.Timestamp(exit_date),
                "symbols": ",".join(weights.keys()),
                "stock_symbols": ",".join(stocks),
                "asset_symbols": ",".join([symbol for symbol in weights if symbol in DEFENSIVE_ASSETS]),
                "weights_json": json.dumps(weights, sort_keys=True),
                "stock_weight": 1.0 - asset_weight,
                "asset_weight": asset_weight,
                "top_sectors": top_sectors,
                "breadth_pct": float(group["trend_gate"].fillna(False).mean() * 100.0),
                "median_ret63_pct": float(group["ret_63d_pct"].median()),
            }
        )
        holdings = stocks
    return pd.DataFrame(rows)


def execution_date(market_dates: pd.DatetimeIndex, signal_date: pd.Timestamp) -> pd.Timestamp | None:
    idx = market_dates.searchsorted(signal_date, side="right")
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


def trade_cost_for_targets(
    target: dict[str, float],
    holding_values: dict[str, float],
) -> tuple[float, float, float, dict[str, float]]:
    all_symbols = set(target) | set(holding_values)
    deltas = {symbol: target.get(symbol, 0.0) - holding_values.get(symbol, 0.0) for symbol in all_symbols}
    buy_value = float(sum(max(delta, 0.0) for delta in deltas.values()))
    sell_value = float(sum(max(-delta, 0.0) for delta in deltas.values()))
    cost = float(
        sum(groww_delivery_cost(max(delta, 0.0), "buy") for delta in deltas.values())
        + sum(groww_delivery_cost(max(-delta, 0.0), "sell") for delta in deltas.values())
    )
    return buy_value, sell_value, cost, deltas


def run_weighted_next_close(periods: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = periods.copy()
    rows["entry_date"] = pd.to_datetime(rows["entry_date"])
    rows["exit_date"] = pd.to_datetime(rows["exit_date"])
    rows["weights"] = rows["weights_json"].map(json.loads)
    start = rows["entry_date"].min() - pd.Timedelta(days=10)
    end = max(rows["exit_date"].max(), LIVE_DATE) + pd.Timedelta(days=5)
    market_dates = load_market_dates(PRICE_DIR, start, end)
    rows["execution_date"] = rows["entry_date"].map(lambda d: execution_date(market_dates, d))
    rows = rows.dropna(subset=["execution_date"]).sort_values("execution_date").reset_index(drop=True)
    if rows.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    symbols = sorted({symbol for weights in rows["weights"] for symbol in weights})
    close = load_price_series(symbols, market_dates)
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
    last_prices: dict[str, float] = {}
    nav_prev = START_CAPITAL
    nav_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    missing_rows: list[dict[str, object]] = []

    for date in sim_dates:
        date = pd.Timestamp(date)
        holding_values, last_prices = value_holdings(shares, close, date, last_prices)
        nav_before = cash + sum(holding_values.values())
        buy_value = sell_value = cost = 0.0
        missing_symbols: list[str] = []

        if date in rebalance_by_date:
            row = rebalance_by_date[date]
            requested_weights: dict[str, float] = dict(row.weights)
            valid_weights = {}
            for symbol, weight in requested_weights.items():
                price = close.get(symbol, pd.Series(dtype=float)).get(date, np.nan)
                if np.isfinite(price) and price > 0:
                    valid_weights[symbol] = float(weight)
                else:
                    missing_symbols.append(symbol)
            weight_sum = sum(valid_weights.values())
            if weight_sum > 1.0:
                valid_weights = {symbol: weight / weight_sum for symbol, weight in valid_weights.items()}

            pre_target = {symbol: nav_before * weight for symbol, weight in valid_weights.items()}
            _, _, cost_estimate, _ = trade_cost_for_targets(pre_target, holding_values)
            invest_nav = max(nav_before - cost_estimate, 0.0)
            target = {symbol: invest_nav * weight for symbol, weight in valid_weights.items()}
            buy_value, sell_value, cost, deltas = trade_cost_for_targets(target, holding_values)

            new_shares = dict(shares)
            cash = cash - buy_value + sell_value - cost
            for symbol, delta_value in deltas.items():
                price = close.get(symbol, pd.Series(dtype=float)).get(date, np.nan)
                if not np.isfinite(price) or price <= 0:
                    continue
                qty_delta = delta_value / float(price)
                new_qty = new_shares.get(symbol, 0.0) + qty_delta
                if abs(new_qty) < 1e-10:
                    new_shares.pop(symbol, None)
                else:
                    new_shares[symbol] = new_qty
                last_prices[symbol] = float(price)
            shares = new_shares
            values_after, last_prices = value_holdings(shares, close, date, last_prices)
            nav_after_trade = cash + sum(values_after.values())
            previous_symbols = set(holding_values)
            trade_rows.append(
                {
                    "date": date,
                    "period_id": int(row.period_id),
                    "period_label": row.period_label,
                    "signal_date": pd.Timestamp(row.entry_date),
                    "execution_date": date,
                    "chosen_count": len(requested_weights),
                    "valid_count": len(valid_weights),
                    "missing_count": len(missing_symbols),
                    "kept_count": len(previous_symbols & set(valid_weights)),
                    "buy_value": buy_value,
                    "sell_value": sell_value,
                    "turnover_pct_nav": (buy_value + sell_value) / nav_before * 100.0 if nav_before else np.nan,
                    "cost": cost,
                    "cost_bps_nav": cost / nav_before * 10000.0 if nav_before else np.nan,
                    "cash_after_rebalance": cash,
                    "nav_after_rebalance": nav_after_trade,
                    "symbols": ",".join(valid_weights),
                    "weights_json": json.dumps(valid_weights, sort_keys=True),
                    "missing_symbols": ",".join(missing_symbols),
                    "is_final_liquidation": False,
                }
            )
            for symbol in missing_symbols:
                missing_rows.append({"date": date, "period_id": int(row.period_id), "signal_date": pd.Timestamp(row.entry_date), "symbol": symbol})

        values_close, last_prices = value_holdings(shares, close, date, last_prices)
        nav_after = cash + sum(values_close.values())
        if date == last_date and shares:
            final_sell_value = float(sum(values_close.values()))
            final_cost = float(sum(groww_delivery_cost(value, "sell") for value in values_close.values()))
            cash = cash + final_sell_value - final_cost
            shares = {}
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
                    "turnover_pct_nav": final_sell_value / max(nav_before, 1e-9) * 100.0,
                    "cost": final_cost,
                    "cost_bps_nav": final_cost / max(nav_before, 1e-9) * 10000.0,
                    "cash_after_rebalance": cash,
                    "nav_after_rebalance": nav_after,
                    "symbols": "",
                    "weights_json": "{}",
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
                "holdings_count": len(shares),
                "cost": cost,
                "buy_value": buy_value,
                "sell_value": sell_value,
                "missing_count": len(missing_symbols),
            }
        )
        nav_prev = nav_after

    return pd.DataFrame(nav_rows), pd.DataFrame(trade_rows), pd.DataFrame(missing_rows)


def summarize(strategy: str, curve: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    slices = [
        ("full_2020_2026", None, None),
        ("train_pre_2024", None, "2023-12-31"),
        ("holdout_post_2024", "2024-01-01", None),
        ("2024", "2024-01-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
        ("2026", "2026-01-01", None),
    ]
    return pd.DataFrame([metric_slice(strategy, "sector_asset", "next_close", curve, trades, *s) for s in slices])


def make_live_recommendations(scored: pd.DataFrame, period_outputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if not LIVE_SNAPSHOT_PATH.exists():
        return pd.DataFrame()
    live = pd.read_parquet(LIVE_SNAPSHOT_PATH)
    live["entry_date"] = LIVE_DATE
    live["exit_date"] = pd.NaT
    live["period_id"] = 53
    live["period_label"] = f"live_{LIVE_DATE_STR}"
    live = add_sector(live, load_sector_map())
    rows = []
    for strategy in STRATEGIES:
        previous = period_outputs[strategy.name].sort_values("period_id").iloc[-1]
        prev_weights = json.loads(previous["weights_json"])
        prev_stocks = [symbol for symbol in prev_weights if symbol not in DEFENSIVE_ASSETS]
        weights, _, top_sectors = choose_weights(live, strategy, prev_stocks, LIVE_DATE)
        by_symbol = live.set_index("symbol")
        for symbol, weight in sorted(weights.items(), key=lambda item: item[1], reverse=True):
            if symbol in by_symbol.index:
                row = by_symbol.loc[symbol]
                company = row.get("company_name", symbol)
                sector = row.get("sector", "Unknown")
                close = row.get("close", np.nan)
                score = row.get("controlled_score", np.nan)
                ret63 = row.get("ret_63d_pct", np.nan)
                ret126 = row.get("ret_126d_pct", np.nan)
            else:
                company = symbol
                sector = "Asset"
                close = asset_feature_table(LIVE_DATE).set_index("symbol").get("close", pd.Series(dtype=float)).get(symbol, np.nan)
                score = ret63 = ret126 = np.nan
            rows.append(
                {
                    "signal_date": LIVE_DATE_STR,
                    "strategy": strategy.name,
                    "symbol": symbol,
                    "company_name": company,
                    "kind": "asset" if symbol in DEFENSIVE_ASSETS else "stock",
                    "sector": sector,
                    "target_weight": weight,
                    "previous_weight": prev_weights.get(symbol, 0.0),
                    "action": "HOLD" if symbol in prev_weights else "BUY",
                    "close": close,
                    "controlled_score": score,
                    "ret_63d_pct": ret63,
                    "ret_126d_pct": ret126,
                    "top_sectors": top_sectors,
                }
            )
    return pd.DataFrame(rows)


def write_report(summary: pd.DataFrame, baseline: pd.DataFrame, live: pd.DataFrame, period_outputs: dict[str, pd.DataFrame]) -> None:
    strict_base = baseline[
        baseline["execution_mode"].eq("next_close")
        & baseline["strategy"].isin(["rotate3_score", "core6_score_sat4_anti", "adaptive_breadth", "consensus5_votes_top10"])
        & baseline["slice"].isin(["full_2020_2026", "holdout_post_2024", "2025", "2026"])
    ].copy()
    overlay_view = summary[summary["slice"].isin(["full_2020_2026", "holdout_post_2024", "2025", "2026"])].copy()
    compare = pd.concat(
        [
            strict_base.assign(group="existing"),
            overlay_view.assign(group="overlay"),
        ],
        ignore_index=True,
    )
    cols = ["group", "strategy", "slice", "total_return_pct", "cagr_pct", "sharpe", "max_drawdown_pct", "avg_turnover_pct", "total_cost", "missing_execution_closes"]
    latest_asset = []
    for name, periods in period_outputs.items():
        row = periods.sort_values("period_id").iloc[-1]
        latest_asset.append(
            {
                "strategy": name,
                "period_label": row["period_label"],
                "asset_weight": row["asset_weight"],
                "stock_weight": row["stock_weight"],
                "top_sectors": row["top_sectors"],
                "asset_symbols": row["asset_symbols"],
            }
        )

    live_cols = ["strategy", "symbol", "kind", "sector", "target_weight", "previous_weight", "action", "top_sectors"]
    lines = [
        "# Sector Asset Overlay Experiment",
        "",
        "Research-only. This keeps the observed calendar and next-close execution, but allows weighted baskets so Liquid/Gold/Silver/Hang Seng sleeves can be represented directly.",
        "",
        "## Strategy Definitions",
        md_table(pd.DataFrame({"strategy": [s.name for s in STRATEGIES], "description": [s.description for s in STRATEGIES]}), digits=2),
        "",
        "## Existing vs Overlay",
        md_table(compare[cols].sort_values(["slice", "group", "cagr_pct"], ascending=[True, True, False]), digits=2),
        "",
        "## Latest Historical Period Shape",
        md_table(pd.DataFrame(latest_asset), digits=2),
        "",
        f"## {LIVE_DATE_STR} Live Overlay Recommendations",
        md_table(live[live_cols] if not live.empty else live, digits=4),
        "",
        "## Interpretation",
        "",
        "- The overlay must beat the existing clean rotate3/core6 baselines on holdout and 2025 to be useful.",
        "- A better 2025 with much worse full-period Sharpe should stay research-only.",
        "- Missing asset prices remain cash sleeves at execution; they are logged in the missing files.",
    ]
    (OUT_DIR / "sector_asset_overlay_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_asset_cache()
    scored = load_scored()

    summaries = []
    period_outputs: dict[str, pd.DataFrame] = {}
    for strategy in STRATEGIES:
        periods = build_period_weights(scored, strategy)
        period_outputs[strategy.name] = periods
        periods.to_csv(OUT_DIR / f"{strategy.name}_period_weights.csv", index=False)
        curve, trades, missing = run_weighted_next_close(periods)
        curve.insert(0, "strategy", strategy.name)
        curve.insert(1, "execution_mode", "next_close")
        trades.insert(0, "strategy", strategy.name)
        trades.insert(1, "execution_mode", "next_close")
        missing.insert(0, "strategy", strategy.name)
        missing.insert(1, "execution_mode", "next_close")
        curve.to_csv(OUT_DIR / f"{strategy.name}_daily_curve.csv", index=False)
        trades.to_csv(OUT_DIR / f"{strategy.name}_trade_ledger.csv", index=False)
        missing.to_csv(OUT_DIR / f"{strategy.name}_missing_prices.csv", index=False)
        summaries.append(summarize(strategy.name, curve, trades))

    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(OUT_DIR / "sector_asset_overlay_summary.csv", index=False)
    live = make_live_recommendations(scored, period_outputs)
    live.to_csv(OUT_DIR / f"sector_asset_overlay_live_{LIVE_DATE_STR}.csv", index=False)

    baseline_path = BASE_DIR / "strict_bias_audit_summary.csv"
    baseline = pd.read_csv(baseline_path) if baseline_path.exists() else pd.DataFrame()
    write_report(summary, baseline, live, period_outputs)

    view = summary[summary["slice"].isin(["full_2020_2026", "holdout_post_2024", "2025", "2026"])].sort_values(
        ["slice", "cagr_pct"], ascending=[True, False]
    )
    print(view[["strategy", "slice", "total_return_pct", "cagr_pct", "sharpe", "max_drawdown_pct", "avg_turnover_pct", "missing_execution_closes"]].to_string(index=False))
    print(f"\nWrote {OUT_DIR / 'sector_asset_overlay_summary.csv'}")
    print(f"Wrote {OUT_DIR / 'sector_asset_overlay_report.md'}")
    print(f"Wrote {OUT_DIR / f'sector_asset_overlay_live_{LIVE_DATE_STR}.csv'}")


if __name__ == "__main__":
    main()
