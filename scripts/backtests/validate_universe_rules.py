#!/usr/bin/env python3
"""Walk-forward validation of mined entry rules on a same-date top-turnover universe.

The mined rules were discovered on selected trades. This script rebuilds a
point-in-time candidate universe from local Dhan OHLCV cache files, scores every
candidate on each rebalance date, and compares rule baskets against the actual
timeline constituents.
"""

from __future__ import annotations

import argparse
import os
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from tqdm import tqdm

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TIMELINE = os.environ.get("MOMENTUM_TIMELINE_XLSX", str(PROJECT_ROOT / "data/input/TGIMO_0005_Timeline.xlsx"))
DEFAULT_PRICE_DIR = os.environ.get("MOMENTUM_PRICE_DIR", str(PROJECT_ROOT / "data/cache/dhan_ohlcv/daily"))
DEFAULT_TRADE_LOG = str(PROJECT_ROOT / "data/processed/trade_log_enriched.csv")
DEFAULT_OUT_DIR = str(PROJECT_ROOT / "backtests/observed_calendar_top700/current")


@dataclass(frozen=True)
class Period:
    period_id: int
    label: str
    start: pd.Timestamp
    end: pd.Timestamp
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeline", default=DEFAULT_TIMELINE)
    parser.add_argument("--price-dir", default=DEFAULT_PRICE_DIR)
    parser.add_argument("--trade-log", default=DEFAULT_TRADE_LOG)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--top-n-universe", type=int, default=700)
    parser.add_argument("--start-date", default="2020-10-26")
    parser.add_argument("--min-price-rows", type=int, default=260)
    return parser.parse_args()


def norm_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def md_table(frame: pd.DataFrame, max_rows: int | None = None, digits: int = 2) -> str:
    if max_rows is not None:
        frame = frame.head(max_rows)
    if frame.empty:
        return "_No rows._"
    headers = list(frame.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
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


def rolling_rank_pct(series: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    min_periods = min_periods or max(20, window // 3)
    try:
        return series.rolling(window, min_periods=min_periods).rank(pct=True) * 100.0
    except Exception:
        def last_rank(values: np.ndarray) -> float:
            values = values[~np.isnan(values)]
            if len(values) == 0:
                return np.nan
            return float((values <= values[-1]).mean() * 100.0)

        return series.rolling(window, min_periods=min_periods).apply(last_rank, raw=True)


def load_timeline(path: Path, trade_log: Path, market_dates: pd.DatetimeIndex, start_date: str) -> tuple[list[Period], pd.DataFrame]:
    alloc = pd.read_excel(path, sheet_name="Historical Constituents")
    alloc["Date Range"] = alloc["Date Range"].ffill()
    alloc[["start", "end"]] = alloc["Date Range"].str.split(" to ", expand=True)
    alloc["start"] = pd.to_datetime(alloc["start"])
    alloc["end"] = pd.to_datetime(alloc["end"])
    alloc = alloc[alloc["start"].ge(pd.Timestamp(start_date))].copy()

    trade = pd.read_csv(trade_log)
    name_to_ticker = {norm_name(row["Stock Name"]): str(row["Ticker"]).upper() for _, row in trade.iterrows()}
    alloc["ticker"] = alloc["Constituents"].map(lambda x: name_to_ticker.get(norm_name(x), ""))
    alloc["is_etf_or_cash"] = alloc["Constituents"].str.contains("ETF|BeES|Liquid|Gold|Silver|Hang Seng", case=False, na=False)

    periods: list[Period] = []
    for pid, (label, group) in enumerate(alloc.groupby("Date Range", sort=False), start=1):
        start = group["start"].iloc[0]
        end = group["end"].iloc[0]
        entry_idx = market_dates.searchsorted(start, side="left")
        exit_idx = market_dates.searchsorted(end, side="right") - 1
        if entry_idx >= len(market_dates) or exit_idx < 0:
            continue
        entry_date = market_dates[entry_idx]
        exit_date = market_dates[min(exit_idx, len(market_dates) - 1)]
        if exit_date < entry_date:
            continue
        periods.append(
            Period(
                period_id=pid,
                label=str(label),
                start=start,
                end=end,
                entry_date=pd.Timestamp(entry_date),
                exit_date=pd.Timestamp(exit_date),
            )
        )
    return periods, alloc


def load_market_dates(price_dir: Path) -> pd.DatetimeIndex:
    for symbol in ["HDFCBANK", "RELIANCE", "ICICIBANK", "INFY"]:
        path = price_dir / f"{symbol}.parquet"
        if path.exists():
            dates = pd.to_datetime(pd.read_parquet(path, columns=["date"])["date"])
            return pd.DatetimeIndex(sorted(dates.unique()))
    all_dates: set[pd.Timestamp] = set()
    for path in list(price_dir.glob("*.parquet"))[:50]:
        dates = pd.to_datetime(pd.read_parquet(path, columns=["date"])["date"])
        all_dates.update(pd.Timestamp(d) for d in dates)
    return pd.DatetimeIndex(sorted(all_dates))


def completed_weekly(df: pd.DataFrame) -> pd.DataFrame:
    weekly = (
        df.set_index("date")
        .resample("W-FRI")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "turnover": "sum"})
        .dropna(subset=["close"])
    )
    return weekly


def compute_features(prices: pd.DataFrame) -> pd.DataFrame:
    p = prices.copy()
    p["date"] = pd.to_datetime(p["date"])
    p = p.sort_values("date").drop_duplicates("date").set_index("date")
    for col in ["open", "high", "low", "close", "volume"]:
        p[col] = pd.to_numeric(p[col], errors="coerce")
    if "turnover" in p.columns:
        p["turnover"] = pd.to_numeric(p["turnover"], errors="coerce")
    else:
        p["turnover"] = p["close"] * p["volume"]

    close = p["close"]
    high = p["high"]
    low = p["low"]
    open_ = p["open"]
    volume = p["volume"]
    turnover = p["turnover"]
    ret1 = close.pct_change()

    out = pd.DataFrame(index=p.index)
    out["close"] = close
    out["avg_turnover_60d"] = turnover.rolling(60, min_periods=30).mean()
    out["dollar_volume_20d_cr"] = turnover.rolling(20, min_periods=10).mean() / 1e7
    out["volume_pctile_252d"] = rolling_rank_pct(volume, 252, min_periods=60)
    out["volume_ratio_20d_60d"] = volume.rolling(20, min_periods=10).mean() / volume.rolling(60, min_periods=30).mean()

    for horizon in [21, 63, 126, 252]:
        out[f"ret_{horizon}d_pct"] = close.pct_change(horizon) * 100.0

    out["realized_vol_21d_pct"] = ret1.rolling(21, min_periods=10).std() * np.sqrt(252) * 100.0

    ema20 = EMAIndicator(close=close, window=20).ema_indicator()
    ema200 = EMAIndicator(close=close, window=200).ema_indicator()
    out["price_vs_20dema_pct"] = (close / ema20 - 1.0) * 100.0
    out["price_vs_200dema_pct"] = (close / ema200 - 1.0) * 100.0
    out["slope_20dema_21d_pct"] = ema20.pct_change(21) * 100.0

    atr = AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()
    out["atr14_pct"] = atr / close * 100.0
    out["atr14_pctile_126d"] = rolling_rank_pct(out["atr14_pct"], 126, min_periods=40)

    bb = BollingerBands(close=close, window=20, window_dev=2)
    bb_high = bb.bollinger_hband()
    bb_low = bb.bollinger_lband()
    bb_mid = bb.bollinger_mavg()
    out["bb_width_pct"] = (bb_high - bb_low) / bb_mid * 100.0
    out["bb_width_vs_126d_median"] = out["bb_width_pct"] / out["bb_width_pct"].rolling(126, min_periods=40).median()

    prior_252_high = close.rolling(252, min_periods=90).max().shift(1)
    out["close_vs_prior_252d_high_pct"] = (close / prior_252_high - 1.0) * 100.0
    out["upper_wick_pct"] = (high - np.maximum(open_, close)) / close * 100.0
    out["close_position_in_day_range"] = (close - low) / (high - low)

    weekly = completed_weekly(p.reset_index())
    if len(weekly) > 20:
        weekly_rsi = RSIIndicator(close=weekly["close"], window=14).rsi()
        out["weekly_rsi14"] = weekly_rsi.reindex(out.index, method="ffill")
    else:
        out["weekly_rsi14"] = np.nan

    return out.reset_index().rename(columns={"index": "date"})


def period_forward_return(prices: pd.DataFrame, entry_date: pd.Timestamp, exit_date: pd.Timestamp) -> float:
    p = prices.sort_values("date")
    dates = pd.to_datetime(p["date"]).to_numpy()
    closes = pd.to_numeric(p["close"], errors="coerce").to_numpy(dtype=float)
    entry_idx = np.searchsorted(dates, np.datetime64(entry_date), side="left")
    exit_idx = np.searchsorted(dates, np.datetime64(exit_date), side="right") - 1
    if entry_idx >= len(dates) or exit_idx < entry_idx:
        return np.nan
    start = closes[entry_idx]
    end = closes[exit_idx]
    if not np.isfinite(start) or start <= 0 or not np.isfinite(end):
        return np.nan
    return (end / start - 1.0) * 100.0


def build_candidate_snapshots(
    price_dir: Path,
    periods: list[Period],
    min_price_rows: int,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    entry_dates = pd.DatetimeIndex(sorted({p.entry_date for p in periods}))
    period_by_entry = defaultdict(list)
    for period in periods:
        period_by_entry[period.entry_date].append(period)

    rows: list[pd.DataFrame] = []
    close_series: dict[str, pd.Series] = {}
    paths = sorted(price_dir.glob("*.parquet"))
    for path in tqdm(paths, desc="Scoring universe symbols"):
        symbol = path.stem.upper()
        try:
            prices = pd.read_parquet(path)
        except Exception:
            continue
        if len(prices) < min_price_rows:
            continue
        prices["date"] = pd.to_datetime(prices["date"])
        prices = prices.sort_values("date").drop_duplicates("date")
        prices = prices[prices["close"].notna()]
        if len(prices) < min_price_rows:
            continue
        close_series[symbol] = prices.set_index("date")["close"].astype(float)
        try:
            feat = compute_features(prices)
        except Exception:
            continue
        feat = feat[feat["date"].isin(entry_dates)].copy()
        if feat.empty:
            continue
        feat["symbol"] = symbol
        return_by_pid = {}
        for period in periods:
            return_by_pid[period.period_id] = period_forward_return(prices, period.entry_date, period.exit_date)
        expanded = []
        for _, row in feat.iterrows():
            for period in period_by_entry[pd.Timestamp(row["date"])]:
                item = row.to_dict()
                item["period_id"] = period.period_id
                item["period_label"] = period.label
                item["entry_date"] = period.entry_date
                item["exit_date"] = period.exit_date
                item["forward_return_pct"] = return_by_pid[period.period_id]
                expanded.append(item)
        if expanded:
            rows.append(pd.DataFrame(expanded))
    if not rows:
        return pd.DataFrame(), close_series
    return pd.concat(rows, ignore_index=True), close_series


def add_rule_flags(universe: pd.DataFrame, top_n: int) -> pd.DataFrame:
    frames = []
    for pid, group in universe.groupby("period_id", sort=False):
        g = group[group["avg_turnover_60d"].notna()].copy()
        g = g.sort_values("avg_turnover_60d", ascending=False).head(top_n).copy()
        g["turnover_rank"] = np.arange(1, len(g) + 1)
        g["xrank_dollar_volume_20d_cr"] = g["dollar_volume_20d_cr"].rank(pct=True) * 100.0
        g["xrank_ret_126d_pct"] = g["ret_126d_pct"].rank(pct=True) * 100.0
        g["xrank_ret_63d_pct"] = g["ret_63d_pct"].rank(pct=True) * 100.0

        g["trend_gate"] = (
            g["price_vs_200dema_pct"].ge(0)
            & g["ret_126d_pct"].ge(0)
            & g["close_vs_prior_252d_high_pct"].ge(-30)
        )
        g["controlled_broad_rule"] = (
            g["trend_gate"]
            & g["realized_vol_21d_pct"].le(58.5877)
            & g["atr14_pctile_126d"].le(80)
            & g["slope_20dema_21d_pct"].le(15.5573)
            & g["xrank_dollar_volume_20d_cr"].le(80)
        )
        g["controlled_stable_rule"] = (
            g["trend_gate"]
            & g["realized_vol_21d_pct"].le(58.5877)
            & g["atr14_pctile_126d"].le(74.6032)
            & g["bb_width_vs_126d_median"].le(1.60743)
            & g["slope_20dema_21d_pct"].le(15.5573)
        )
        g["precision_rule"] = (
            g["trend_gate"]
            & g["upper_wick_pct"].le(0.448446)
            & g["atr14_pctile_126d"].le(80)
            & g["volume_pctile_252d"].le(80)
            & g["xrank_dollar_volume_20d_cr"].le(80)
        )
        g["stable_precision_rule"] = (
            g["trend_gate"]
            & g["atr14_pctile_126d"].le(74.6032)
            & g["upper_wick_pct"].le(0.869223)
            & g["price_vs_20dema_pct"].le(5)
            & g["xrank_dollar_volume_20d_cr"].le(80)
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
            + g["xrank_ret_126d_pct"].fillna(0) / 100.0
            + g["xrank_ret_63d_pct"].fillna(0) / 200.0
        )
        g["score_percentile"] = g["controlled_score"].rank(pct=True) * 100.0
        frames.append(g)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_allocations_by_period(alloc: pd.DataFrame, periods: list[Period]) -> pd.DataFrame:
    period_lookup = {p.label: p.period_id for p in periods}
    out = alloc[alloc["Date Range"].isin(period_lookup)].copy()
    out["period_id"] = out["Date Range"].map(period_lookup)
    out["ticker"] = out["ticker"].astype(str).str.upper()
    return out


def basket_return(group: pd.DataFrame, mask: pd.Series, top_n: int | None = None) -> tuple[float, int, str]:
    # Select only from signal-date information. Future return availability is
    # an accounting concern, not a ranking filter.
    basket = group[mask].copy()
    if top_n is not None:
        basket = basket.sort_values(["controlled_score", "xrank_ret_126d_pct"], ascending=False).head(top_n)
    if basket.empty:
        return np.nan, 0, ""
    return basket["forward_return_pct"].mean(), int(len(basket)), ",".join(basket["symbol"].tolist())


def evaluate_periods(scored: pd.DataFrame, alloc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    period_rows = []
    overlap_rows = []
    selected_lookup = {
        pid: group.copy()
        for pid, group in alloc.groupby("period_id")
    }

    for pid, group in scored.groupby("period_id", sort=True):
        selected = selected_lookup.get(pid, pd.DataFrame())
        selected_equity = selected[~selected["is_etf_or_cash"] & selected["ticker"].ne("")].copy()
        selected_symbols = set(selected_equity["ticker"].tolist())
        universe_symbols = set(group["symbol"].tolist())
        selected_in_universe = selected_equity[selected_equity["ticker"].isin(universe_symbols)].copy()
        selected_group = group[group["symbol"].isin(selected_symbols)].copy()

        period_info = {
            "period_id": pid,
            "period_label": group["period_label"].iloc[0],
            "entry_date": group["entry_date"].iloc[0],
            "exit_date": group["exit_date"].iloc[0],
            "universe_size": int(len(group)),
            "selected_equity_count": int(len(selected_equity)),
            "selected_in_universe_count": int(len(selected_in_universe)),
            "selected_in_universe_pct": (len(selected_in_universe) / len(selected_equity) * 100.0) if len(selected_equity) else np.nan,
            "selected_score_pctile_mean": selected_group["score_percentile"].mean(),
            "selected_score_pctile_median": selected_group["score_percentile"].median(),
            "selected_in_score_top20_count": int(selected_group["score_percentile"].ge(group["score_percentile"].nlargest(min(20, len(group))).min()).sum()) if len(group) else 0,
            "selected_controlled_broad_pass_pct": selected_group["controlled_broad_rule"].mean() * 100.0 if len(selected_group) else np.nan,
            "selected_controlled_stable_pass_pct": selected_group["controlled_stable_rule"].mean() * 100.0 if len(selected_group) else np.nan,
            "selected_precision_pass_pct": selected_group["precision_rule"].mean() * 100.0 if len(selected_group) else np.nan,
        }

        strategies = {
            "all_top700": (pd.Series(True, index=group.index), None),
            "trend_gate_all": (group["trend_gate"], None),
            "controlled_broad_all": (group["controlled_broad_rule"], None),
            "controlled_broad_top20": (group["controlled_broad_rule"], 20),
            "controlled_stable_all": (group["controlled_stable_rule"], None),
            "controlled_stable_top20": (group["controlled_stable_rule"], 20),
            "precision_all": (group["precision_rule"], None),
            "precision_top20": (group["precision_rule"], 20),
            "stable_precision_all": (group["stable_precision_rule"], None),
            "stable_precision_top20": (group["stable_precision_rule"], 20),
            "score_top10": (group["trend_gate"], 10),
            "score_top20": (group["trend_gate"], 20),
            "score_top30": (group["trend_gate"], 30),
        }
        for name, (mask, top_n) in strategies.items():
            ret, n, symbols = basket_return(group, mask, top_n)
            period_info[f"{name}_return_pct"] = ret
            period_info[f"{name}_count"] = n
            if name in {"controlled_stable_top20", "score_top20", "precision_top20"}:
                period_info[f"{name}_symbols"] = symbols

        if not selected_group.empty:
            period_info["actual_selected_eq_return_pct"] = selected_group["forward_return_pct"].mean()
            selected_weighted = selected_group.merge(
                selected_equity[["ticker", "Weightage"]], left_on="symbol", right_on="ticker", how="left"
            )
            weights = selected_weighted["Weightage"].astype(float)
            if weights.notna().sum() and selected_weighted["forward_return_pct"].notna().sum():
                weights = weights / weights.sum()
                period_info["actual_selected_weighted_return_pct"] = (
                    selected_weighted["forward_return_pct"].astype(float) * weights
                ).sum()
            else:
                period_info["actual_selected_weighted_return_pct"] = np.nan
        else:
            period_info["actual_selected_eq_return_pct"] = np.nan
            period_info["actual_selected_weighted_return_pct"] = np.nan

        period_rows.append(period_info)

        if not selected_equity.empty:
            tmp = selected_equity[["period_id", "Date Range", "Constituents", "ticker", "Weightage", "is_etf_or_cash"]].merge(
                group[
                    [
                        "symbol",
                        "turnover_rank",
                        "forward_return_pct",
                        "trend_gate",
                        "controlled_broad_rule",
                        "controlled_stable_rule",
                        "precision_rule",
                        "stable_precision_rule",
                        "controlled_score",
                        "score_percentile",
                    ]
                ],
                left_on="ticker",
                right_on="symbol",
                how="left",
            )
            overlap_rows.append(tmp)

    return pd.DataFrame(period_rows), pd.concat(overlap_rows, ignore_index=True) if overlap_rows else pd.DataFrame()


def summarize_strategies(period_returns: pd.DataFrame) -> pd.DataFrame:
    return_cols = [c for c in period_returns.columns if c.endswith("_return_pct")]
    rows = []
    start = pd.to_datetime(period_returns["entry_date"].min())
    end = pd.to_datetime(period_returns["exit_date"].max())
    years = max((end - start).days / 365.25, 1e-9)
    for col in return_cols:
        returns = pd.to_numeric(period_returns[col], errors="coerce").dropna() / 100.0
        if returns.empty:
            continue
        equity = (1.0 + returns).cumprod()
        total = equity.iloc[-1] - 1.0
        cagr = equity.iloc[-1] ** (1.0 / years) - 1.0
        drawdown = equity / equity.cummax() - 1.0
        rows.append(
            {
                "strategy": col[: -len("_return_pct")],
                "periods": int(len(returns)),
                "total_return_pct": total * 100.0,
                "cagr_pct": cagr * 100.0,
                "hit_rate_pct": returns.gt(0).mean() * 100.0,
                "mean_period_return_pct": returns.mean() * 100.0,
                "median_period_return_pct": returns.median() * 100.0,
                "stdev_period_return_pct": returns.std(ddof=1) * 100.0,
                "max_period_drawdown_pct": drawdown.min() * 100.0,
            }
        )
    return pd.DataFrame(rows).sort_values(["cagr_pct", "median_period_return_pct"], ascending=False)


def summarize_subset(period_returns: pd.DataFrame, mask: pd.Series, label: str) -> pd.DataFrame:
    subset = period_returns[mask].copy()
    if subset.empty:
        return pd.DataFrame()
    return_cols = [c for c in subset.columns if c.endswith("_return_pct")]
    rows = []
    start = pd.to_datetime(subset["entry_date"].min())
    end = pd.to_datetime(subset["exit_date"].max())
    years = max((end - start).days / 365.25, 1e-9)
    for col in return_cols:
        returns = pd.to_numeric(subset[col], errors="coerce").dropna() / 100.0
        if returns.empty:
            continue
        equity = (1.0 + returns).cumprod()
        total = equity.iloc[-1] - 1.0
        cagr = equity.iloc[-1] ** (1.0 / years) - 1.0
        rows.append(
            {
                "split": label,
                "strategy": col[: -len("_return_pct")],
                "periods": int(len(returns)),
                "total_return_pct": total * 100.0,
                "cagr_pct": cagr * 100.0,
                "hit_rate_pct": returns.gt(0).mean() * 100.0,
                "mean_period_return_pct": returns.mean() * 100.0,
                "median_period_return_pct": returns.median() * 100.0,
            }
        )
    return pd.DataFrame(rows)


def split_summary(period_returns: pd.DataFrame) -> pd.DataFrame:
    entry = pd.to_datetime(period_returns["entry_date"])
    parts = [
        summarize_subset(period_returns, entry < pd.Timestamp("2024-01-01"), "pre_2024"),
        summarize_subset(period_returns, entry >= pd.Timestamp("2024-01-01"), "post_2024"),
    ]
    out = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    if out.empty:
        return out
    return out.sort_values(["split", "cagr_pct"], ascending=[True, False]).reset_index(drop=True)


def yearly_returns(period_returns: pd.DataFrame) -> pd.DataFrame:
    entry = pd.to_datetime(period_returns["entry_date"])
    return_cols = [c for c in period_returns.columns if c.endswith("_return_pct")]
    rows = []
    for year, group in period_returns.groupby(entry.dt.year):
        row = {"year": int(year), "periods": int(len(group))}
        for col in return_cols:
            returns = pd.to_numeric(group[col], errors="coerce").dropna() / 100.0
            row[col[: -len("_return_pct")] + "_return_pct"] = ((1.0 + returns).prod() - 1.0) * 100.0 if len(returns) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("year")


def make_report(
    periods: list[Period],
    scored: pd.DataFrame,
    period_returns: pd.DataFrame,
    overlap: pd.DataFrame,
    summary: pd.DataFrame,
    split_df: pd.DataFrame,
    yearly_df: pd.DataFrame,
    top_n: int,
) -> str:
    selected_rows = overlap[overlap["is_etf_or_cash"].eq(False)]
    actual_coverage = selected_rows["symbol"].notna().mean() * 100.0 if len(selected_rows) else np.nan
    selected_broad = selected_rows["controlled_broad_rule"].mean() * 100.0 if len(selected_rows) else np.nan
    selected_stable = selected_rows["controlled_stable_rule"].mean() * 100.0 if len(selected_rows) else np.nan
    selected_precision = selected_rows["precision_rule"].mean() * 100.0 if len(selected_rows) else np.nan
    selected_score = selected_rows["score_percentile"].median()

    summary_cols = [
        "strategy",
        "periods",
        "total_return_pct",
        "cagr_pct",
        "hit_rate_pct",
        "mean_period_return_pct",
        "median_period_return_pct",
        "max_period_drawdown_pct",
    ]
    period_cols = [
        "period_label",
        "universe_size",
        "selected_equity_count",
        "selected_in_universe_pct",
        "selected_score_pctile_median",
        "actual_selected_eq_return_pct",
        "all_top700_return_pct",
        "controlled_stable_top20_return_pct",
        "score_top20_return_pct",
        "precision_top20_return_pct",
    ]
    split_cols = [
        "split",
        "strategy",
        "periods",
        "total_return_pct",
        "cagr_pct",
        "hit_rate_pct",
        "median_period_return_pct",
    ]
    preferred_year_cols = [
        "year",
        "periods",
        "actual_selected_weighted_return_pct",
        "score_top10_return_pct",
        "score_top20_return_pct",
        "controlled_stable_top20_return_pct",
        "controlled_broad_top20_return_pct",
        "all_top700_return_pct",
    ]
    rule_counts = (
        scored.groupby("period_id")[
            ["trend_gate", "controlled_broad_rule", "controlled_stable_rule", "precision_rule", "stable_precision_rule"]
        ]
        .sum()
        .describe()
        .T.reset_index()
        .rename(columns={"index": "rule"})
    )

    return "\n".join(
        [
            "# Universe rule validation",
            "",
            f"Universe: rolling top {top_n} symbols by 60-day rupee turnover from local Dhan OHLCV cache.",
            f"Periods: {len(periods)} allocation windows, {periods[0].entry_date.date()} to {periods[-1].exit_date.date()}.",
            f"Candidate snapshots scored: {len(scored):,}.",
            "",
            "## Main Read",
            "",
            f"- Actual non-ETF picks found inside the top-{top_n} universe: {actual_coverage:.1f}%.",
            f"- Actual-pick median score percentile within same-date universe: {selected_score:.1f}.",
            f"- Actual-pick pass rate: broad {selected_broad:.1f}%, stable {selected_stable:.1f}%, precision {selected_precision:.1f}%.",
            "- The test is point-in-time on prices/turnover: every feature uses data available at the rebalance date.",
            "",
            "## Strategy Summary",
            "",
            md_table(summary[summary_cols], max_rows=20, digits=2),
            "",
            "## Regime Split",
            "",
            md_table(
                split_df[split_df["strategy"].isin(
                    [
                        "actual_selected_weighted",
                        "actual_selected_eq",
                        "score_top10",
                        "score_top20",
                        "controlled_stable_top20",
                        "controlled_broad_top20",
                        "all_top700",
                    ]
                )][split_cols],
                max_rows=20,
                digits=2,
            ),
            "",
            "## Year-Wise Returns",
            "",
            md_table(yearly_df[[c for c in preferred_year_cols if c in yearly_df.columns]], digits=2),
            "",
            "## Per-Period Check",
            "",
            md_table(period_returns[period_cols], max_rows=30, digits=2),
            "",
            "## Rule Basket Sizes",
            "",
            md_table(rule_counts, digits=2),
            "",
            "## Interpretation Notes",
            "",
            "- `actual_selected_eq_return_pct` is the equal-weight return of actual non-ETF names that were also present in the top-turnover universe.",
            "- Rule and score portfolios are equal-weight baskets rebalanced at each allocation-window start and held to that window's end.",
            "- ETF/cash sleeves are excluded from stock-universe validation because the candidate universe is equities from Dhan OHLCV.",
        ]
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    price_dir = Path(args.price_dir)
    market_dates = load_market_dates(price_dir)
    periods, alloc = load_timeline(Path(args.timeline), Path(args.trade_log), market_dates, args.start_date)
    scored_raw, _ = build_candidate_snapshots(price_dir, periods, args.min_price_rows)
    if scored_raw.empty:
        raise SystemExit("No candidate snapshots were created.")
    scored = add_rule_flags(scored_raw, args.top_n_universe)
    alloc_period = load_allocations_by_period(alloc, periods)
    period_returns, overlap = evaluate_periods(scored, alloc_period)
    summary = summarize_strategies(period_returns)
    split_df = split_summary(period_returns)
    yearly_df = yearly_returns(period_returns)

    scored.to_parquet(out_dir / "candidate_snapshot_scores.parquet", index=False)
    scored.to_csv(out_dir / "candidate_snapshot_scores_sample.csv", index=False)
    period_returns.to_csv(out_dir / "period_basket_returns.csv", index=False)
    overlap.to_csv(out_dir / "actual_selected_overlap.csv", index=False)
    summary.to_csv(out_dir / "strategy_validation_summary.csv", index=False)
    split_df.to_csv(out_dir / "strategy_validation_split_summary.csv", index=False)
    yearly_df.to_csv(out_dir / "strategy_validation_yearly_returns.csv", index=False)
    report = make_report(periods, scored, period_returns, overlap, summary, split_df, yearly_df, args.top_n_universe)
    (out_dir / "universe_rule_validation_report.md").write_text(report, encoding="utf-8")

    print(f"Periods: {len(periods)}")
    print(f"Candidate snapshots: {len(scored):,}")
    print(f"Output: {out_dir}")
    print("\nTop strategy summary:")
    print(
        summary[
            [
                "strategy",
                "periods",
                "total_return_pct",
                "cagr_pct",
                "hit_rate_pct",
                "median_period_return_pct",
                "max_period_drawdown_pct",
            ]
        ]
        .head(12)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
