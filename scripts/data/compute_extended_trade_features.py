#!/usr/bin/env python3
"""Add a wider technical/factor feature set to the enriched trade log."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from ta.momentum import ROCIndicator, RSIIndicator, StochasticOscillator, WilliamsRIndicator
from ta.trend import ADXIndicator, CCIIndicator, EMAIndicator, MACD
from ta.volatility import AverageTrueRange, BollingerBands, KeltnerChannel
from ta.volume import ChaikinMoneyFlowIndicator, OnBalanceVolumeIndicator

try:
    from jugaad_data.nse import stock_df as jugaad_stock_df
except ImportError:  # pragma: no cover
    jugaad_stock_df = None


PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class SnapshotRequest:
    row_index: int
    side: str
    ticker: str
    date: pd.Timestamp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "data/processed/trade_log_enriched.csv"),
    )
    parser.add_argument(
        "--cache-dir",
        default=str(PROJECT_ROOT / "data/cache/trade_enrichment"),
    )
    parser.add_argument(
        "--timeline",
        default=os.environ.get("MOMENTUM_TIMELINE_XLSX", str(PROJECT_ROOT / "data/input/TGIMO_0005_Timeline.xlsx")),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data/processed/trade_log_extended_features.csv"),
    )
    parser.add_argument(
        "--coverage-report",
        default=str(PROJECT_ROOT / "data/processed/extended_feature_coverage.csv"),
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(message, file=sys.stderr)


def safe_ticker(ticker: str) -> str:
    return str(ticker).replace("&", "_")


def normalize_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    out = frame.copy()
    out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
    out = out.rename(columns={c: str(c).lower().replace(" ", "_") for c in out.columns})
    for col in PRICE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    out = out[PRICE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    out = out.dropna(subset=["close"])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.replace([np.inf, -np.inf], np.nan)


def fetch_nse_bhavcopy(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if jugaad_stock_df is None:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    try:
        raw = jugaad_stock_df(symbol=ticker, from_date=start.date(), to_date=end.date(), series="EQ")
    except Exception as exc:
        log(f"[{ticker}] NSE bhavcopy fallback failed: {exc}")
        return pd.DataFrame(columns=PRICE_COLUMNS)
    if raw.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    raw = raw[raw["SERIES"].astype(str).str.upper().eq("EQ")].copy()
    dates = (pd.to_datetime(raw["DATE"]) + pd.Timedelta(hours=5, minutes=30)).dt.normalize()
    frame = pd.DataFrame(
        {
            "open": raw["OPEN"].values,
            "high": raw["HIGH"].values,
            "low": raw["LOW"].values,
            "close": raw["CLOSE"].values,
            "volume": raw["VOLUME"].values,
        },
        index=dates,
    )
    return normalize_ohlcv(frame)


def load_prices(cache_dir: Path, ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, str]:
    cache_path = cache_dir / f"{safe_ticker(ticker)}.parquet"
    source = "cache"
    if not cache_path.exists():
        raise FileNotFoundError(cache_path)
    prices = normalize_ohlcv(pd.read_parquet(cache_path))
    in_window = prices.loc[start:end]
    expected = max(len(pd.bdate_range(start, end)), 1)
    coverage = len(in_window) / expected
    if coverage < 0.50:
        fallback = fetch_nse_bhavcopy(ticker, start, end)
        if not fallback.empty:
            source = "cache_plus_nse_bhavcopy"
            prices = normalize_ohlcv(pd.concat([fallback, prices]).sort_index())
    return prices, source


def rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    def pct_rank(values: np.ndarray) -> float:
        valid = values[~np.isnan(values)]
        if len(valid) < 5:
            return np.nan
        return float((valid <= valid[-1]).sum() / len(valid) * 100.0)

    return series.rolling(window, min_periods=max(5, window // 4)).apply(pct_rank, raw=True)


def bars_since_rolling_high(close: pd.Series, window: int) -> pd.Series:
    def since_high(values: np.ndarray) -> float:
        valid = values[~np.isnan(values)]
        if len(valid) < 5:
            return np.nan
        return float(len(valid) - 1 - np.argmax(valid))

    return close.rolling(window, min_periods=max(5, window // 4)).apply(since_high, raw=True)


def completed_weekly(prices: pd.DataFrame) -> pd.DataFrame:
    weekly = prices.resample("W-FRI").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return weekly.dropna(subset=["close"])


def completed_monthly(prices: pd.DataFrame) -> pd.DataFrame:
    monthly = prices.resample("ME").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return monthly.dropna(subset=["close"])


def load_benchmark(timeline: Path) -> pd.Series | None:
    if not timeline.exists():
        return None
    try:
        frame = pd.read_excel(timeline, sheet_name="Historical Index Values")
    except Exception:
        return None
    if "NIFTY Smallcap 100" not in frame.columns:
        return None
    return pd.Series(
        pd.to_numeric(frame["NIFTY Smallcap 100"], errors="coerce").values,
        index=pd.to_datetime(frame["Date"]).dt.normalize(),
        name="NIFTY Smallcap 100",
    ).dropna()


def add_indicator_safely(out: pd.DataFrame, name: str, values: pd.Series) -> None:
    out[name] = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def compute_features(prices: pd.DataFrame, benchmark: pd.Series | None) -> pd.DataFrame:
    p = normalize_ohlcv(prices)
    close = p["close"]
    high = p["high"]
    low = p["low"]
    open_ = p["open"]
    volume = p["volume"]
    ret1 = close.pct_change()

    out = pd.DataFrame(index=p.index)
    out["close_ext"] = close

    for horizon in [1, 5, 10, 21, 42, 63, 126, 189, 252]:
        out[f"ret_{horizon}d_pct_ext"] = close.pct_change(horizon) * 100.0
        if benchmark is not None:
            b = benchmark.reindex(p.index).ffill()
            out[f"rs_{horizon}d_vs_smallcap_pct_ext"] = (
                close.pct_change(horizon) - b.pct_change(horizon)
            ) * 100.0

    for window in [21, 63, 126]:
        vol = ret1.rolling(window, min_periods=max(10, window // 2)).std() * np.sqrt(252)
        out[f"realized_vol_{window}d_pct_ext"] = vol * 100.0
        downside = ret1.where(ret1 < 0).rolling(window, min_periods=max(8, window // 3)).std() * np.sqrt(252)
        out[f"downside_vol_{window}d_pct_ext"] = downside * 100.0
        out[f"risk_adj_ret_{window}d_ext"] = out[f"ret_{window}d_pct_ext"] / out[
            f"realized_vol_{window}d_pct_ext"
        ]
        roll_high = close.rolling(window, min_periods=max(10, window // 3)).max()
        roll_low = close.rolling(window, min_periods=max(10, window // 3)).min()
        out[f"drawdown_from_{window}d_high_pct_ext"] = (close / roll_high - 1.0) * 100.0
        out[f"bounce_from_{window}d_low_pct_ext"] = (close / roll_low - 1.0) * 100.0

    for window in [20, 55, 126, 252]:
        prior_high = close.rolling(window, min_periods=max(10, window // 3)).max().shift(1)
        prior_low = close.rolling(window, min_periods=max(10, window // 3)).min().shift(1)
        out[f"close_vs_prior_{window}d_high_pct_ext"] = (close / prior_high - 1.0) * 100.0
        out[f"close_vs_prior_{window}d_low_pct_ext"] = (close / prior_low - 1.0) * 100.0
        out[f"breakout_prior_{window}d_high_ext"] = (close >= prior_high).astype(float)
        out[f"breakdown_prior_{window}d_low_ext"] = (close <= prior_low).astype(float)
    out["bars_since_252d_high_ext"] = bars_since_rolling_high(close, 252)

    ema: dict[int, pd.Series] = {}
    for window in [10, 20, 50, 100, 200]:
        ema[window] = EMAIndicator(close=close, window=window).ema_indicator()
        out[f"price_vs_{window}dema_pct_ext"] = (close / ema[window] - 1.0) * 100.0
        slope_window = 21 if window <= 100 else 63
        out[f"slope_{window}dema_{slope_window}d_pct_ext"] = ema[window].pct_change(slope_window) * 100.0
    out["ema_stack_10_20_50_100_200_ext"] = (
        (ema[10] > ema[20]) & (ema[20] > ema[50]) & (ema[50] > ema[100]) & (ema[100] > ema[200])
    ).astype(float)
    out["ema_stack_20_50_100_200_ext"] = (
        (ema[20] > ema[50]) & (ema[50] > ema[100]) & (ema[100] > ema[200])
    ).astype(float)

    atr = AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()
    out["atr14_pct_ext"] = atr / close * 100.0
    out["atr14_pctile_126d_ext"] = rolling_percentile(out["atr14_pct_ext"], 126)

    adx = ADXIndicator(high=high, low=low, close=close, window=14)
    out["adx14_ext"] = adx.adx()
    out["plus_di14_ext"] = adx.adx_pos()
    out["minus_di14_ext"] = adx.adx_neg()
    out["di_spread14_ext"] = out["plus_di14_ext"] - out["minus_di14_ext"]
    out["adx_trend_plus_ext"] = ((out["adx14_ext"] >= 20) & (out["di_spread14_ext"] > 0)).astype(float)

    bb = BollingerBands(close=close, window=20, window_dev=2)
    bb_mid = bb.bollinger_mavg()
    bb_high = bb.bollinger_hband()
    bb_low = bb.bollinger_lband()
    out["bb_width_pct_ext"] = (bb_high - bb_low) / bb_mid * 100.0
    out["bb_percent_b_ext"] = (close - bb_low) / (bb_high - bb_low)
    out["close_vs_bb_high_pct_ext"] = (close / bb_high - 1.0) * 100.0
    out["bb_width_vs_126d_median_ext"] = out["bb_width_pct_ext"] / out["bb_width_pct_ext"].rolling(
        126, min_periods=40
    ).median()

    kc = KeltnerChannel(high=high, low=low, close=close, window=20, window_atr=10)
    kc_high = kc.keltner_channel_hband()
    kc_low = kc.keltner_channel_lband()
    kc_mid = kc.keltner_channel_mband()
    out["kc_width_pct_ext"] = (kc_high - kc_low) / kc_mid * 100.0
    out["close_vs_kc_high_pct_ext"] = (close / kc_high - 1.0) * 100.0
    out["bb_inside_kc_squeeze_ext"] = ((bb_high < kc_high) & (bb_low > kc_low)).astype(float)

    stoch = StochasticOscillator(high=high, low=low, close=close, window=14, smooth_window=3)
    out["stoch14_k_ext"] = stoch.stoch()
    out["stoch14_d_ext"] = stoch.stoch_signal()
    out["stoch_k_above_d_ext"] = (out["stoch14_k_ext"] > out["stoch14_d_ext"]).astype(float)
    out["williams_r14_ext"] = WilliamsRIndicator(high=high, low=low, close=close, lbp=14).williams_r()
    out["cci20_ext"] = CCIIndicator(high=high, low=low, close=close, window=20).cci()
    for window in [21, 63, 126]:
        out[f"roc_{window}d_ext"] = ROCIndicator(close=close, window=window).roc()

    out["dollar_volume_20d_cr_ext"] = (close * volume).rolling(20, min_periods=10).mean() / 1e7
    out["volume_ratio_5d_20d_ext"] = volume.rolling(5, min_periods=3).mean() / volume.rolling(
        20, min_periods=10
    ).mean()
    out["volume_ratio_20d_60d_ext"] = volume.rolling(20, min_periods=10).mean() / volume.rolling(
        60, min_periods=30
    ).mean()
    out["volume_pctile_252d_ext"] = rolling_percentile(volume, 252)
    up_volume = volume.where(ret1 > 0, 0.0)
    out["up_volume_share_20d_ext"] = up_volume.rolling(20, min_periods=10).sum() / volume.rolling(
        20, min_periods=10
    ).sum()
    obv = OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()
    out["obv_21d_chg_vol_units_ext"] = (obv - obv.shift(21)) / volume.rolling(21, min_periods=10).mean()
    out["cmf20_ext"] = ChaikinMoneyFlowIndicator(high=high, low=low, close=close, volume=volume, window=20).chaikin_money_flow()

    out["day_range_pct_ext"] = (high - low) / close * 100.0
    out["close_position_in_day_range_ext"] = (close - low) / (high - low)
    out["gap_pct_ext"] = (open_ / close.shift(1) - 1.0) * 100.0
    out["upper_wick_pct_ext"] = (high - np.maximum(open_, close)) / close * 100.0
    out["lower_wick_pct_ext"] = (np.minimum(open_, close) - low) / close * 100.0

    weekly = completed_weekly(p)
    wclose = weekly["close"]
    wout = pd.DataFrame(index=weekly.index)
    for horizon in [4, 13, 26, 52]:
        wout[f"weekly_ret_{horizon}w_pct_ext"] = wclose.pct_change(horizon) * 100.0
    wout["weekly_rsi14_ext"] = RSIIndicator(close=wclose, window=14).rsi()
    wem20 = EMAIndicator(close=wclose, window=20).ema_indicator()
    wem50 = EMAIndicator(close=wclose, window=50).ema_indicator()
    wem100 = EMAIndicator(close=wclose, window=100).ema_indicator()
    wout["weekly_price_vs_20wema_pct_ext"] = (wclose / wem20 - 1.0) * 100.0
    wout["weekly_price_vs_50wema_pct_ext"] = (wclose / wem50 - 1.0) * 100.0
    wout["weekly_20wema_above_50wema_ext"] = (wem20 > wem50).astype(float)
    wout["weekly_50wema_above_100wema_ext"] = (wem50 > wem100).astype(float)
    wout["weekly_slope_20wema_13w_pct_ext"] = wem20.pct_change(13) * 100.0
    wout["weekly_close_vs_prior_26w_high_pct_ext"] = (
        wclose / wclose.rolling(26, min_periods=10).max().shift(1) - 1.0
    ) * 100.0
    wout["weekly_close_vs_prior_52w_high_pct_ext"] = (
        wclose / wclose.rolling(52, min_periods=20).max().shift(1) - 1.0
    ) * 100.0
    wout = wout.reindex(p.index).ffill()
    out = out.join(wout)

    monthly = completed_monthly(p)
    mclose = monthly["close"]
    mout = pd.DataFrame(index=monthly.index)
    for horizon in [1, 3, 6, 12]:
        mout[f"monthly_ret_{horizon}m_pct_ext"] = mclose.pct_change(horizon) * 100.0
    mmacd = MACD(close=mclose, window_slow=26, window_fast=12, window_sign=9)
    mout["monthly_macd_hist_ext"] = mmacd.macd_diff()
    mout["monthly_macd_hist_uptick_ext"] = (mout["monthly_macd_hist_ext"] > mout["monthly_macd_hist_ext"].shift(1)).astype(float)
    mout = mout.reindex(p.index).ffill()
    out = out.join(mout)

    return out.replace([np.inf, -np.inf], np.nan)


def asof_row(features: pd.DataFrame, date: pd.Timestamp) -> pd.Series:
    eligible = features.index[features.index <= date]
    if len(eligible) == 0:
        return pd.Series(dtype=float)
    return features.loc[eligible[-1]]


def add_cross_sectional_ranks(
    out: pd.DataFrame,
    requests: list[SnapshotRequest],
    feature_tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rank_features = [
        "ret_21d_pct_ext",
        "ret_63d_pct_ext",
        "ret_126d_pct_ext",
        "ret_252d_pct_ext",
        "rs_63d_vs_smallcap_pct_ext",
        "rs_126d_vs_smallcap_pct_ext",
        "weekly_ret_13w_pct_ext",
        "weekly_ret_26w_pct_ext",
        "weekly_rsi14_ext",
        "dollar_volume_20d_cr_ext",
        "adx14_ext",
        "atr14_pct_ext",
        "bb_width_pct_ext",
    ]
    by_date_side: dict[tuple[str, pd.Timestamp], list[SnapshotRequest]] = {}
    for req in requests:
        by_date_side.setdefault((req.side, req.date), []).append(req)

    for (side, date), reqs in by_date_side.items():
        universe_rows = {}
        for ticker, table in feature_tables.items():
            row = asof_row(table, date)
            if not row.empty:
                universe_rows[ticker] = row
        if not universe_rows:
            continue
        cross = pd.DataFrame(universe_rows).T
        for feature in rank_features:
            if feature not in cross.columns:
                continue
            ranks = cross[feature].rank(pct=True) * 100.0
            for req in reqs:
                out.at[req.row_index, f"xrank_{feature}_{side}"] = ranks.get(req.ticker, np.nan)
    return out


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    cache_dir = Path(args.cache_dir)
    timeline = Path(args.timeline)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    df["Ticker"] = df["Ticker"].astype(str).str.upper()
    df["Buy Date"] = pd.to_datetime(df["Buy Date"]).dt.normalize()
    df["Sell Date"] = pd.to_datetime(df["Sell Date"], errors="coerce").dt.normalize()
    df["buy_date_snapped"] = pd.to_datetime(df["buy_date_snapped"], errors="coerce").dt.normalize()
    df["sell_indicator_date"] = pd.to_datetime(df["sell_indicator_date"], errors="coerce").dt.normalize()

    benchmark = load_benchmark(timeline)
    min_needed = df["Buy Date"].min() - pd.Timedelta(days=420)
    max_needed = df["sell_indicator_date"].max() + pd.Timedelta(days=5)

    feature_tables: dict[str, pd.DataFrame] = {}
    coverage_rows = []
    for ticker in sorted(df["Ticker"].unique()):
        prices, source = load_prices(cache_dir, ticker, min_needed, max_needed)
        feature_tables[safe_ticker(ticker)] = compute_features(prices, benchmark)
        required = df[df["Ticker"].eq(ticker)]
        coverage_rows.append(
            {
                "ticker": ticker,
                "source": source,
                "price_start": prices.index.min().date().isoformat() if not prices.empty else "",
                "price_end": prices.index.max().date().isoformat() if not prices.empty else "",
                "price_rows": len(prices),
                "trade_rows": len(required),
            }
        )

    out = df.copy()
    requests: list[SnapshotRequest] = []
    feature_cols = sorted(next(iter(feature_tables.values())).columns)
    for idx, row in out.iterrows():
        ticker = safe_ticker(row["Ticker"])
        table = feature_tables[ticker]
        for side, date_col in [("buy", "buy_date_snapped"), ("sell", "sell_indicator_date")]:
            date = row[date_col]
            requests.append(SnapshotRequest(idx, side, ticker, date))
            snap = asof_row(table, date)
            for col in feature_cols:
                out.at[idx, f"{col}_{side}"] = snap.get(col, np.nan)

    out = add_cross_sectional_ranks(out, requests, feature_tables)
    out.to_csv(output, index=False)
    pd.DataFrame(coverage_rows).to_csv(args.coverage_report, index=False)
    print(f"Wrote {output} with {len(out.columns)} columns and {len(out)} rows")
    print(f"Wrote {args.coverage_report}")


if __name__ == "__main__":
    main()
