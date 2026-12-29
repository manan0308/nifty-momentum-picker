#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import re
import sqlite3
import sys
import time
import zipfile
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - handled at runtime
    yf = None

try:
    from jugaad_data.nse import stock_df as jugaad_stock_df
except ImportError:  # pragma: no cover - optional NSE archive helper
    jugaad_stock_df = None

try:
    from ta.momentum import RSIIndicator
    from ta.trend import EMAIndicator, MACD
except ImportError as exc:  # pragma: no cover - handled at runtime
    raise SystemExit(
        "Missing dependency `ta`. Install it with: python3 -m pip install ta"
    ) from exc


DHAN_HISTORICAL_URL = "https://api.dhan.co/v2/charts/historical"
DHAN_MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"

INDICATORS = [
    "price_vs_50dema_pct",
    "price_vs_100dema_pct",
    "price_vs_200dema_pct",
    "price_vs_50wema_pct",
    "price_vs_200wema_pct",
    "above_50dema",
    "above_200dema",
    "above_50wema",
    "above_200wema",
    "golden_cross_daily",
    "golden_cross_weekly",
    "ema50_above_ema100_daily",
    "slope_50wema_pct",
    "support_50dema_proxy",
    "support_200dema_proxy",
    "support_50wema_proxy",
    "macd_hist_daily",
    "macd_hist_weekly",
    "macd_above_zero_daily",
    "macd_above_zero_weekly",
    "macd_line_above_signal",
    "macd_hist_rising_daily",
    "macd_hist_monthly_uptick",
    "rsi14_daily",
    "rsi14_weekly",
    "rsi_rising_daily",
    "rsi_above_60_daily",
    "vol_ratio_20d",
    "vol_spike",
    "vol_contraction_5w",
    "pct_from_52w_high",
    "pct_from_52w_low",
]

BREAKOUTS = [
    "ath_breakout",
    "range_breakout_3y",
    "range_breakout_5y",
    "range_breakout_10y",
]

FEATURES = INDICATORS + BREAKOUTS

BOOL_FEATURES = {
    "above_50dema",
    "above_200dema",
    "above_50wema",
    "above_200wema",
    "golden_cross_daily",
    "golden_cross_weekly",
    "ema50_above_ema100_daily",
    "support_50dema_proxy",
    "support_200dema_proxy",
    "support_50wema_proxy",
    "macd_above_zero_daily",
    "macd_above_zero_weekly",
    "macd_line_above_signal",
    "macd_hist_rising_daily",
    "macd_hist_monthly_uptick",
    "rsi_rising_daily",
    "rsi_above_60_daily",
    "vol_spike",
    "vol_contraction_5w",
    "ath_breakout",
    "range_breakout_3y",
    "range_breakout_5y",
    "range_breakout_10y",
}

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]

SYMBOL_ALIASES = {
    "INDMEDICO": "INDRAMEDCO",
}


@dataclass
class SymbolData:
    ticker: str
    prices: pd.DataFrame
    features: pd.DataFrame
    source: str
    status: str


def log(message: str) -> None:
    print(message, file=sys.stderr)


def clean_ticker(value: Any) -> str:
    ticker = str(value).strip().upper()
    ticker = re.sub(r"\.NS$", "", ticker)
    return ticker


def safe_name(ticker: str) -> str:
    return re.sub(r"[^A-Z0-9_.-]+", "_", ticker.upper())


def read_trade_log(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    required = {"Stock Name", "Ticker", "Buy Date", "Sell Date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    df = df.copy()
    df["Ticker"] = df["Ticker"].map(clean_ticker)
    df["Buy Date"] = pd.to_datetime(df["Buy Date"], errors="coerce").dt.normalize()
    df["Sell Date"] = pd.to_datetime(df["Sell Date"], errors="coerce").dt.normalize()
    return df


def read_token(path: Path | None) -> str | None:
    if path is None:
        return None
    token = path.read_text().strip()
    return token or None


def load_dhan_master(cache_dir: Path, refresh: bool = False) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "dhan_instrument_master.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, low_memory=False)

    df = pd.read_csv(DHAN_MASTER_URL, low_memory=False)
    df.to_csv(path, index=False)
    return df


def build_dhan_symbol_map(master: pd.DataFrame) -> dict[str, dict[str, Any]]:
    required = {
        "SEM_EXM_EXCH_ID",
        "SEM_SEGMENT",
        "SEM_SMST_SECURITY_ID",
        "SEM_INSTRUMENT_NAME",
        "SEM_TRADING_SYMBOL",
        "SEM_SERIES",
    }
    missing = required - set(master.columns)
    if missing:
        raise ValueError(f"Dhan master missing expected columns: {sorted(missing)}")

    eq = master[
        (master["SEM_EXM_EXCH_ID"].astype(str).str.upper() == "NSE")
        & (master["SEM_SEGMENT"].astype(str).str.upper() == "E")
    ].copy()
    eq["symbol_key"] = eq["SEM_TRADING_SYMBOL"].astype(str).str.strip().str.upper()
    eq["series_rank"] = np.where(eq["SEM_SERIES"].astype(str).str.upper() == "EQ", 0, 1)
    eq["instrument_rank"] = np.where(
        eq["SEM_INSTRUMENT_NAME"].astype(str).str.upper() == "EQUITY", 0, 1
    )
    eq = eq.sort_values(["symbol_key", "series_rank", "instrument_rank"])
    return {
        row["symbol_key"]: row.drop(labels=["symbol_key", "series_rank", "instrument_rank"]).to_dict()
        for _, row in eq.drop_duplicates("symbol_key", keep="first").iterrows()
    }


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    out = df.copy()
    out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
    out = out.rename(columns={c: c.lower().replace(" ", "_") for c in out.columns})
    if "adj_close" in out.columns and "close" not in out.columns:
        out["close"] = out["adj_close"]
    for col in PRICE_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    out = out[PRICE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=["close"])
    return out


def fetch_dhan_history(
    ticker: str,
    meta: dict[str, Any],
    token: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    timeout: int = 30,
) -> pd.DataFrame:
    to_date = (end + timedelta(days=1)).strftime("%Y-%m-%d")
    payload = {
        "securityId": str(int(meta["SEM_SMST_SECURITY_ID"])),
        "exchangeSegment": "NSE_EQ",
        "instrument": str(meta.get("SEM_INSTRUMENT_NAME") or "EQUITY"),
        "expiryCode": 0,
        "oi": False,
        "fromDate": start.strftime("%Y-%m-%d"),
        "toDate": to_date,
    }
    headers = {"Content-Type": "application/json", "access-token": token}
    response = requests.post(
        DHAN_HISTORICAL_URL, json=payload, headers=headers, timeout=timeout
    )
    if response.status_code != 200:
        raise RuntimeError(f"Dhan HTTP {response.status_code}: {response.text[:180]}")

    data = response.json()
    if not isinstance(data, dict) or not data.get("timestamp"):
        raise RuntimeError(f"Dhan empty response for {ticker}: {str(data)[:180]}")

    frame = pd.DataFrame(
        {
            "open": data.get("open", []),
            "high": data.get("high", []),
            "low": data.get("low", []),
            "close": data.get("close", []),
            "volume": data.get("volume", []),
        }
    )
    ts = pd.to_datetime(data["timestamp"], unit="s", utc=True)
    frame.index = ts.tz_convert("Asia/Kolkata").tz_localize(None).normalize()
    return normalize_ohlcv(frame)


def fetch_yfinance_history(
    ticker: str, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    if yf is None:
        raise RuntimeError("yfinance is not installed")

    symbol = f"{ticker}.NS"
    frame = yf.download(
        symbol,
        start=start.strftime("%Y-%m-%d"),
        end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    if frame.empty:
        raise RuntimeError(f"yfinance empty response for {symbol}")
    return normalize_ohlcv(frame)


def fetch_bhavcopy_history(
    ticker: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    max_requests: int,
) -> pd.DataFrame:
    if jugaad_stock_df is not None:
        try:
            raw = jugaad_stock_df(
                symbol=ticker,
                from_date=start.date(),
                to_date=end.date(),
                series="EQ",
            )
            if not raw.empty:
                raw = raw[raw["SERIES"].astype(str).str.upper() == "EQ"].copy()
                frame = pd.DataFrame(
                    {
                        "date": pd.to_datetime(raw["DATE"])
                        + pd.Timedelta(hours=5, minutes=30),
                        "open": raw["OPEN"],
                        "high": raw["HIGH"],
                        "low": raw["LOW"],
                        "close": raw["CLOSE"],
                        "volume": raw["VOLUME"],
                    }
                )
                frame = frame.set_index(frame["date"].dt.normalize()).drop(columns=["date"])
                return normalize_ohlcv(frame)
        except Exception as exc:
            log(f"[{ticker}] jugaad_data NSE archive failed; trying daily archives. {exc}")

    rows: list[dict[str, Any]] = []
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
            )
        }
    )
    checked = 0
    for day in pd.date_range(start, end, freq="B"):
        if checked >= max_requests:
            break
        checked += 1
        mon = day.strftime("%b").upper()
        url = (
            "https://archives.nseindia.com/content/historical/EQUITIES/"
            f"{day.year}/{mon}/cm{day.strftime('%d')}{mon}{day.year}bhav.csv.zip"
        )
        try:
            response = session.get(url, timeout=15)
            if response.status_code != 200:
                continue
            with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
                names = zf.namelist()
                if not names:
                    continue
                bhav = pd.read_csv(zf.open(names[0]))
        except Exception:
            continue

        bhav.columns = [str(c).strip().upper() for c in bhav.columns]
        if "SYMBOL" not in bhav.columns:
            continue
        series = (
            bhav["SERIES"].astype(str).str.upper()
            if "SERIES" in bhav.columns
            else pd.Series("EQ", index=bhav.index)
        )
        hit = bhav[
            (bhav["SYMBOL"].astype(str).str.upper() == ticker)
            & (series.isin(["EQ", "BE"]))
        ]
        if hit.empty:
            continue
        record = hit.iloc[0]
        rows.append(
            {
                "date": day.normalize(),
                "open": record.get("OPEN"),
                "high": record.get("HIGH"),
                "low": record.get("LOW"),
                "close": record.get("CLOSE"),
                "volume": record.get("TOTTRDQTY"),
            }
        )

    if not rows:
        raise RuntimeError(f"NSE bhavcopy empty response for {ticker}")
    frame = pd.DataFrame(rows).set_index("date")
    return normalize_ohlcv(frame)


def load_symbol_data(
    ticker: str,
    token: str | None,
    dhan_map: dict[str, dict[str, Any]],
    cache_dir: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    refresh: bool,
    bhavcopy_max_requests: int,
) -> SymbolData:
    cache_path = cache_dir / f"{safe_name(ticker)}.parquet"
    meta_path = cache_dir / f"{safe_name(ticker)}.meta.txt"
    if cache_path.exists() and not refresh:
        prices = pd.read_parquet(cache_path)
        prices.index = pd.to_datetime(prices.index).normalize()
        source = meta_path.read_text().strip() if meta_path.exists() else "cache"
        return SymbolData(ticker, prices, compute_features(prices), source, "cache")

    errors: list[str] = []
    source = ""
    prices = pd.DataFrame()
    candidates = [ticker]
    alias = SYMBOL_ALIASES.get(ticker)
    if alias and alias not in candidates:
        candidates.append(alias)

    if not token:
        errors.append("No Dhan token provided")
    else:
        for candidate in candidates:
            if candidate not in dhan_map:
                if candidate == ticker:
                    errors.append("Dhan symbol not found in instrument master")
                    log(f"[{ticker}] Dhan symbol not found in instrument master; falling back.")
                continue
            try:
                prices = fetch_dhan_history(candidate, dhan_map[candidate], token, start, end)
                source = "dhan" if candidate == ticker else f"dhan_alias:{candidate}"
                if candidate != ticker:
                    log(f"[{ticker}] Using Dhan alias {candidate}.")
                time.sleep(0.08)
                break
            except Exception as exc:
                errors.append(f"Dhan failed for {candidate}: {exc}")
                log(f"[{ticker}] Dhan failed for {candidate}; falling back. {exc}")

    if prices.empty:
        for candidate in candidates:
            try:
                prices = fetch_yfinance_history(candidate, start, end)
                source = "yfinance" if candidate == ticker else f"yfinance_alias:{candidate}"
                if candidate != ticker:
                    log(f"[{ticker}] Using yfinance alias {candidate}.")
                break
            except Exception as exc:
                errors.append(f"yfinance failed for {candidate}: {exc}")
                if candidate == candidates[-1]:
                    log(f"[{ticker}] yfinance failed; trying NSE bhavcopy. {exc}")

    if prices.empty:
        try:
            prices = fetch_bhavcopy_history(ticker, start, end, bhavcopy_max_requests)
            source = "nse_bhavcopy"
        except Exception as exc:
            errors.append(f"NSE bhavcopy failed: {exc}")
            log(f"[{ticker}] NSE bhavcopy failed. {exc}")

    if prices.empty:
        status = " | ".join(errors) if errors else "no data"
        return SymbolData(ticker, prices, empty_features(), "missing", status)

    prices.to_parquet(cache_path)
    meta_path.write_text(source)
    return SymbolData(ticker, prices, compute_features(prices), source, "ok")


def bool_series(condition: pd.Series, valid: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=condition.index, dtype="float64")
    mask = valid.fillna(False)
    out.loc[mask] = condition.loc[mask].astype(bool).astype(float)
    return out


def ema(close: pd.Series, window: int) -> pd.Series:
    return EMAIndicator(close=close, window=window, fillna=False).ema_indicator()


def macd_frame(close: pd.Series) -> pd.DataFrame:
    indicator = MACD(
        close=close, window_slow=26, window_fast=12, window_sign=9, fillna=False
    )
    return pd.DataFrame(
        {
            "macd": indicator.macd(),
            "signal": indicator.macd_signal(),
            "hist": indicator.macd_diff(),
        },
        index=close.index,
    )


def rsi(close: pd.Series) -> pd.Series:
    return RSIIndicator(close=close, window=14, fillna=False).rsi()


def resample_ohlcv(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    work = df[PRICE_COLUMNS].copy()
    work["_last_date"] = work.index
    grouped = work.resample(freq, label="right", closed="right").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "_last_date": "last",
        }
    )
    grouped = grouped.dropna(subset=["close", "_last_date"])
    grouped.index = pd.to_datetime(grouped.pop("_last_date")).dt.normalize()
    return normalize_ohlcv(grouped)


def pct_vs(value: pd.Series, base: pd.Series) -> pd.Series:
    return (value - base) / base * 100.0


def support_proxy(
    close: pd.Series, low: pd.Series, line: pd.Series, window: int, threshold: float
) -> pd.Series:
    valid_touch = low.notna() & line.notna() & (line != 0)
    touch = pd.Series(np.nan, index=close.index, dtype="float64")
    touch.loc[valid_touch] = (
        ((low.loc[valid_touch] - line.loc[valid_touch]).abs() / line.loc[valid_touch])
        <= threshold
    ).astype(float)
    recent_touch = touch.rolling(window, min_periods=1).max()
    valid = close.notna() & line.notna() & recent_touch.notna()
    condition = (recent_touch == 1.0) & (close > line)
    return bool_series(condition, valid)


def range_breakout(close: pd.Series, years: int) -> pd.Series:
    window = years * 252
    prior_high = close.shift(1).rolling(window, min_periods=window).max()
    below = pd.Series(np.nan, index=close.index, dtype="float64")
    valid_below = close.shift(1).notna() & prior_high.notna()
    below.loc[valid_below] = (close.shift(1).loc[valid_below] < prior_high.loc[valid_below]).astype(float)
    below_recent = below.rolling(60, min_periods=1).max()
    valid = close.notna() & prior_high.notna() & below_recent.notna()
    condition = (close >= prior_high) & (below_recent == 1.0)
    return bool_series(condition, valid)


def daily_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    ema50 = ema(close, 50)
    ema100 = ema(close, 100)
    ema200 = ema(close, 200)
    out["price_vs_50dema_pct"] = pct_vs(close, ema50)
    out["price_vs_100dema_pct"] = pct_vs(close, ema100)
    out["price_vs_200dema_pct"] = pct_vs(close, ema200)
    out["above_50dema"] = bool_series(close > ema50, close.notna() & ema50.notna())
    out["above_200dema"] = bool_series(close > ema200, close.notna() & ema200.notna())
    out["ema50_above_ema100_daily"] = bool_series(
        ema50 > ema100, ema50.notna() & ema100.notna()
    )
    out["golden_cross_daily"] = bool_series(
        (ema50 > ema200) & (ema50.shift(60) <= ema200.shift(60)),
        ema50.notna()
        & ema200.notna()
        & ema50.shift(60).notna()
        & ema200.shift(60).notna(),
    )
    out["support_50dema_proxy"] = support_proxy(close, low, ema50, 5, 0.015)
    out["support_200dema_proxy"] = support_proxy(close, low, ema200, 5, 0.015)

    macd = macd_frame(close)
    out["macd_hist_daily"] = macd["hist"]
    out["macd_above_zero_daily"] = bool_series(
        macd["macd"] > 0, macd["macd"].notna()
    )
    out["macd_line_above_signal"] = bool_series(
        macd["macd"] > macd["signal"], macd["macd"].notna() & macd["signal"].notna()
    )
    out["macd_hist_rising_daily"] = bool_series(
        macd["hist"] > macd["hist"].shift(5),
        macd["hist"].notna() & macd["hist"].shift(5).notna(),
    )

    rsi14 = rsi(close)
    out["rsi14_daily"] = rsi14
    out["rsi_rising_daily"] = bool_series(
        rsi14 > rsi14.shift(5), rsi14.notna() & rsi14.shift(5).notna()
    )
    out["rsi_above_60_daily"] = bool_series(rsi14 > 60, rsi14.notna())

    vol20 = volume.rolling(20, min_periods=20).mean()
    out["vol_ratio_20d"] = volume / vol20
    out["vol_spike"] = bool_series(out["vol_ratio_20d"] > 2.0, out["vol_ratio_20d"].notna())

    high_252 = close.rolling(252, min_periods=252).max()
    low_252 = close.rolling(252, min_periods=252).min()
    out["pct_from_52w_high"] = pct_vs(close, high_252)
    out["pct_from_52w_low"] = pct_vs(close, low_252)

    prior_ath = close.cummax().shift(1)
    out["ath_breakout"] = bool_series(close >= prior_ath, close.notna() & prior_ath.notna())
    out["range_breakout_3y"] = range_breakout(close, 3)
    out["range_breakout_5y"] = range_breakout(close, 5)
    out["range_breakout_10y"] = range_breakout(close, 10)
    return out


def weekly_features(df: pd.DataFrame) -> pd.DataFrame:
    weekly = resample_ohlcv(df, "W-FRI")
    out = pd.DataFrame(index=weekly.index)
    if weekly.empty:
        return out

    close = weekly["close"]
    low = weekly["low"]
    volume = weekly["volume"]
    ema50w = ema(close, 50)
    ema200w = ema(close, 200)
    out["price_vs_50wema_pct"] = pct_vs(close, ema50w)
    out["price_vs_200wema_pct"] = pct_vs(close, ema200w)
    out["above_50wema"] = bool_series(close > ema50w, close.notna() & ema50w.notna())
    out["above_200wema"] = bool_series(close > ema200w, close.notna() & ema200w.notna())
    out["golden_cross_weekly"] = bool_series(
        (ema50w > ema200w) & (ema50w.shift(26) <= ema200w.shift(26)),
        ema50w.notna()
        & ema200w.notna()
        & ema50w.shift(26).notna()
        & ema200w.shift(26).notna(),
    )
    out["slope_50wema_pct"] = pct_vs(ema50w, ema50w.shift(20))
    out["support_50wema_proxy"] = support_proxy(close, low, ema50w, 3, 0.02)

    macd = macd_frame(close)
    out["macd_hist_weekly"] = macd["hist"]
    out["macd_above_zero_weekly"] = bool_series(
        macd["macd"] > 0, macd["macd"].notna()
    )
    rsi14 = rsi(close)
    out["rsi14_weekly"] = rsi14

    avg_last5 = volume.rolling(5, min_periods=5).mean()
    avg_prior5 = volume.shift(5).rolling(5, min_periods=5).mean()
    out["vol_contraction_5w"] = bool_series(
        avg_last5 < avg_prior5, avg_last5.notna() & avg_prior5.notna()
    )
    return out


def monthly_features(df: pd.DataFrame) -> pd.DataFrame:
    monthly = resample_ohlcv(df, "ME")
    out = pd.DataFrame(index=monthly.index)
    if monthly.empty:
        return out
    macd = macd_frame(monthly["close"])
    out["macd_hist_monthly_uptick"] = bool_series(
        macd["hist"] > macd["hist"].shift(1),
        macd["hist"].notna() & macd["hist"].shift(1).notna(),
    )
    return out


def empty_features() -> pd.DataFrame:
    return pd.DataFrame(columns=FEATURES)


def compute_features(prices: pd.DataFrame) -> pd.DataFrame:
    if prices.empty:
        return empty_features()
    features = pd.DataFrame(index=prices.index)
    daily = daily_features(prices)
    weekly = weekly_features(prices)
    monthly = monthly_features(prices)
    for col in FEATURES:
        if col in daily:
            features[col] = daily[col]
        elif col in weekly:
            features[col] = weekly[col].reindex(prices.index, method="ffill")
        elif col in monthly:
            features[col] = monthly[col].reindex(prices.index, method="ffill")
        else:
            features[col] = np.nan
    return features[FEATURES]


def snap_next(index: pd.DatetimeIndex, date_value: pd.Timestamp | None) -> pd.Timestamp | None:
    if date_value is None or pd.isna(date_value) or index.empty:
        return None
    target = pd.Timestamp(date_value).normalize()
    pos = index.searchsorted(target, side="left")
    if pos >= len(index):
        return None
    return pd.Timestamp(index[pos]).normalize()


def value_at(frame: pd.DataFrame, date_value: pd.Timestamp | None, column: str) -> float:
    if date_value is None or frame.empty or column not in frame:
        return np.nan
    try:
        return frame.at[date_value, column]
    except KeyError:
        return np.nan


def feature_values(
    features: pd.DataFrame, date_value: pd.Timestamp | None, suffix: str
) -> dict[str, float]:
    values: dict[str, float] = {}
    for feature in FEATURES:
        values[f"{feature}_{suffix}"] = value_at(features, date_value, feature)
    return values


def enrich_trades(
    trades: pd.DataFrame,
    data_by_ticker: dict[str, SymbolData],
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for _, row in tqdm(trades.iterrows(), total=len(trades), desc="Enrich rows"):
        ticker = clean_ticker(row["Ticker"])
        symbol_data = data_by_ticker[ticker]
        prices = symbol_data.prices
        features = symbol_data.features
        open_trade = pd.isna(row["Sell Date"])

        buy_snap = snap_next(prices.index, row["Buy Date"])
        sell_snap = (
            prices.index[-1]
            if (open_trade and not prices.empty)
            else snap_next(prices.index, row["Sell Date"])
        )
        if (
            sell_snap is None
            and not open_trade
            and not prices.empty
            and pd.notna(row["Sell Date"])
            and pd.Timestamp(row["Sell Date"]).normalize() > prices.index[-1]
        ):
            sell_snap = prices.index[-1]

        buy_price = value_at(prices, buy_snap, "close")
        sell_price_for_features = value_at(prices, sell_snap, "close")
        realized_sell_price = np.nan if open_trade else sell_price_for_features
        cmp_price = value_at(prices, prices.index[-1] if not prices.empty else None, "close")

        realized = (
            (realized_sell_price - buy_price) / buy_price * 100.0
            if pd.notna(realized_sell_price) and pd.notna(buy_price) and buy_price != 0
            else np.nan
        )
        if_held = (
            (cmp_price - buy_price) / buy_price * 100.0
            if pd.notna(cmp_price) and pd.notna(buy_price) and buy_price != 0
            else np.nan
        )

        out = row.to_dict()
        out.update(
            {
                "price_source": symbol_data.source,
                "data_status": symbol_data.status,
                "buy_date_snapped": buy_snap.date().isoformat() if buy_snap is not None else "",
                "sell_indicator_date": sell_snap.date().isoformat() if sell_snap is not None else "",
                "buy_close_adj": buy_price,
                "sell_close_adj": realized_sell_price,
                "cmp": cmp_price,
                "return_pct_realized": realized,
                "return_pct_if_held": if_held,
            }
        )
        out.update(feature_values(features, buy_snap, "buy"))
        out.update(feature_values(features, sell_snap, "sell"))
        records.append(out)

    return pd.DataFrame(records)


def print_summary(enriched: pd.DataFrame) -> None:
    closed_mask = enriched["Sell Date"].notna()
    closed = enriched.loc[closed_mask]
    realized = pd.to_numeric(closed["return_pct_realized"], errors="coerce")
    if_held = pd.to_numeric(enriched["return_pct_if_held"], errors="coerce")

    print("\nSUMMARY")
    print(f"Total rows: {len(enriched)}")
    print(f"Closed vs open: {int(closed_mask.sum())} closed / {int((~closed_mask).sum())} open")
    valid_realized = realized.dropna()
    if len(valid_realized):
        print(
            "Hit rate: "
            f"{(valid_realized > 0).mean() * 100:.2f}% "
            f"({int((valid_realized > 0).sum())}/{len(valid_realized)} closed with return)"
        )
        print(
            "Return realized pct: "
            f"mean={valid_realized.mean():.2f}, "
            f"median={valid_realized.median():.2f}, "
            f"stdev={valid_realized.std(ddof=1):.2f}"
        )
    else:
        print("Hit rate: n/a")
        print("Return realized pct: n/a")
    print(
        "Return if held pct: "
        f"mean={if_held.mean():.2f}, median={if_held.median():.2f}"
    )

    regret_mask = (
        closed_mask
        & enriched["return_pct_if_held"].notna()
        & enriched["return_pct_realized"].notna()
        & (enriched["return_pct_if_held"] > enriched["return_pct_realized"] + 5.0)
    )
    print(
        "Regret count (>5pp better if held): "
        f"{int(regret_mask.sum())}/{int(closed_mask.sum())}"
    )

    source_counts = enriched["price_source"].value_counts(dropna=False).to_dict()
    print(f"Price sources: {source_counts}")
    failed = enriched.loc[enriched["price_source"].eq("missing"), ["Stock Name", "Ticker"]]
    if not failed.empty:
        names = [f"{r['Stock Name']} ({r['Ticker']})" for _, r in failed.drop_duplicates().iterrows()]
        print("No-data symbols: " + "; ".join(names))

    print("\nNaN coverage by indicator column:")
    indicator_cols = [f"{feature}_{side}" for feature in FEATURES for side in ("buy", "sell")]
    for col in indicator_cols:
        pct = enriched[col].isna().mean() * 100.0
        print(f"{col}: {pct:.2f}%")


def write_sqlite(enriched: pd.DataFrame, output_csv: Path) -> Path:
    sqlite_path = output_csv.with_suffix(".sqlite")
    with sqlite3.connect(sqlite_path) as conn:
        enriched.to_sql("trade_log_enriched", conn, if_exists="replace", index=False)
    return sqlite_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enrich trade log with adjusted prices and indicators.")
    parser.add_argument("--token-file", type=Path, default=None)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/processed/trade_log_enriched.csv")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "data/cache/trade_enrichment")
    parser.add_argument("--sqlite", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached ticker parquet files.")
    parser.add_argument("--years-before", type=int, default=12)
    parser.add_argument(
        "--bhavcopy-max-requests",
        type=int,
        default=0,
        help=(
            "Last-resort NSE archive requests per symbol after Dhan and yfinance fail. "
            "Default 0 keeps runs fast; increase for old delisted names."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    token = read_token(args.token_file)

    trades = read_trade_log(args.input)
    min_buy = trades["Buy Date"].min()
    if pd.isna(min_buy):
        raise ValueError("No valid Buy Date values found.")
    start = (min_buy - pd.DateOffset(years=args.years_before)).normalize()
    end = pd.Timestamp.today().normalize()

    master = load_dhan_master(args.cache_dir, refresh=args.refresh)
    dhan_map = build_dhan_symbol_map(master)

    tickers = sorted(trades["Ticker"].dropna().map(clean_ticker).unique())
    data_by_ticker: dict[str, SymbolData] = {}
    for ticker in tqdm(tickers, desc="Fetch/cache symbols"):
        data_by_ticker[ticker] = load_symbol_data(
            ticker=ticker,
            token=token,
            dhan_map=dhan_map,
            cache_dir=args.cache_dir,
            start=start,
            end=end,
            refresh=args.refresh,
            bhavcopy_max_requests=args.bhavcopy_max_requests,
        )

    enriched = enrich_trades(trades, data_by_ticker)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(args.output, index=False)
    print(f"Wrote {args.output}")

    if args.sqlite:
        sqlite_path = write_sqlite(enriched, args.output)
        print(f"Wrote {sqlite_path}")

    print_summary(enriched)


if __name__ == "__main__":
    main()
