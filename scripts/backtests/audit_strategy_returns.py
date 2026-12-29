#!/usr/bin/env python3
"""Independent close-to-close portfolio audit from allocation weights and cached prices."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from jugaad_data.nse import stock_df as jugaad_stock_df
except ImportError:  # pragma: no cover - optional fallback
    jugaad_stock_df = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def safe_ticker(ticker: str) -> str:
    return str(ticker).replace("&", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--timeline",
        default=os.environ.get("MOMENTUM_TIMELINE_XLSX", str(PROJECT_ROOT / "data/input/TGIMO_0005_Timeline.xlsx")),
        help="Workbook containing Historical Constituents weights.",
    )
    parser.add_argument(
        "--enriched",
        default=str(PROJECT_ROOT / "data/processed/trade_log_enriched.csv"),
        help="Enriched trade log used for stock-name to ticker mapping.",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(PROJECT_ROOT / "data/cache/trade_enrichment"),
        help="Directory of adjusted OHLCV parquet files.",
    )
    parser.add_argument(
        "--start-capital",
        type=float,
        default=500_000.0,
        help="Starting capital in rupees.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "backtests/workbook_weight_audit"),
        help="Output directory for audit CSVs.",
    )
    return parser.parse_args()


def load_allocations(timeline: Path, enriched: Path) -> pd.DataFrame:
    alloc = pd.read_excel(timeline, sheet_name="Historical Constituents")
    alloc["Date Range"] = alloc["Date Range"].ffill()
    alloc[["start", "end"]] = alloc["Date Range"].str.split(" to ", expand=True)
    alloc["start"] = pd.to_datetime(alloc["start"]).dt.normalize()
    alloc["end"] = pd.to_datetime(alloc["end"]).dt.normalize()

    trade_log = pd.read_csv(enriched)
    name_to_ticker = (
        trade_log.drop_duplicates("Stock Name").set_index("Stock Name")["Ticker"].to_dict()
    )
    alloc["ticker"] = alloc["Constituents"].map(name_to_ticker)
    missing = alloc[alloc["ticker"].isna()]["Constituents"].drop_duplicates().tolist()
    if missing:
        raise ValueError(f"Missing ticker mapping for: {missing}")
    alloc["cache_ticker"] = alloc["ticker"].map(safe_ticker)
    weight_sums = alloc.groupby("Date Range")["Weightage"].sum()
    if not np.allclose(weight_sums.values, 1.0, atol=1e-8):
        bad = weight_sums[~np.isclose(weight_sums.values, 1.0, atol=1e-8)]
        raise ValueError(f"Allocation weights do not sum to 1.0:\n{bad}")
    return alloc


def fetch_nse_bhavcopy_series(
    ticker: str, start: pd.Timestamp, end: pd.Timestamp
) -> pd.Series:
    if jugaad_stock_df is None:
        return pd.Series(dtype=float, name=ticker)
    try:
        raw = jugaad_stock_df(
            symbol=ticker,
            from_date=start.date(),
            to_date=end.date(),
            series="EQ",
        )
    except Exception:
        return pd.Series(dtype=float, name=ticker)
    if raw.empty:
        return pd.Series(dtype=float, name=ticker)
    raw = raw[raw["SERIES"].astype(str).str.upper().eq("EQ")].copy()
    # jugaad_data exposes NSE timestamps as UTC-like 18:30 on the prior day.
    dates = (pd.to_datetime(raw["DATE"]) + pd.Timedelta(hours=5, minutes=30)).dt.normalize()
    series = pd.Series(pd.to_numeric(raw["CLOSE"], errors="coerce").values, index=dates, name=ticker)
    return series.dropna().sort_index()


def load_prices(cache_dir: Path, alloc: pd.DataFrame) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    prices: dict[str, pd.Series] = {}
    source_rows: list[dict[str, object]] = []
    required = alloc.groupby("cache_ticker").agg(required_start=("start", "min"), required_end=("end", "max"))
    for ticker, req in required.iterrows():
        path = cache_dir / f"{ticker}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path)
        series = pd.Series(
            frame["close"].astype(float).values,
            index=pd.to_datetime(frame.index).normalize(),
            name=ticker,
        )
        series = series[~series.index.duplicated(keep="last")].sort_index()

        required_start = pd.Timestamp(req["required_start"])
        required_end = pd.Timestamp(req["required_end"])
        required_calendar = pd.bdate_range(required_start, required_end)
        cached_points = int(series.loc[required_start:required_end].notna().sum())
        coverage_ratio = cached_points / max(len(required_calendar), 1)
        fallback_points = 0
        source_note = "cache"

        if coverage_ratio < 0.5:
            fallback = fetch_nse_bhavcopy_series(ticker, required_start, required_end)
            fallback_points = int(fallback.notna().sum())
            if fallback_points:
                combined = pd.concat([fallback, series])
                series = combined[~combined.index.duplicated(keep="last")].sort_index()
                source_note = "cache_plus_nse_bhavcopy"

        prices[ticker] = series
        source_rows.append(
            {
                "ticker": ticker,
                "required_start": required_start.date().isoformat(),
                "required_end": required_end.date().isoformat(),
                "cached_points_in_window": cached_points,
                "fallback_points": fallback_points,
                "final_points_in_window": int(series.loc[required_start:required_end].notna().sum()),
                "source_note": source_note,
            }
        )
    return prices, pd.DataFrame(source_rows)


def weight_lookup(alloc: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Series]]:
    periods = []
    for _, group in alloc.groupby("Date Range", sort=False):
        weights = group.set_index("cache_ticker")["Weightage"].astype(float)
        periods.append((group["start"].iloc[0], group["end"].iloc[0], weights))
    return periods


def weights_for_date(
    date: pd.Timestamp, periods: list[tuple[pd.Timestamp, pd.Timestamp, pd.Series]]
) -> pd.Series | None:
    for start, end, weights in periods:
        if start <= date <= end:
            return weights
    return None


def build_curve(
    alloc: pd.DataFrame,
    prices: dict[str, pd.Series],
    start_capital: float,
    mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    start_date = alloc["start"].min()
    end_date = alloc["end"].max()
    calendar = sorted(
        {
            date
            for series in prices.values()
            for date in series.index
            if start_date <= date <= end_date
        }
    )
    close_exact = pd.DataFrame({ticker: prices[ticker] for ticker in prices}).reindex(calendar)
    close = close_exact.ffill()
    periods = weight_lookup(alloc)

    rows = [
        {
            "date": calendar[0],
            "equity": start_capital,
            "daily_return": np.nan,
            "mode": mode,
            "stale_weight": 0.0,
            "missing_weight": 0.0,
            "missing_tickers": "",
            "stale_tickers": "",
        }
    ]
    equity = start_capital
    diagnostics = []

    for i in range(1, len(calendar)):
        prev_date = calendar[i - 1]
        date = calendar[i]
        weight_date = prev_date if mode == "previous_close" else date
        weights = weights_for_date(weight_date, periods)
        if weights is None:
            raise ValueError(f"No weights for {weight_date.date()} in mode={mode}")

        day_return = 0.0
        missing_weight = 0.0
        stale_weight = 0.0
        missing_tickers: list[str] = []
        stale_tickers: list[str] = []
        for ticker, weight in weights.items():
            p0 = close.at[prev_date, ticker]
            p1 = close.at[date, ticker]
            if pd.isna(p0) or pd.isna(p1):
                missing_weight += weight
                missing_tickers.append(ticker)
                continue
            day_return += weight * (p1 / p0 - 1.0)
            if pd.isna(close_exact.at[date, ticker]):
                stale_weight += weight
                stale_tickers.append(ticker)

        equity *= 1.0 + day_return
        rows.append(
            {
                "date": date,
                "equity": equity,
                "daily_return": day_return,
                "mode": mode,
                "stale_weight": stale_weight,
                "missing_weight": missing_weight,
                "missing_tickers": ",".join(missing_tickers),
                "stale_tickers": ",".join(stale_tickers),
            }
        )
        if missing_weight or stale_weight:
            diagnostics.append(rows[-1])

    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def performance_summary(curve: pd.DataFrame, start_capital: float) -> dict[str, float | str]:
    returns = curve["daily_return"].dropna()
    start_date = curve["date"].iloc[0]
    end_date = curve["date"].iloc[-1]
    years = (end_date - start_date).days / 365.25
    final_value = curve["equity"].iloc[-1]
    drawdown = curve["equity"] / curve["equity"].cummax() - 1.0
    return {
        "start_date": start_date.date().isoformat(),
        "end_date": end_date.date().isoformat(),
        "start_capital_rs": start_capital,
        "final_value_rs": final_value,
        "absolute_return_pct": (final_value / start_capital - 1.0) * 100.0,
        "cagr_pct": ((final_value / start_capital) ** (1.0 / years) - 1.0) * 100.0,
        "annualized_sharpe_0rf": returns.mean() / returns.std(ddof=1) * math.sqrt(252.0),
        "annualized_volatility_pct": returns.std(ddof=1) * math.sqrt(252.0) * 100.0,
        "max_drawdown_pct": drawdown.min() * 100.0,
        "trading_days": len(curve),
        "calendar_days": (end_date - start_date).days,
    }


def yearly_returns(curve: pd.DataFrame) -> pd.DataFrame:
    rows = []
    first_year = curve["date"].dt.year.min()
    last_year = curve["date"].dt.year.max()
    for year in range(first_year, last_year + 1):
        if year == first_year:
            start_row = curve[curve["date"].dt.year == year].iloc[0]
        else:
            start_row = curve[curve["date"] <= pd.Timestamp(year - 1, 12, 31)].iloc[-1]
        end_candidates = curve[curve["date"] <= pd.Timestamp(year, 12, 31)]
        end_row = end_candidates.iloc[-1]
        if end_row["date"].year < year:
            continue
        days = (end_row["date"] - start_row["date"]).days
        ret = end_row["equity"] / start_row["equity"] - 1.0
        rows.append(
            {
                "year": year,
                "start_date": start_row["date"].date().isoformat(),
                "end_date": end_row["date"].date().isoformat(),
                "start_value_rs": start_row["equity"],
                "end_value_rs": end_row["equity"],
                "return_pct": ret * 100.0,
                "annualized_pct": ((1.0 + ret) ** (365.25 / days) - 1.0) * 100.0
                if days
                else np.nan,
                "days": days,
            }
        )
    return pd.DataFrame(rows)


def compare_to_workbook(timeline: Path, curve: pd.DataFrame, start_capital: float) -> dict[str, float]:
    index = pd.read_excel(timeline, sheet_name="Historical Index Values")
    index["Date"] = pd.to_datetime(index["Date"]).dt.normalize()
    merged = curve.merge(index, left_on="date", right_on="Date", how="inner")
    audit_index = merged["equity"] / start_capital * 100.0
    official = merged["21G Trend Rider Quant"].astype(float)
    diff = audit_index - official
    return {
        "matched_dates": int(len(merged)),
        "audit_final_index": float(audit_index.iloc[-1]),
        "workbook_final_index": float(official.iloc[-1]),
        "final_index_diff": float(diff.iloc[-1]),
        "mean_abs_daily_index_diff": float(diff.abs().mean()),
        "max_abs_daily_index_diff": float(diff.abs().max()),
    }


def main() -> None:
    args = parse_args()
    timeline = Path(args.timeline)
    enriched = Path(args.enriched)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    alloc = load_allocations(timeline, enriched)
    prices, price_sources = load_prices(cache_dir, alloc)
    price_sources.to_csv(out_dir / "strategy_audit_price_sources.csv", index=False)

    summaries = []
    comparisons = []
    for mode in ["previous_close", "same_day"]:
        curve, diagnostics = build_curve(alloc, prices, args.start_capital, mode)
        summary = performance_summary(curve, args.start_capital)
        summary["mode"] = mode
        summaries.append(summary)
        comparison = compare_to_workbook(timeline, curve, args.start_capital)
        comparison["mode"] = mode
        comparisons.append(comparison)

        curve.to_csv(out_dir / f"strategy_audit_daily_curve_{mode}.csv", index=False)
        yearly_returns(curve).to_csv(
            out_dir / f"strategy_audit_yearly_returns_{mode}.csv", index=False
        )
        diagnostics.to_csv(out_dir / f"strategy_audit_data_diagnostics_{mode}.csv", index=False)

    pd.DataFrame(summaries).to_csv(out_dir / "strategy_audit_summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out_dir / "strategy_audit_vs_workbook_index.csv", index=False)

    print(pd.DataFrame(summaries).to_string(index=False))
    print()
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
