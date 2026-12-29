#!/usr/bin/env python3
"""Strict PIT Nifty 500 audit on the observed 2020-2026 strategy calendar.

This intentionally keeps the same rebalance dates as the reverse-engineering
workbook and changes only the candidate universe to point-in-time Nifty 500
membership. It exists because the monthly 2014 PIT run changed too many things
at once for an apples-to-apples comparison.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from run_pit2014_strict_strategies import (
    OUT_DIR as MONTHLY_OUT_DIR,
    START_CAPITAL,
    add_rule_flags,
    execution_date,
    fill_to_ten,
    run_daily_backtest,
    strategy_list,
)
from validate_universe_rules import compute_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "backtests/pit500_actual_calendar/current"
SCHEDULE_PATH = PROJECT_ROOT / "backtests/observed_calendar_top700/current/persistence_baseline_score_top10_periods.csv"
MOMENTUM_ROOT = Path(os.environ.get("MOMENTUM_EXTERNAL_ROOT", str(PROJECT_ROOT / "external/momentum")))
MEMBERSHIP_PATH = Path(
    os.environ.get("MOMENTUM_PIT500_MEMBERSHIP_CSV", str(MOMENTUM_ROOT / "backtest data/universe/reference/nifty500_daily_membership.csv"))
)
SIGNAL_PRICE_DIR = Path(os.environ.get("MOMENTUM_PRICE_DIR", str(PROJECT_ROOT / "data/cache/dhan_ohlcv/daily")))
MOMENTUM_PRICE_DIR = Path(os.environ.get("MOMENTUM_PIT500_PRICE_DIR", str(MOMENTUM_ROOT / "backtest data/prices/dhan")))


def load_schedule() -> pd.DatetimeIndex:
    schedule = pd.read_csv(SCHEDULE_PATH, parse_dates=["entry_date", "exit_date"])
    return pd.DatetimeIndex(sorted(schedule["entry_date"].dropna().unique()))


def load_membership_for_signals(signal_dates: pd.DatetimeIndex) -> pd.DataFrame:
    membership = pd.read_csv(MEMBERSHIP_PATH, usecols=["date", "symbol"])
    membership["date"] = pd.to_datetime(membership["date"])
    membership["symbol"] = membership["symbol"].astype(str).str.upper().str.strip()
    exact = membership[membership["date"].isin(signal_dates)].copy()
    missing_dates = sorted(set(signal_dates) - set(exact["date"].unique()))
    if missing_dates:
        rows = []
        all_dates = pd.DatetimeIndex(sorted(membership["date"].unique()))
        for date in missing_dates:
            idx = all_dates.searchsorted(date, side="right") - 1
            if idx < 0:
                continue
            asof_date = all_dates[idx]
            tmp = membership[membership["date"].eq(asof_date)].copy()
            tmp["date"] = pd.Timestamp(date)
            tmp["membership_asof_date"] = pd.Timestamp(asof_date)
            rows.append(tmp)
        if rows:
            exact["membership_asof_date"] = exact["date"]
            exact = pd.concat([exact] + rows, ignore_index=True)
    else:
        exact["membership_asof_date"] = exact["date"]
    return exact


def load_price_file(symbol: str) -> pd.DataFrame | None:
    parquet_path = SIGNAL_PRICE_DIR / f"{symbol}.parquet"
    if parquet_path.exists():
        try:
            prices = pd.read_parquet(parquet_path)
        except Exception:
            prices = None
    else:
        prices = None

    if prices is None:
        csv_path = MOMENTUM_PRICE_DIR / f"{symbol}.csv"
        if not csv_path.exists():
            return None
        try:
            prices = pd.read_csv(csv_path)
        except Exception:
            return None

    needed = {"date", "open", "high", "low", "close", "volume"}
    if not needed.issubset(prices.columns):
        return None
    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    prices = prices.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")
    for col in ["open", "high", "low", "close", "volume"]:
        prices[col] = pd.to_numeric(prices[col], errors="coerce")
    prices = prices[prices["close"].notna()].copy()
    if "turnover" not in prices.columns:
        prices["turnover"] = prices["close"] * prices["volume"]
    else:
        prices["turnover"] = pd.to_numeric(prices["turnover"], errors="coerce").fillna(prices["close"] * prices["volume"])
    return prices


def load_market_dates(symbols: list[str]) -> pd.DatetimeIndex:
    dates: set[pd.Timestamp] = set()
    for symbol in ["HDFCBANK", "RELIANCE", "ICICIBANK", "INFY", "TCS", "SBIN"]:
        prices = load_price_file(symbol)
        if prices is not None:
            dates.update(pd.Timestamp(d) for d in prices["date"])
    if not dates:
        for symbol in symbols:
            prices = load_price_file(symbol)
            if prices is not None:
                dates.update(pd.Timestamp(d) for d in prices["date"])
    return pd.DatetimeIndex(sorted(dates))


def build_candidate_snapshots(signal_dates: pd.DatetimeIndex, refresh: bool = False) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scored_path = OUT_DIR / "pit500_actual_calendar_candidate_snapshot_scores.parquet"
    close_path = OUT_DIR / "pit500_actual_calendar_close_matrix.parquet"
    if scored_path.exists() and close_path.exists() and not refresh:
        scored = pd.read_parquet(scored_path)
        scored["date"] = pd.to_datetime(scored["date"])
        close_matrix = pd.read_parquet(close_path)
        close_matrix.index = pd.to_datetime(close_matrix.index)
        return scored, {col: close_matrix[col].dropna() for col in close_matrix.columns}

    membership = load_membership_for_signals(signal_dates)
    signal_set = {pd.Timestamp(d) for d in signal_dates}
    symbols = sorted(membership["symbol"].unique())
    feature_frames = []
    close_series: dict[str, pd.Series] = {}
    coverage_rows = []

    for symbol in tqdm(symbols, desc="Computing actual-calendar PIT features"):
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
        raise RuntimeError("No PIT feature frames built.")
    features = pd.concat(feature_frames, ignore_index=True)
    scored = membership.merge(features, on=["date", "symbol"], how="left")
    scored = scored[scored["close"].notna()].copy()
    scored = add_rule_flags(scored)

    close_matrix = pd.concat(close_series, axis=1).sort_index()
    scored.to_parquet(scored_path, index=False)
    close_matrix.to_parquet(close_path)
    scored.head(2000).to_csv(OUT_DIR / "pit500_actual_calendar_candidate_snapshot_scores_sample.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(OUT_DIR / "pit500_actual_calendar_feature_coverage.csv", index=False)
    return scored, close_series


def build_targets(scored: pd.DataFrame, signal_dates: pd.DatetimeIndex, market_dates: pd.DatetimeIndex, close_series: dict[str, pd.Series], strategy) -> pd.DataFrame:
    holdings: list[str] = []
    entry_prices: dict[str, float] = {}
    state: dict[str, object] = {"last_returns": {}}
    rows = []
    scored_by_date = {pd.Timestamp(date): group.copy() for date, group in scored.groupby("date", sort=True)}
    for signal_date in signal_dates:
        group = scored_by_date.get(pd.Timestamp(signal_date))
        if group is None or group.empty:
            continue
        last_returns = {}
        for symbol in holdings:
            entry = entry_prices.get(symbol, np.nan)
            signal_close = close_series.get(symbol, pd.Series(dtype=float)).get(pd.Timestamp(signal_date), np.nan)
            if np.isfinite(entry) and entry > 0 and np.isfinite(signal_close) and signal_close > 0:
                last_returns[symbol] = (float(signal_close) / float(entry) - 1.0) * 100.0
        state["last_returns"] = last_returns
        chosen = fill_to_ten(group, list(dict.fromkeys(strategy.chooser(group, holdings, state))))[:10]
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


def metric_slice(strategy, curve: pd.DataFrame, trades: pd.DataFrame, slice_name: str, start: str | None) -> dict[str, object]:
    view = curve.copy()
    if start:
        view = view[view["date"] >= pd.Timestamp(start)]
    trade_view = trades.copy()
    if start:
        trade_view = trade_view[trade_view["date"] >= pd.Timestamp(start)]
    non_final_trade_view = (
        trade_view[~trade_view["is_final_liquidation"].eq(True)]
        if "is_final_liquidation" in trade_view
        else trade_view
    )
    if len(view) < 2:
        return {"strategy": strategy.name, "family": strategy.family, "slice": slice_name, "days": len(view)}
    start_nav = START_CAPITAL if start is None else float(view["nav"].iloc[0])
    end_nav = float(view["nav"].iloc[-1])
    years = max((view["date"].iloc[-1] - view["date"].iloc[0]).days / 365.25, 1e-9)
    if start is None and "daily_return" in view:
        rets = view["daily_return"].replace([np.inf, -np.inf], np.nan).dropna()
    else:
        rets = view["nav"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    drawdown = view["nav"] / view["nav"].cummax() - 1.0
    return {
        "strategy": strategy.name,
        "family": strategy.family,
        "slice": slice_name,
        "days": int(len(view)),
        "rebalances": int(len(trade_view)),
        "start_nav": start_nav,
        "end_nav": end_nav,
        "total_return_pct": (end_nav / start_nav - 1.0) * 100.0,
        "cagr_pct": ((end_nav / start_nav) ** (1.0 / years) - 1.0) * 100.0,
        "sharpe": rets.mean() / rets.std(ddof=1) * np.sqrt(252) if len(rets) > 2 and rets.std(ddof=1) > 0 else np.nan,
        "ann_vol_pct": rets.std(ddof=1) * np.sqrt(252) * 100.0 if len(rets) > 2 else np.nan,
        "max_drawdown_pct": drawdown.min() * 100.0,
        "avg_rebalance_turnover_pct": non_final_trade_view["turnover_pct_nav"].mean() if "turnover_pct_nav" in non_final_trade_view else np.nan,
        "annualized_turnover_x": non_final_trade_view["turnover_pct_nav"].sum() / 100.0 / years if years > 0 and "turnover_pct_nav" in non_final_trade_view else np.nan,
        "total_cost": trade_view["cost"].sum() if "cost" in trade_view else 0.0,
        "avg_cost_bps": trade_view["cost_bps_nav"].mean() if "cost_bps_nav" in trade_view else np.nan,
        "missing_execution_closes": int(trade_view["missing_count"].sum()) if "missing_count" in trade_view else 0,
    }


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


def write_report(summary: pd.DataFrame, scored: pd.DataFrame, signal_dates: pd.DatetimeIndex) -> None:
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
    lines = [
        "# PIT Nifty 500 Actual-Calendar Strict Audit",
        "",
        "This is the apples-to-apples correction: same observed 2020-2026 rebalance dates as the workbook, same strict next-close accounting, same six strategy definitions. Only the candidate universe changes to point-in-time Nifty 500 membership.",
        "",
        f"Observed signal dates: {len(signal_dates)}, {signal_dates.min().date()} to {signal_dates.max().date()}.",
        f"Average PIT candidates per signal after price/features: {scored.groupby('date')['symbol'].count().mean():.1f}.",
        "",
        "## 2020-2026 Observed Calendar",
        md_table(summary[summary["slice"].eq("observed_2020_2026")].sort_values("cagr_pct", ascending=False)[cols], digits=2),
        "",
        "## 2024-2026 Observed Calendar",
        md_table(summary[summary["slice"].eq("observed_2024_2026")].sort_values("cagr_pct", ascending=False)[cols], digits=2),
        "",
        "## Note On 2014-2020",
        "",
        "The workbook/trade log only contains observed rebalance windows from 2020-10-26 onward. A true same-calendar 2014-2026 result cannot be produced without the pre-2020 rebalance dates. The earlier monthly 2014 run is therefore a separate robustness test, not an apples-to-apples replacement for this report.",
    ]
    (OUT_DIR / "pit500_actual_calendar_strict_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    signal_dates = load_schedule()
    scored, close_series = build_candidate_snapshots(signal_dates)
    market_dates = load_market_dates(sorted(close_series))

    all_summary = []
    target_frames = []
    curve_frames = []
    trade_frames = []
    missing_frames = []
    for strategy in strategy_list():
        targets = build_targets(scored, signal_dates, market_dates, close_series, strategy)
        curve, trades, missing = run_daily_backtest(targets, market_dates, close_series, strategy)
        all_summary.append(
            pd.DataFrame(
                [
                    metric_slice(strategy, curve, trades, "observed_2020_2026", None),
                    metric_slice(strategy, curve, trades, "observed_2024_2026", "2024-01-01"),
                ]
            )
        )
        target_frames.append(targets)
        curve_frames.append(curve)
        trade_frames.append(trades)
        missing_frames.append(missing)

    summary = pd.concat(all_summary, ignore_index=True)
    targets_all = pd.concat(target_frames, ignore_index=True)
    curves_all = pd.concat(curve_frames, ignore_index=True)
    trades_all = pd.concat(trade_frames, ignore_index=True)
    missing_all = pd.concat(missing_frames, ignore_index=True) if any(not x.empty for x in missing_frames) else pd.DataFrame()

    summary.to_csv(OUT_DIR / "pit500_actual_calendar_strict_summary.csv", index=False)
    targets_all.to_csv(OUT_DIR / "pit500_actual_calendar_strict_targets.csv", index=False)
    curves_all.to_csv(OUT_DIR / "pit500_actual_calendar_strict_daily_curves.csv", index=False)
    trades_all.to_csv(OUT_DIR / "pit500_actual_calendar_strict_trade_ledger.csv", index=False)
    missing_all.to_csv(OUT_DIR / "pit500_actual_calendar_strict_missing_prices.csv", index=False)
    write_report(summary, scored, signal_dates)
    print(summary.sort_values(["slice", "cagr_pct"], ascending=[True, False]).to_string(index=False))
    print(f"\nWrote {OUT_DIR / 'pit500_actual_calendar_strict_summary.csv'}")
    print(f"Wrote {OUT_DIR / 'pit500_actual_calendar_strict_report.md'}")


if __name__ == "__main__":
    main()
