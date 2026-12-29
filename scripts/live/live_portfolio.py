"""Build the live recommendation and P&L state for the local dashboard."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .groww_client import GrowwAPIError, GrowwClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "backtests/observed_calendar_top700/current"
OVERLAY_DIR = BASE_DIR / "sector_asset_overlay"
REPORTS_DIR = PROJECT_ROOT / "reports"
DHAN_CACHE_DIRS = [
    Path(os.environ["MOMENTUM_PRICE_DIR"]) if os.environ.get("MOMENTUM_PRICE_DIR") else None,
    PROJECT_ROOT / "data/cache/dhan_ohlcv/daily",
]
DHAN_CACHE_DIRS = [path for path in DHAN_CACHE_DIRS if path is not None]
START_CAPITAL = 500_000.0

PREFERRED_STRATEGIES = [
    "sector_asset_overlay_defensive",
    "sector_asset_overlay_balanced",
    "asset_overlay_rotate3",
    "rotate3_score",
    "adaptive_breadth",
    "core6_score_sat4_anti",
    "consensus5_votes_top10",
    "consensus5_min2_fill",
    "consensus5_min3_fill",
    "consensus5_top3each",
    "anti_chase_fresh",
    "winner_trail_10_cap2",
    "winner_trail_40_cap1",
    "baseline_score_top10",
    "sector_overlay_rotate3",
]

ASSET_SYMBOLS = {"LIQUIDBEES", "GOLDBEES", "SILVERBEES", "HNGSNGBEES", "BANKBEES", "ITBEES"}


@dataclass(frozen=True)
class Quote:
    symbol: str
    cmp: float | None
    source: str
    as_of: str | None = None
    error: str | None = None


def clean_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def json_safe(value: Any) -> Any:
    """Convert pandas/numpy-ish values into strict JSON-safe values."""

    if value is None:
        return None
    if value is pd.NA:
        return None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def latest_path(pattern: str, directory: Path) -> Path | None:
    paths = sorted(directory.glob(pattern))
    return paths[-1] if paths else None


def sort_strategy(name: str) -> tuple[int, str]:
    if name in PREFERRED_STRATEGIES:
        return PREFERRED_STRATEGIES.index(name), name
    return len(PREFERRED_STRATEGIES), name


def latest_signal_date_from_files() -> pd.Timestamp | None:
    dates: list[pd.Timestamp] = []
    for path in BASE_DIR.glob("live_signal_*_all_strategies.csv"):
        match = re.search(r"live_signal_(\d{4}-\d{2}-\d{2})_", path.name)
        if match:
            dates.append(pd.Timestamp(match.group(1)))
    for path in OVERLAY_DIR.glob("sector_asset_overlay_live_*.csv"):
        match = re.search(r"live_(\d{4}-\d{2}-\d{2})", path.name)
        if match:
            dates.append(pd.Timestamp(match.group(1)))
    return max(dates) if dates else None


def latest_active_report_path() -> Path | None:
    paths = sorted(REPORTS_DIR.glob("live_execution_check_*/active_pick_detail_by_strategy.csv"))
    return paths[-1] if paths else None


def normalize_recommendations(df: pd.DataFrame, source_path: Path | None = None) -> pd.DataFrame:
    work = df.copy()
    for col in ["signal_date", "strategy", "symbol", "company_name", "kind", "sector", "target_weight", "action", "close"]:
        if col not in work:
            work[col] = None
    work["signal_date"] = pd.to_datetime(work["signal_date"], errors="coerce")
    work["symbol"] = work["symbol"].astype(str).str.strip().str.upper()
    work["strategy"] = work["strategy"].astype(str).str.strip()
    work["company_name"] = work["company_name"].fillna(work["symbol"]).astype(str)
    work["kind"] = work["kind"].fillna("stock").astype(str)
    work["sector"] = work["sector"].fillna("").astype(str)
    work["target_weight"] = pd.to_numeric(work["target_weight"], errors="coerce")
    work["action"] = work["action"].fillna("").astype(str).str.upper()
    if "signal_close" in work:
        work["recommendation_price"] = pd.to_numeric(work["signal_close"], errors="coerce")
    else:
        work["recommendation_price"] = pd.to_numeric(work["close"], errors="coerce")
    if "controlled_score" not in work:
        work["controlled_score"] = None
    if "ret_63d_pct" not in work:
        work["ret_63d_pct"] = None
    if "ret_126d_pct" not in work:
        work["ret_126d_pct"] = None
    if source_path:
        try:
            work["source_file"] = str(source_path.relative_to(PROJECT_ROOT))
        except ValueError:
            work["source_file"] = str(source_path)
    else:
        work["source_file"] = ""
    keep_cols = [
        "signal_date",
        "strategy",
        "symbol",
        "company_name",
        "kind",
        "sector",
        "target_weight",
        "action",
        "recommendation_price",
        "controlled_score",
        "ret_63d_pct",
        "ret_126d_pct",
        "source_file",
    ]
    work = work[keep_cols].dropna(subset=["signal_date", "strategy", "symbol"])
    work = work[work["symbol"].ne("")]
    return work


def load_active_recommendations() -> pd.DataFrame:
    """Load the current active recommendation rows.

    Prefer the latest execution-check artifact because it already contains all
    strategy families, target weights, sectors, and signal-date prices. If a new
    rebalance file appears without a generated report, fall back to raw signal
    CSVs and period-weight files.
    """

    latest_signal_date = latest_signal_date_from_files()
    report_path = latest_active_report_path()
    if report_path:
        report = normalize_recommendations(pd.read_csv(report_path), report_path)
        if not report.empty and (latest_signal_date is None or report["signal_date"].max() >= latest_signal_date):
            return report.sort_values(["strategy", "target_weight", "symbol"], ascending=[True, False, True])

    frames: list[pd.DataFrame] = []
    standard_path = latest_path("live_signal_*_all_strategies.csv", BASE_DIR)
    if standard_path:
        standard = pd.read_csv(standard_path)
        standard = standard[standard["action"].astype(str).str.upper().ne("SELL")].copy()
        standard = standard[pd.to_numeric(standard.get("rank"), errors="coerce").notna()].copy()
        standard["kind"] = "stock"
        standard["sector"] = ""
        standard["target_weight"] = standard.groupby("strategy")["symbol"].transform(lambda series: 1.0 / len(series))
        frames.append(normalize_recommendations(standard, standard_path))

    overlay_live_path = latest_path("sector_asset_overlay_live_*.csv", OVERLAY_DIR)
    if overlay_live_path:
        overlay = pd.read_csv(overlay_live_path)
        overlay = overlay[overlay["action"].astype(str).str.upper().ne("SELL")].copy()
        frames.append(normalize_recommendations(overlay, overlay_live_path))

    for weights_path in sorted(OVERLAY_DIR.glob("*_period_weights.csv")):
        df = pd.read_csv(weights_path)
        if df.empty or "weights_json" not in df:
            continue
        row = df.sort_values("period_id").iloc[-1]
        try:
            weights = json.loads(row["weights_json"])
        except (TypeError, ValueError):
            continue
        rows = []
        for symbol, weight in weights.items():
            symbol = str(symbol).upper()
            rows.append(
                {
                    "signal_date": latest_signal_date or row.get("entry_date"),
                    "strategy": row["strategy"],
                    "symbol": symbol,
                    "company_name": symbol,
                    "kind": "asset" if symbol in ASSET_SYMBOLS or symbol.endswith("BEES") else "stock",
                    "sector": "Asset" if symbol in ASSET_SYMBOLS or symbol.endswith("BEES") else "",
                    "target_weight": weight,
                    "action": "HOLD",
                    "close": None,
                }
            )
        frames.append(normalize_recommendations(pd.DataFrame(rows), weights_path))

    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(["signal_date", "strategy", "symbol"], keep="first")
    return combined.sort_values(["strategy", "target_weight", "symbol"], ascending=[True, False, True])


def load_strategy_summaries() -> pd.DataFrame:
    paths = sorted(REPORTS_DIR.glob("live_execution_check_*/active_strategy_execution_summary.csv"))
    if not paths:
        return pd.DataFrame()
    return pd.read_csv(paths[-1])


def cache_quote(symbol: str) -> Quote | None:
    symbol = symbol.upper()
    for directory in DHAN_CACHE_DIRS:
        path = directory / f"{symbol}.parquet"
        if not path.exists():
            continue
        try:
            df = pd.read_parquet(path)
        except Exception:
            continue
        if df.empty or "close" not in df:
            continue
        date_col = "date" if "date" in df else None
        close = pd.to_numeric(df["close"], errors="coerce").dropna()
        if close.empty:
            continue
        as_of = None
        if date_col:
            dates = pd.to_datetime(df.loc[close.index, date_col], errors="coerce").dropna()
            if not dates.empty:
                as_of = str(dates.max().date())
        return Quote(symbol=symbol, cmp=float(close.iloc[-1]), source="dhan_cache", as_of=as_of)
    return None


def fetch_quotes(symbols: list[str], groww: GrowwClient | None) -> tuple[dict[str, Quote], str | None]:
    quotes: dict[str, Quote] = {}
    error: str | None = None
    symbols = sorted({symbol.upper() for symbol in symbols if symbol})

    if groww and groww.configured:
        try:
            ltp = groww.get_ltp(symbols)
            for symbol, price in ltp.items():
                quotes[symbol] = Quote(symbol=symbol, cmp=price, source="groww_ltp")
        except GrowwAPIError as exc:
            error = str(exc)

    for symbol in symbols:
        if symbol in quotes:
            continue
        cached = cache_quote(symbol)
        if cached:
            quotes[symbol] = cached
        else:
            quotes[symbol] = Quote(symbol=symbol, cmp=None, source="missing", error=error)
    return quotes, error


def enrich_picks_with_quotes(picks: pd.DataFrame, quotes: dict[str, Quote]) -> pd.DataFrame:
    rows = []
    for row in picks.to_dict(orient="records"):
        quote = quotes.get(str(row["symbol"]).upper())
        cmp_value = quote.cmp if quote else None
        rec_price = clean_float(row.get("recommendation_price"))
        ret_pct = None
        if rec_price and rec_price > 0 and cmp_value is not None:
            ret_pct = (cmp_value / rec_price - 1.0) * 100.0
        row.update(
            {
                "cmp": cmp_value,
                "quote_source": quote.source if quote else "missing",
                "quote_as_of": quote.as_of if quote else None,
                "return_pct": ret_pct,
                "recommendation_price": rec_price,
                "target_weight": clean_float(row.get("target_weight")) or 0.0,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def strategy_baskets(enriched: pd.DataFrame) -> list[dict[str, Any]]:
    if enriched.empty:
        return []
    rows: list[dict[str, Any]] = []
    for strategy, group in enriched.groupby("strategy", sort=False):
        weights = pd.to_numeric(group["target_weight"], errors="coerce").fillna(0.0)
        returns = pd.to_numeric(group["return_pct"], errors="coerce")
        known = returns.notna()
        basket_return = float((weights[known] * returns[known]).sum())
        total_weight = float(weights.sum())
        known_weight = float(weights[known].sum())
        rows.append(
            {
                "strategy": strategy,
                "signal_date": str(pd.to_datetime(group["signal_date"]).max().date()),
                "positions": int(len(group)),
                "buy_count": int(group["action"].astype(str).str.upper().eq("BUY").sum()),
                "keep_count": int(group["action"].astype(str).str.upper().isin(["KEEP", "HOLD"]).sum()),
                "target_weight_sum": total_weight,
                "known_price_weight": known_weight,
                "missing_price_weight": max(total_weight - known_weight, 0.0),
                "basket_return_pct": basket_return,
                "basket_pnl_rs_on_5l": START_CAPITAL * basket_return / 100.0,
            }
        )
    return sorted(rows, key=lambda item: sort_strategy(item["strategy"]))


def load_strategy_history(strategy: str) -> dict[str, Any]:
    curve_paths = [
        BASE_DIR / f"strict_daily_curve_{strategy}_next_close.csv",
        BASE_DIR / f"execution_timing_daily_curve_{strategy}_next_close.csv",
        OVERLAY_DIR / f"{strategy}_daily_curve.csv",
    ]
    ledger_paths = [
        BASE_DIR / f"strict_trade_ledger_{strategy}_next_close.csv",
        BASE_DIR / f"execution_timing_trade_ledger_{strategy}_next_close.csv",
        OVERLAY_DIR / f"{strategy}_trade_ledger.csv",
    ]
    curve_path = next((path for path in curve_paths if path.exists()), None)
    ledger_path = next((path for path in ledger_paths if path.exists()), None)
    history: dict[str, Any] = {"curve": [], "recent_rebalances": [], "model_pnl_proxy_rs": None}

    if curve_path:
        curve = pd.read_csv(curve_path, parse_dates=["date"]).sort_values("date")
        if "holdings_count" in curve:
            curve = curve[pd.to_numeric(curve["holdings_count"], errors="coerce").fillna(1).gt(0)]
        history["curve"] = [
            {"date": str(row.date.date()), "nav": clean_float(row.nav)}
            for row in curve.tail(180).itertuples(index=False)
            if clean_float(getattr(row, "nav", None)) is not None
        ]
        if not curve.empty:
            history["model_pnl_proxy_rs"] = float(curve["nav"].iloc[-1] - START_CAPITAL)

    if ledger_path:
        ledger = pd.read_csv(ledger_path)
        if "is_final_liquidation" in ledger:
            final = ledger["is_final_liquidation"].astype(str).str.lower().isin(["true", "1"])
            ledger = ledger[~final].copy()
        recent = ledger.tail(10)
        for row in recent.to_dict(orient="records"):
            history["recent_rebalances"].append(
                {
                    "date": row.get("date"),
                    "signal_date": row.get("signal_date"),
                    "execution_date": row.get("execution_date"),
                    "turnover_pct_nav": clean_float(row.get("turnover_pct_nav")),
                    "cost": clean_float(row.get("cost")),
                    "buy_value": clean_float(row.get("buy_value")),
                    "sell_value": clean_float(row.get("sell_value")),
                    "nav_after_rebalance": clean_float(row.get("nav_after_rebalance")),
                    "symbols": row.get("symbols"),
                }
            )
    return history


def broker_snapshot(groww: GrowwClient | None) -> dict[str, Any]:
    if not groww or not groww.configured:
        return {"status": "not_configured", "message": "Groww access token not configured"}

    try:
        holdings = groww.get_holdings()
        positions = groww.get_positions(segment="CASH")
    except GrowwAPIError as exc:
        return {"status": "error", "message": str(exc)}

    holding_symbols = sorted(
        {
            str(item.get("trading_symbol", "")).strip().upper()
            for item in holdings
            if str(item.get("trading_symbol", "")).strip()
        }
    )
    try:
        prices = groww.get_ltp(holding_symbols) if holding_symbols else {}
    except GrowwAPIError:
        prices = {}

    holding_rows = []
    total_value = 0.0
    unrealized = 0.0
    for item in holdings:
        symbol = str(item.get("trading_symbol", "")).strip().upper()
        qty = clean_float(item.get("quantity")) or 0.0
        avg = clean_float(item.get("average_price")) or 0.0
        cmp_value = prices.get(symbol)
        value = qty * cmp_value if cmp_value is not None else None
        pnl = qty * (cmp_value - avg) if cmp_value is not None else None
        if value is not None:
            total_value += value
        if pnl is not None:
            unrealized += pnl
        holding_rows.append(
            {
                "symbol": symbol,
                "quantity": qty,
                "average_price": avg,
                "cmp": cmp_value,
                "value": value,
                "unrealized_pnl": pnl,
            }
        )

    realised = sum(clean_float(item.get("realised_pnl")) or 0.0 for item in positions)
    return {
        "status": "ok",
        "holdings_count": len(holding_rows),
        "positions_count": len(positions),
        "holding_value": total_value,
        "unrealized_pnl": unrealized,
        "realised_pnl": realised,
        "holdings": holding_rows,
        "positions": positions,
    }


def build_live_state(strategy: str | None = None, groww: GrowwClient | None = None) -> dict[str, Any]:
    picks = load_active_recommendations()
    if picks.empty:
        return {"status": "error", "message": "No active recommendation files found"}

    quotes, quote_error = fetch_quotes(picks["symbol"].tolist(), groww)
    enriched = enrich_picks_with_quotes(picks, quotes)
    baskets = strategy_baskets(enriched)
    strategy_names = [row["strategy"] for row in baskets]
    selected = strategy if strategy in strategy_names else strategy_names[0]
    selected_rows = enriched[enriched["strategy"].eq(selected)].copy()
    selected_rows = selected_rows.sort_values(["target_weight", "return_pct", "symbol"], ascending=[False, False, True])

    summaries = load_strategy_summaries()
    summary_rows = summaries.to_dict(orient="records") if not summaries.empty else []
    payload = {
        "status": "ok",
        "generated_at": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(),
        "selected_strategy": selected,
        "strategies": strategy_names,
        "baskets": baskets,
        "picks": selected_rows.where(pd.notna(selected_rows), None).to_dict(orient="records"),
        "all_picks": enriched.where(pd.notna(enriched), None).to_dict(orient="records"),
        "strategy_summary": summary_rows,
        "history": load_strategy_history(selected),
        "broker": broker_snapshot(groww),
        "quote_error": quote_error,
    }
    return json_safe(payload)
