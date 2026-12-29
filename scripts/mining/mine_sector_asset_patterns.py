#!/usr/bin/env python3
"""Mine sector and asset-allocation patterns from historical source baskets."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "backtests/observed_calendar_top700/current"
OUT_DIR = BASE_DIR / "sector_asset_mining"
UNIVERSE_PATH = Path(os.environ.get("MOMENTUM_UNIVERSE_CSV", str(PROJECT_ROOT / "data/input/universe.csv")))
TIMELINE_PATH = Path(os.environ.get("MOMENTUM_TIMELINE_XLSX", str(PROJECT_ROOT / "data/input/TGIMO_0005_Timeline.xlsx")))
TRADE_LOG_PATH = PROJECT_ROOT / "data/processed/trade_log_enriched.csv"

SECTOR_OVERRIDES = {
    "63MOONS": "Capital_Markets",
    "ADANIENSOL": "Power",
    "ADFFOODS": "FMCG",
    "AETHER": "Chemicals",
    "AIAENG": "Capgoods",
    "ANANDRATHI": "Capital_Markets",
    "ALEMBICLTD": "Pharma",
    "ANDHRAPAP": "Paper",
    "APTECHT": "IT",
    "ARVIND": "Textiles",
    "ASTERDM": "Healthcare",
    "ASAHIINDIA": "AutoAnc",
    "ASTEC": "Chemicals",
    "ATUL": "Chemicals",
    "AUROPHARMA": "Pharma",
    "AUTOAXLES": "AutoAnc",
    "BAJAJELEC": "ConsDisc",
    "BANKINDIA": "Banks",
    "BBOX": "IT",
    "BEML": "Defense",
    "BFUTILITIE": "Power",
    "BHARATFORG": "AutoAnc",
    "BLISSGVS": "Pharma",
    "CCL": "FMCG",
    "CHALET": "Travel",
    "CHENNPETRO": "Energy",
    "CIGNITITEC": "IT",
    "COROMANDEL": "Chemicals",
    "COSMOFIRST": "Chemicals",
    "CUB": "Banks",
    "CYIENT": "IT",
    "DATAMATICS": "IT",
    "DEEPAKFERT": "Chemicals",
    "DMART": "ConsDisc",
    "EIDPARRY": "Sugar",
    "EPL": "Packaging",
    "FEDERALBNK": "Banks",
    "FIEMIND": "AutoAnc",
    "FORTIS": "Healthcare",
    "GESHIP": "Logistics",
    "GLOBUSSPR": "FMCG",
    "GMBREW": "FMCG",
    "GMRAIRPORT": "Infra",
    "GODAVARIB": "FMCG",
    "GPIL": "Metals",
    "GRANULES": "Pharma",
    "GRASIM": "Conglomerate",
    "GREAVESCOT": "AutoAnc",
    "GRMOVER": "FMCG",
    "GVPIL": "Infra",
    "HINDALCO": "Metals",
    "HGS": "IT",
    "ICIL": "ConsDisc",
    "IDEA": "Telecom",
    "IMFA": "Metals",
    "IPCALAB": "Pharma",
    "IRB": "Infra",
    "JAMNAAUTO": "AutoAnc",
    "JBCHEPHARM": "Pharma",
    "JINDALSTEL": "Metals",
    "JKPAPER": "Paper",
    "JKTYRE": "AutoAnc",
    "KMEW": "Logistics",
    "KARURVYSYA": "Banks",
    "KEC": "Capgoods",
    "KRBL": "FMCG",
    "KSB": "Capgoods",
    "KSCL": "FMCG",
    "KTKBANK": "Banks",
    "LTFOODS": "FMCG",
    "LAURUSLABS": "Pharma",
    "LINDEINDIA": "Chemicals",
    "LUMAXTECH": "AutoAnc",
    "MANAPPURAM": "NBFC",
    "MARKSANS": "Pharma",
    "MASTEK": "IT",
    "MRPL": "Energy",
    "MTARTECH": "Defense",
    "NAVA": "Metals",
    "NATCOPHARM": "Pharma",
    "NCC": "Infra",
    "NYKAA": "ConsDisc",
    "ONGC": "Energy",
    "ORIENTHOT": "Travel",
    "PANACEABIO": "Pharma",
    "POLICYBZR": "Capital_Markets",
    "POKARNA": "BuildingMaterials",
    "POLYCAB": "Capgoods",
    "PRIVISCL": "Chemicals",
    "PRICOLLTD": "AutoAnc",
    "PVRINOX": "Media",
    "RALLIS": "Chemicals",
    "RENUKA": "Sugar",
    "SAGCEM": "Cement",
    "SAILIFE": "Pharma",
    "SARDAEN": "Metals",
    "SBC": "Textiles",
    "SHARDACROP": "Chemicals",
    "SHANTIGEAR": "Capgoods",
    "SHRIRAMFIN": "NBFC",
    "SMSPHARMA": "Pharma",
    "STARPAPER": "Paper",
    "STAR": "Pharma",
    "STERTOOLS": "AutoAnc",
    "SYNGENE": "Healthcare",
    "TAJGVK": "Travel",
    "TANLA": "IT",
    "TATACOMM": "Telecom",
    "TATAINVEST": "Capital_Markets",
    "TCI": "Logistics",
    "TIPSMUSIC": "Media",
    "THANGAMAYL": "ConsDisc",
    "TITAN": "ConsDisc",
    "TORNTPHARM": "Pharma",
    "TRIVENI": "Sugar",
    "UBL": "FMCG",
    "VOLTAMP": "Capgoods",
    "VTL": "Textiles",
    "WELENT": "Infra",
    "WELSPUNLIV": "ConsDisc",
    "WOCKPHARMA": "Pharma",
    "WSTCSTPAPR": "Paper",
    "ZENSARTECH": "IT",
}


def parse_symbols(value: str) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip().upper() for part in str(value).split(",") if part.strip()]


def load_sector_map() -> dict[str, str]:
    universe = pd.read_csv(UNIVERSE_PATH)
    return {
        str(row.ticker).upper().strip(): str(row.sector).strip()
        for row in universe.itertuples(index=False)
        if pd.notna(row.ticker) and pd.notna(row.sector)
    }


def sector_for_symbol(symbol: str, sector_map: dict[str, str]) -> str:
    key = str(symbol).upper().strip()
    sector = sector_map.get(key) or SECTOR_OVERRIDES.get(key)
    if not sector or str(sector).lower() == "nan":
        return "Unknown"
    return str(sector)


def classify_asset(row: pd.Series, sector_map: dict[str, str]) -> tuple[str, str]:
    name = str(row.get("Constituents", row.get("company_name", ""))).upper()
    ticker = str(row.get("ticker", "")).upper().strip()
    symbol = str(row.get("symbol", "")).upper().strip()
    key = symbol if symbol and symbol != "NAN" else ticker
    text = f"{name} {ticker} {symbol}"

    if any(token in text for token in ["LIQUID", "1D RATE", "LIQUIDBEES", "LIQUIDADD"]):
        return "Cash/Liquid", "asset"
    if any(token in text for token in ["GOLD", "GOLDBEES"]):
        return "Gold", "asset"
    if any(token in text for token in ["SILVER", "SILVERBEES"]):
        return "Silver", "asset"
    if any(token in text for token in ["HANG SENG", "HNGSNGBEES"]):
        return "International/HangSeng", "asset"
    if any(token in text for token in ["BANK BEES", "BANKBEES"]):
        return "Bank ETF", "asset"
    if any(token in text for token in ["NIFTY IT", "ITBEES"]):
        return "IT ETF", "asset"
    if "ETF" in text or "BEES" in text:
        return "ETF/Other", "asset"

    sector = sector_for_symbol(key, sector_map)
    if sector == "Unknown" and ticker:
        sector = sector_for_symbol(ticker, sector_map)
    if not sector or str(sector).lower() == "nan":
        return "Unknown", "stock"
    return sector, "stock"


def strategy_sector_exposure(strategy: str, sector_map: dict[str, str]) -> pd.DataFrame:
    path = BASE_DIR / f"persistence_{strategy}_periods.csv"
    if not path.exists():
        path = BASE_DIR / f"{strategy}_periods.csv"
    periods = pd.read_csv(path, parse_dates=["entry_date", "exit_date"])
    rows = []
    for row in periods.itertuples(index=False):
        symbols = parse_symbols(row.symbols)
        weight = 1.0 / len(symbols) if symbols else np.nan
        for symbol in symbols:
            rows.append(
                {
                    "strategy": strategy,
                    "period_id": int(row.period_id),
                    "period_label": row.period_label,
                    "entry_date": row.entry_date,
                    "exit_date": row.exit_date,
                    "symbol": symbol,
                    "bucket": sector_for_symbol(symbol, sector_map),
                    "bucket_type": "stock",
                    "weight": weight,
                }
            )
    return pd.DataFrame(rows)


def summarize_weights(frame: pd.DataFrame, label_cols: list[str]) -> pd.DataFrame:
    return (
        frame.groupby(label_cols + ["bucket", "bucket_type"], dropna=False)["weight"]
        .sum()
        .reset_index()
        .sort_values(label_cols + ["weight"], ascending=[True] * len(label_cols) + [False])
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sector_map = load_sector_map()
    periods = pd.read_csv(BASE_DIR / "period_basket_returns.csv", parse_dates=["entry_date", "exit_date"])
    timeline = pd.read_excel(TIMELINE_PATH, sheet_name="Historical Constituents")
    timeline["Date Range"] = timeline["Date Range"].ffill()
    timeline["period_label"] = timeline["Date Range"].astype(str)
    timeline[["start", "end"]] = timeline["Date Range"].str.split(" to ", expand=True)
    timeline["entry_date"] = pd.to_datetime(timeline["start"])
    timeline["exit_date"] = pd.to_datetime(timeline["end"])

    trade = pd.read_csv(TRADE_LOG_PATH, usecols=["Stock Name", "Ticker"])
    name_to_ticker = {
        str(row["Stock Name"]).strip().lower(): str(row["Ticker"]).upper().strip()
        for _, row in trade.dropna(subset=["Stock Name", "Ticker"]).iterrows()
    }
    timeline["ticker"] = timeline["Constituents"].map(lambda value: name_to_ticker.get(str(value).strip().lower(), ""))
    timeline = timeline.merge(
        periods[
            [
                "period_id",
                "period_label",
                "entry_date",
                "exit_date",
                "actual_selected_weighted_return_pct",
                "all_top700_return_pct",
                "score_top10_return_pct",
                "trend_gate_all_count",
                "universe_size",
            ]
        ],
        on=["period_label"],
        how="left",
        suffixes=("", "_market"),
    )
    actual = timeline.copy()
    overlap = pd.read_csv(BASE_DIR / "actual_selected_overlap.csv", usecols=["period_id", "Constituents", "forward_return_pct"])
    actual = actual.merge(overlap, on=["period_id", "Constituents"], how="left")
    actual["symbol"] = actual["ticker"]
    actual["is_etf_or_cash"] = actual["Constituents"].str.contains("ETF|BeES|Liquid|Gold|Silver|Hang Seng", case=False, na=False)
    actual["weight"] = pd.to_numeric(actual["Weightage"], errors="coerce").fillna(0.0)
    classified = actual.apply(lambda row: classify_asset(row, sector_map), axis=1)
    actual["bucket"] = [item[0] for item in classified]
    actual["bucket_type"] = [item[1] for item in classified]
    actual["year"] = pd.to_datetime(actual["entry_date"]).dt.year
    actual["weighted_forward_contribution"] = actual["weight"] * pd.to_numeric(actual["forward_return_pct"], errors="coerce")

    actual.to_csv(OUT_DIR / "og_constituents_classified.csv", index=False)

    period_exposure = summarize_weights(actual, ["period_id", "period_label", "entry_date", "exit_date"])
    period_exposure.to_csv(OUT_DIR / "og_period_sector_asset_weights.csv", index=False)

    yearly = (
        actual.groupby(["year", "bucket", "bucket_type"])
        .agg(
            avg_weight=("weight", "mean"),
            total_weight=("weight", "sum"),
            periods_present=("period_id", "nunique"),
            contribution_pp=("weighted_forward_contribution", "sum"),
        )
        .reset_index()
        .sort_values(["year", "avg_weight"], ascending=[True, False])
    )
    yearly.to_csv(OUT_DIR / "og_yearly_sector_asset_summary.csv", index=False)

    period_wide = period_exposure.pivot_table(
        index=["period_id", "period_label", "entry_date", "exit_date"],
        columns="bucket",
        values="weight",
        aggfunc="sum",
        fill_value=0.0,
    ).reset_index()
    defensive_cols = [col for col in ["Cash/Liquid", "Gold", "Silver", "International/HangSeng"] if col in period_wide.columns]
    period_wide["defensive_asset_weight"] = period_wide[defensive_cols].sum(axis=1) if defensive_cols else 0.0
    period_wide = period_wide.merge(
        periods[
            [
                "period_id",
                "all_top700_return_pct",
                "score_top10_return_pct",
                "actual_selected_weighted_return_pct",
                "trend_gate_all_count",
                "universe_size",
            ]
        ],
        on="period_id",
        how="left",
    )
    period_wide["trend_gate_breadth_pct"] = period_wide["trend_gate_all_count"] / period_wide["universe_size"] * 100.0
    period_wide.to_csv(OUT_DIR / "og_period_sector_asset_matrix.csv", index=False)

    strategies = [
        "rotate3_score",
        "adaptive_breadth",
        "core6_score_sat4_anti",
        "baseline_score_top10",
        "consensus5_votes_top10",
    ]
    strategy_frames = []
    for strategy in strategies:
        try:
            strategy_frames.append(strategy_sector_exposure(strategy, sector_map))
        except FileNotFoundError:
            continue
    strategy_exposure = pd.concat(strategy_frames, ignore_index=True)
    strategy_exposure["year"] = pd.to_datetime(strategy_exposure["entry_date"]).dt.year
    strategy_exposure.to_csv(OUT_DIR / "strategy_constituents_sector_classified.csv", index=False)
    strategy_period_exposure = summarize_weights(
        strategy_exposure,
        ["strategy", "period_id", "period_label", "entry_date", "exit_date"],
    )
    strategy_period_exposure.to_csv(OUT_DIR / "strategy_period_sector_weights.csv", index=False)

    live_path = BASE_DIR / "live_signal_2026-04-30_all_strategies.csv"
    if live_path.exists():
        live = pd.read_csv(live_path)
        live["rank"] = pd.to_numeric(live["rank"], errors="coerce")
        live = live[live["rank"].notna()].copy()
        live_classified = live.copy()
        live_buckets = live_classified.apply(lambda row: classify_asset(row, sector_map), axis=1)
        live_classified["bucket"] = [item[0] for item in live_buckets]
        live_classified["bucket_type"] = [item[1] for item in live_buckets]
        live_classified["weight"] = live_classified.groupby("strategy")["symbol"].transform(lambda x: 1.0 / len(x))
        live_classified.to_csv(OUT_DIR / "live_signal_2026-04-30_sector_classified.csv", index=False)
        live_summary = summarize_weights(live_classified, ["signal_date", "strategy"])
        live_summary.to_csv(OUT_DIR / "live_signal_2026-04-30_sector_summary.csv", index=False)

    # Focus file for the suspicious 2025-2026 regime.
    focus = period_wide[pd.to_datetime(period_wide["entry_date"]).dt.year.ge(2024)].copy()
    focus_top = []
    for _, row in focus.iterrows():
        exposures = period_exposure[period_exposure["period_id"].eq(row["period_id"])].head(6)
        focus_top.append(
            {
                "period_id": row["period_id"],
                "period_label": row["period_label"],
                "actual_return_pct": row["actual_selected_weighted_return_pct"],
                "score_top10_return_pct": row["score_top10_return_pct"],
                "top700_return_pct": row["all_top700_return_pct"],
                "trend_gate_breadth_pct": row["trend_gate_breadth_pct"],
                "defensive_asset_weight": row["defensive_asset_weight"],
                "top_buckets": "; ".join(f"{r.bucket}:{r.weight:.1%}" for r in exposures.itertuples(index=False)),
            }
        )
    pd.DataFrame(focus_top).to_csv(OUT_DIR / "og_2024_2026_period_regime_summary.csv", index=False)

    print(f"Wrote {OUT_DIR}")
    print("\n2024-2026 OG regimes:")
    print(pd.DataFrame(focus_top).to_string(index=False, max_colwidth=110))
    print("\n2025-2026 average OG weights:")
    view = yearly[yearly["year"].isin([2025, 2026])]
    print(view.groupby("year").head(10).to_string(index=False))


if __name__ == "__main__":
    main()
