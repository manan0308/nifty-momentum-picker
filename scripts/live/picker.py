"""Build weekly, historical strategy selections from a verified data release or OHLCV CSV."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from .generate_live_signals import (
    add_rule_flags, add_secondary_scores, choose_consensus, fill_to_ten, live_strategy_configs,
)
from validate_universe_rules import compute_features

RELEASE = "20260812T115652.406683Z-cc4c723088b1"
HASHES = {
    "all_market_adjusted.parquet": "6f58f1957278a0172f8cf5cdba624e2d13a058c6f90a117aec69d3e1b23f0ded",
    "nifty500_membership.parquet": "b0492454ce583b8f8886141cd558a39de56c741e90ca950ab63417f3d0b45c89",
    "all_market_ca_risk_events.csv": "786af668978a07107f99a8b5141fc46cfc9c8624eff904002b28e8c444ba0642",
}
BAR_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume"]


def release_data(root, membership=None):
    for file, expected in HASHES.items():
        with (root / file).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"{file} does not match the pinned release")
    if membership is None:
        membership = pd.read_parquet(root / "nifty500_membership.parquet")
    membership = membership[membership.exit_date.fillna("9999") > "2025-08-01"]
    prices = pd.read_parquet(
        root / "all_market_adjusted.parquet", columns=BAR_COLUMNS + ["series"],
        filters=[("date", ">=", pd.Timestamp("2023-01-01"))],
    )
    prices = prices[prices.symbol.isin(membership.symbol) & prices.series.isin(["EQ", "BE", "BZ"])]
    risks = pd.read_csv(root / "all_market_ca_risk_events.csv")
    risks = risks[risks.enforced_by_default]
    return prices, membership, risks


def features(prices, dates, renames=()):
    # Join verified same-security ticker changes for indicators, but keep the
    # symbol that was actually in use on the date shown in the archive.
    identity = prices.symbol.copy()
    for day, old, new in renames:
        if ((prices.symbol.eq(old) & prices.date.ge(day)) |
                (prices.symbol.eq(new) & prices.date.lt(day))).any():
            raise ValueError(f"Overlapping or misdated ticker history for {old}/{new}")
        identity.loc[identity.eq(old)] = new
    frames = []
    for _, group in prices.groupby(identity):
        if len(group) < 260:
            continue
        # Trim by observation count at each signal, even if more bars follow later.
        indicators = compute_features(group).iloc[259:].copy()
        indicators = indicators[indicators.date.isin(dates)]
        indicators["symbol"] = indicators.date.map(group.set_index("date").symbol)
        frames.append(indicators)
    if not frames:
        raise ValueError("A symbol needs at least 260 observations")
    return pd.concat(frames, ignore_index=True)


def candidates(indicators, date, membership, risks):
    today = date.date().isoformat()
    rows = indicators.loc[indicators.date == date].copy()
    total = None
    if membership is not None:
        members = membership[
            (membership.entry_date <= today) & (membership.exit_date.fillna("9999") > today)
        ]
        total = members.symbol.nunique()
        rows = rows[rows.symbol.isin(members.symbol)]
        excluded = risks[(risks.date <= today) & (risks.quarantine_through >= today)]
        rows = rows[~rows.symbol.isin(excluded.symbol)]
    if rows.empty:
        raise ValueError(f"No usable rows for {today}")
    rows["period_id"] = 1
    scores = add_secondary_scores(add_rule_flags(rows, len(rows)))
    return scores, total


def screen(prices, membership=None, risks=None, weeks=53, *, renames=()):
    bars = prices[BAR_COLUMNS].copy()
    bars["date"] = pd.to_datetime(bars.date, format="%Y-%m-%d", errors="raise")
    if bars.empty:
        raise ValueError("No complete scoring dates")
    if bars.isna().any().any() or bars.duplicated(["date", "symbol"]).any():
        raise ValueError("Check missing values or duplicate symbol dates")
    if not bars.symbol.map(lambda v: bool(re.fullmatch(r"[A-Z0-9][A-Z0-9.&_-]{0,29}", str(v)))).all():
        raise ValueError("Use uppercase tickers with letters, digits, dots, dashes, underscores or &")
    bars["symbol"] = bars.symbol.astype(str)
    if ((bars.low <= 0) | (bars.volume < 0)
            | (bars.high < bars[["open", "close"]].max(axis=1))
            | (bars.low > bars[["open", "close"]].min(axis=1))).any():
        raise ValueError("Check high, low and volume values")
    days = bars.date.drop_duplicates().sort_values()
    dates = days.iloc[259:].groupby(days.iloc[259:].dt.to_period("W-FRI")).max().tail(weeks)
    if dates.empty:
        raise ValueError("No complete scoring dates")
    frames = features(bars, dates, renames)
    results = []
    previous, last_close = {}, {}
    for date in dates:
        if not (frames.date == date).any():
            continue
        scores, total = candidates(frames, date, membership, risks)
        rows = scores.set_index("symbol")
        switches = {old: new for day, old, new in renames
                    if results and results[-1]["date"] < day <= date.date().isoformat()}
        if switches:
            previous = {name: [switches.get(s, s) for s in symbols]
                        for name, symbols in previous.items()}
            last_close = {switches.get(s, s): v for s, v in last_close.items()}
        prices_now = rows.close.to_dict()
        changes = {key: 100 * (price / last_close[key] - 1)
                   for key, price in prices_now.items() if key in last_close}
        picks = {}
        for config in live_strategy_configs():
            selected = config.chooser(scores, previous.get(config.name, []), {"last_returns": changes})
            picks[config.name] = fill_to_ten(scores, selected)
        picks.update(choose_consensus(picks))
        cols = ["controlled_score", "xrank_ret_63d_pct", "xrank_ret_126d_pct"]
        chosen = sorted(set().union(*picks.values()))
        results.append({
            "date": date.date().isoformat(),
            "members": total, "covered": len(scores), "passed": int(scores.trend_gate.sum()),
            "baskets": picks,
            **({"renames": switches} if switches else {}),
            "metrics": rows.loc[chosen, cols].round(2).to_dict(orient="index"),
        })
        previous, last_close = picks, prices_now
    if not results:
        raise ValueError("No symbol has 260 bars on a weekly screen date")
    return {"release": RELEASE if membership is not None else None, "weeks": results}


def write_report(report, target):
    data = json.dumps(report, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(f"const ARCHIVE = {data};\n", encoding="utf-8")
    tmp.replace(target)
    print(f"{len(report['weeks'])} weekly screens through {report['weeks'][-1]['date']} -> {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--release", type=Path, help="Directory holding the pinned generation")
    source.add_argument("--csv", type=Path, help="Custom universe of daily OHLCV bars")
    parser.add_argument("--output", type=Path, default=Path("dist/archive.js"))
    args = parser.parse_args()
    if args.release:
        report = screen(*release_data(args.release))
    else:
        report = screen(pd.read_csv(args.csv, dtype={"symbol": str}, keep_default_na=False))
    write_report(report, args.output)


if __name__ == "__main__":
    main()
