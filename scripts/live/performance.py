"""Build after-cost returns of the 11 archived weekly baskets from daily NSE files.

The archive determines the selections. No return or price from the measurement
window is allowed to change them. Output contains derived portfolios only.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import csv
from datetime import date
import hashlib
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .refresh_picker import ACTIONS, RENAMES, NSE, END
from run_pit2014_strict_strategies import START_CAPITAL, SLOTS, groww_delivery_cost

ROOT = Path(__file__).resolve().parents[2]
WEEKLY_SHA = "b143aa06e721601710d4318c71697851046864620f2b2403c5e8a30bca11f481"
PERIODS = {6: "2026-07-01", 12: "2026-01-01"}
ALIAS = {old: new for _, old, new in RENAMES}
# Factors agree with the split- and bonus-adjusted base release. Later events
# use the same audited schedule as the archive extension. No dividend credit.
EVENTS = (
    ("2026-01-02", "MCX", 5), ("2026-01-13", "AIIL", 5),
    ("2026-01-14", "KOTAKBANK", 5), ("2026-02-26", "ANGELONE", 10),
    ("2026-03-13", "ECLERX", 2), ("2026-06-03", "ANANDRATHI", 2),
    ("2026-06-04", "TRENT", 3/2), ("2026-06-12", "CUB", 4/3),
    ("2026-06-17", "BRIGADE", 4/3), ("2026-06-24", "ZFCVINDIA", 6),
    *ACTIONS,
)
SPLITS = {(d, s): factor for d, s, factor in EVENTS}


def check(ok: bool, message: str):
    if not ok:
        raise ValueError(message)


def weekly():
    raw = (ROOT / "picker/archive.js").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == WEEKLY_SHA, "Review changed archive before regenerating results")
    data = json.loads(raw.decode().removeprefix("const ARCHIVE = ").removesuffix(";\n"))
    weeks = data["weeks"]
    signals = {w["date"]: w["baskets"] for w in weeks}
    check(len(signals) == 74 and list(signals) == sorted(signals) and weeks[-1]["date"] == END,
          "Unexpected weekly archive")
    keys = set(weeks[-1]["baskets"])
    check(len(keys) == 11 and all(set(s) == keys for s in signals.values()), "Unexpected strategy set")
    return signals


def load_report(cache, when, kind, digest, download):
    day = date.fromisoformat(when)
    stem = f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv"
    url = (NSE + stem + ".zip" if kind == "zip" else
           f"https://nsearchives.nseindia.com/content/indices/ind_close_all_{day:%d%m%Y}.csv")
    dest = cache / f"{when}.{kind}"
    if dest.exists():
        raw = dest.read_bytes()
    else:
        check(download, f"Missing {dest}. Use --download or supply the NSE report")
        with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=40) as response:
            raw = response.read(5_000_001)
        time.sleep(1)
    check(len(raw) <= 5_000_000, "Oversized NSE report")
    content = raw
    if kind == "zip":
        with ZipFile(BytesIO(raw)) as z:
            check(z.namelist() == [stem] and z.getinfo(stem).file_size < 15_000_000, f"Invalid tape {when}")
            content = z.read(stem)
    check(hashlib.sha256(content).hexdigest() == digest, f"Changed {kind} report on {when}")
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(raw)
    return csv.DictReader(StringIO(content.decode("utf-8-sig")))


def exchange(cache, download, signals):
    pairs = [row.split() for row in Path(__file__).with_name("returns.sha256").read_text().splitlines()]
    days = [d for d, _, _ in pairs]
    check(len(days) == 248 and days == sorted(set(days)) and days[0] == PERIODS[12]
          and days[-1] == END and days[-128] == PERIODS[6], "Incomplete NSE calendar")
    check(all(d in days for d in signals if d >= days[0]), "Screen outside trading calendar")
    used = {s for t, baskets in signals.items() if "2025-12-26" <= t < END
            for basket in baskets.values() for s in basket}
    prices, index = {}, {}
    for day, eq_hash, idx_hash in pairs:
        quote = {}
        for r in load_report(cache, day, "zip", eq_hash, download):
            check(r["TradDt"] == day, f"Wrong equity date {day}")
            name = r["TckrSymb"]
            if name not in used or r["SctySrs"] not in {"EQ", "BE", "BZ"}:
                continue
            code = ALIAS.get(name, name)
            check(code not in quote, f"Duplicate equity {day} {code}")
            if int(r["TtlTradgVol"]) > 0:
                quote[code] = float(r["ClsPric"])
        prices[day] = quote
        rows = [r for r in load_report(cache, day, "csv", idx_hash, download) if r["Index Name"] == "Nifty 500"]
        check(len(rows) == 1 and rows[0]["Index Date"] == date.fromisoformat(day).strftime("%d-%m-%Y"),
              f"Missing or misdated index {day}")
        level = float(rows[0]["Closing Index Value"])
        check(math.isfinite(level) and level > 0, "Invalid benchmark close")
        if index:
            check(abs(level - previous - float(rows[0]["Points Change"])) < .010001, f"Index gap {day}")
        previous = index[day] = level
    return prices, index


def schedule(days, signals):
    keys = sorted(signals)
    changes = {}
    last = None
    # Initial purchase at the first close uses the last known completed basket.
    # A signal on the last trading date is never eligible within its own window.
    for day in days[:-1]:
        pos = bisect_left(keys, day)
        check(pos > 0, "A prior screen is required on the entry date")
        signal = keys[pos - 1]
        if signal != last:
            changes[day] = signal
            last = signal
    return changes


def replay(days, changes, signals, strategy, prices, fee=groww_delivery_cost):
    units, cash = {}, START_CAPITAL
    ledger, costs = [], []
    for day in days:
        quotes = prices[day]
        exiting = day == days[-1]
        basket = [] if exiting or day not in changes else [
            ALIAS.get(s, s) for s in signals[changes[day]][strategy]
        ]
        check(len(basket) == len(set(basket)) <= SLOTS, "Invalid basket")
        for symbol in set(units).union(basket):
            v = quotes.get(symbol, 0)
            check(math.isfinite(v) and v > 0, f"Missing held or traded price for {symbol} on {day}")
        holdings = {s: q * SPLITS.get((day, s), 1) for s, q in units.items()}
        values = {s: q * quotes[s] for s, q in holdings.items()}
        units = holdings
        nav = cash + math.fsum(values.values())
        expense = 0.0
        if day in changes or exiting:
            # Use the strict study's cost convention: quote the change to the
            # pre-cost target, then fund ten equal sleeves from the remaining NAV.
            delta = [(nav / SLOTS if s in basket else 0) - values.get(s, 0)
                     for s in sorted(set(values).union(basket))]
            expense = math.fsum(fee(abs(v), "buy" if v > 0 else "sell") for v in delta)
            nav -= expense
            units = {s: nav / SLOTS / quotes[s] for s in basket}
            cash = nav * (SLOTS - len(units)) / SLOTS
        check(math.isfinite(nav) and nav > 0, "Invalid portfolio value")
        ledger.append(nav)
        costs.append(expense)
    return ledger, math.fsum(costs)


def summary(days, path):
    peak, peak_day = START_CAPITAL, days[0]
    worst, high, low = 0.0, days[0], days[0]
    for day, value in zip(days, path, strict=True):
        if value > peak:
            peak, peak_day = value, day
        drawdown = 100 * (value / peak - 1)
        if drawdown < worst:
            worst, high, low = drawdown, peak_day, day
    return dict(net=round(100 * (path[-1] / START_CAPITAL - 1), 8),
                drawdown=round(worst, 8), peak=high, low=low,
                nav=[round(v, 2) for v in path])


def build(prices, index, signals):
    windows = {}
    for months, since in PERIODS.items():
        days = [d for d in index if d >= since]
        changes = schedule(days, signals)
        benchmark = summary(days, [START_CAPITAL * index[d] / index[since] for d in days])
        results = []
        for key in signals[END]:
            net, costs = replay(days, changes, signals, key, prices)
            gross, _ = replay(days, changes, signals, key, prices, fee=lambda value, side: 0.0)
            metrics = summary(days, net)
            results.append(dict(strategy=key, **metrics, gross=round(100 * (gross[-1] / START_CAPITAL - 1), 8),
                                cost=round(costs, 2), excess=round(metrics["net"] - benchmark["net"], 8)))
        results.sort(key=lambda x: -x["net"])
        for i, row in enumerate(results):
            row["rank"] = i+1 if not i or row["net"] != results[i-1]["net"] else results[i-1]["rank"]
        windows[months] = dict(dates=days, benchmark=benchmark, rows=results,
                               firstSignal=changes[since], purchases=len(changes))
    return dict(capital=START_CAPITAL, through=END, windows=windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    signals = weekly()
    reports, levels = exchange(args.cache, args.download, signals)
    published = build(reports, levels, signals)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(published, separators=(",", ":"), allow_nan=False)
    args.output.write_text("const PERFORMANCE = " + text + ";\n")
    for months, window in published["windows"].items():
        print(months, "months", len(window["dates"]), "closes", window["purchases"], "basket dates")
        for row in window["rows"]:
            print(row["rank"], row["strategy"], row["net"], row["excess"], row["drawdown"], row["cost"])
