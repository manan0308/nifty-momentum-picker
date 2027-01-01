"""Reproduce the public picker from the pinned release, dated constituents and final NSE tapes."""

from __future__ import annotations

import argparse
from datetime import date
from fractions import Fraction
import hashlib
from io import BytesIO
from pathlib import Path
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .picker import BAR_COLUMNS, release_data, screen, write_report

BASE_END = "2026-08-07"
END = "2027-01-01"
# Same interval digest as dataset/nifty500_2026.json in the history repo.
INTERVALS = "569a8cd00a3e82c52f730d8f2d974fb43b36e6ae0595c903759c9b7a575b1e12"
SESSIONS = Path(__file__).with_name("nse_sessions.sha256")
NSE = "https://nsearchives.nseindia.com/content/cm/"
# The pinned generation missed two weekend Budget trading sessions. The
# surrounding official tapes let us verify the adjustment basis of every bar.
BUDGET_SESSIONS = {
    "2025-02-01": ("2025-01-31", "2025-02-03", 533),
    "2026-02-01": ("2026-01-30", "2026-02-02", 567),
}
BUDGET_TAPES = {
    "2025-01-31": "141f77d079ebe9dd0fddc723f2d8431a3e0f87cbdd45f23c218713f78b347d47",
    "2025-02-01": "2b9daf229534409f7aca21e0559938e3a9895e19e06e9aaf8208f467abb0823f",
    "2025-02-03": "726cccb119c122fed2ed9cba2a01b80df3833616c855864878672b0d43dbbebc",
    "2026-01-30": "fc7265e5170ce0d78f0fb47f1988970f1911e1bd4fc7b804a773033fa64edc32",
    "2026-02-01": "7bcafd7d358d5da09a453fd4e5bcbaa0e73c484340619fd3f21aa19718cd6858",
    "2026-02-02": "ad6a185b6f1eaeadbbfed16a355cb60254c15514c23a604f357c487eb2619127",
}
RR = {"BIRET", "BAGMANE", "EMBASSY"}
# Same ISIN before and after each ticker change. HEG is deliberately separate.
RENAMES = (("2026-02-27", "LTIM", "LTM"), ("2026-10-23", "ICICIPRULI", "ICICILIFE"))
# Exchange ex-dates and factors, reviewed against the corporate actions register.
# Adjust prices and quantities, never count a cash dividend as a stock split.
ACTIONS = (
    ("2026-08-24", "TDPOWERSYS", 2),
    ("2026-10-22", "JSWDULUX", 10),
    ("2026-11-04", "CONCORDBIO", 2),
    ("2026-11-30", "TECHM", 2),
    ("2026-12-18", "CHOICEIN", 2),
    ("2026-12-23", "BOSCHLTD", 5 * 4),  # 10 to 2 face value plus 3:1 bonus
)
FIELDS = dict(zip(
    ("TradDt", "TckrSymb", "OpnPric", "HghPric", "LwPric", "ClsPric", "TtlTradgVol"),
    BAR_COLUMNS, strict=True,
))


def load_members(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    fields = ["symbol", "isin", "entry_date", "exit_date", "exit_reason"]
    ordered = frame[fields].sort_values(["symbol", "entry_date"]).fillna("")
    text = "".join(",".join(row) + "\n" for row in ordered.itertuples(index=False, name=None))
    digest = hashlib.sha256(text.encode()).hexdigest()
    if digest != INTERVALS:
        raise ValueError("The dated constituents are not the reviewed December edition")
    return frame


def expected_sessions() -> dict[str, str]:
    pairs = [row.split() for row in SESSIONS.read_text().splitlines()]
    sessions = {date.fromisoformat(file.removesuffix(".csv")).isoformat(): digest
                for digest, file in pairs}
    if len(sessions) != 100 or min(sessions) != "2026-08-10" or max(sessions) != END:
        raise ValueError("Incomplete NSE tape manifest")
    return sessions


def read_tape(day: str, digest: str, cache: Path, download: bool) -> pd.DataFrame:
    file = f"BhavCopy_NSE_CM_0_0_0_{day.replace('-', '')}_F_0000.csv"
    target = cache / f"{day}.zip"
    if target.exists():
        payload = target.read_bytes()
    elif download:
        request = Request(NSE + file + ".zip", headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(request, timeout=30) as response:
            payload = response.read(5_000_001)
        time.sleep(1)
    else:
        raise FileNotFoundError(f"{target} missing. Use --download to fetch final NSE files.")
    if len(payload) > 5_000_000:
        raise ValueError(f"Oversized tape for {day}")
    with ZipFile(BytesIO(payload)) as z:
        if z.namelist() != [file] or z.getinfo(file).file_size > 15_000_000:
            raise ValueError(f"Unexpected tape format for {day}")
        csv = z.read(file)
    if hashlib.sha256(csv).hexdigest() != digest:
        raise ValueError(f"NSE CSV for {day} has changed. Review the revision before publishing.")
    data = pd.read_csv(BytesIO(csv), usecols=list(FIELDS) + ["SctySrs", "ISIN"], keep_default_na=False)
    if set(data.TradDt) != {day}:
        raise ValueError(f"Unexpected exchange date for {day}")
    if not target.exists():
        target.parent.mkdir(exist_ok=True, parents=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(payload)
        tmp.replace(target)
    return data.rename(columns=FIELDS)


def basis_factor(tape: pd.DataFrame, pinned: pd.DataFrame) -> pd.Series:
    """Recover the pinned split/bonus basis by matching the same day's NSE bar."""
    pinned = pinned.loc[tape.index]
    columns = ["open", "high", "low", "close"]
    factor = (tape.close / pinned.close).map(lambda f: float(Fraction(f).limit_denominator(500)))
    if (not (factor > 0).all()
            or not np.allclose(tape[columns].div(factor, axis=0), pinned[columns], atol=1e-9, rtol=1e-12)
            or not np.allclose(tape.volume * factor, pinned.volume, atol=1e-9, rtol=1e-12)):
        raise ValueError("NSE bars do not reconcile with the pinned split/bonus basis")
    return factor


def budget_bars(prices: pd.DataFrame, members: pd.DataFrame, cache: Path, download: bool) -> pd.DataFrame:
    """Fill two missing indicator dates without introducing extra weekly signals."""
    def equities(day: str) -> pd.DataFrame:
        tape = read_tape(day, BUDGET_TAPES[day], cache, download)
        selected = tape.SctySrs.isin(["EQ", "BE", "BZ"]) & tape.symbol.isin(members.symbol)
        return tape[selected].set_index("symbol", verify_integrity=True)

    frames = []
    for day, (previous, following, count) in BUDGET_SESSIONS.items():
        bars = equities(day)
        if prices.date.eq(day).any() or len(bars) != count:
            raise ValueError(f"Unexpected coverage of Budget session {day}")
        factors = []
        for neighbour in (previous, following):
            quote = equities(neighbour)
            # RELINFRA's previous trade was on 27 January, so it has only
            # the following-session anchor. The raw tape identifies the same ISIN.
            missing = set(bars.index) - set(quote.index)
            if missing != ({"RELINFRA"} if neighbour == "2026-01-30" else set()):
                raise ValueError(f"Missing adjustment reference on {neighbour}")
            quote = quote.loc[bars.index.intersection(quote.index)]
            if not quote.ISIN.equals(bars.loc[quote.index, "ISIN"]):
                raise ValueError(f"Security identifier changed around {day}")
            pinned = prices[prices.date.eq(neighbour)].set_index("symbol", verify_integrity=True)
            factors.append(basis_factor(quote, pinned))
        before, after = factors
        if not before.equals(after.loc[before.index]):
            raise ValueError(f"Adjustment basis changed across {day}")
        # Only the unit conversion comes from the neighbours. Each value and
        # volume comes from that session's own final bhavcopy.
        for column in ("open", "high", "low", "close"):
            bars[column] = bars[column] / after
        bars["volume"] = bars.volume * after
        frames.append(bars.reset_index()[BAR_COLUMNS])
    data = pd.concat(frames, ignore_index=True)
    data["date"] = pd.to_datetime(data.date)
    return data


def read_extension(members: pd.DataFrame, cache: Path, download: bool) -> pd.DataFrame:
    universe = set(members.symbol)
    frames = []
    for day, digest in expected_sessions().items():
        tape = read_tape(day, digest, cache, download)
        # Match on both identifier and symbol for every non-dummy member, even
        # RR-series REITs, which stay out of this equity-only score by design.
        active = members[(members.entry_date <= day) & (members.exit_date.fillna("9999") > day)]
        active = active[active.symbol.ne("DUMMYHEG")]
        rows = tape[tape.SctySrs.isin(["EQ", "BE", "BZ", "RR"]) & tape.symbol.isin(active.symbol)]
        if (len(rows) != len(active) or rows.symbol.duplicated().any()
                or set(zip(rows.symbol, rows.ISIN)) != set(zip(active.symbol, active["isin"]))
                or set(rows[rows.SctySrs == "RR"].symbol) != RR.intersection(active.symbol)):
            raise ValueError(f"Unreconciled membership or stock tape for {day}")
        stocks = tape[tape.SctySrs.isin(["EQ", "BE", "BZ"]) & tape.symbol.isin(universe)]
        frames.append(stocks[BAR_COLUMNS])
    result = pd.concat(frames, ignore_index=True)
    result["date"] = pd.to_datetime(result.date)
    for name in BAR_COLUMNS[2:]:
        result[name] = pd.to_numeric(result[name], errors="raise")
    return result


def adjusted(prices: pd.DataFrame, actions=ACTIONS) -> pd.DataFrame:
    bars = prices.copy()
    prices_only = ["open", "high", "low", "close"]
    bars[prices_only + ["volume"]] = bars[prices_only + ["volume"]].astype(float)
    for day, symbol, factor in actions:
        at = bars.symbol.eq(symbol)
        before = at & bars.date.lt(day)
        if not before.any() or not (at & bars.date.eq(day)).any():
            raise ValueError(f"Missing corporate-action boundary for {symbol} on {day}")
        bars.loc[before, prices_only] /= factor
        bars.loc[before, "volume"] *= factor
    return bars


def update(release: Path, membership: Path, cache: Path, download: bool) -> dict:
    members = load_members(membership)
    prices, members, risks = release_data(release, members)
    if prices.date.max() != pd.Timestamp(BASE_END):
        raise ValueError("Check the last date of the base tape")
    restored = budget_bars(prices, members, cache, download)
    extra = read_extension(members, cache, download)
    combined = adjusted(pd.concat([prices[BAR_COLUMNS], restored, extra], ignore_index=True))
    # Neither HEG nor HEGAM gets an inferred split factor for the demerger.
    # The company left the index before 252 post-event sessions elapsed.
    exceptions = pd.DataFrame([dict(symbol=s, date="2026-09-07", quarantine_through=END)
                               for s in ("HEG", "HEGAM")])
    risks = pd.concat([risks, exceptions], ignore_index=True)
    report = screen(combined, members, risks, weeks=74, renames=RENAMES)
    weeks = report["weeks"]
    if (len(weeks) != 74 or weeks[0]["date"] != "2025-08-08" or weeks[-1]["date"] != END
            or any(w["covered"] < 450 for w in weeks)
            or any(w["covered"] > w["members"] for w in weeks)):
        raise ValueError("Unexpected date range or coverage, archive left unchanged")
    report["extension"] = {"through": END, "sessions": len(expected_sessions())}
    report["restored_sessions"] = list(BUDGET_SESSIONS)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--membership", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/cache/nse"))
    parser.add_argument("--download", action="store_true", help="Fetch missing ZIPs from NSE")
    parser.add_argument("--output", type=Path, default=Path("dist/archive.js"))
    args = parser.parse_args()
    write_report(update(args.release, args.membership, args.cache, args.download), args.output)


if __name__ == "__main__":
    main()
