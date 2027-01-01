import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from scripts.live.generate_live_signals import choose_consensus
from scripts.live.picker import RELEASE, screen
from scripts.live.refresh_picker import (
    ACTIONS, BUDGET_SESSIONS, BUDGET_TAPES, adjusted, budget_bars, expected_sessions, read_tape,
)

ROOT = Path(__file__).resolve().parents[1]


def archive():
    raw = (ROOT / "picker/archive.js").read_text()
    return json.loads(raw.removeprefix("const ARCHIVE = ").rstrip(";\n"))


def test_weekly_archive_has_dated_coverage_and_no_raw_prices():
    report = archive()
    weeks = report["weeks"]
    assert report["release"] == RELEASE
    assert report["extension"] == {"through": "2027-01-01", "sessions": 100}
    assert report["restored_sessions"] == ["2025-02-01", "2026-02-01"]
    assert len(weeks) == 74
    assert weeks[0]["date"] == "2025-08-08"
    assert weeks[-2]["date"] == "2026-12-24"
    assert weeks[-1]["date"] == "2027-01-01"
    assert [weeks[-1][key] for key in ["members", "covered", "passed"]] == [500, 487, 153]
    assert [week["date"] for week in weeks] == sorted(set(week["date"] for week in weeks))
    for week in weeks:
        assert 0 < week["passed"] <= week["covered"] <= week["members"]
        assert len(week["baskets"]) == 11
        for selections in week["baskets"].values():
            assert len(set(selections)) == len(selections) <= 10
            for name in selections:
                info = week["metrics"][name]
                assert set(info) == {"controlled_score", "xrank_ret_63d_pct", "xrank_ret_126d_pct"}
                assert 0 < info["xrank_ret_126d_pct"] <= 100
                assert 0 < info["xrank_ret_63d_pct"] <= 100


def test_consensus_recomputes_from_archived_component_baskets():
    for week in archive()["weeks"]:
        for name, selection in choose_consensus(week["baskets"]).items():
            assert week["baskets"][name] == selection


def test_renames_and_demerger_exclusions():
    weeks = archive()["weeks"]
    assert {w["date"]: w["renames"] for w in weeks if "renames" in w} == {
        "2026-02-27": {"LTIM": "LTM"},
        "2026-10-23": {"ICICIPRULI": "ICICILIFE"},
    }
    for week in weeks:
        if week["date"] >= "2026-09-07":
            assert not {"HEG", "HEGAM", "DUMMYHEG"} & week["metrics"].keys()


def test_bosch_split_and_bonus_adjust_pre_event_bars_only():
    prices = pd.DataFrame({
        "date": pd.to_datetime(["2026-12-22", "2026-12-23"]),
        "symbol": ["BOSCHLTD", "BOSCHLTD"],
        "volume": [100, 2000],
        **{key: [2000, 100] for key in ["open", "high", "low", "close"]},
    })
    bars = adjusted(prices, [a for a in ACTIONS if a[1] == "BOSCHLTD"])
    assert bars.close.tolist() == [100, 100]
    assert bars.volume.tolist() == [2000, 2000]
    assert (bars.close * bars.volume).equals((prices.close * prices.volume).astype(float))
    with pytest.raises(ValueError, match="Missing corporate-action boundary"):
        adjusted(prices.iloc[:1], [a for a in ACTIONS if a[1] == "BOSCHLTD"])


def test_session_manifest_and_bad_tape(tmp_path):
    sessions = expected_sessions()
    assert len(sessions) == 100 and "2026-11-08" in sessions
    assert "2026-12-25" not in sessions
    with ZipFile(tmp_path / "2027-01-01.zip", "w") as z:
        z.writestr("BhavCopy_NSE_CM_0_0_0_20270101_F_0000.csv", "unexpected revision")
    with pytest.raises(ValueError, match="has changed"):
        read_tape("2027-01-01", sessions["2027-01-01"], tmp_path, False)


def test_budget_sessions_feed_indicators_without_becoming_weekly_signals():
    weeks = {w["date"]: w for w in archive()["weeks"]}
    assert set(BUDGET_SESSIONS).isdisjoint(weeks)
    assert set(BUDGET_TAPES) == {d for day, (prev, nxt, _) in BUDGET_SESSIONS.items()
                                  for d in [prev, day, nxt]}
    assert weeks["2025-12-26"]["baskets"]["winner_trail_10_cap2"] == [
        "IIFL", "ABCAPITAL", "RBLBANK", "BANKINDIA", "USHAMART",
        "ADANIPOWER", "CCL", "ECLERX", "ASAHIINDIA", "3MINDIA",
    ]
    assert weeks["2026-06-25"]["baskets"]["winner_trail_10_cap2"] == [
        "LLOYDSME", "BANDHANBNK", "GMDCLTD", "MAHABANK", "ANGELONE",
        "ELGIEQUIP", "AUROPHARMA", "JINDALSAW", "SCI", "DEEPAKFERT",
    ]


def test_budget_session_restores_own_prices_and_rejects_basis_changes(monkeypatch, tmp_path):
    import scripts.live.refresh_picker as refresh

    before, day, after = "2025-01-31", "2025-02-01", "2025-02-03"
    monkeypatch.setattr(refresh, "BUDGET_SESSIONS", {day: (before, after, 1)})
    quotes = {}
    for dt, close in [(before, 100), (day, 112), (after, 114)]:
        quotes[dt] = pd.DataFrame([dict(date=dt, symbol="ABC", ISIN="ISIN1", SctySrs="EQ",
                                       open=close - 2, high=close + 2, low=close - 4,
                                       close=close, volume=900)])
    monkeypatch.setattr(refresh, "read_tape", lambda dt, *_: quotes[dt])
    pinned = pd.concat([quotes[before], quotes[after]], ignore_index=True)
    pinned["date"] = pd.to_datetime(pinned.date)
    cols = ["open", "high", "low", "close"]
    pinned[cols] = pinned[cols] / 2
    pinned["volume"] *= 2
    members = pd.DataFrame({"symbol": ["ABC"]})
    filled = budget_bars(pinned, members, tmp_path, False)
    assert filled.date.tolist() == [pd.Timestamp(day)]
    assert filled[cols + ["volume"]].values.tolist() == [[55, 57, 54, 56, 1800]]
    quotes[after].loc[0, "ISIN"] = "ISIN2"
    with pytest.raises(ValueError, match="identifier changed"):
        budget_bars(pinned, members, tmp_path, False)
    quotes[after].loc[0, "ISIN"] = "ISIN1"
    pinned.loc[1, "volume"] += 1
    with pytest.raises(ValueError, match="do not reconcile"):
        budget_bars(pinned, members, tmp_path, False)
    pinned.loc[1, cols] *= 2
    pinned.loc[1, "volume"] = 900
    with pytest.raises(ValueError, match="basis changed"):
        budget_bars(pinned, members, tmp_path, False)


def test_empty_file_fails_cleanly():
    with pytest.raises(ValueError, match="No complete scoring dates"):
        screen(pd.DataFrame(columns=["date", "symbol", "open", "high", "low", "close", "volume"]))


def test_custom_file_matches_browser_when_available(tmp_path):
    """Optionally check parity using a real user-supplied price file, never bundled here."""
    import os
    import shutil
    import subprocess

    path = os.environ.get("PICKER_OHLCV_CSV")
    node = shutil.which("node")
    if not path or not node:
        pytest.skip("Set PICKER_OHLCV_CSV and install Node to compare live OHLCV inputs")
    reference = screen(pd.read_csv(path, dtype={"symbol": str}, keep_default_na=False))
    program = tmp_path / "compare.cjs"
    program.write_text(
        (ROOT / "picker/engine.js").read_text()
        + '\nconst input = require("node:fs").readFileSync(process.argv[2], "utf8");'
        + '\nprocess.stdout.write(JSON.stringify(screenCSV(input)));\n'
    )
    browser = json.loads(subprocess.check_output([node, str(program), path], timeout=120))
    assert len(reference["weeks"]) == len(browser["weeks"])
    for expected, actual in zip(reference["weeks"], browser["weeks"]):
        for field in ["date", "covered", "passed", "baskets"]:
            assert expected[field] == actual[field]
        for symbol, stats in expected["metrics"].items():
            for label, value in stats.items():
                assert actual["metrics"][symbol][label] == pytest.approx(value, abs=0.00501)
