import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.live.generate_live_signals import choose_consensus
from scripts.live.picker import RELEASE, screen

ROOT = Path(__file__).resolve().parents[1]


def archive():
    raw = (ROOT / "picker/archive.js").read_text()
    return json.loads(raw.removeprefix("const ARCHIVE = ").rstrip(";\n"))


def test_weekly_archive_has_dated_coverage_and_no_raw_prices():
    report = archive()
    weeks = report["weeks"]
    assert report["release"] == RELEASE
    assert len(weeks) == 53
    assert weeks[0]["date"] == "2025-08-08"
    assert weeks[-1]["date"] == "2026-08-07"
    assert [weeks[-1][key] for key in ["members", "covered", "passed"]] == [500, 476, 257]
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
