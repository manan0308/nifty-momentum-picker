import json
from pathlib import Path

import pytest

from scripts.live.performance import START_CAPITAL, schedule, replay, summary, weekly

ROOT = Path(__file__).resolve().parents[1]


def test_trades_never_use_current_or_future_picks():
    signals = {"2026-07-24": {}, "2026-07-31": {}, "2026-08-07": {}}
    dates = ["2026-07-31", "2026-08-03", "2026-08-04", "2026-08-07"]
    assert schedule(dates, signals) == {dates[0]: "2026-07-24", dates[1]: "2026-07-31"}
    with pytest.raises(ValueError, match="prior screen"):
        schedule(["2026-07-24", "2026-07-31"], signals)


def test_entry_and_exit_costs_unfilled_slots_and_split():
    days = ["2026-01-01", "2026-01-02"]
    signals = {"2025-12-26": {"test": ["MCX"]}}
    quotes = {days[0]: {"MCX": 100}, days[1]: {"MCX": 20}}
    trades = []
    def fee(value, side):
        trades.append((side, value))
        return 10
    path, fees = replay(days, schedule(days, signals), signals, "test", quotes, fee)
    assert path == pytest.approx([START_CAPITAL-10, START_CAPITAL-20])
    assert fees == 20
    assert trades == [("buy", 50_000), ("sell", 49_999)]
    del quotes[days[1]]["MCX"]
    with pytest.raises(ValueError, match="Missing held"):
        replay(days, schedule(days, signals), signals, "test", quotes)


def test_drawdown_starts_from_cash_and_tracks_the_daily_peak():
    out = summary(["a", "b", "c", "d"], [480000, 600000, 450000, 550000])
    assert (out["peak"], out["low"], out["drawdown"], out["net"]) == ("b", "c", -25, 10)
    assert summary(["a", "b"], [490000, 500000])["drawdown"] == -2


@pytest.mark.parametrize("months,closes,wins,first,idx,net", [
    ("6", 128, 1, "2026-06-25", 2.16968499, 6.17965416),
    ("12", 248, 8, "2025-12-26", -1.23988114, 14.47261658),
])
def test_archive_results(months, closes, wins, first, idx, net):
    signals = weekly()
    text = (ROOT / "picker/performance.js").read_text()
    report = json.loads(text.removeprefix("const PERFORMANCE = ").removesuffix(";\n"))
    window = report["windows"][months]
    dates, rows = window["dates"], window["rows"]
    assert len(dates) == closes and dates == sorted(set(dates))
    assert dates[-1] == "2027-01-01" and window["firstSignal"] == first
    assert "2026-11-08" in dates and ("2026-02-01" in dates) == (months == "12")
    assert len(rows) == 11 and {r["strategy"] for r in rows} == set(signals[dates[-1]])
    assert [r["rank"] for r in rows] == [1, 2, 2, 4, 4, 4, 7, 8, 9, 10, 11]
    assert [r["net"] for r in rows] == sorted((r["net"] for r in rows), reverse=True)
    assert rows[0]["strategy"] == "winner_trail_10_cap2" and rows[0]["net"] == net
    assert window["benchmark"]["net"] == pytest.approx(idx)
    assert sum(r["excess"] > 0 for r in rows) == wins
    for r in rows + [window["benchmark"]]:
        derived = summary(dates, r["nav"])
        assert derived["drawdown"] == pytest.approx(r["drawdown"], abs=0.00001)
        assert derived["net"] == pytest.approx(r["net"], abs=0.00001)
        assert (derived["peak"], derived["low"]) == (r["peak"], r["low"])
        if "strategy" in r:
            assert r["excess"] == pytest.approx(r["net"]-window["benchmark"]["net"])
            assert r["gross"] > r["net"] and r["cost"] > 0
