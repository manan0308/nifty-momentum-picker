import json
import re
import socket

from scripts.live import demo, generate_live_signals


def test_demo_runs_offline_without_user_data(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("The demo may not access a network or private company map")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(generate_live_signals, "company_map", forbidden)
    target = tmp_path / "public" / "index.html"
    demo.write_demo(target)
    html = target.read_text(encoding="utf-8")
    assert "__SNAPSHOTS__" not in html and "/api/" not in html
    assert "fetch(" not in html and "Simulated data" in html
    assert str(tmp_path) not in html

    data = json.loads(re.search(r"const snapshots = (.+);", html).group(1))
    assert [snap["date"] for snap in data] == ["2025-11-28", "2025-12-26"]
    for snap in data:
        assert len(snap["stocks"]) == demo.UNIVERSE_SIZE
        assert len(snap["strategies"]) == 11
        assert 0 < snap["eligible"] < demo.UNIVERSE_SIZE
        for symbol, info in snap["stocks"].items():
            assert symbol.startswith("SIM")
            assert len(info["prices"]) == 64
        for key, strategy in snap["strategies"].items():
            assert f"{key}: [" in html
            assert 0 < len(set(strategy["picks"])) == len(strategy["picks"]) <= 10
            assert set(strategy["picks"]).issubset(snap["stocks"])
    for key, latest in data[1]["strategies"].items():
        start = set(data[0]["strategies"][key]["picks"])
        assert start - set(latest["picks"]) == set(latest["removed"])
    assert len(data[1]["strategies"]["rotate3_score"]["removed"]) == 3
