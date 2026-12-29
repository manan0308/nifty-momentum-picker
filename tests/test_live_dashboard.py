from __future__ import annotations

import importlib
import json
import sys
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from typing import Any
from urllib.error import HTTPError
from urllib.request import urlopen

import pandas as pd
import pytest

from scripts.live import groww_client
from scripts.live.groww_client import GrowwClient, chunked
from scripts.live import live_portfolio
from scripts.live.journal import connect, journal_summary, record_live_state
from scripts.live.live_portfolio import (
    START_CAPITAL,
    build_live_state,
    enrich_picks_with_quotes,
    load_active_recommendations,
    strategy_baskets,
    Quote,
)


def sample_live_state(selected_strategy: str = "rotate3_score") -> dict[str, Any]:
    return {
        "status": "ok",
        "generated_at": "2026-05-06T10:00:00+05:30",
        "selected_strategy": selected_strategy,
        "strategies": ["rotate3_score", "asset_overlay_rotate3"],
        "baskets": [
            {
                "strategy": selected_strategy,
                "signal_date": "2026-05-05",
                "positions": 2,
                "buy_count": 1,
                "known_price_weight": 1.0,
                "missing_price_weight": 0.0,
                "basket_return_pct": 3.0,
                "basket_pnl_rs_on_5l": 15_000.0,
            }
        ],
        "picks": [
            {
                "signal_date": "2026-05-05T00:00:00",
                "strategy": selected_strategy,
                "symbol": "AAA",
                "company_name": "AAA Ltd",
                "kind": "stock",
                "sector": "Industrials",
                "target_weight": 0.5,
                "action": "BUY",
                "recommendation_price": 100.0,
                "cmp": 106.0,
                "quote_source": "test_ltp",
                "quote_as_of": "2026-05-06",
                "return_pct": 6.0,
            },
            {
                "signal_date": "2026-05-05T00:00:00",
                "strategy": selected_strategy,
                "symbol": "BBB",
                "company_name": "BBB Ltd",
                "kind": "stock",
                "sector": "Financials",
                "target_weight": 0.5,
                "action": "HOLD",
                "recommendation_price": 100.0,
                "cmp": 100.0,
                "quote_source": "test_ltp",
                "quote_as_of": "2026-05-06",
                "return_pct": 0.0,
            },
        ],
        "all_picks": [
            {
                "signal_date": "2026-05-05T00:00:00",
                "strategy": selected_strategy,
                "symbol": "AAA",
                "action": "BUY",
                "kind": "stock",
                "sector": "Industrials",
                "target_weight": 0.5,
                "recommendation_price": 100.0,
                "cmp": 106.0,
                "return_pct": 6.0,
                "quote_source": "test_ltp",
                "quote_as_of": "2026-05-06",
            },
            {
                "signal_date": "2026-05-05T00:00:00",
                "strategy": selected_strategy,
                "symbol": "BBB",
                "action": "HOLD",
                "kind": "stock",
                "sector": "Financials",
                "target_weight": 0.5,
                "recommendation_price": 100.0,
                "cmp": 100.0,
                "return_pct": 0.0,
                "quote_source": "test_ltp",
                "quote_as_of": "2026-05-06",
            },
        ],
        "strategy_summary": [],
        "history": {"curve": [], "recent_rebalances": [], "model_pnl_proxy_rs": 15_000.0},
        "broker": {"status": "not_configured", "message": "Groww access token not configured"},
        "quote_error": None,
    }


@contextmanager
def running_handler(handler_cls: type[Any]):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def read_url(url: str) -> tuple[int, dict[str, str], bytes]:
    try:
        with urlopen(url, timeout=5) as response:
            return response.status, dict(response.headers), response.read()
    except HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


@pytest.fixture()
def live_server_module(monkeypatch: pytest.MonkeyPatch):
    class FakeGrowwClient:
        configured = False

        def __init__(self, *args: object, **kwargs: object) -> None:
            self.configured = False

    monkeypatch.setattr(groww_client, "GrowwClient", FakeGrowwClient)
    sys.modules.pop("scripts.live.server", None)
    module = importlib.import_module("scripts.live.server")
    module.Handler.client = FakeGrowwClient()
    try:
        yield module
    finally:
        sys.modules.pop("scripts.live.server", None)


def test_chunked_respects_groww_ltp_batch_shape() -> None:
    values = [str(i) for i in range(101)]
    groups = chunked(values, 50)
    assert [len(group) for group in groups] == [50, 50, 1]


def test_groww_client_refreshes_access_token_on_http_401(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(groww_client, "read_api_key", lambda: "api-key")
    monkeypatch.setattr(groww_client, "read_totp_secret", lambda: "totp-secret")
    client = GrowwClient(token="stale-token")
    monkeypatch.setattr(client, "generate_access_token", lambda api_key, totp_secret: "fresh-token")
    calls: list[str] = []

    class Response:
        def __init__(self, status_code: int, body: dict[str, object], text: str = "") -> None:
            self.status_code = status_code
            self._body = body
            self.text = text

        def json(self) -> dict[str, object]:
            return self._body

    def fake_get(*args: object, **kwargs: object) -> Response:
        calls.append(kwargs["headers"]["Authorization"])  # type: ignore[index]
        if len(calls) == 1:
            return Response(401, {}, "expired")
        return Response(200, {"status": "SUCCESS", "payload": {"NSE_AAA": 123.0}})

    monkeypatch.setattr(groww_client.requests, "get", fake_get)
    assert client._get("/live-data/ltp") == {"NSE_AAA": 123.0}
    assert calls == ["Bearer stale-token", "Bearer fresh-token"]


def test_groww_client_refreshes_access_token_on_json_401(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(groww_client, "read_api_key", lambda: "api-key")
    monkeypatch.setattr(groww_client, "read_totp_secret", lambda: "totp-secret")
    client = GrowwClient(token="stale-token")
    monkeypatch.setattr(client, "generate_access_token", lambda api_key, totp_secret: "fresh-token")
    calls: list[str] = []

    class Response:
        status_code = 200
        text = ""

        def __init__(self, body: dict[str, object]) -> None:
            self._body = body

        def json(self) -> dict[str, object]:
            return self._body

    def fake_get(*args: object, **kwargs: object) -> Response:
        calls.append(kwargs["headers"]["Authorization"])  # type: ignore[index]
        if len(calls) == 1:
            return Response({"status": "FAILURE", "errorCode": 401})
        return Response({"status": "SUCCESS", "payload": {"NSE_AAA": 123.0}})

    monkeypatch.setattr(groww_client.requests, "get", fake_get)
    assert client._get("/live-data/ltp") == {"NSE_AAA": 123.0}
    assert calls == ["Bearer stale-token", "Bearer fresh-token"]


def test_groww_client_can_be_disabled_for_offline_e2e(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOMENTUM_DISABLE_GROWW", "1")
    monkeypatch.setenv("GROWW_ACCESS_TOKEN", "would-not-be-used")
    assert GrowwClient().configured is False


def test_active_recommendations_have_core_live_columns(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_dir = tmp_path / "backtests" / "observed_calendar_top700" / "current"
    overlay_dir = base_dir / "sector_asset_overlay"
    reports_dir = tmp_path / "reports"
    base_dir.mkdir(parents=True)
    overlay_dir.mkdir(parents=True)
    reports_dir.mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "signal_date": "2026-05-05",
                "strategy": "rotate3_score",
                "symbol": "AAA",
                "company_name": "AAA Ltd",
                "action": "BUY",
                "rank": 1,
                "signal_close": 100.0,
            },
            {
                "signal_date": "2026-05-05",
                "strategy": "rotate3_score",
                "symbol": "BBB",
                "company_name": "BBB Ltd",
                "action": "BUY",
                "rank": 2,
                "signal_close": 200.0,
            },
        ]
    ).to_csv(base_dir / "live_signal_2026-05-05_all_strategies.csv", index=False)
    pd.DataFrame(
        [
            {
                "signal_date": "2026-05-05",
                "strategy": "asset_overlay_rotate3",
                "symbol": "LIQUIDBEES",
                "company_name": "LIQUIDBEES",
                "kind": "asset",
                "sector": "Asset",
                "target_weight": 1.0,
                "action": "HOLD",
                "signal_close": 1000.0,
            }
        ]
    ).to_csv(overlay_dir / "sector_asset_overlay_live_2026-05-05.csv", index=False)

    monkeypatch.setattr(live_portfolio, "BASE_DIR", base_dir)
    monkeypatch.setattr(live_portfolio, "OVERLAY_DIR", overlay_dir)
    monkeypatch.setattr(live_portfolio, "REPORTS_DIR", reports_dir)

    picks = load_active_recommendations()
    assert not picks.empty
    required = {"signal_date", "strategy", "symbol", "target_weight", "recommendation_price", "action"}
    assert required.issubset(picks.columns)
    assert {"rotate3_score", "asset_overlay_rotate3"}.issubset(set(picks["strategy"]))
    assert picks[picks["strategy"].eq("rotate3_score")]["target_weight"].sum() == pytest.approx(1.0)


def test_strategy_basket_return_uses_weights_without_renormalizing_cash() -> None:
    picks = pd.DataFrame(
        [
            {
                "signal_date": pd.Timestamp("2026-04-30"),
                "strategy": "demo",
                "symbol": "AAA",
                "company_name": "AAA",
                "kind": "stock",
                "sector": "",
                "target_weight": 0.5,
                "action": "BUY",
                "recommendation_price": 100.0,
                "controlled_score": None,
                "ret_63d_pct": None,
                "ret_126d_pct": None,
                "source_file": "",
            },
            {
                "signal_date": pd.Timestamp("2026-04-30"),
                "strategy": "demo",
                "symbol": "CASH",
                "company_name": "CASH",
                "kind": "asset",
                "sector": "",
                "target_weight": 0.5,
                "action": "HOLD",
                "recommendation_price": 100.0,
                "controlled_score": None,
                "ret_63d_pct": None,
                "ret_126d_pct": None,
                "source_file": "",
            },
        ]
    )
    quotes = {"AAA": Quote("AAA", 110.0, "test"), "CASH": Quote("CASH", None, "missing")}
    enriched = enrich_picks_with_quotes(picks, quotes)
    basket = strategy_baskets(enriched)[0]
    assert basket["basket_return_pct"] == pytest.approx(5.0)
    assert basket["basket_pnl_rs_on_5l"] == pytest.approx(START_CAPITAL * 0.05)
    assert basket["known_price_weight"] == 0.5


def test_build_live_state_without_broker_credentials_is_json_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    picks = pd.DataFrame(
        [
            {
                "signal_date": pd.Timestamp("2026-05-05"),
                "strategy": "rotate3_score",
                "symbol": "AAA",
                "company_name": "AAA Ltd",
                "kind": "stock",
                "sector": "Industrials",
                "target_weight": 0.5,
                "action": "BUY",
                "recommendation_price": 100.0,
                "controlled_score": None,
                "ret_63d_pct": None,
                "ret_126d_pct": None,
                "source_file": "unit.csv",
            },
            {
                "signal_date": pd.Timestamp("2026-05-05"),
                "strategy": "rotate3_score",
                "symbol": "BBB",
                "company_name": "BBB Ltd",
                "kind": "stock",
                "sector": "Financials",
                "target_weight": 0.5,
                "action": "HOLD",
                "recommendation_price": 200.0,
                "controlled_score": None,
                "ret_63d_pct": None,
                "ret_126d_pct": None,
                "source_file": "unit.csv",
            },
            {
                "signal_date": pd.Timestamp("2026-05-05"),
                "strategy": "asset_overlay_rotate3",
                "symbol": "CCC",
                "company_name": "CCC Ltd",
                "kind": "stock",
                "sector": "Technology",
                "target_weight": 1.0,
                "action": "BUY",
                "recommendation_price": 100.0,
                "controlled_score": None,
                "ret_63d_pct": None,
                "ret_126d_pct": None,
                "source_file": "unit.csv",
            },
        ]
    )
    quotes = {
        "AAA": Quote("AAA", 110.0, "unit_ltp", "2026-05-06"),
        "BBB": Quote("BBB", None, "missing", error="not found"),
        "CCC": Quote("CCC", 95.0, "unit_ltp", "2026-05-06"),
    }

    monkeypatch.setattr(live_portfolio, "load_active_recommendations", lambda: picks)
    monkeypatch.setattr(live_portfolio, "fetch_quotes", lambda symbols, groww: (quotes, None))
    monkeypatch.setattr(live_portfolio, "load_strategy_summaries", lambda: pd.DataFrame())
    monkeypatch.setattr(
        live_portfolio,
        "load_strategy_history",
        lambda strategy: {"curve": [], "recent_rebalances": [], "model_pnl_proxy_rs": None},
    )

    state = build_live_state(strategy="asset_overlay_rotate3", groww=None)

    assert state["status"] == "ok"
    assert state["selected_strategy"] == "asset_overlay_rotate3"
    assert state["broker"] == {"status": "not_configured", "message": "Groww access token not configured"}
    assert {row["strategy"] for row in state["all_picks"]} == {"rotate3_score", "asset_overlay_rotate3"}
    assert [row["symbol"] for row in state["picks"]] == ["CCC"]
    assert state["baskets"][0]["strategy"] == "asset_overlay_rotate3"
    assert state["baskets"][0]["basket_return_pct"] == pytest.approx(-5.0)
    json.dumps(state, allow_nan=False)


def test_live_dashboard_http_smoke_without_broker_credentials(
    live_server_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_calls: list[tuple[str | None, object]] = []
    recorded_states: list[dict[str, Any]] = []
    fake_client = live_server_module.Handler.client

    def fake_build_live_state(strategy: str | None = None, groww: object | None = None) -> dict[str, Any]:
        build_calls.append((strategy, groww))
        return sample_live_state(strategy or "rotate3_score")

    monkeypatch.setattr(live_server_module, "build_live_state", fake_build_live_state)
    monkeypatch.setattr(live_server_module, "record_live_state", lambda state: recorded_states.append(state))
    monkeypatch.setattr(
        live_server_module,
        "journal_summary",
        lambda: {"db_path": "memory", "live_runs": 3, "latest_live_run": "2026-05-06T10:00:00+05:30"},
    )

    with running_handler(live_server_module.Handler) as base_url:
        status, headers, body = read_url(f"{base_url}/")
        html = body.decode("utf-8")
        assert status == 200
        assert headers["Content-Type"].startswith("text/html")
        assert headers["Cache-Control"] == "no-store"
        assert "Momentum Live Strategy Monitor" in html
        assert "fetch(`/api/state" in html
        assert "GROWW_ACCESS_TOKEN" not in html
        assert "Authorization" not in html
        assert "/orders" not in html

        status, headers, body = read_url(f"{base_url}/api/health")
        assert status == 200
        assert headers["Cache-Control"] == "no-store"
        assert json.loads(body) == {"status": "ok", "groww_configured": False}

        status, headers, body = read_url(f"{base_url}/api/state?strategy=asset_overlay_rotate3")
        payload = json.loads(body)
        assert status == 200
        assert headers["Content-Type"].startswith("application/json")
        assert payload["status"] == "ok"
        assert payload["selected_strategy"] == "asset_overlay_rotate3"
        assert payload["journal"]["live_runs"] == 3
        assert build_calls == [("asset_overlay_rotate3", fake_client)]
        assert recorded_states[0]["selected_strategy"] == "asset_overlay_rotate3"
        json.dumps(payload, allow_nan=False)

        status, _, body = read_url(f"{base_url}/does-not-exist")
        assert status == 404
        assert json.loads(body) == {"status": "error", "message": "Not found"}


def test_live_dashboard_escapes_api_text_before_rendering(live_server_module: Any) -> None:
    html = live_server_module.HTML_PATH.read_text(encoding="utf-8")

    assert "const escapeHtml =" in html
    assert "q-rail" in html
    assert "strategy-sort" in html
    assert "mobile-strategy-sort" in html
    assert "data-tab=\"performance\"" in html
    assert "Basket Comparison" in html
    assert "${escapeHtml(item.symbol)}" in html
    assert "${escapeHtml(item.company_name || \"\")}" in html
    assert "${escapeHtml(item.quote_source || \"—\")}" in html
    assert "${escapeHtml(item.strategy)}" in html


def test_live_dashboard_api_returns_json_error_on_state_failure(
    live_server_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_build_live_state(strategy: str | None = None, groww: object | None = None) -> dict[str, Any]:
        raise RuntimeError("state fixture failed")

    monkeypatch.setattr(live_server_module, "build_live_state", fail_build_live_state)
    monkeypatch.setattr(live_server_module, "record_live_state", lambda state: None)

    with running_handler(live_server_module.Handler) as base_url:
        status, headers, body = read_url(f"{base_url}/api/state")

    assert status == 500
    assert headers["Content-Type"].startswith("application/json")
    assert headers["Cache-Control"] == "no-store"
    assert json.loads(body) == {"status": "error", "message": "state fixture failed"}


def test_live_journal_records_dashboard_snapshots_in_temp_sqlite(tmp_path) -> None:
    db_path = tmp_path / "live_portfolio.sqlite"
    state = sample_live_state()

    run_id = record_live_state(state, db_path=db_path)

    assert run_id == 1
    assert journal_summary(db_path=db_path)["live_runs"] == 1
    with connect(db_path) as conn:
        live_run = conn.execute("SELECT selected_strategy, broker_status FROM live_refresh_runs").fetchone()
        rec_count = conn.execute("SELECT COUNT(*) AS n FROM recommendation_snapshots").fetchone()["n"]
        basket_count = conn.execute("SELECT COUNT(*) AS n FROM basket_snapshots").fetchone()["n"]
        broker = conn.execute("SELECT status, payload_json FROM broker_snapshots").fetchone()

    assert live_run["selected_strategy"] == "rotate3_score"
    assert live_run["broker_status"] == "not_configured"
    assert rec_count == 2
    assert basket_count == 1
    assert broker["status"] == "not_configured"
    assert json.loads(broker["payload_json"])["message"] == "Groww access token not configured"
