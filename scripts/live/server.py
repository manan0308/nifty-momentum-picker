#!/usr/bin/env python3
"""Run the read-only live recommendation dashboard on localhost."""

from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.live.groww_client import GrowwClient
from scripts.live.journal import journal_summary, record_live_state
from scripts.live.live_portfolio import build_live_state


HTML_PATH = Path(__file__).with_name("frontend.html")


class Handler(BaseHTTPRequestHandler):
    client = GrowwClient()

    def log_message(self, fmt: str, *args: object) -> None:
        sys.stderr.write(f"[live-server] {self.address_string()} {fmt % args}\n")

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self) -> None:
        body = HTML_PATH.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/index.html"}:
            self._send_html()
            return
        if parsed.path == "/api/state":
            query = parse_qs(parsed.query)
            strategy = query.get("strategy", [None])[0]
            try:
                state = build_live_state(strategy=strategy, groww=self.client)
                record_live_state(state)
                state["journal"] = journal_summary()
                self._send_json(state)
            except Exception as exc:
                self._send_json({"status": "error", "message": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if parsed.path == "/api/journal":
            self._send_json({"status": "ok", "journal": journal_summary()})
            return
        if parsed.path == "/api/health":
            self._send_json({"status": "ok", "groww_configured": self.client.configured})
            return
        self._send_json({"status": "error", "message": "Not found"}, HTTPStatus.NOT_FOUND)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Momentum live dashboard running at http://{args.host}:{args.port}/")
    print("Read-only mode: no order endpoints are implemented.")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
