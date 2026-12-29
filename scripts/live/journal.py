"""SQLite journal for live quote snapshots and signal refresh runs."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data/live/live_portfolio.sqlite"


@contextmanager
def connect(db_path: Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        init_db(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS live_refresh_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            generated_at TEXT NOT NULL,
            selected_strategy TEXT,
            quote_error TEXT,
            broker_status TEXT,
            broker_message TEXT
        );
        CREATE TABLE IF NOT EXISTS recommendation_snapshots (
            run_id INTEGER NOT NULL,
            signal_date TEXT,
            strategy TEXT NOT NULL,
            symbol TEXT NOT NULL,
            action TEXT,
            kind TEXT,
            sector TEXT,
            target_weight REAL,
            recommendation_price REAL,
            cmp REAL,
            return_pct REAL,
            quote_source TEXT,
            quote_as_of TEXT,
            PRIMARY KEY (run_id, strategy, symbol),
            FOREIGN KEY (run_id) REFERENCES live_refresh_runs(id)
        );
        CREATE TABLE IF NOT EXISTS basket_snapshots (
            run_id INTEGER NOT NULL,
            strategy TEXT NOT NULL,
            signal_date TEXT,
            positions INTEGER,
            buy_count INTEGER,
            known_price_weight REAL,
            missing_price_weight REAL,
            basket_return_pct REAL,
            basket_pnl_rs_on_5l REAL,
            PRIMARY KEY (run_id, strategy),
            FOREIGN KEY (run_id) REFERENCES live_refresh_runs(id)
        );
        CREATE TABLE IF NOT EXISTS broker_snapshots (
            run_id INTEGER PRIMARY KEY,
            status TEXT,
            holdings_count INTEGER,
            positions_count INTEGER,
            holding_value REAL,
            unrealized_pnl REAL,
            realised_pnl REAL,
            payload_json TEXT,
            FOREIGN KEY (run_id) REFERENCES live_refresh_runs(id)
        );
        CREATE TABLE IF NOT EXISTS signal_refresh_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            live_date TEXT,
            status TEXT NOT NULL,
            command TEXT,
            stdout TEXT,
            stderr TEXT,
            error TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_recommendation_snapshots_strategy_symbol
            ON recommendation_snapshots(strategy, symbol);
        CREATE INDEX IF NOT EXISTS idx_basket_snapshots_strategy
            ON basket_snapshots(strategy);
        CREATE INDEX IF NOT EXISTS idx_signal_refresh_runs_started_at
            ON signal_refresh_runs(started_at);
        """
    )


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def record_live_state(state: dict[str, Any], db_path: Path = DEFAULT_DB_PATH) -> int:
    with connect(db_path) as conn:
        broker = state.get("broker") or {}
        cur = conn.execute(
            """
            INSERT INTO live_refresh_runs
            (generated_at, selected_strategy, quote_error, broker_status, broker_message)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                state.get("generated_at"),
                state.get("selected_strategy"),
                state.get("quote_error"),
                broker.get("status"),
                broker.get("message"),
            ),
        )
        run_id = int(cur.lastrowid)
        conn.executemany(
            """
            INSERT INTO recommendation_snapshots
            (run_id, signal_date, strategy, symbol, action, kind, sector, target_weight,
             recommendation_price, cmp, return_pct, quote_source, quote_as_of)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    str(row.get("signal_date") or "")[:10],
                    row.get("strategy"),
                    row.get("symbol"),
                    row.get("action"),
                    row.get("kind"),
                    row.get("sector"),
                    as_float(row.get("target_weight")),
                    as_float(row.get("recommendation_price")),
                    as_float(row.get("cmp")),
                    as_float(row.get("return_pct")),
                    row.get("quote_source"),
                    row.get("quote_as_of"),
                )
                for row in state.get("all_picks", [])
            ],
        )
        conn.executemany(
            """
            INSERT INTO basket_snapshots
            (run_id, strategy, signal_date, positions, buy_count, known_price_weight,
             missing_price_weight, basket_return_pct, basket_pnl_rs_on_5l)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    row.get("strategy"),
                    row.get("signal_date"),
                    row.get("positions"),
                    row.get("buy_count"),
                    as_float(row.get("known_price_weight")),
                    as_float(row.get("missing_price_weight")),
                    as_float(row.get("basket_return_pct")),
                    as_float(row.get("basket_pnl_rs_on_5l")),
                )
                for row in state.get("baskets", [])
            ],
        )
        conn.execute(
            """
            INSERT INTO broker_snapshots
            (run_id, status, holdings_count, positions_count, holding_value,
             unrealized_pnl, realised_pnl, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                broker.get("status"),
                broker.get("holdings_count"),
                broker.get("positions_count"),
                as_float(broker.get("holding_value")),
                as_float(broker.get("unrealized_pnl")),
                as_float(broker.get("realised_pnl")),
                json.dumps(broker, allow_nan=False),
            ),
        )
        return run_id


def record_signal_refresh(
    *,
    started_at: str,
    finished_at: str | None,
    live_date: str | None,
    status: str,
    command: str | None = None,
    stdout: str | None = None,
    stderr: str | None = None,
    error: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    with connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO signal_refresh_runs
            (started_at, finished_at, live_date, status, command, stdout, stderr, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (started_at, finished_at, live_date, status, command, stdout, stderr, error),
        )
        return int(cur.lastrowid)


def journal_summary(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    if not db_path.exists():
        return {"db_path": str(db_path), "live_runs": 0, "latest_live_run": None, "signal_refresh_runs": 0}
    with connect(db_path) as conn:
        live = conn.execute("SELECT COUNT(*) AS n, MAX(generated_at) AS latest FROM live_refresh_runs").fetchone()
        signal = conn.execute("SELECT COUNT(*) AS n, MAX(started_at) AS latest FROM signal_refresh_runs").fetchone()
        return {
            "db_path": str(db_path),
            "live_runs": int(live["n"] or 0),
            "latest_live_run": live["latest"],
            "signal_refresh_runs": int(signal["n"] or 0),
            "latest_signal_refresh": signal["latest"],
        }

