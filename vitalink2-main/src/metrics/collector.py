"""Structured SQLite event log collector (Sections 4, 12, 13, 15, 18).

Every state change is recorded with a simulated timestamp so metrics can be
recomputed offline and determinism/invariants can be verified.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.protocol.messages import assert_no_pii_keys


class MetricsCollector:
    """SQLite-backed structured event logger implementing metrics.log(event_type, **fields)."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS events (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        sim_time REAL NOT NULL,
        event_type TEXT NOT NULL,
        entity_type TEXT,
        entity_id TEXT,
        run_id TEXT NOT NULL,
        seed INTEGER NOT NULL,
        payload_json TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_events_time ON events (sim_time);
    CREATE INDEX IF NOT EXISTS idx_events_type ON events (event_type);
    CREATE INDEX IF NOT EXISTS idx_events_entity ON events (entity_type, entity_id);
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        run_id: str = "default",
        seed: int = 42,
        clock_fn: Callable[[], float] | None = None,
        invariant_hook: Callable[[], None] | None = None,
        overwrite: bool = True,
    ) -> None:
        self.db_path = str(db_path)
        self.run_id = run_id
        self.seed = seed
        self._clock_fn = clock_fn
        self._invariant_hook = invariant_hook

        if self.db_path != ":memory:":
            path = Path(self.db_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if overwrite and path.exists():
                path.unlink()

        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(self.SCHEMA_SQL)
        self._conn.commit()

    def attach_clock(self, clock_fn: Callable[[], float]) -> None:
        """Bind a simulation clock callable (e.g., lambda: env.now)."""
        self._clock_fn = clock_fn

    def set_invariant_hook(self, hook: Callable[[], None] | None) -> None:
        """Attach a callback invoked after every logged event to verify invariants."""
        self._invariant_hook = hook

    def log(
        self,
        event_type: str,
        *,
        sim_time: float | None = None,
        entity_type: str | None = None,
        entity_id: str | None = None,
        **fields: Any,
    ) -> int:
        """Record a state-change event with a simulated timestamp (Section 13)."""
        assert_no_pii_keys(fields)
        resolved_time = sim_time
        if resolved_time is None:
            resolved_time = float(self._clock_fn()) if self._clock_fn is not None else 0.0

        payload_json = json.dumps(fields, sort_keys=True, default=str)
        cursor = self._conn.execute(
            """
            INSERT INTO events (sim_time, event_type, entity_type, entity_id, run_id, seed, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                float(resolved_time),
                event_type,
                entity_type,
                entity_id,
                self.run_id,
                self.seed,
                payload_json,
            ),
        )
        self._conn.commit()

        if self._invariant_hook is not None:
            self._invariant_hook()

        return int(cursor.lastrowid)

    def fetch_events(self, event_type: str | None = None) -> list[dict[str, Any]]:
        """Return ordered event records as dictionaries for verification or analysis."""
        if event_type is None:
            rows = self._conn.execute("SELECT * FROM events ORDER BY seq ASC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM events WHERE event_type = ? ORDER BY seq ASC",
                (event_type,),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "seq": row["seq"],
                    "sim_time": row["sim_time"],
                    "event_type": row["event_type"],
                    "entity_type": row["entity_type"],
                    "entity_id": row["entity_id"],
                    "run_id": row["run_id"],
                    "seed": row["seed"],
                    "payload": json.loads(row["payload_json"]),
                }
            )
        return results

    def count_events(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS n FROM events").fetchone()
        return int(row["n"])

    def close(self) -> None:
        self._conn.close()
