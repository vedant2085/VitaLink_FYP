"""Unit tests for the SQLite MetricsCollector contract and privacy/invariant hooks."""

from pathlib import Path

import pytest

from src.metrics.collector import MetricsCollector


def test_metrics_collector_logs_structured_events(tmp_path: Path) -> None:
    db_file = tmp_path / "events.db"
    now = {"t": 10.5}
    hook_calls = 0

    def hook() -> None:
        nonlocal hook_calls
        hook_calls += 1

    collector = MetricsCollector(
        db_file,
        run_id="test-run",
        seed=42,
        clock_fn=lambda: now["t"],
        invariant_hook=hook,
    )

    seq1 = collector.log(
        "AMBULANCE_STATE_CHANGE",
        entity_type="ambulance",
        entity_id="amb-1",
        old_state="IDLE",
        new_state="DISPATCHED",
    )
    now["t"] = 45.0
    seq2 = collector.log(
        "RESERVATION_HELD",
        entity_type="reservation",
        entity_id="res-1",
        hospital_id="H1",
    )

    assert seq1 == 1
    assert seq2 == 2
    assert hook_calls == 2
    assert collector.count_events() == 2

    events = collector.fetch_events()
    assert events[0]["sim_time"] == 10.5
    assert events[0]["payload"] == {"new_state": "DISPATCHED", "old_state": "IDLE"}
    assert events[1]["sim_time"] == 45.0
    assert events[1]["event_type"] == "RESERVATION_HELD"
    collector.close()


def test_metrics_collector_rejects_pii() -> None:
    collector = MetricsCollector(":memory:", run_id="privacy-test", seed=1)
    with pytest.raises(ValueError, match="Privacy violation"):
        collector.log("PATIENT_LOADED", entity_type="patient", entity_id="p-1", phone="9999999999")
    collector.close()
