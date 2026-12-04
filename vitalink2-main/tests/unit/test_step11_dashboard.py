"""Unit tests for Step 11 dashboard replay reconstruction and Folium map rendering."""

from __future__ import annotations

from src.dashboard.app import (
    build_folium_map,
    reconstruct_replay_state,
    run_replayable_scenario,
)


def test_dashboard_replay_and_folium_map() -> None:
    cfg, events, metrics = run_replayable_scenario(
        scenario="NORMAL",
        strategy="P1",
        seed=42,
        duration_s=7200.0,
    )
    assert metrics["incidents_created"] > 0
    assert len(events) > 0

    replay = reconstruct_replay_state(cfg, events, t_replay=3600.0)
    assert len(replay["hospitals"]) == len(cfg.hospitals)
    assert len(replay["ambulances"]) == cfg.ambulances.count

    fmap = build_folium_map(replay)
    html = fmap._repr_html_()
    assert "leaflet" in html.lower() or "folium" in html.lower()
