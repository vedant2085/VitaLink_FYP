"""Unit and integration tests for Step 4 core simulator, routing, B0 baseline, and determinism."""

from __future__ import annotations

import math

from src.metrics.analysis import compute_metrics
from src.metrics.collector import MetricsCollector
from src.protocol.messages import Location
from src.sim.engine import SimulationEngine
from src.sim.routing import RoadRoutingService, build_synthetic_grid_graph
from src.sim.scenario import RegionConfig, TrafficConfig, load_config


def test_routing_time_of_day_disruption_and_closure() -> None:
    region = RegionConfig(
        name="Synthetic Silchar",
        osm_place="Silchar",
        graph_cache_path="data/cached/does_not_exist.graphml",
        default_speed_kmh=30.0,
    )
    traffic = TrafficConfig(
        time_of_day_multipliers={"00-06": 1.0, "09-12": 1.5},
        disruption_prob_per_hour=0.0,
    )
    grid = build_synthetic_grid_graph(rows=3, cols=3, spacing_m=500.0, default_speed_kmh=30.0)
    routing = RoadRoutingService(region, traffic, graph=grid)

    orig = routing.node_location(1)
    dest = routing.node_location(9)

    t_night = routing.travel_time(orig, dest, t=3600.0)  # 01:00 -> 1.0x
    t_peak = routing.travel_time(orig, dest, t=10 * 3600.0)  # 10:00 -> 1.5x
    assert math.isclose(t_peak, t_night * 1.5, rel_tol=1e-6)

    # Disrupt an edge along the route
    path, _ = routing.route_and_time(orig, dest, t=3600.0)
    routing.add_disruption(path[0], path[1], 0, multiplier=2.0, start_time=3500.0, end_time=4000.0)
    t_disrupted = routing.travel_time(orig, dest, t=3600.0)
    assert t_disrupted >= t_night

    # Close all edges out of node 1 -> unreachable
    for _, v, k in list(routing.graph.out_edges(1, keys=True)):
        routing.close_edge(1, v, k)
    assert math.isinf(routing.travel_time(orig, dest, t=3600.0))


def test_step4_24h_b0_simulation_and_metrics() -> None:
    cfg = load_config("config/default.yaml", seed_override=42)
    cfg.logging.backend = "memory"
    collector = MetricsCollector(":memory:", run_id="step4-b0", seed=cfg.seed)
    engine = SimulationEngine(cfg, collector, strategy="B0")
    engine.run()

    metrics = compute_metrics(collector, hospital_ids=[h.id for h in cfg.hospitals])
    assert metrics["incidents_created"] > 20
    assert metrics["patients_treated"] > 0
    assert metrics["critical_count"] > 0
    assert metrics["critical_ttt_median_s"] is not None
    assert metrics["critical_ttt_p90_s"] is not None
    assert 0.0 <= metrics["reroute_rate"] <= 1.0
    assert 0.0 <= metrics["gini_hospital_load"] <= 1.0
    collector.close()


def test_step4_determinism_identical_logs() -> None:
    def run_once(seed: int) -> list[tuple]:
        cfg = load_config("config/default.yaml", seed_override=seed)
        cfg.simulation.duration_s = 14400.0  # 4 hours for fast test
        cfg.logging.backend = "memory"
        collector = MetricsCollector(":memory:", run_id="det-test", seed=seed)
        engine = SimulationEngine(cfg, collector, strategy="B0")
        engine.run()
        events = [
            (e["sim_time"], e["event_type"], e["entity_type"], e["entity_id"], e["payload"])
            for e in collector.fetch_events()
        ]
        collector.close()
        return events

    log_a = run_once(101)
    log_b = run_once(101)
    log_c = run_once(102)
    assert log_a == log_b
    assert log_a != log_c


def test_step4_degenerate_zero_hospitals_and_zero_ambulances() -> None:
    # Zero hospitals
    cfg0 = load_config("config/default.yaml", seed_override=7)
    cfg0.simulation.duration_s = 3600.0
    cfg0.hospitals = []
    c0 = MetricsCollector(":memory:", run_id="zero-hosp", seed=7)
    SimulationEngine(cfg0, c0, strategy="B0").run()
    m0 = compute_metrics(c0)
    assert m0["patients_treated"] == 0
    c0.close()

    # Zero ambulances
    cfg1 = load_config("config/default.yaml", seed_override=7)
    cfg1.simulation.duration_s = 3600.0
    cfg1.ambulances.count = 0
    c1 = MetricsCollector(":memory:", run_id="zero-amb", seed=7)
    SimulationEngine(cfg1, c1, strategy="B0").run()
    m1 = compute_metrics(c1)
    assert m1["patients_treated"] == 0
    c1.close()
