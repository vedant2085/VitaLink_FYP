"""Unit and integration tests for Step 10 multi-ambulance optimiser (P2)."""

from __future__ import annotations

import numpy as np
import simpy

from src.agents.hospital import HospitalAgent
from src.decision.optimiser import MultiAmbulanceOptimiser, OptimiserDemand, hungarian_assign, milp_assign
from src.decision.scoring import DecisionModule
from src.metrics.analysis import compute_metrics
from src.metrics.collector import MetricsCollector
from src.protocol.messages import (
    CONDITION_REQUIRED_RESOURCES,
    TERMINAL_RESERVATION_STATES,
    ConditionClass,
    ResourceType,
    Severity,
    SyntheticPatient,
)
from src.sim.engine import SimulationEngine
from src.sim.routing import RoadRoutingService, build_synthetic_grid_graph
from src.sim.scenario import HospitalSpec, load_config


def test_hungarian_and_milp_avoid_conflicts() -> None:
    cfg = load_config("config/default.yaml", seed_override=42)
    env = simpy.Environment()
    collector = MetricsCollector(":memory:", run_id="step10-unit", seed=42)
    grid = build_synthetic_grid_graph(rows=6, cols=6, spacing_m=500.0)
    routing = RoadRoutingService(cfg.region, cfg.traffic, graph=grid)

    specs = [
        HospitalSpec(
            id="H_A",
            name="Hospital A",
            lat=routing.node_location(1).lat,
            lon=routing.node_location(1).lon,
            total_resources={
                ResourceType.CATH_LAB: 1,
                ResourceType.ICU_BED: 1,
                ResourceType.CARDIOLOGIST_ON_CALL: 1,
                ResourceType.VENTILATOR: 1,
            },
        ),
        HospitalSpec(
            id="H_B",
            name="Hospital B",
            lat=routing.node_location(10).lat,
            lon=routing.node_location(10).lon,
            total_resources={
                ResourceType.CATH_LAB: 1,
                ResourceType.ICU_BED: 1,
                ResourceType.CARDIOLOGIST_ON_CALL: 1,
                ResourceType.VENTILATOR: 1,
            },
        ),
    ]
    hospitals = {
        sp.id: HospitalAgent(sp, cfg.hospitals_config, env, collector, np.random.default_rng(i))
        for i, sp in enumerate(specs)
    }
    for h in hospitals.values():
        routing.snap_hospital(h.entity)
    dm = DecisionModule(hospitals, routing, cfg.protocol)

    # Both ambulances sit right next to H_A (node 1), which only has 1 ICU_BED!
    p1 = SyntheticPatient(
        id="P1",
        age_band="65-79",
        condition_class=ConditionClass.CARDIAC,
        true_severity=Severity.CRITICAL,
        predicted_severity=Severity.CRITICAL,
        confidence=0.95,
        required_resources=list(CONDITION_REQUIRED_RESOURCES[ConditionClass.CARDIAC]),
    )
    p2 = SyntheticPatient(
        id="P2",
        age_band="50-64",
        condition_class=ConditionClass.RESPIRATORY,
        true_severity=Severity.CRITICAL,
        predicted_severity=Severity.CRITICAL,
        confidence=0.95,
        required_resources=list(CONDITION_REQUIRED_RESOURCES[ConditionClass.RESPIRATORY]),
    )
    demands = [
        OptimiserDemand("AMB-01", routing.node_location(1), p1),
        OptimiserDemand("AMB-02", routing.node_location(1), p2),
    ]

    assign_h = hungarian_assign(demands, hospitals, routing, dm, 0.0)
    assign_m = milp_assign(demands, hospitals, routing, dm, 0.0)

    # Both must split across H_A and H_B without colliding on H_A's single ICU_BED
    assert set(assign_h.values()) == {"H_A", "H_B"}
    assert set(assign_m.values()) == {"H_A", "H_B"}

    opt = MultiAmbulanceOptimiser(hospitals, routing, dm, cfg.protocol, method="milp")
    assert opt.assign_batch(demands, 0.0) == assign_m

    cfg.protocol.max_candidates = 1
    capped_assignment = milp_assign(demands, hospitals, routing, dm, 0.0)
    selected_ids = {
        assignment
        for assignment in capped_assignment.values()
        if assignment in hospitals
    }
    assert selected_ids <= {"H_A"}
    assert len(selected_ids) == 1
    collector.close()


def test_step10_p2_vs_p1_high_load_simulation() -> None:
    metrics_by_strat = {}
    for strat in ("P1", "P2"):
        cfg = load_config("config/default.yaml", scenario_path="config/scenarios/high.yaml", seed_override=42)
        cfg.logging.backend = "memory"
        c = MetricsCollector(":memory:", run_id=f"s10-{strat}", seed=42)
        eng = SimulationEngine(cfg, c, strategy=strat)
        eng.run()
        for res in eng.reservation_manager.all_reservations():
            assert res.state in TERMINAL_RESERVATION_STATES
        if strat == "P2":
            batches = c.fetch_events("OPTIMISER_BATCH_ASSIGNED")
            assert batches
            counts = batches[0]["payload"]["candidate_counts"]
            assert counts
            assert all(
                item["candidate_count"] <= item["eligible_candidate_count"]
                for item in counts.values()
            )
        metrics_by_strat[strat] = compute_metrics(c, hospital_ids=[h.id for h in cfg.hospitals])
        c.close()

    assert metrics_by_strat["P2"]["patients_treated"] > 0
    assert metrics_by_strat["P2"]["reroute_rate"] <= 0.25
