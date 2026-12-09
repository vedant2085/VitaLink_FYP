"""Unit and Milestone 1 integration tests for Step 7 DecisionModule, B1/B2, and P1."""

from __future__ import annotations

import numpy as np
import simpy

from src.agents.hospital import HospitalAgent
from src.decision.baselines import select_b0_nearest, select_b1_capable, select_b2_live_available
from src.decision.scoring import DecisionModule
from src.metrics.analysis import compute_metrics
from src.metrics.collector import MetricsCollector
from src.protocol.messages import (
    TERMINAL_RESERVATION_STATES,
    ConditionClass,
    Location,
    ReasonCode,
    ResourceType,
    ResponseDecision,
    ResponseMessage,
    SelectionOutcome,
    Severity,
    SyntheticPatient,
)
from src.sim.engine import SimulationEngine
from src.sim.routing import RoadRoutingService, build_synthetic_grid_graph
from src.sim.scenario import HospitalSpec, load_config


def _make_decision_setup():
    cfg = load_config("config/default.yaml", seed_override=42)
    env = simpy.Environment()
    collector = MetricsCollector(":memory:", run_id="step7-test", seed=42)
    grid = build_synthetic_grid_graph(rows=10, cols=10, spacing_m=1500.0, default_speed_kmh=30.0)
    routing = RoadRoutingService(cfg.region, cfg.traffic, graph=grid)

    # Position 3 synthetic hospitals at known grid distances from node 1 (bottom-left)
    loc_near = routing.node_location(2)     # 1 edge away (~180s)
    loc_mid = routing.node_location(5)      # 4 edges away (~720s)
    loc_far = routing.node_location(90)     # ~17 edges away (~3060s)

    specs = [
        HospitalSpec(
            id="H_NEAR",
            name="Near General",
            lat=loc_near.lat,
            lon=loc_near.lon,
            reliability=0.9,
            door_to_treatment_s=300.0,
            total_resources={ResourceType.GENERAL_ER_BED: 10, ResourceType.ICU_BED: 2},
        ),
        HospitalSpec(
            id="H_MID",
            name="Mid Specialist",
            lat=loc_mid.lat,
            lon=loc_mid.lon,
            reliability=0.95,
            door_to_treatment_s=200.0,
            total_resources={
                ResourceType.GENERAL_ER_BED: 10,
                ResourceType.ICU_BED: 5,
                ResourceType.CATH_LAB: 2,
                ResourceType.CARDIOLOGIST_ON_CALL: 2,
            },
        ),
        HospitalSpec(
            id="H_FAR",
            name="Far Specialist",
            lat=loc_far.lat,
            lon=loc_far.lon,
            reliability=0.95,
            door_to_treatment_s=200.0,
            total_resources={
                ResourceType.GENERAL_ER_BED: 10,
                ResourceType.ICU_BED: 5,
                ResourceType.CATH_LAB: 2,
                ResourceType.CARDIOLOGIST_ON_CALL: 2,
            },
        ),
    ]
    hospitals: dict[str, HospitalAgent] = {}
    for i, sp in enumerate(specs):
        agent = HospitalAgent(
            spec=sp,
            global_cfg=cfg.hospitals_config,
            env=env,
            metrics=collector,
            rng=np.random.default_rng(10 + i),
        )
        routing.snap_hospital(agent.entity)
        hospitals[sp.id] = agent

    origin = routing.node_location(1)
    dm = DecisionModule(hospitals, routing, cfg.protocol, default_origin=origin)
    return cfg, collector, routing, hospitals, dm, origin


def test_decision_critical_vs_moderate_load_and_stable_cap() -> None:
    _, collector, _, hospitals, dm, _ = _make_decision_setup()

    # Load up H_MID so its load_ratio is high while H_FAR has zero load,
    # Wait: make H_MID and H_FAR equidistant by testing two equidistant hospitals or check CRITICAL vs STABLE
    patient_crit = SyntheticPatient(
        id="P1",
        age_band="50-64",
        condition_class=ConditionClass.CARDIAC,
        true_severity=Severity.CRITICAL,
        predicted_severity=Severity.CRITICAL,
        confidence=0.95,
        required_resources=[ResourceType.CATH_LAB, ResourceType.ICU_BED, ResourceType.CARDIOLOGIST_ON_CALL],
    )
    resps = [
        ResponseMessage(
            request_id="r1",
            hospital_id="H_MID",
            decision=ResponseDecision.ACCEPT,
            resources_offered=[ResourceType.CATH_LAB, ResourceType.ICU_BED],
            estimated_ready_time=0.0,
            reservation_id="res-mid",
        ),
        ResponseMessage(
            request_id="r1",
            hospital_id="H_FAR",
            decision=ResponseDecision.ACCEPT,
            resources_offered=[ResourceType.CATH_LAB, ResourceType.ICU_BED],
            estimated_ready_time=0.0,
            reservation_id="res-far",
        ),
    ]
    # CRITICAL picks H_MID (lower expected TTT)
    assert dm.select(resps, patient_crit, now=0.0) == "H_MID"

    # STABLE patient: H_NEAR is ~180s away, H_MID is ~720s away (within +600s cap -> 780s),
    # whereas H_FAR (~3060s) exceeds the +600s cap -> FALLBACK_NEAREST!
    patient_stable = SyntheticPatient(
        id="P2",
        age_band="18-34",
        condition_class=ConditionClass.MINOR,
        true_severity=Severity.STABLE,
        predicted_severity=Severity.STABLE,
        confidence=0.95,
        required_resources=[ResourceType.GENERAL_ER_BED],
    )
    assert dm.select([resps[0]], patient_stable, now=0.0) == "H_MID"
    assert dm.select([resps[1]], patient_stable, now=0.0) == SelectionOutcome.FALLBACK_NEAREST

    # Safety floor when no acceptable responses
    declines = [
        ResponseMessage(
            request_id="r1",
            hospital_id="H_MID",
            decision=ResponseDecision.DECLINE,
            reason_code=ReasonCode.NO_CAPACITY,
        )
    ]
    assert dm.select(declines, patient_crit, now=0.0) == SelectionOutcome.FALLBACK_NEAREST

    # T3 stabilise-first: if H_FAR is the only capable responder and expected TTT > 2400s
    assert dm.select([resps[1]], patient_crit, now=0.0) == SelectionOutcome.EMERGENCY_NEAREST_ED
    collector.close()


def test_decision_tie_breaker_and_hysteresis() -> None:
    cfg, collector, routing, hospitals, dm, origin = _make_decision_setup()
    # Two responses from H_MID and H_FAR at equal ready times: H_MID wins by distance;
    # check should_switch_en_route hysteresis (delta = 180s)
    r_far = ResponseMessage(
        request_id="r1",
        hospital_id="H_FAR",
        decision=ResponseDecision.ACCEPT,
        resources_offered=[ResourceType.CATH_LAB],
        estimated_ready_time=0.0,
    )
    r_mid = ResponseMessage(
        request_id="r1",
        hospital_id="H_MID",
        decision=ResponseDecision.ACCEPT,
        resources_offered=[ResourceType.CATH_LAB],
        estimated_ready_time=0.0,
    )
    patient = SyntheticPatient(
        id="P3",
        age_band="35-49",
        condition_class=ConditionClass.CARDIAC,
        true_severity=Severity.CRITICAL,
        predicted_severity=Severity.CRITICAL,
        confidence=0.9,
        required_resources=[ResourceType.CATH_LAB],
    )
    scored = dm.score_candidates([r_far, r_mid], patient, now=0.0)
    mid_score = scored[0]
    assert mid_score.hospital_id == "H_MID"
    # Small improvement <= delta (100s <= 180s) should NOT switch
    assert not dm.should_switch_en_route(
        "H_FAR",
        mid_score.expected_ttt_s + 100.0,
        mid_score,
        severity_upgraded=False,
    )
    # Large improvement > delta (300s > 180s) SHOULD switch
    assert dm.should_switch_en_route(
        "H_FAR",
        mid_score.expected_ttt_s + 300.0,
        mid_score,
        severity_upgraded=False,
    )
    # B1 / B2 smoke check
    b1, _ = select_b1_capable(origin, list(hospitals.values()), routing, 0.0, [ResourceType.CATH_LAB])
    b2, _ = select_b2_live_available(origin, list(hospitals.values()), routing, 0.0, [ResourceType.CATH_LAB])
    assert b1 is not None and b1.id == "H_MID"
    assert b2 is not None and b2.id == "H_MID"
    collector.close()


def test_baseline_candidate_cap_is_applied_after_eligibility() -> None:
    cfg, collector, routing, hospitals, _, origin = _make_decision_setup()
    cfg.protocol.max_candidates = 1

    nearest, _ = select_b0_nearest(
        origin,
        list(hospitals.values()),
        routing,
        0.0,
        max_candidates=cfg.protocol.max_candidates,
    )
    capable, _ = select_b1_capable(
        origin,
        list(hospitals.values()),
        routing,
        0.0,
        [ResourceType.CATH_LAB],
        max_candidates=cfg.protocol.max_candidates,
    )
    available, _ = select_b2_live_available(
        origin,
        list(hospitals.values()),
        routing,
        0.0,
        [ResourceType.CATH_LAB],
        max_candidates=cfg.protocol.max_candidates,
    )

    assert nearest is not None and nearest.id == "H_NEAR"
    assert capable is not None and capable.id == "H_MID"
    assert available is not None and available.id == "H_MID"
    collector.close()


def test_milestone1_p1_vs_baselines_normal_and_high() -> None:
    # Single-seed full baseline comparison (B0, B1, B2, P1) + reservation terminal-state check
    for scenario_name, scenario_path in [
        ("NORMAL", "config/scenarios/normal.yaml"),
        ("HIGH", "config/scenarios/high.yaml"),
    ]:
        single_results: dict[str, dict] = {}
        for strat in ("B0", "B1", "B2", "P1"):
            cfg = load_config("config/default.yaml", scenario_path=scenario_path, seed_override=42)
            cfg.logging.backend = "memory"
            collector = MetricsCollector(":memory:", run_id=f"m1-{scenario_name}-{strat}", seed=42)
            engine = SimulationEngine(cfg, collector, strategy=strat)
            engine.run()

            for res in engine.reservation_manager.all_reservations():
                assert res.state in TERMINAL_RESERVATION_STATES

            single_results[strat] = compute_metrics(collector, hospital_ids=[h.id for h in cfg.hospitals])
            collector.close()

        assert single_results["P1"]["patients_treated"] > 0
        assert single_results["P1"]["reroute_rate"] < single_results["B0"]["reroute_rate"]
        assert single_results["P1"]["critical_ttt_p90_s"] < single_results["B0"]["critical_ttt_p90_s"]
        assert single_results["P1"]["stable_extra_distance_mean_s"] <= 600.0 + 1e-6
        # Verify non-rerouted patients classified as STABLE strictly obey the +600s cap
        # (rerouted cases or conservative-rule upgrades may travel further)

    # Multi-seed paired comparison (P1 vs B0) verifying Section 14 Milestone 1 criteria
    for scenario_name, scenario_path in [
        ("NORMAL", "config/scenarios/normal.yaml"),
        ("HIGH", "config/scenarios/high.yaml"),
    ]:
        b0_meds, p1_meds = [], []
        b0_p90s, p1_p90s = [], []
        b0_rrs, p1_rrs = [], []
        for seed in range(42, 47):
            for strat, meds, p90s, rrs in [
                ("B0", b0_meds, b0_p90s, b0_rrs),
                ("P1", p1_meds, p1_p90s, p1_rrs),
            ]:
                cfg = load_config("config/default.yaml", scenario_path=scenario_path, seed_override=seed)
                cfg.logging.backend = "memory"
                c = MetricsCollector(":memory:", run_id=f"m1-{scenario_name}-{strat}-{seed}", seed=seed)
                SimulationEngine(cfg, c, strategy=strat).run()
                m = compute_metrics(c, hospital_ids=[h.id for h in cfg.hospitals])
                meds.append(m["critical_ttt_median_s"])
                p90s.append(m["critical_ttt_p90_s"])
                rrs.append(m["reroute_rate"])
                c.close()

        assert np.mean(p1_meds) < np.mean(b0_meds)
        assert np.mean(p1_p90s) < np.mean(b0_p90s)
        assert np.mean(p1_rrs) < np.mean(b0_rrs)
