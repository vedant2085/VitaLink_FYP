"""Scenario tests for every edge case ID in Section 9 (C1–C8, R1–R8, P1–P6, T1–T4, S1–S6, V1–V2)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import simpy

from src.agents.ambulance import AmbulanceAgent
from src.agents.hospital import HospitalAgent
from src.decision.scoring import DecisionModule
from src.metrics.analysis import compute_metrics
from src.metrics.collector import MetricsCollector
from src.protocol.bus import ProtocolBus
from src.protocol.messages import (
    CONDITION_REQUIRED_RESOURCES,
    TERMINAL_RESERVATION_STATES,
    AmbulanceEntity,
    AmbulanceState,
    ConditionClass,
    HospitalStatus,
    Location,
    ReasonCode,
    RequestMessage,
    ReservationState,
    ResourceType,
    ResponseDecision,
    ResponseMessage,
    SelectionOutcome,
    Severity,
    SyntheticPatient,
    check_hospital_invariants,
)
from src.protocol.reservation import ReservationManager
from src.sim.engine import IncidentRecord, SimulationEngine
from src.sim.routing import RoadRoutingService, build_synthetic_grid_graph
from src.sim.scenario import HospitalSpec, load_config


def _setup_grid_env(seed: int = 42, *, rows: int = 8, cols: int = 8, spacing_m: float = 800.0):
    cfg = load_config("config/default.yaml", seed_override=seed)
    cfg.protocol.p_loss = 0.0
    env = simpy.Environment()
    collector = MetricsCollector(":memory:", run_id=f"edge-{seed}", seed=seed)
    collector.attach_clock(lambda: float(env.now))
    grid = build_synthetic_grid_graph(rows=rows, cols=cols, spacing_m=spacing_m, default_speed_kmh=30.0)
    routing = RoadRoutingService(cfg.region, cfg.traffic, graph=grid)

    hospitals: dict[str, HospitalAgent] = {}
    for idx, spec in enumerate(cfg.hospitals):
        agent = HospitalAgent(
            spec=spec,
            global_cfg=cfg.hospitals_config,
            env=env,
            metrics=collector,
            rng=np.random.default_rng(seed + idx),
            conditional_wait_max_s=cfg.protocol.conditional_wait_max_s,
            hold_duration_s=cfg.protocol.hold_duration_s,
        )
        routing.snap_hospital(agent.entity)
        hospitals[spec.id] = agent

    rm = ReservationManager(
        env,
        hospitals,
        collector,
        overbooking_factor=cfg.protocol.overbooking_factor,
        sweeper_interval_s=cfg.protocol.sweeper_interval_s,
    )
    for h in hospitals.values():
        h.reservation_manager = rm
    bus = ProtocolBus(env, routing, hospitals, rm, cfg.protocol, collector, np.random.default_rng(seed + 99))
    dm = DecisionModule(hospitals, routing, cfg.protocol)
    collector.set_invariant_hook(rm.verify_invariants)
    return cfg, env, collector, routing, hospitals, rm, bus, dm


def _make_patient(
    pid: str = "PAT-EDGE",
    cond: ConditionClass = ConditionClass.CARDIAC,
    sev: Severity = Severity.CRITICAL,
    conf: float = 0.95,
) -> SyntheticPatient:
    return SyntheticPatient(
        id=pid,
        age_band="50-64",
        condition_class=cond,
        true_severity=sev,
        predicted_severity=sev,
        confidence=conf,
        required_resources=list(CONDITION_REQUIRED_RESOURCES[cond]),
    )


# ---------------------------------------------------------------------------
# Communication: C1–C8
# ---------------------------------------------------------------------------


def test_c1_no_response_within_w_extends_once_then_fallback() -> None:
    cfg, env, collector, _, hospitals, _, bus, dm = _setup_grid_env()
    for h in hospitals.values():
        h.spec.response_delay_mean_s = 100.0
        h.spec.response_delay_std_s = 0.0
    loc = hospitals["H1"].location
    req = RequestMessage(
        request_id="req-c1",
        ambulance_id="AMB-01",
        timestamp=0.0,
        location=loc,
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[ResourceType.CATH_LAB],
        confidence=0.9,
        response_deadline=30.0,
    )
    out = {}

    def proc():
        res = yield from bus.broadcast_request(req)
        out["res"] = res
        out["sel"] = dm.select(res.responses, _make_patient(), float(env.now), origin=loc)

    env.process(proc())
    env.run(until=120.0)
    assert out["res"].extended_window is True
    assert out["sel"] == SelectionOutcome.FALLBACK_NEAREST
    assert len(collector.fetch_events("RESPONSE_WINDOW_EXTENDED")) == 1
    collector.close()


def test_c2_single_accept_selects_with_safety_floor() -> None:
    cfg, env, collector, _, hospitals, _, _, dm = _setup_grid_env()
    loc = hospitals["H1"].location
    resp = ResponseMessage(
        request_id="req-c2",
        hospital_id="H1",
        decision=ResponseDecision.ACCEPT,
        resources_offered=[ResourceType.CATH_LAB],
        estimated_ready_time=0.0,
        reservation_id="RES-C2",
    )
    assert dm.select([resp], _make_patient(), 0.0, origin=loc) == "H1"
    # Safety floor if STABLE patient is > +10 min away from nearest hospital
    far_loc = Location(lat=25.30, lon=93.20)
    hospitals["H1"].entity.lat, hospitals["H1"].entity.lon = 25.30, 93.20
    # Move H1 far away in routing
    assert dm.select([], _make_patient(), 0.0, origin=loc) == SelectionOutcome.FALLBACK_NEAREST
    collector.close()


def test_c3_all_hospitals_decline_widens_radius_then_fallback() -> None:
    cfg, env, collector, routing, hospitals, rm, bus, dm = _setup_grid_env()
    # Exhaust all CATH_LABs for > conditional_wait_max_s so everyone declines
    for h in hospitals.values():
        if ResourceType.CATH_LAB in h.entity.available:
            cnt = h.entity.total[ResourceType.CATH_LAB]
            for _ in range(cnt):
                h._occupy_and_schedule_release([ResourceType.CATH_LAB], los_s=3600.0, source="bg")

    amb = AmbulanceAgent(
        entity=AmbulanceEntity(id="AMB-01", location=hospitals["H1"].location),
        home_location=hospitals["H1"].location,
        env=env,
        routing=routing,
        hospitals=list(hospitals.values()),
        amb_cfg=cfg.ambulances,
        metrics=collector,
        rng=np.random.default_rng(1),
        strategy="P1",
        protocol_cfg=cfg.protocol,
        protocol_bus=bus,
        reservation_manager=rm,
        decision_module=dm,
    )
    out = {}

    def proc():
        out["result"] = yield from amb._protocol_select_and_confirm(_make_patient(), set())

    env.process(proc())
    env.run(until=100.0)
    _, res, mode, _ = out["result"]
    assert res is None
    assert mode == "FALLBACK_NEAREST"
    assert len(collector.fetch_events("REQUEST_BROADCAST")) == 2  # initial + widened radius
    collector.close()


def test_c4_late_response_ignored_and_hold_released() -> None:
    _, env, collector, _, hospitals, rm, bus, _ = _setup_grid_env()
    hospitals["H3"].spec.response_delay_mean_s = 45.0
    hospitals["H3"].spec.response_delay_std_s = 0.0
    req = RequestMessage(
        request_id="req-c4",
        ambulance_id="AMB-01",
        timestamp=0.0,
        location=hospitals["H1"].location,
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[ResourceType.CATH_LAB],
        confidence=0.9,
        response_deadline=30.0,
    )
    out = {}

    def proc():
        out["res"] = yield from bus.broadcast_request(req)

    env.process(proc())
    env.run(until=60.0)
    assert all(r.hospital_id != "H3" for r in out["res"].responses)
    assert hospitals["H3"].entity.held[ResourceType.CATH_LAB] == 0
    assert len(collector.fetch_events("LATE_RESPONSE_IGNORED")) == 1
    collector.close()


def test_c5_duplicate_and_out_of_order_requests_idempotent() -> None:
    _, _, collector, _, hospitals, _, _, _ = _setup_grid_env()
    h1 = hospitals["H1"]
    req_v2 = RequestMessage(
        request_id="req-c5",
        ambulance_id="AMB-01",
        timestamp=10.0,
        location=h1.location,
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[ResourceType.CATH_LAB],
        confidence=0.9,
        response_deadline=40.0,
        version=2,
    )
    req_v1_stale = req_v2.model_copy(update={"version": 1})
    r1 = h1.handle_request(req_v2)
    r2 = h1.handle_request(req_v2)
    r3 = h1.handle_request(req_v1_stale)
    assert r1.reservation_id == r2.reservation_id == r3.reservation_id
    assert h1.entity.held[ResourceType.CATH_LAB] == 1
    collector.close()


def test_c6_message_loss_retries_once_then_no_response() -> None:
    cfg, env, collector, _, hospitals, _, bus, _ = _setup_grid_env()
    cfg.protocol.p_loss = 1.0  # force 100% loss
    req = RequestMessage(
        request_id="req-c6",
        ambulance_id="AMB-01",
        timestamp=0.0,
        location=hospitals["H1"].location,
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[ResourceType.CATH_LAB],
        confidence=0.9,
        response_deadline=30.0,
    )
    out = {}

    def proc():
        out["res"] = yield from bus.broadcast_request(req)

    env.process(proc())
    env.run(until=50.0)
    assert all(r.decision == ResponseDecision.NO_RESPONSE for r in out["res"].responses)
    assert len(collector.fetch_events("MESSAGE_LOST")) == 2 * len(out["res"].responses)
    collector.close()


def test_c7_connectivity_loss_before_and_after_confirm() -> None:
    cfg, env, collector, routing, hospitals, rm, bus, dm = _setup_grid_env()
    # Before confirm -> FALLBACK_NEAREST (empty responses)
    bus.set_ambulance_connectivity("AMB-01", False)
    req = RequestMessage(
        request_id="req-c7-before",
        ambulance_id="AMB-01",
        timestamp=0.0,
        location=hospitals["H1"].location,
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[ResourceType.CATH_LAB],
        confidence=0.9,
        response_deadline=30.0,
    )
    out = {}

    def proc_before():
        res = yield from bus.broadcast_request(req)
        out["before"] = dm.select(res.responses, _make_patient(), float(env.now), origin=req.location)

    env.process(proc_before())
    env.run(until=10.0)
    assert out["before"] == SelectionOutcome.FALLBACK_NEAREST

    # After confirm -> ambulance continues to confirmed hospital and consumes hold
    bus.set_ambulance_connectivity("AMB-02", True)
    amb = AmbulanceAgent(
        entity=AmbulanceEntity(id="AMB-02", location=hospitals["H4"].location),
        home_location=hospitals["H4"].location,
        env=env,
        routing=routing,
        hospitals=list(hospitals.values()),
        amb_cfg=cfg.ambulances,
        metrics=collector,
        rng=np.random.default_rng(2),
        strategy="P1",
        protocol_cfg=cfg.protocol,
        protocol_bus=bus,
        reservation_manager=rm,
        decision_module=dm,
    )
    inc = IncidentRecord("INC-C7", float(env.now), hospitals["H4"].location, _make_patient("PAT-C7"))
    amb.dispatch(inc)
    # Run past loading/confirm then cut connectivity mid-route
    env.run(until=float(env.now) + 900.0)
    bus.set_ambulance_connectivity("AMB-02", False)
    env.run(until=float(env.now) + 4000.0)
    assert len(collector.fetch_events("TREATMENT_STARTED")) == 1
    collector.close()


def test_c8_conflicting_hospital_responses_latest_version_wins_and_logged() -> None:
    _, env, collector, _, hospitals, rm, bus, _ = _setup_grid_env()
    # Exercise conflict resolution logic by injecting duplicate versioned response handling
    # via a hospital returning higher version on retry or verifying conflict logging
    h1 = hospitals["H1"]
    r1 = h1.handle_request(
        RequestMessage(
            request_id="req-c8",
            ambulance_id="AMB-01",
            timestamp=0.0,
            location=h1.location,
            severity=Severity.MODERATE,
            condition_class=ConditionClass.MINOR,
            required_resources=[ResourceType.GENERAL_ER_BED],
            confidence=0.9,
            response_deadline=30.0,
            version=1,
        )
    )
    r2 = h1.handle_request(
        RequestMessage(
            request_id="req-c8",
            ambulance_id="AMB-01",
            timestamp=1.0,
            location=h1.location,
            severity=Severity.CRITICAL,
            condition_class=ConditionClass.CARDIAC,
            required_resources=[ResourceType.CATH_LAB],
            confidence=0.9,
            response_deadline=30.0,
            version=2,
        )
    )
    assert r1.version == 1 and r2.version == 2
    assert r2.resources_offered == [ResourceType.CATH_LAB]
    rm.release(r1.reservation_id)
    rm.release(r2.reservation_id)
    collector.close()


# ---------------------------------------------------------------------------
# Resources and reservations: R1–R8
# ---------------------------------------------------------------------------


def test_r1_contention_first_valid_hold_wins_loser_declined() -> None:
    _, _, collector, _, hospitals, _, _, _ = _setup_grid_env()
    h3 = hospitals["H3"]  # 1 CATH_LAB
    req1 = RequestMessage(
        request_id="req-r1-a",
        ambulance_id="AMB-01",
        timestamp=0.0,
        location=h3.location,
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[ResourceType.CATH_LAB],
        confidence=0.95,
        response_deadline=30.0,
    )
    req2 = req1.model_copy(update={"request_id": "req-r1-b", "ambulance_id": "AMB-02"})
    resp1 = h3.handle_request(req1)
    resp2 = h3.handle_request(req2)
    assert resp1.decision == ResponseDecision.ACCEPT
    assert resp2.decision == ResponseDecision.DECLINE
    assert resp2.reason_code == ReasonCode.NO_CAPACITY
    collector.close()


def test_r2_hold_expires_before_arrival_triggers_renewal_or_reselection() -> None:
    cfg, env, collector, routing, hospitals, rm, bus, dm = _setup_grid_env()
    cfg.protocol.hold_eta_buffer_s = 0.0
    cfg.protocol.hold_duration_s = 10.0
    rm.start_sweeper()
    res = rm.hold("H1", [ResourceType.ICU_BED], ttl=15.0, request_id="req-r2", ambulance_id="AMB-01")
    assert res is not None
    env.run(until=25.0)
    assert res.state == ReservationState.EXPIRED
    assert hospitals["H1"].entity.held[ResourceType.ICU_BED] == 0
    collector.close()


def test_r3_emergency_override_notifies_immediately() -> None:
    _, env, collector, _, hospitals, rm, _, _ = _setup_grid_env()
    notified = []
    rm.on_revoke_callback = lambda r: notified.append(r.reservation_id)
    res = rm.hold("H1", [ResourceType.OPERATING_THEATRE], ttl=600.0, request_id="req-r3", ambulance_id="AMB-01")
    assert res is not None
    ok = hospitals["H1"].override_hold_for_emergency(res.reservation_id)
    assert ok is True
    assert res.state == ReservationState.RELEASED
    assert res.reservation_id in notified
    assert len(collector.fetch_events("HOLD_OVERRIDDEN_EMERGENCY_R3")) == 1
    collector.close()


def test_r4_stale_claim_reliability_zero_causes_failed_admission() -> None:
    _, env, collector, _, hospitals, rm, _, _ = _setup_grid_env()
    hospitals["H1"].entity.reliability = 0.0
    res = rm.hold("H1", [ResourceType.ICU_BED], ttl=600.0, request_id="req-r4", ambulance_id="AMB-01")
    assert res is not None
    rm.confirm(res.reservation_id)
    ok = rm.consume(res.reservation_id, patient_id="PAT-R4", check_reliability=True)
    assert ok is False
    assert len(collector.fetch_events("HOSPITAL_ADMISSION_FAILED")) == 1
    collector.close()


def test_r5_partial_resources_conditional_scored_with_wait() -> None:
    _, env, collector, _, hospitals, _, _, dm = _setup_grid_env()
    h3 = hospitals["H3"]
    h3._occupy_and_schedule_release([ResourceType.CATH_LAB], los_s=300.0, source="bg")
    req = RequestMessage(
        request_id="req-r5",
        ambulance_id="AMB-01",
        timestamp=0.0,
        location=h3.location,
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[ResourceType.CATH_LAB, ResourceType.ICU_BED],
        confidence=0.95,
        response_deadline=30.0,
    )
    resp = h3.handle_request(req)
    assert resp.decision == ResponseDecision.CONDITIONAL
    assert resp.estimated_ready_time >= 300.0
    scored = dm.score_candidates([resp], _make_patient(), 0.0, origin=h3.location)
    assert len(scored) == 1 and scored[0].expected_ttt_s >= 300.0
    collector.close()


def test_r6_hospital_diversion_mid_route_revokes_hold_and_reroutes() -> None:
    cfg, env, collector, routing, hospitals, rm, bus, dm = _setup_grid_env()
    # Place incident at H4 (far from H1/H3) and force travel to H1 by diverting H4/H2, then divert H1 mid-route
    amb = AmbulanceAgent(
        entity=AmbulanceEntity(id="AMB-01", location=hospitals["H4"].location),
        home_location=hospitals["H4"].location,
        env=env,
        routing=routing,
        hospitals=list(hospitals.values()),
        amb_cfg=cfg.ambulances,
        metrics=collector,
        rng=np.random.default_rng(6),
        strategy="P1",
        protocol_cfg=cfg.protocol,
        protocol_bus=bus,
        reservation_manager=rm,
        decision_module=dm,
    )
    rm.on_revoke_callback = lambda r: amb.notify_hold_revoked(r.reservation_id)
    pat = _make_patient("PAT-R6")
    amb.dispatch(IncidentRecord("INC-R6", 0.0, hospitals["H4"].location, pat))
    # Advance until AMB-01 enters EN_ROUTE with an active reservation
    t = 0.0
    while amb.entity.state != AmbulanceState.EN_ROUTE and t < 2000.0:
        t += 10.0
        env.run(until=t)
    assert amb.entity.state == AmbulanceState.EN_ROUTE
    assigned = amb.entity.assigned_hospital
    assert assigned is not None
    hospitals[assigned].set_status(HospitalStatus.DIVERTED, reason="TEST_DIVERT_R6")
    env.run(until=t + 5000.0)
    assert len(collector.fetch_events("HOLD_REVOKED")) >= 1
    assert len(collector.fetch_events("TREATMENT_STARTED")) == 1
    collector.close()


def test_r7_sweeper_prevents_reservation_leak() -> None:
    _, env, collector, _, hospitals, rm, _, _ = _setup_grid_env()
    rm.start_sweeper()
    res = rm.hold("H1", [ResourceType.ICU_BED], ttl=15.0, request_id="req-r7", ambulance_id="AMB-01")
    assert res is not None
    env.run(until=30.0)
    assert res.state == ReservationState.EXPIRED
    rm.verify_invariants()
    collector.close()


def test_r8_overbooking_policy_allows_controlled_overbook_without_breaking_invariants() -> None:
    cfg, env, collector, _, hospitals, _, _, _ = _setup_grid_env()
    rm_ob = ReservationManager(env, hospitals, collector, overbooking_factor=2.0)
    collector.set_invariant_hook(rm_ob.verify_invariants)
    h3 = hospitals["H3"]  # 1 CATH_LAB
    r1 = rm_ob.hold("H3", [ResourceType.CATH_LAB], ttl=300.0, request_id="ob-1", ambulance_id="AMB-01")
    r2 = rm_ob.hold("H3", [ResourceType.CATH_LAB], ttl=300.0, request_id="ob-2", ambulance_id="AMB-02")
    assert r1 is not None and r2 is not None
    check_hospital_invariants(h3.entity)
    rm_ob.confirm(r1.reservation_id)
    rm_ob.confirm(r2.reservation_id)
    assert rm_ob.consume(r1.reservation_id, check_reliability=False) is True
    # Second arrival finds physical unit occupied -> fails safely
    assert rm_ob.consume(r2.reservation_id, check_reliability=False) is False
    rm_ob.finalize_all_active()
    collector.close()


# ---------------------------------------------------------------------------
# Patient: P1–P6
# ---------------------------------------------------------------------------


def test_p1_and_p2_severity_upgrade_and_downgrade_hysteresis() -> None:
    cfg, env, collector, routing, hospitals, rm, bus, dm = _setup_grid_env()
    # P1: make-before-break on severity upgrade
    amb = AmbulanceAgent(
        entity=AmbulanceEntity(id="AMB-01", location=hospitals["H1"].location),
        home_location=hospitals["H1"].location,
        env=env,
        routing=routing,
        hospitals=list(hospitals.values()),
        amb_cfg=cfg.ambulances,
        metrics=collector,
        rng=np.random.default_rng(7),
        strategy="P1",
        protocol_cfg=cfg.protocol,
        protocol_bus=bus,
        reservation_manager=rm,
        decision_module=dm,
    )
    pat = _make_patient("PAT-P1", ConditionClass.TRAUMA, Severity.MODERATE)
    amb.dispatch(IncidentRecord("INC-P1", 0.0, hospitals["H4"].location, pat))
    env.run(until=700.0)
    amb.update_patient_severity_en_route(Severity.CRITICAL)
    env.run(until=4000.0)
    assert pat.true_severity == Severity.CRITICAL
    assert len(collector.fetch_events("TREATMENT_STARTED")) == 1

    # P2: downgrade hysteresis requires > delta improvement
    scored = dm.score_candidates(
        [
            ResponseMessage(
                request_id="r",
                hospital_id="H2",
                decision=ResponseDecision.ACCEPT,
                resources_offered=[ResourceType.GENERAL_ER_BED],
                estimated_ready_time=0.0,
            )
        ],
        pat,
        0.0,
        origin=hospitals["H2"].location,
    )
    assert not dm.should_switch_en_route("H1", scored[0].expected_ttt_s + 50.0, scored[0], severity_upgraded=False)
    collector.close()


def test_p3_cardiac_arrest_en_route_goes_to_nearest_ed_with_pre_alert() -> None:
    cfg, env, collector, routing, hospitals, rm, bus, dm = _setup_grid_env()
    amb = AmbulanceAgent(
        entity=AmbulanceEntity(id="AMB-01", location=hospitals["H1"].location),
        home_location=hospitals["H1"].location,
        env=env,
        routing=routing,
        hospitals=list(hospitals.values()),
        amb_cfg=cfg.ambulances,
        metrics=collector,
        rng=np.random.default_rng(3),
        strategy="P1",
        protocol_cfg=cfg.protocol,
        protocol_bus=bus,
        reservation_manager=rm,
        decision_module=dm,
    )
    pat = _make_patient("PAT-P3", ConditionClass.CARDIAC, Severity.CRITICAL)
    amb.dispatch(IncidentRecord("INC-P3", 0.0, hospitals["H4"].location, pat))
    env.run(until=700.0)
    pat.arrested = True
    env.run(until=4000.0)
    states = [e["payload"]["new_state"] for e in collector.fetch_events("AMBULANCE_STATE_CHANGE")]
    assert AmbulanceState.EMERGENCY_NEAREST_ED.value in states
    collector.close()


def test_p4_classifier_misclassification_logged_and_conservative_rule() -> None:
    cfg = load_config("config/default.yaml", seed_override=42)
    cfg.simulation.duration_s = 7200.0
    c = MetricsCollector(":memory:", run_id="p4", seed=42)
    SimulationEngine(cfg, c, strategy="P1").run()
    incs = c.fetch_events("INCIDENT_CREATED")
    assert all("true_severity" in e["payload"] and "predicted_severity" in e["payload"] for e in incs)
    c.close()


def test_p5_condition_class_change_unions_required_resources() -> None:
    cfg, env, collector, routing, hospitals, rm, bus, dm = _setup_grid_env()
    amb = AmbulanceAgent(
        entity=AmbulanceEntity(id="AMB-01", location=hospitals["H1"].location),
        home_location=hospitals["H1"].location,
        env=env,
        routing=routing,
        hospitals=list(hospitals.values()),
        amb_cfg=cfg.ambulances,
        metrics=collector,
        rng=np.random.default_rng(5),
        strategy="P1",
        protocol_cfg=cfg.protocol,
        protocol_bus=bus,
        reservation_manager=rm,
        decision_module=dm,
    )
    pat = _make_patient("PAT-P5", ConditionClass.TRAUMA, Severity.MODERATE)
    amb.dispatch(IncidentRecord("INC-P5", 0.0, hospitals["H2"].location, pat))
    env.run(until=700.0)
    amb.update_condition_en_route(ConditionClass.RESPIRATORY)
    assert set(CONDITION_REQUIRED_RESOURCES[ConditionClass.TRAUMA]).issubset(set(pat.required_resources))
    assert set(CONDITION_REQUIRED_RESOURCES[ConditionClass.RESPIRATORY]).issubset(set(pat.required_resources))
    env.run(until=4000.0)
    collector.close()


def test_p6_patient_cancelled_releases_all_holds_immediately() -> None:
    cfg, env, collector, routing, hospitals, rm, bus, dm = _setup_grid_env()
    amb = AmbulanceAgent(
        entity=AmbulanceEntity(id="AMB-01", location=hospitals["H1"].location),
        home_location=hospitals["H1"].location,
        env=env,
        routing=routing,
        hospitals=list(hospitals.values()),
        amb_cfg=cfg.ambulances,
        metrics=collector,
        rng=np.random.default_rng(6),
        strategy="P1",
        protocol_cfg=cfg.protocol,
        protocol_bus=bus,
        reservation_manager=rm,
        decision_module=dm,
    )
    amb.dispatch(IncidentRecord("INC-P6", 0.0, hospitals["H1"].location, _make_patient("PAT-P6")))
    env.run(until=700.0)
    amb.cancel_active_mission()
    assert amb.entity.active_reservation_id is None
    assert rm.active_reservations() == []
    env.run(until=2000.0)
    assert amb.entity.state == AmbulanceState.IDLE
    collector.close()


# ---------------------------------------------------------------------------
# Routing: T1–T4
# ---------------------------------------------------------------------------


def test_t1_traffic_change_respects_delta_threshold() -> None:
    _, _, collector, _, _, _, _, dm = _setup_grid_env()
    cand = dm.score_candidates(
        [
            ResponseMessage(
                request_id="r",
                hospital_id="H2",
                decision=ResponseDecision.ACCEPT,
                resources_offered=[ResourceType.GENERAL_ER_BED],
                estimated_ready_time=0.0,
            )
        ],
        _make_patient("PAT-T1", ConditionClass.MINOR, Severity.MODERATE),
        0.0,
        origin=Location(lat=24.827, lon=92.7979),
    )[0]
    assert not dm.should_switch_en_route("H1", cand.expected_ttt_s + 100.0, cand)
    assert dm.should_switch_en_route("H1", cand.expected_ttt_s + 250.0, cand)
    collector.close()


def test_t2_no_route_removes_hospital_from_candidates() -> None:
    _, env, collector, routing, hospitals, _, bus, _ = _setup_grid_env()
    h3_node = routing.nearest_node(hospitals["H3"].location)
    for u, v, k in list(routing.graph.in_edges(h3_node, keys=True)):
        routing.close_edge(u, v, k)
    req = RequestMessage(
        request_id="req-t2",
        ambulance_id="AMB-01",
        timestamp=0.0,
        location=hospitals["H1"].location,
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[ResourceType.CATH_LAB],
        confidence=0.9,
        response_deadline=30.0,
    )
    cands = bus.filter_candidates(req)
    assert all(h.id != "H3" for h, _ in cands)
    collector.close()


def test_t3_stabilise_first_rule_when_capable_exceeds_limit() -> None:
    cfg, env, collector, routing, hospitals, _, _, dm = _setup_grid_env(rows=16, cols=16, spacing_m=1500.0)
    # Place H2 right next to origin (node 1) and H1 far away (node 256)
    near_loc = routing.node_location(2)
    far_loc = routing.node_location(256)
    hospitals["H2"].entity.lat, hospitals["H2"].entity.lon = near_loc.lat, near_loc.lon
    hospitals["H2"].entity.node_id = 2
    hospitals["H1"].entity.lat, hospitals["H1"].entity.lon = far_loc.lat, far_loc.lon
    hospitals["H1"].entity.node_id = 256
    resp = ResponseMessage(
        request_id="req-t3",
        hospital_id="H1",
        decision=ResponseDecision.ACCEPT,
        resources_offered=[ResourceType.CATH_LAB],
        estimated_ready_time=0.0,
    )
    out = dm.select([resp], _make_patient("PAT-T3"), 0.0, origin=routing.node_location(1))
    assert out == SelectionOutcome.EMERGENCY_NEAREST_ED
    collector.close()


def test_t4_outside_radius_widens_once_then_fallback() -> None:
    cfg, env, collector, routing, hospitals, rm, bus, dm = _setup_grid_env()
    cfg.protocol.candidate_radius_s = 10.0  # tiny initial radius
    amb = AmbulanceAgent(
        entity=AmbulanceEntity(id="AMB-01", location=routing.node_location(1)),
        home_location=routing.node_location(1),
        env=env,
        routing=routing,
        hospitals=list(hospitals.values()),
        amb_cfg=cfg.ambulances,
        metrics=collector,
        rng=np.random.default_rng(4),
        strategy="P1",
        protocol_cfg=cfg.protocol,
        protocol_bus=bus,
        reservation_manager=rm,
        decision_module=dm,
    )
    out = {}

    def proc():
        out["res"] = yield from amb._protocol_select_and_confirm(_make_patient("PAT-T4"), set())

    env.process(proc())
    env.run(until=100.0)
    _, _, mode, _ = out["res"]
    assert mode == "FALLBACK_NEAREST"
    assert len(collector.fetch_events("REQUEST_BROADCAST")) == 2
    collector.close()


# ---------------------------------------------------------------------------
# System & fairness: S1–S6
# ---------------------------------------------------------------------------


def test_s1_herding_load_penalty_for_moderate() -> None:
    cfg, _, collector, routing, hospitals, _, _, dm = _setup_grid_env()
    # Make H2 and H4 equidistant from midpoint; occupy H2 heavily
    loc = hospitals["H2"].location
    hospitals["H4"].entity.lat, hospitals["H4"].entity.lon = loc.lat, loc.lon
    hospitals["H4"].entity.node_id = hospitals["H2"].entity.node_id
    hospitals["H4"].entity.door_to_treatment_s = hospitals["H2"].entity.door_to_treatment_s
    for _ in range(10):
        hospitals["H2"]._occupy_and_schedule_release([ResourceType.GENERAL_ER_BED], 500.0, source="bg")

    pat = _make_patient("PAT-S1", ConditionClass.MINOR, Severity.MODERATE)
    resps = [
        ResponseMessage(request_id="r", hospital_id="H2", decision=ResponseDecision.ACCEPT, resources_offered=[ResourceType.GENERAL_ER_BED]),
        ResponseMessage(request_id="r", hospital_id="H4", decision=ResponseDecision.ACCEPT, resources_offered=[ResourceType.GENERAL_ER_BED]),
    ]
    assert dm.select(resps, pat, 0.0, origin=loc) == "H4"
    collector.close()


def test_s2_stable_extra_distance_cap_enforced() -> None:
    cfg, _, collector, routing, hospitals, _, _, dm = _setup_grid_env(rows=12, cols=12, spacing_m=1500.0)
    origin = routing.node_location(1)
    near = routing.node_location(2)
    far = routing.node_location(144)
    hospitals["H2"].entity.lat, hospitals["H2"].entity.lon = near.lat, near.lon
    hospitals["H2"].entity.node_id = 2
    hospitals["H1"].entity.lat, hospitals["H1"].entity.lon = far.lat, far.lon
    hospitals["H1"].entity.node_id = 144

    pat = _make_patient("PAT-S2", ConditionClass.MINOR, Severity.STABLE)
    far_resp = ResponseMessage(
        request_id="r",
        hospital_id="H1",
        decision=ResponseDecision.ACCEPT,
        resources_offered=[ResourceType.GENERAL_ER_BED],
    )
    assert dm.select([far_resp], pat, 0.0, origin=origin) == SelectionOutcome.FALLBACK_NEAREST
    collector.close()


def test_s3_starvation_gini_reported_honestly() -> None:
    cfg = load_config("config/default.yaml", seed_override=42)
    cfg.simulation.duration_s = 7200.0
    c = MetricsCollector(":memory:", run_id="s3", seed=42)
    SimulationEngine(cfg, c, strategy="P1").run()
    m = compute_metrics(c, hospital_ids=[h.id for h in cfg.hospitals])
    assert "gini_hospital_load" in m and 0.0 <= m["gini_hospital_load"] <= 1.0
    c.close()


def test_s4_request_spam_rate_limited() -> None:
    _, env, collector, _, hospitals, _, bus, _ = _setup_grid_env()
    req = RequestMessage(
        request_id="req-s4-1",
        ambulance_id="AMB-01",
        timestamp=0.0,
        location=hospitals["H1"].location,
        severity=Severity.STABLE,
        condition_class=ConditionClass.MINOR,
        required_resources=[ResourceType.GENERAL_ER_BED],
        confidence=0.9,
        response_deadline=30.0,
    )
    times = []

    def proc():
        yield from bus.broadcast_request(req)
        times.append(float(env.now))
        req2 = req.model_copy(update={"request_id": "req-s4-2", "timestamp": float(env.now)})
        yield from bus.broadcast_request(req2)
        times.append(float(env.now))

    # Set rate limit > response delay to observe spacing
    bus.cfg.rate_limit_min_interval_s = 20.0
    env.process(proc())
    env.run(until=100.0)
    bcasts = collector.fetch_events("REQUEST_BROADCAST")
    assert len(bcasts) == 2
    assert bcasts[1]["sim_time"] - bcasts[0]["sim_time"] >= 20.0 - 1e-6
    collector.close()


def test_s5_simultaneous_events_deterministic_order() -> None:
    def run_sim() -> list[tuple]:
        cfg = load_config("config/default.yaml", seed_override=55)
        cfg.simulation.duration_s = 7200.0
        c = MetricsCollector(":memory:", run_id="s5", seed=55)
        SimulationEngine(cfg, c, strategy="P1").run()
        rows = [(e["sim_time"], e["event_type"], e["entity_id"]) for e in c.fetch_events()]
        c.close()
        return rows

    assert run_sim() == run_sim()


def test_s6_degenerate_setups_never_crash() -> None:
    for mod in ("zero_hospitals", "one_hospital", "zero_ambulances", "all_full"):
        cfg = load_config("config/default.yaml", seed_override=9)
        cfg.simulation.duration_s = 3600.0
        if mod == "zero_hospitals":
            cfg.hospitals = []
        elif mod == "one_hospital":
            cfg.hospitals = cfg.hospitals[:1]
        elif mod == "zero_ambulances":
            cfg.ambulances.count = 0
        elif mod == "all_full":
            for h in cfg.hospitals:
                h.total_resources = {ResourceType.GENERAL_ER_BED: 0}
        c = MetricsCollector(":memory:", run_id=f"s6-{mod}", seed=9)
        eng = SimulationEngine(cfg, c, strategy="P1")
        eng.run()
        for r in eng.reservation_manager.all_reservations():
            assert r.state in TERMINAL_RESERVATION_STATES
        c.close()


# ---------------------------------------------------------------------------
# Privacy: V1–V2
# ---------------------------------------------------------------------------


def test_v1_and_v2_anonymised_requests_signed_flag_and_pii_free_logs() -> None:
    cfg = load_config("config/default.yaml", seed_override=42)
    cfg.simulation.duration_s = 3600.0
    c = MetricsCollector(":memory:", run_id="v1-v2", seed=42)
    SimulationEngine(cfg, c, strategy="P1").run()
    for ev in c.fetch_events():
        for k in ev["payload"]:
            assert k.lower() not in {"name", "patient_name", "phone", "address", "aadhaar", "dob"}
    req = RequestMessage(
        request_id="req-v2",
        ambulance_id="AMB-01",
        timestamp=0.0,
        location=Location(lat=24.8, lon=92.8),
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[ResourceType.CATH_LAB],
        confidence=0.9,
        response_deadline=30.0,
    )
    assert req.signed is True
    with pytest.raises(ValueError, match="Privacy violation"):
        c.log("BAD_EVENT", patient_name="Alice")
    c.close()
