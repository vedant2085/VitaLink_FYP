"""Unit tests for Step 6 ReservationManager, HospitalAgent protocol, and ProtocolBus."""

from __future__ import annotations

import numpy as np
import pytest
import simpy

from src.agents.hospital import HospitalAgent
from src.metrics.collector import MetricsCollector
from src.protocol.bus import ProtocolBus
from src.protocol.messages import (
    HospitalStatus,
    Location,
    ReasonCode,
    RequestMessage,
    ReservationState,
    ResourceType,
    ResponseDecision,
    Severity,
    ConditionClass,
    check_hospital_invariants,
)
from src.protocol.reservation import ReservationManager
from src.sim.routing import RoadRoutingService, build_synthetic_grid_graph
from src.sim.scenario import load_config


def _make_setup(seed: int = 42):
    cfg = load_config("config/default.yaml", seed_override=seed)
    env = simpy.Environment()
    collector = MetricsCollector(":memory:", run_id="step6-test", seed=seed)
    collector.attach_clock(lambda: float(env.now))
    grid = build_synthetic_grid_graph(rows=6, cols=6, spacing_m=500.0)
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

    collector.set_invariant_hook(rm.verify_invariants)
    return cfg, env, collector, routing, hospitals, rm


def test_reservation_lifecycle_and_atomic_hold() -> None:
    _, env, collector, _, hospitals, rm = _make_setup()
    h3 = hospitals["H3"]  # has 1 CATH_LAB, 6 ICU_BED, 1 CARDIOLOGIST_ON_CALL
    needed = [ResourceType.CATH_LAB, ResourceType.ICU_BED, ResourceType.CARDIOLOGIST_ON_CALL]

    r1 = rm.hold("H3", needed, ttl=600.0, request_id="req-1", ambulance_id="AMB-01")
    assert r1 is not None
    assert r1.state == ReservationState.HELD
    assert h3.entity.available[ResourceType.CATH_LAB] == 0
    assert h3.entity.held[ResourceType.CATH_LAB] == 1

    # Second hold for last CATH_LAB must fail atomically without touching ICU_BED
    icu_before = h3.entity.available[ResourceType.ICU_BED]
    r2 = rm.hold("H3", needed, ttl=600.0, request_id="req-2", ambulance_id="AMB-02")
    assert r2 is None
    assert h3.entity.available[ResourceType.ICU_BED] == icu_before

    # Confirm and consume r1
    rm.confirm(r1.reservation_id, new_ttl=900.0)
    assert r1.state == ReservationState.CONFIRMED
    ok = rm.consume(r1.reservation_id, patient_id="PAT-1", check_reliability=False)
    assert ok is True
    assert r1.state == ReservationState.CONSUMED
    assert h3.entity.held[ResourceType.CATH_LAB] == 0
    assert h3.entity.occupied[ResourceType.CATH_LAB] == 1
    check_hospital_invariants(h3.entity)
    collector.close()


def test_reservation_sweeper_expires_due_holds() -> None:
    _, env, collector, _, hospitals, rm = _make_setup()
    rm.start_sweeper()
    r = rm.hold("H1", [ResourceType.ICU_BED], ttl=25.0, request_id="req-exp", ambulance_id="AMB-01")
    assert r is not None
    assert hospitals["H1"].entity.held[ResourceType.ICU_BED] == 1

    env.run(until=35.0)
    assert r.state == ReservationState.EXPIRED
    assert hospitals["H1"].entity.held[ResourceType.ICU_BED] == 0
    assert hospitals["H1"].entity.available[ResourceType.ICU_BED] == hospitals["H1"].entity.total[ResourceType.ICU_BED]
    collector.close()


def test_hospital_handle_request_idempotency_and_conditional() -> None:
    _, env, collector, _, hospitals, rm = _make_setup()
    h3 = hospitals["H3"]
    req = RequestMessage(
        request_id="req-idem",
        ambulance_id="AMB-01",
        timestamp=0.0,
        location=h3.location,
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[
            ResourceType.CATH_LAB,
            ResourceType.ICU_BED,
            ResourceType.CARDIOLOGIST_ON_CALL,
        ],
        confidence=0.9,
        response_deadline=30.0,
        version=1,
    )
    resp1 = h3.handle_request(req)
    resp2 = h3.handle_request(req)
    assert resp1.decision == ResponseDecision.ACCEPT
    assert resp1.reservation_id == resp2.reservation_id
    assert h3.entity.held[ResourceType.CATH_LAB] == 1

    # Occupy CATH_LAB directly? No, it's held; release first then occupy CATH_LAB -> CONDITIONAL
    rm.release(resp1.reservation_id)
    h3._occupy_and_schedule_release([ResourceType.CATH_LAB], los_s=300.0, source="bg")
    req_v2 = req.model_copy(update={"request_id": "req-cond", "version": 1})
    resp_cond = h3.handle_request(req_v2)
    assert resp_cond.decision == ResponseDecision.CONDITIONAL
    assert resp_cond.reservation_id is None  # A3: no hold on CONDITIONAL
    assert resp_cond.estimated_ready_time > 0.0
    collector.close()


def test_protocol_bus_broadcast_confirm_release_and_late_c4() -> None:
    cfg, env, collector, routing, hospitals, rm = _make_setup()
    cfg.protocol.p_loss = 0.0
    bus = ProtocolBus(
        env,
        routing,
        hospitals,
        rm,
        cfg.protocol,
        collector,
        np.random.default_rng(10),
    )

    # Make H3 respond very slowly (after W=30s) to trigger C4 late response hold release
    hospitals["H3"].spec.response_delay_mean_s = 45.0
    hospitals["H3"].spec.response_delay_std_s = 0.0

    req = RequestMessage(
        request_id="req-bus-1",
        ambulance_id="AMB-01",
        timestamp=0.0,
        location=hospitals["H1"].location,
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[
            ResourceType.CATH_LAB,
            ResourceType.ICU_BED,
            ResourceType.CARDIOLOGIST_ON_CALL,
        ],
        confidence=0.95,
        response_deadline=30.0,
    )

    outcome = {}

    def runner():
        res = yield from bus.broadcast_request(req)
        outcome["res"] = res
        accepts = [r for r in res.responses if r.decision == ResponseDecision.ACCEPT]
        assert len(accepts) == 1
        assert accepts[0].hospital_id == "H1"
        confirmed = bus.confirm_and_release_others(
            accepts[0],
            res.responses,
            ambulance_id="AMB-01",
            eta_seconds=300.0,
        )
        outcome["confirmed"] = confirmed

    env.process(runner())
    env.run(until=60.0)

    assert outcome["confirmed"] is not None
    assert outcome["confirmed"].state == ReservationState.CONFIRMED
    # H3's late response at t=45s must have had its hold released by C4
    assert hospitals["H3"].entity.held[ResourceType.CATH_LAB] == 0
    late_events = collector.fetch_events("LATE_RESPONSE_IGNORED")
    assert len(late_events) == 1
    collector.close()


def test_protocol_bus_candidate_cap_logs_eligible_and_selected_counts() -> None:
    cfg, env, collector, routing, hospitals, rm = _make_setup(seed=77)
    cfg.protocol.max_candidates = 1
    bus = ProtocolBus(
        env,
        routing,
        hospitals,
        rm,
        cfg.protocol,
        collector,
        np.random.default_rng(77),
    )
    request = RequestMessage(
        request_id="req-capped",
        ambulance_id="AMB-77",
        timestamp=0.0,
        location=hospitals["H1"].location,
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[
            ResourceType.CATH_LAB,
            ResourceType.ICU_BED,
            ResourceType.CARDIOLOGIST_ON_CALL,
        ],
        confidence=0.9,
        response_deadline=30.0,
    )

    def run_request():
        yield from bus.broadcast_request(request)

    env.process(run_request())
    env.run(until=35.0)
    event = collector.fetch_events("REQUEST_BROADCAST")[0]
    assert event["payload"]["candidate_count"] == 1
    assert event["payload"]["eligible_candidate_count"] >= 1
    assert len(event["payload"]["candidates"]) == 1
    collector.close()


def test_hospital_diversion_revokes_holds_r6() -> None:
    _, env, collector, _, hospitals, rm = _make_setup()
    r = rm.hold("H1", [ResourceType.ICU_BED], ttl=600.0, request_id="req-div", ambulance_id="AMB-03")
    assert r is not None
    revocations = hospitals["H1"].set_status(HospitalStatus.DIVERTED, reason="INTERNAL_DIVERSION")
    assert len(revocations) == 1
    assert revocations[0].reason_code == ReasonCode.REVOKED_DIVERSION
    assert r.state == ReservationState.RELEASED
    assert hospitals["H1"].entity.held[ResourceType.ICU_BED] == 0
    collector.close()
