"""Regression tests for the fixes made after the code review.

1. NEWS2 rule baseline must not score 0 for fractional vitals that fall between integer bands.
2. The low-confidence conservative severity rule (P4) must be applied exactly once.
3. hungarian_assign must respect per-resource capacity (not just head count per hospital).
4. Strategy-dependent hospital draws must not shift the background-load RNG stream.
"""

from __future__ import annotations

import numpy as np
import pytest
import simpy

from src.agents.hospital import HospitalAgent
from src.decision.optimiser import OptimiserDemand, hungarian_assign
from src.decision.scoring import DecisionModule
from src.metrics.collector import MetricsCollector
from src.ml.classifier import RuleBasedNEWS2Classifier, _news2_subscores
from src.protocol.messages import (
    CONDITION_REQUIRED_RESOURCES,
    ConditionClass,
    ResourceType,
    Severity,
    SyntheticPatient,
    VitalsReading,
)
from src.sim.engine import SimulationEngine
from src.sim.routing import RoadRoutingService, build_synthetic_grid_graph
from src.sim.scenario import HospitalSpec, load_config

# ---------------------------------------------------------------------------
# 1. NEWS2 fractional vitals
# ---------------------------------------------------------------------------


def _reading(**overrides: float) -> VitalsReading:
    base = dict(
        timestamp=0.0,
        heart_rate=75.0,
        spo2=98.0,
        systolic_bp=120.0,
        diastolic_bp=80.0,
        respiratory_rate=16.0,
        temperature_c=36.8,
        ecg_abnormal=False,
    )
    base.update(overrides)
    return VitalsReading(**base)


@pytest.mark.parametrize(
    ("field", "value", "expected_score"),
    [
        ("spo2", 91.4, 3),
        ("spo2", 93.4, 2),
        ("spo2", 94.6, 1),
        ("respiratory_rate", 8.4, 3),
        ("respiratory_rate", 11.4, 1),
        ("respiratory_rate", 24.4, 2),
        ("systolic_bp", 90.4, 3),
        ("systolic_bp", 100.4, 2),
        ("systolic_bp", 110.4, 1),
        ("heart_rate", 50.4, 1),
        ("heart_rate", 110.4, 1),
        ("heart_rate", 130.4, 2),
        ("temperature_c", 35.04, 3),
        ("temperature_c", 38.14, 1),
        ("temperature_c", 39.04, 1),
    ],
)
def test_news2_fractional_vitals_never_fall_between_bands(field: str, value: float, expected_score: int) -> None:
    total, _ = _news2_subscores(_reading(**{field: value}))
    assert total == expected_score


def test_news2_integer_and_fractional_neighbours_agree() -> None:
    # A reading just above or below a whole number scores like that whole number.
    for spo2 in range(84, 100):
        assert _news2_subscores(_reading(spo2=spo2 + 0.2))[0] == _news2_subscores(_reading(spo2=float(spo2)))[0]
        assert _news2_subscores(_reading(spo2=spo2 - 0.2))[0] == _news2_subscores(_reading(spo2=float(spo2)))[0]


def test_rule_classifier_flags_severe_fractional_patient_as_critical() -> None:
    severe = _reading(
        heart_rate=130.5, spo2=91.5, systolic_bp=90.5, respiratory_rate=24.5, temperature_c=39.05
    )
    severity, _ = RuleBasedNEWS2Classifier().predict([severe])
    assert severity == Severity.CRITICAL


# ---------------------------------------------------------------------------
# 2. Conservative rule applied exactly once
# ---------------------------------------------------------------------------


def _engine() -> tuple[SimulationEngine, MetricsCollector]:
    cfg = load_config("config/default.yaml", seed_override=7)
    cfg.simulation.duration_s = 600.0
    cfg.logging.backend = "memory"
    collector = MetricsCollector(":memory:", run_id="review-fixes", seed=7)
    return SimulationEngine(cfg, collector, strategy="P1"), collector


def test_low_confidence_escalation_is_applied_exactly_once() -> None:
    engine, collector = _engine()
    engine.classifier.predict = lambda vitals: (Severity.STABLE, 0.55)  # type: ignore[method-assign]
    patient = engine._build_patient(1)

    assert patient.predicted_severity == Severity.STABLE  # raw model output, not pre-escalated
    assert patient.confidence == pytest.approx(0.55)
    # One level (STABLE -> MODERATE), not two (STABLE -> CRITICAL).
    assert engine.decision_module.effective_severity(patient) == Severity.MODERATE

    engine.classifier.predict = lambda vitals: (Severity.MODERATE, 0.90)  # type: ignore[method-assign]
    confident = engine._build_patient(2)
    assert engine.decision_module.effective_severity(confident) == Severity.MODERATE
    collector.close()


def test_en_route_upgrade_is_relative_to_effective_severity() -> None:
    engine, collector = _engine()
    amb = engine.ambulances[0]
    engine.classifier.predict = lambda vitals: (Severity.STABLE, 0.55)  # type: ignore[method-assign]

    # Effective severity is already MODERATE, so a report of MODERATE is not an upgrade ...
    amb._active_patient = engine._build_patient(1)
    amb.update_patient_severity_en_route(Severity.MODERATE)
    assert amb._en_route_severity_upgraded is False

    # ... but a report of CRITICAL is.
    amb._active_patient = engine._build_patient(2)
    amb.update_patient_severity_en_route(Severity.CRITICAL)
    assert amb._en_route_severity_upgraded is True
    collector.close()


# ---------------------------------------------------------------------------
# 3. Hungarian assignment respects per-resource capacity
# ---------------------------------------------------------------------------


def test_hungarian_does_not_oversubscribe_a_scarce_resource() -> None:
    cfg = load_config("config/default.yaml", seed_override=42)
    env = simpy.Environment()
    collector = MetricsCollector(":memory:", run_id="hungarian-capacity", seed=42)
    routing = RoadRoutingService(
        cfg.region, cfg.traffic, graph=build_synthetic_grid_graph(rows=6, cols=6, spacing_m=500.0)
    )

    # Plenty of ICU beds / ventilators but exactly ONE cath lab and ONE cardiologist per hospital.
    resources = {
        ResourceType.CATH_LAB: 1,
        ResourceType.ICU_BED: 5,
        ResourceType.CARDIOLOGIST_ON_CALL: 1,
        ResourceType.VENTILATOR: 5,
    }
    specs = [
        HospitalSpec(
            id=hid,
            name=hid,
            lat=routing.node_location(node).lat,
            lon=routing.node_location(node).lon,
            total_resources=dict(resources),
        )
        for hid, node in (("H_A", 1), ("H_B", 10))
    ]
    hospitals = {
        sp.id: HospitalAgent(sp, cfg.hospitals_config, env, collector, np.random.default_rng(i))
        for i, sp in enumerate(specs)
    }
    for h in hospitals.values():
        routing.snap_hospital(h.entity)
    dm = DecisionModule(hospitals, routing, cfg.protocol)

    def cardiac(pid: str) -> SyntheticPatient:
        return SyntheticPatient(
            id=pid,
            age_band="65-79",
            condition_class=ConditionClass.CARDIAC,
            true_severity=Severity.CRITICAL,
            predicted_severity=Severity.CRITICAL,
            confidence=0.95,
            required_resources=list(CONDITION_REQUIRED_RESOURCES[ConditionClass.CARDIAC]),
        )

    origin = routing.node_location(1)
    demands = [OptimiserDemand(f"AMB-0{i}", origin, cardiac(f"P{i}")) for i in (1, 2, 3)]
    assignment = hungarian_assign(demands, hospitals, routing, dm, 0.0)

    placed = [v for v in assignment.values() if v in hospitals]
    assert len(placed) == 2, assignment          # only two cath labs exist in total
    assert len(set(placed)) == 2, assignment      # never two ambulances on one hospital's single cath lab
    collector.close()


# ---------------------------------------------------------------------------
# 4. Strategy-dependent draws do not disturb the background-load stream
# ---------------------------------------------------------------------------


def test_protocol_draws_do_not_shift_background_stream() -> None:
    cfg = load_config("config/default.yaml", seed_override=42)
    env = simpy.Environment()
    collector = MetricsCollector(":memory:", run_id="rng-streams", seed=42)
    spec = cfg.hospitals[0]
    a = HospitalAgent(spec, cfg.hospitals_config, env, collector, np.random.default_rng(5))
    b = HospitalAgent(spec, cfg.hospitals_config, env, collector, np.random.default_rng(5))

    # Hospital A serves many protocol requests / ambulance admissions; B serves none.
    for _ in range(50):
        a._sample_response_delay_s()
        a._sample_los_s(a.protocol_rng)
        a.protocol_rng.random()

    assert [a.rng.random() for _ in range(5)] == [b.rng.random() for _ in range(5)]
    collector.close()
