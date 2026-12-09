"""Criticality- and resource-aware destination scoring module (Sections 8 & 13).

Implements expected time-to-treatment scoring, severity-dependent selection rules
(CRITICAL, MODERATE, STABLE with strict extra-distance cap), deterministic tie-breaking,
T3 stabilise-first limit, safety floor fallback, and make-before-break hysteresis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.agents.hospital import HospitalAgent
from src.decision.baselines import select_b0_nearest
from src.ml.classifier import apply_conservative_rule
from src.protocol.messages import (
    Location,
    ResponseDecision,
    ResponseMessage,
    SelectionOutcome,
    Severity,
    SyntheticPatient,
)
from src.sim.routing import RoadRoutingService
from src.sim.scenario import ProtocolConfig


@dataclass(frozen=True)
class CandidateScore:
    """Detailed scoring record for one ACCEPT or CONDITIONAL hospital response."""

    hospital_id: str
    response: ResponseMessage
    travel_time_s: float
    expected_start_time: float
    expected_ttt_s: float
    score_value: float
    reliability: float
    load_ratio: float


class DecisionModule:
    """Rule-based decision module implementing decision.select(responses, patient, now)."""

    def __init__(
        self,
        hospitals: dict[str, HospitalAgent],
        routing: RoadRoutingService,
        protocol_cfg: ProtocolConfig,
        *,
        default_origin: Location | None = None,
        use_criticality: bool = True,
        use_reliability: bool = True,
    ) -> None:
        self.hospitals = hospitals
        self.routing = routing
        self.cfg = protocol_cfg
        self.default_origin = default_origin
        self.use_criticality = use_criticality
        self.use_reliability = use_reliability

    def effective_severity(self, patient: SyntheticPatient) -> Severity:
        """Resolve effective severity using classifier prediction + conservative rule (P4)."""
        if not self.use_criticality:
            return Severity.MODERATE
        raw = patient.predicted_severity or patient.true_severity
        conf = 1.0 if patient.confidence is None else patient.confidence
        return apply_conservative_rule(raw, conf, self.cfg.low_confidence_threshold)

    def score_candidates(
        self,
        responses: list[ResponseMessage],
        patient: SyntheticPatient,
        now: float,
        *,
        origin: Location | None = None,
    ) -> list[CandidateScore]:
        """Compute Section 8 expected TTT and severity-aware scores for acceptable responses."""
        eff_sev = self.effective_severity(patient)
        src_loc = origin or self.default_origin
        options = [
            r
            for r in responses
            if r.decision in (ResponseDecision.ACCEPT, ResponseDecision.CONDITIONAL)
        ]

        scored: list[CandidateScore] = []
        for resp in options:
            hosp = self.hospitals.get(resp.hospital_id)
            if hosp is None:
                continue
            if src_loc is not None:
                travel_s = self.routing.travel_time(src_loc, hosp.location, now)
            else:
                travel_s = 0.0
            if math.isinf(travel_s):
                continue

            arrival = now + travel_s
            ready_at = now + resp.estimated_ready_time
            start = max(arrival, ready_at) + hosp.entity.door_to_treatment_s
            rel = hosp.entity.reliability if self.use_reliability else 1.0
            # Unheld CONDITIONAL carries additional contention risk vs guaranteed ACCEPT hold
            eff_rel = rel if resp.decision == ResponseDecision.ACCEPT else rel * 0.75
            expected_start = eff_rel * start + (1.0 - eff_rel) * (start + self.cfg.reroute_penalty_s)
            expected_ttt_s = expected_start - now
            load_ratio = hosp.current_load_ratio()

            if eff_sev == Severity.CRITICAL:
                score_val = expected_ttt_s
            elif eff_sev == Severity.MODERATE:
                score_val = expected_ttt_s + self.cfg.moderate_load_penalty_weight_s * load_ratio
            else:  # STABLE: choose nearest hospital that can treat (within cap)
                score_val = travel_s

            scored.append(
                CandidateScore(
                    hospital_id=hosp.id,
                    response=resp,
                    travel_time_s=travel_s,
                    expected_start_time=expected_start,
                    expected_ttt_s=expected_ttt_s,
                    score_value=score_val,
                    reliability=hosp.entity.reliability,
                    load_ratio=load_ratio,
                )
            )

        # Tie-breaker order (Section 8): score -> higher reliability -> lower load -> lower hospital id
        scored.sort(
            key=lambda c: (
                round(c.score_value, 6),
                -round(c.reliability, 6),
                round(c.load_ratio, 6),
                c.hospital_id,
            )
        )
        return scored

    def select_detailed(
        self,
        responses: list[ResponseMessage],
        patient: SyntheticPatient,
        now: float,
        *,
        origin: Location | None = None,
        excluded_hospital_ids: set[str] | None = None,
    ) -> tuple[str | SelectionOutcome, CandidateScore | None, list[CandidateScore]]:
        """Select best hospital_id or SelectionOutcome, returning full score breakdown."""
        if patient.arrested:
            return SelectionOutcome.EMERGENCY_NEAREST_ED, None, []

        scored = self.score_candidates(responses, patient, now, origin=origin)
        if not scored:
            return SelectionOutcome.FALLBACK_NEAREST, None, []

        eff_sev = self.effective_severity(patient)
        src_loc = origin or self.default_origin

        # STABLE rule (Section 8 & A4): enforce extra-distance cap strictly over nearest hospital
        if eff_sev == Severity.STABLE and src_loc is not None:
            nearest_hosp, nearest_tt = select_b0_nearest(
                src_loc,
                list(self.hospitals.values()),
                self.routing,
                now,
                excluded_hospital_ids=excluded_hospital_ids,
                max_candidates=self.cfg.max_candidates,
            )
            if nearest_hosp is not None and not math.isinf(nearest_tt):
                cap_s = nearest_tt + self.cfg.stable_extra_distance_cap_s
                within_cap = [c for c in scored if c.travel_time_s <= cap_s + 1e-6]
                if not within_cap:
                    return SelectionOutcome.FALLBACK_NEAREST, None, scored
                return within_cap[0].hospital_id, within_cap[0], scored

        best = scored[0]

        # T3 stabilise-first rule: if CRITICAL expected TTT exceeds limit and a nearer ED exists
        if (
            eff_sev == Severity.CRITICAL
            and best.expected_ttt_s > self.cfg.critical_stabilise_first_limit_s
            and src_loc is not None
        ):
            nearest_hosp, nearest_tt = select_b0_nearest(
                src_loc,
                list(self.hospitals.values()),
                self.routing,
                now,
                excluded_hospital_ids=excluded_hospital_ids,
                max_candidates=self.cfg.max_candidates,
            )
            if (
                nearest_hosp is not None
                and nearest_hosp.id != best.hospital_id
                and nearest_tt < best.travel_time_s
            ):
                return SelectionOutcome.EMERGENCY_NEAREST_ED, best, scored

        return best.hospital_id, best, scored

    def select(
        self,
        responses: list[ResponseMessage],
        patient: SyntheticPatient,
        now: float,
        *,
        origin: Location | None = None,
    ) -> str | SelectionOutcome:
        """Return selected hospital_id or a SelectionOutcome fallback (Section 13)."""
        outcome, _, _ = self.select_detailed(responses, patient, now, origin=origin)
        return outcome

    def should_switch_en_route(
        self,
        current_hospital_id: str,
        current_expected_ttt_s: float,
        new_score: CandidateScore,
        *,
        severity_upgraded: bool = False,
    ) -> bool:
        """Section 8 / T1 / P2 hysteresis check before switching hospitals en route."""
        if new_score.hospital_id == current_hospital_id:
            return False
        improvement = current_expected_ttt_s - new_score.expected_ttt_s
        if severity_upgraded:
            # On severity upgrade (P1), switch if new option is strictly better
            return improvement > 0.0
        # On traffic change (T1) or downgrade (P2), require improvement > delta
        return improvement > self.cfg.reroute_threshold_s
