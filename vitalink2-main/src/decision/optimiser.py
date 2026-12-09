"""Multi-ambulance conflict-free assignment optimiser (Sections 8 & 16, Step 10 / P2).

Implements both Hungarian (linear sum assignment) slot expansion and exact 0-1 ILP
via scipy.optimize.milp to coordinate simultaneous ambulances without resource conflicts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp

from src.agents.hospital import HospitalAgent
from src.decision.baselines import limit_hospital_candidates, select_b0_nearest
from src.decision.scoring import DecisionModule
from src.protocol.messages import (
    HospitalStatus,
    Location,
    ResourceType,
    ResponseDecision,
    ResponseMessage,
    SelectionOutcome,
    Severity,
    SyntheticPatient,
)
from src.sim.routing import RoadRoutingService
from src.sim.scenario import ProtocolConfig

_UNASSIGNED_PENALTY = 1_000_000.0


def _eligible_hospital_candidates(
    demand: OptimiserDemand,
    hospitals: dict[str, HospitalAgent],
    routing: RoadRoutingService,
    now: float,
    max_candidates: int | None,
) -> tuple[set[str], int]:
    candidates: list[tuple[HospitalAgent, float]] = []
    for hospital_id in sorted(hospitals):
        if hospital_id in demand.excluded_hospital_ids:
            continue
        hospital = hospitals[hospital_id]
        if not hospital.can_treat_now(demand.patient.required_resources):
            continue
        travel_time = routing.travel_time(demand.origin, hospital.location, now)
        if not math.isinf(travel_time):
            candidates.append((hospital, travel_time))
    selected = limit_hospital_candidates(candidates, max_candidates)
    return {hospital.id for hospital, _ in selected}, len(candidates)


@dataclass(frozen=True)
class OptimiserDemand:
    """Single ambulance demand entry for batch conflict-free hospital assignment."""

    ambulance_id: str
    origin: Location
    patient: SyntheticPatient
    excluded_hospital_ids: frozenset[str] = frozenset()


def hungarian_assign(
    demands: list[OptimiserDemand],
    hospitals: dict[str, HospitalAgent],
    routing: RoadRoutingService,
    decision_module: DecisionModule,
    now: float,
) -> dict[str, str | SelectionOutcome]:
    """Conflict-free assignment via Hungarian algorithm with hospital capacity slot expansion."""
    if not demands:
        return {}

    sorted_demands = sorted(demands, key=lambda d: d.ambulance_id)
    sorted_hids = sorted(hospitals.keys())

    # Expand each hospital into slots. A demand can only use a hospital up to the availability of
    # the scarcest resource it needs there, so a hospital gets at most
    #   min(len(demands), max over demands of min(available[r] for r in demand.required_resources))
    # slots. (Taking the max over *all* resources, as before, let two cardiac demands share one
    # cath lab just because the hospital had many free ventilators.) Slots only bound the head
    # count; exact per-resource feasibility is enforced after the assignment below.
    slots: list[tuple[str, int]] = []
    for hid in sorted_hids:
        hosp = hospitals[hid]
        if hosp.entity.status != HospitalStatus.OPEN:
            continue
        cap_hint = 0
        for dem in sorted_demands:
            req = set(dem.patient.required_resources)
            if not req.issubset(hosp.entity.capabilities):
                continue
            cap_hint = max(cap_hint, min((hosp.entity.available.get(r, 0) for r in req), default=len(sorted_demands)))
        n_slots = min(len(sorted_demands), cap_hint)
        for s_idx in range(n_slots):
            slots.append((hid, s_idx))

    if not slots:
        return {d.ambulance_id: SelectionOutcome.FALLBACK_NEAREST for d in sorted_demands}

    # Add dummy fallback column per ambulance so infeasible cases remain solvable
    n_amb = len(sorted_demands)
    n_slots = len(slots)
    cost_matrix = np.full((n_amb, n_slots + n_amb), _UNASSIGNED_PENALTY, dtype=float)

    for i, dem in enumerate(sorted_demands):
        # Fallback dummy column for ambulance i
        cost_matrix[i, n_slots + i] = _UNASSIGNED_PENALTY * 0.5
        eff_sev = decision_module.effective_severity(dem.patient)
        sev_weight = 3.0 if eff_sev == Severity.CRITICAL else (1.5 if eff_sev == Severity.MODERATE else 1.0)

        nearest_hosp, nearest_tt = select_b0_nearest(
            dem.origin,
            list(hospitals.values()),
            routing,
            now,
            excluded_hospital_ids=set(dem.excluded_hospital_ids),
            max_candidates=decision_module.cfg.max_candidates,
        )
        eligible_hospital_ids, _ = _eligible_hospital_candidates(
            dem,
            hospitals,
            routing,
            now,
            decision_module.cfg.max_candidates,
        )

        for j, (hid, _) in enumerate(slots):
            if hid not in eligible_hospital_ids:
                continue
            hosp = hospitals[hid]
            if not hosp.can_treat_now(dem.patient.required_resources):
                continue
            tt = routing.travel_time(dem.origin, hosp.location, now)
            if math.isinf(tt):
                continue
            if eff_sev == Severity.STABLE and nearest_hosp is not None and not math.isinf(nearest_tt):
                if tt > nearest_tt + decision_module.cfg.stable_extra_distance_cap_s + 1e-6:
                    continue

            resp = ResponseMessage(
                request_id=f"opt-{dem.ambulance_id}",
                hospital_id=hid,
                decision=ResponseDecision.ACCEPT,
                resources_offered=dem.patient.required_resources,
                estimated_ready_time=0.0,
            )
            scored = decision_module.score_candidates([resp], dem.patient, now, origin=dem.origin)
            if scored:
                cost_matrix[i, j] = sev_weight * scored[0].score_value

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    decided: dict[str, str | SelectionOutcome] = {}
    chosen: list[tuple[float, OptimiserDemand, str]] = []
    for r, c in zip(row_ind, col_ind):
        dem = sorted_demands[r]
        if c < n_slots and cost_matrix[r, c] < _UNASSIGNED_PENALTY * 0.4:
            chosen.append((float(cost_matrix[r, c]), dem, slots[c][0]))
        else:
            decided[dem.ambulance_id] = SelectionOutcome.FALLBACK_NEAREST

    # Enforce exact per-resource capacity (slot expansion only bounds head count): accept the
    # cheapest assignments first and send anyone whose resources are already used up to fallback.
    remaining = {hid: dict(hospitals[hid].entity.available) for hid in sorted_hids}
    for _, dem, hid in sorted(chosen, key=lambda t: (t[0], t[1].ambulance_id)):
        req = set(dem.patient.required_resources)
        if all(remaining[hid].get(res, 0) >= 1 for res in req):
            for res in req:
                remaining[hid][res] -= 1
            decided[dem.ambulance_id] = hid
        else:
            decided[dem.ambulance_id] = SelectionOutcome.FALLBACK_NEAREST

    return {d.ambulance_id: decided[d.ambulance_id] for d in sorted_demands}


def milp_assign(
    demands: list[OptimiserDemand],
    hospitals: dict[str, HospitalAgent],
    routing: RoadRoutingService,
    decision_module: DecisionModule,
    now: float,
) -> dict[str, str | SelectionOutcome]:
    """Exact 0-1 ILP multi-ambulance assignment respecting every per-resource capacity."""
    if not demands:
        return {}

    sorted_demands = sorted(demands, key=lambda d: d.ambulance_id)
    sorted_hids = sorted(hospitals.keys())
    n_amb = len(sorted_demands)
    n_hosp = len(sorted_hids)
    if n_hosp == 0:
        return {d.ambulance_id: SelectionOutcome.FALLBACK_NEAREST for d in sorted_demands}

    # Variables: x[i, h] in {0, 1} for i in 0..n_amb-1, h in 0..n_hosp-1
    # Objective: minimize sum_{i,h} (cost_{i,h} - REWARD) * x_{i,h}
    n_vars = n_amb * n_hosp
    c_vec = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)

    for i, dem in enumerate(sorted_demands):
        eff_sev = decision_module.effective_severity(dem.patient)
        sev_weight = 3.0 if eff_sev == Severity.CRITICAL else (1.5 if eff_sev == Severity.MODERATE else 1.0)
        nearest_hosp, nearest_tt = select_b0_nearest(
            dem.origin,
            list(hospitals.values()),
            routing,
            now,
            excluded_hospital_ids=set(dem.excluded_hospital_ids),
            max_candidates=decision_module.cfg.max_candidates,
        )
        eligible_hospital_ids, _ = _eligible_hospital_candidates(
            dem,
            hospitals,
            routing,
            now,
            decision_module.cfg.max_candidates,
        )

        for h_idx, hid in enumerate(sorted_hids):
            v_idx = i * n_hosp + h_idx
            hosp = hospitals[hid]
            if hid not in eligible_hospital_ids:
                ub[v_idx] = 0.0
                c_vec[v_idx] = 0.0
                continue
            tt = routing.travel_time(dem.origin, hosp.location, now)
            if math.isinf(tt):
                ub[v_idx] = 0.0
                c_vec[v_idx] = 0.0
                continue
            if eff_sev == Severity.STABLE and nearest_hosp is not None and not math.isinf(nearest_tt):
                if tt > nearest_tt + decision_module.cfg.stable_extra_distance_cap_s + 1e-6:
                    ub[v_idx] = 0.0
                    c_vec[v_idx] = 0.0
                    continue

            resp = ResponseMessage(
                request_id=f"opt-{dem.ambulance_id}",
                hospital_id=hid,
                decision=ResponseDecision.ACCEPT,
                resources_offered=dem.patient.required_resources,
                estimated_ready_time=0.0,
            )
            scored = decision_module.score_candidates([resp], dem.patient, now, origin=dem.origin)
            if scored:
                c_vec[v_idx] = sev_weight * scored[0].score_value - _UNASSIGNED_PENALTY
            else:
                ub[v_idx] = 0.0

    rows_A: list[np.ndarray] = []
    upper_bounds: list[float] = []

    # Constraint 1: Each ambulance assigned to at most 1 hospital
    for i in range(n_amb):
        row = np.zeros(n_vars, dtype=float)
        row[i * n_hosp : (i + 1) * n_hosp] = 1.0
        rows_A.append(row)
        upper_bounds.append(1.0)

    # Constraint 2: Per (hospital, resource_type) capacity cannot be exceeded across all ambulances
    for h_idx, hid in enumerate(sorted_hids):
        hosp = hospitals[hid]
        for res in sorted(hosp.entity.capabilities, key=lambda r: r.value):
            avail = hosp.entity.available.get(res, 0)
            row = np.zeros(n_vars, dtype=float)
            has_any = False
            for i, dem in enumerate(sorted_demands):
                if res in dem.patient.required_resources:
                    row[i * n_hosp + h_idx] = 1.0
                    has_any = True
            if has_any:
                rows_A.append(row)
                upper_bounds.append(float(avail))

    A_mat = np.vstack(rows_A)
    constraints = LinearConstraint(A_mat, -np.inf, np.asarray(upper_bounds, dtype=float))
    result = milp(
        c=c_vec,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(np.zeros(n_vars), ub),
        constraints=constraints,
    )

    assignments: dict[str, str | SelectionOutcome] = {
        d.ambulance_id: SelectionOutcome.FALLBACK_NEAREST for d in sorted_demands
    }
    if result.success and result.x is not None:
        for i, dem in enumerate(sorted_demands):
            for h_idx, hid in enumerate(sorted_hids):
                if result.x[i * n_hosp + h_idx] > 0.5:
                    assignments[dem.ambulance_id] = hid
                    break
    return assignments


class MultiAmbulanceOptimiser:
    """Coordinator for P2 conflict-free simultaneous ambulance hospital assignment."""

    def __init__(
        self,
        hospitals: dict[str, HospitalAgent],
        routing: RoadRoutingService,
        decision_module: DecisionModule,
        protocol_cfg: ProtocolConfig,
        *,
        method: str = "milp",
    ) -> None:
        self.hospitals = hospitals
        self.routing = routing
        self.decision_module = decision_module
        self.cfg = protocol_cfg
        self.method = method

    def candidate_counts(self, demand: OptimiserDemand, now: float) -> tuple[int, int]:
        """Return (eligible, selected) P2 hospital candidate counts for one demand."""
        selected_ids, eligible_count = _eligible_hospital_candidates(
            demand,
            self.hospitals,
            self.routing,
            now,
            self.cfg.max_candidates,
        )
        return eligible_count, len(selected_ids)

    def assign_batch(
        self,
        demands: list[OptimiserDemand],
        now: float,
    ) -> dict[str, str | SelectionOutcome]:
        if self.method == "hungarian":
            return hungarian_assign(demands, self.hospitals, self.routing, self.decision_module, now)
        if self.method == "milp":
            return milp_assign(demands, self.hospitals, self.routing, self.decision_module, now)
        raise ValueError(f"Unknown optimiser method: {self.method}")
