"""Ambulance agent state machine and protocol loop (Sections 4, 6, 7, 8, 9).

Supports baseline strategies (B0, B1, B2) and the full decentralised
criticality- and resource-aware protocol with timed reservations (P1).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import simpy

from src.agents.hospital import HospitalAgent
from src.decision.baselines import (
    select_b0_nearest,
    select_b1_capable,
    select_b2_live_available,
    select_nearest_ed,
)
from src.decision.scoring import DecisionModule
from src.metrics.collector import MetricsCollector
from src.protocol.bus import ProtocolBus
from src.protocol.messages import (
    CONDITION_REQUIRED_RESOURCES,
    AmbulanceEntity,
    AmbulanceState,
    ConditionClass,
    EnRouteUpdateMessage,
    Location,
    RequestMessage,
    Reservation,
    ReservationState,
    ResourceType,
    ResponseDecision,
    SelectionOutcome,
    Severity,
    SyntheticPatient,
)
from src.protocol.reservation import ReservationManager
from src.sim.routing import RoadRoutingService
from src.sim.scenario import AmbulancesConfig, ProtocolConfig

if TYPE_CHECKING:
    from src.sim.engine import IncidentRecord


class AmbulanceAgent:
    """Discrete-event ambulance agent following Section 6 state transitions."""

    def __init__(
        self,
        entity: AmbulanceEntity,
        home_location: Location,
        env: simpy.Environment,
        routing: RoadRoutingService,
        hospitals: list[HospitalAgent],
        amb_cfg: AmbulancesConfig,
        metrics: MetricsCollector,
        rng: np.random.Generator,
        *,
        strategy: str = "B0",
        protocol_cfg: ProtocolConfig | None = None,
        protocol_bus: ProtocolBus | None = None,
        reservation_manager: ReservationManager | None = None,
        decision_module: DecisionModule | None = None,
        optimiser_submit_fn: Callable[[AmbulanceAgent, SyntheticPatient, set[str]], simpy.Event] | None = None,
        on_idle_callback: Callable[[AmbulanceAgent], None] | None = None,
    ) -> None:
        self.entity = entity
        self.home_location = home_location
        self.env = env
        self.routing = routing
        self.hospitals = hospitals
        self.hospitals_by_id = {h.id: h for h in hospitals}
        self.amb_cfg = amb_cfg
        self.metrics = metrics
        self.rng = rng
        self.strategy = strategy
        self.protocol_cfg = protocol_cfg
        self.protocol_bus = protocol_bus
        self.reservation_manager = reservation_manager
        self.decision_module = decision_module
        self.optimiser_submit_fn = optimiser_submit_fn
        self.on_idle_callback = on_idle_callback

        self._busy = False
        self._req_counter = 0
        self._active_patient: SyntheticPatient | None = None
        self._cancelled_event = False
        self._revoked_notice: bool = False
        self._en_route_reeval_reason: str | None = None
        self._en_route_severity_upgraded: bool = False

    @property
    def id(self) -> str:
        return self.entity.id

    @property
    def is_idle(self) -> bool:
        return not self._busy and self.entity.state == AmbulanceState.IDLE

    def notify_hold_revoked(self, reservation_id: str) -> None:
        """Called when a hospital revokes or expires an active hold mid-route (R2/R6)."""
        if self.entity.active_reservation_id == reservation_id:
            self._revoked_notice = True

    def cancel_active_mission(self, reason: str = "PATIENT_CANCELLED_P6") -> None:
        """Cancel mission immediately and release any active hold (P6)."""
        self._cancelled_event = True
        if self.entity.active_reservation_id and self.reservation_manager is not None:
            self.reservation_manager.release(self.entity.active_reservation_id, reason=reason)
            self.entity.active_reservation_id = None

    def update_patient_severity_en_route(self, new_severity: Severity) -> None:
        """Trigger P1 (upgrade) or P2 (downgrade) en-route re-evaluation."""
        if self._active_patient is None:
            return
        order = {Severity.STABLE: 0, Severity.MODERATE: 1, Severity.CRITICAL: 2}
        # Compare against the severity the system is actually acting on (raw prediction after the
        # conservative low-confidence rule), not the raw classifier output.
        if self.decision_module is not None:
            cur = self.decision_module.effective_severity(self._active_patient)
        else:
            cur = self._active_patient.predicted_severity or self._active_patient.true_severity
        self._en_route_severity_upgraded = order[new_severity] > order[cur]
        self._active_patient.true_severity = new_severity
        self._active_patient.predicted_severity = new_severity
        self._active_patient.confidence = 1.0
        self._en_route_reeval_reason = "SEVERITY_UPGRADE_P1" if self._en_route_severity_upgraded else "SEVERITY_DOWNGRADE_P2"

    def update_condition_en_route(self, new_condition: ConditionClass) -> None:
        """Trigger P5 condition class change: union required resources and re-evaluate."""
        if self._active_patient is None:
            return
        union_res = list(
            dict.fromkeys(
                list(self._active_patient.required_resources)
                + list(CONDITION_REQUIRED_RESOURCES[new_condition])
            )
        )
        self._active_patient.condition_class = new_condition
        self._active_patient.required_resources = union_res
        self._en_route_reeval_reason = "CONDITION_CHANGE_P5"
        self._en_route_severity_upgraded = True

    def _transition(self, new_state: AmbulanceState, **extra: object) -> None:
        old_state = self.entity.state
        self.entity.state = new_state
        self.entity.last_update_time = float(self.env.now)
        self.metrics.log(
            "AMBULANCE_STATE_CHANGE",
            entity_type="ambulance",
            entity_id=self.id,
            old_state=old_state.value,
            new_state=new_state.value,
            patient_id=self.entity.patient_id,
            assigned_hospital=self.entity.assigned_hospital,
            **extra,
        )

    def _sample_scene_time(self) -> float:
        val = self.rng.normal(self.amb_cfg.scene_time_mean_s, self.amb_cfg.scene_time_std_s)
        return float(max(30.0, val))

    def _sample_loading_time(self) -> float:
        val = self.rng.normal(self.amb_cfg.loading_time_mean_s, self.amb_cfg.loading_time_std_s)
        return float(max(15.0, val))

    def dispatch(self, incident: IncidentRecord) -> simpy.Process:
        """Start SimPy mission process for an assigned incident."""
        self._busy = True
        self._cancelled_event = False
        self._revoked_notice = False
        return self.env.process(self._run_mission(incident))

    def _next_request_id(self) -> str:
        self._req_counter += 1
        return f"{self.id}-REQ-{self._req_counter:05d}"

    def _select_baseline(
        self,
        origin: Location,
        patient: SyntheticPatient,
        excluded: set[str],
    ) -> tuple[HospitalAgent | None, float]:
        now = float(self.env.now)
        if self.strategy == "B0":
            return select_b0_nearest(
                origin,
                self.hospitals,
                self.routing,
                now,
                excluded_hospital_ids=excluded,
                max_candidates=self.protocol_cfg.max_candidates if self.protocol_cfg else None,
            )
        if self.strategy == "B1":
            hosp, tt = select_b1_capable(
                origin,
                self.hospitals,
                self.routing,
                now,
                patient.required_resources,
                excluded_hospital_ids=excluded,
                max_candidates=self.protocol_cfg.max_candidates if self.protocol_cfg else None,
            )
            if hosp is not None:
                return hosp, tt
            return select_b0_nearest(
                origin,
                self.hospitals,
                self.routing,
                now,
                excluded_hospital_ids=excluded,
                max_candidates=self.protocol_cfg.max_candidates if self.protocol_cfg else None,
            )
        if self.strategy == "B2":
            hosp, tt = select_b2_live_available(
                origin,
                self.hospitals,
                self.routing,
                now,
                patient.required_resources,
                excluded_hospital_ids=excluded,
                max_candidates=self.protocol_cfg.max_candidates if self.protocol_cfg else None,
            )
            if hosp is not None:
                return hosp, tt
            # Fallback to capable then nearest if all live units busy
            hosp, tt = select_b1_capable(
                origin,
                self.hospitals,
                self.routing,
                now,
                patient.required_resources,
                excluded_hospital_ids=excluded,
                max_candidates=self.protocol_cfg.max_candidates if self.protocol_cfg else None,
            )
            if hosp is not None:
                return hosp, tt
            return select_b0_nearest(
                origin,
                self.hospitals,
                self.routing,
                now,
                excluded_hospital_ids=excluded,
                max_candidates=self.protocol_cfg.max_candidates if self.protocol_cfg else None,
            )
        raise ValueError(f"Unsupported baseline strategy: {self.strategy}")

    def _protocol_select_and_confirm(
        self,
        patient: SyntheticPatient,
        excluded: set[str],
        *,
        version: int = 1,
    ):
        """Run Section 7 broadcast + window + C3 radius widen + DecisionModule + confirm."""
        assert self.protocol_bus is not None
        assert self.decision_module is not None
        assert self.protocol_cfg is not None

        now = float(self.env.now)
        eff_sev = self.decision_module.effective_severity(patient)
        req_id = self._next_request_id()
        req = RequestMessage(
            request_id=req_id,
            ambulance_id=self.id,
            timestamp=now,
            location=self.entity.location,
            severity=eff_sev,
            condition_class=patient.condition_class,
            required_resources=patient.required_resources,
            confidence=1.0 if patient.confidence is None else patient.confidence,
            response_deadline=now + self.protocol_cfg.response_window_s,
            version=version,
        )

        self._transition(AmbulanceState.BROADCASTING, request_id=req_id)
        self._transition(AmbulanceState.AWAITING_RESPONSES, request_id=req_id)
        b_res = yield from self.protocol_bus.broadcast_request(
            req,
            excluded_hospital_ids=excluded,
        )

        acceptable = [
            r
            for r in b_res.responses
            if r.decision in (ResponseDecision.ACCEPT, ResponseDecision.CONDITIONAL)
        ]

        # C3 / T4: All hospitals declined or out of radius -> widen radius once
        if not acceptable:
            wider_r = self.protocol_cfg.candidate_radius_s * self.protocol_cfg.expanded_radius_factor
            req_widen = req.model_copy(
                update={
                    "request_id": self._next_request_id(),
                    "timestamp": float(self.env.now),
                    "response_deadline": float(self.env.now) + self.protocol_cfg.response_window_s,
                }
            )
            b_res = yield from self.protocol_bus.broadcast_request(
                req_widen,
                radius_s=wider_r,
                excluded_hospital_ids=excluded,
            )

        self._transition(AmbulanceState.SELECTING, request_id=req_id)
        outcome, best_score, _ = self.decision_module.select_detailed(
            b_res.responses,
            patient,
            float(self.env.now),
            origin=self.entity.location,
            excluded_hospital_ids=excluded,
        )
        self.metrics.log(
            "PROTOCOL_DECISION",
            entity_type="request",
            entity_id=b_res.request.request_id,
            ambulance_id=self.id,
            outcome=outcome.value if isinstance(outcome, SelectionOutcome) else outcome,
            latency_s=round(b_res.latency_s, 3),
        )

        if outcome == SelectionOutcome.EMERGENCY_NEAREST_ED:
            for r in b_res.responses:
                if r.reservation_id and self.reservation_manager is not None:
                    self.reservation_manager.release(r.reservation_id, reason="EMERGENCY_NEAREST_ED")
            ed_hosp, ed_tt = select_nearest_ed(
                self.entity.location,
                self.hospitals,
                self.routing,
                float(self.env.now),
                excluded_hospital_ids=excluded,
                max_candidates=self.protocol_cfg.max_candidates,
            )
            return ed_hosp, None, "EMERGENCY_NEAREST_ED", ed_tt

        if outcome == SelectionOutcome.FALLBACK_NEAREST or best_score is None:
            for r in b_res.responses:
                if r.reservation_id and self.reservation_manager is not None:
                    self.reservation_manager.release(r.reservation_id, reason="FALLBACK_NEAREST")
            fb_hosp, fb_tt = select_nearest_ed(
                self.entity.location,
                self.hospitals,
                self.routing,
                float(self.env.now),
                excluded_hospital_ids=excluded,
                max_candidates=self.protocol_cfg.max_candidates,
            )
            return fb_hosp, None, "FALLBACK_NEAREST", fb_tt

        if (
            best_score.response.decision == ResponseDecision.CONDITIONAL
            or best_score.response.reservation_id is None
        ):
            # CONDITIONAL or unreserved ablation (E6) has no hold; release others and proceed
            for r in b_res.responses:
                if r.reservation_id and self.reservation_manager is not None:
                    self.reservation_manager.release(r.reservation_id, reason="UNRESERVED_SELECTED")
            cond_hosp = self.hospitals_by_id[best_score.hospital_id]
            return cond_hosp, None, "CONDITIONAL", best_score.travel_time_s

        confirmed = self.protocol_bus.confirm_and_release_others(
            best_score.response,
            b_res.responses,
            ambulance_id=self.id,
            eta_seconds=best_score.travel_time_s,
        )
        if confirmed is None:
            fb_hosp, fb_tt = select_nearest_ed(
                self.entity.location,
                self.hospitals,
                self.routing,
                float(self.env.now),
                excluded_hospital_ids=excluded,
                max_candidates=self.protocol_cfg.max_candidates,
            )
            return fb_hosp, None, "FALLBACK_NEAREST", fb_tt

        hosp = self.hospitals_by_id[confirmed.hospital_id]
        return hosp, confirmed, "RESERVED", best_score.travel_time_s

    def _run_mission(self, incident: IncidentRecord):
        patient: SyntheticPatient = incident.patient
        self._active_patient = patient
        self.entity.patient_id = patient.id
        self._transition(AmbulanceState.DISPATCHED, incident_id=incident.incident_id)

        # 1. Travel to incident scene
        route_to_scene, to_scene_s = self.routing.route_and_time(
            self.entity.location,
            incident.location,
            float(self.env.now),
        )
        if math.isinf(to_scene_s):
            self._transition(AmbulanceState.CANCELLED, reason="SCENE_UNREACHABLE")
            self._reset_to_idle()
            return

        self.entity.route = route_to_scene
        self.entity.eta = to_scene_s
        yield self.env.timeout(to_scene_s)
        if self._cancelled_event:
            self._transition(AmbulanceState.CANCELLED, reason="PATIENT_CANCELLED")
            self._reset_to_idle()
            return

        self.entity.location = incident.location
        self._transition(AmbulanceState.ON_SCENE, travel_to_scene_s=round(to_scene_s, 2))

        # 2. Scene care and loading
        scene_s = self._sample_scene_time()
        loading_s = self._sample_loading_time()
        yield self.env.timeout(scene_s + loading_s)
        if self._cancelled_event:
            self._transition(AmbulanceState.CANCELLED, reason="PATIENT_CANCELLED")
            self._reset_to_idle()
            return

        loaded_time = float(self.env.now)
        self._transition(
            AmbulanceState.PATIENT_LOADED,
            scene_s=round(scene_s, 2),
            loading_s=round(loading_s, 2),
            true_severity=patient.true_severity.value,
            condition_class=patient.condition_class.value,
        )

        # 3. Hospital selection & transport loop
        tried: set[str] = set()
        reroutes = 0
        total_patient_travel_s = 0.0
        nearest_baseline_s = self._nearest_any_travel_time(incident.location, float(self.env.now))
        admitted = False
        is_protocol = self.strategy.startswith("P1") and self.protocol_bus is not None
        is_optimised = self.strategy == "P2" and self.optimiser_submit_fn is not None

        while True:
            if self._cancelled_event:
                self._transition(AmbulanceState.CANCELLED, reason="PATIENT_CANCELLED")
                break

            active_res: Reservation | None = None
            mode = "BASELINE"
            if is_optimised and self.optimiser_submit_fn is not None:
                self._transition(AmbulanceState.SELECTING)
                ev = self.optimiser_submit_fn(self, patient, tried)
                hosp, active_res, mode, _ = yield ev
            elif is_protocol:
                hosp, active_res, mode, _ = yield from self._protocol_select_and_confirm(
                    patient,
                    tried,
                )
            else:
                self._transition(AmbulanceState.SELECTING)
                hosp, _ = self._select_baseline(self.entity.location, patient, tried)

            if hosp is None:
                self._transition(AmbulanceState.CANCELLED, reason="NO_REACHABLE_HOSPITAL")
                self.metrics.log(
                    "PATIENT_UNSERVED",
                    entity_type="patient",
                    entity_id=patient.id,
                    incident_id=incident.incident_id,
                    reroutes=reroutes,
                )
                break

            route, leg_s = self.routing.route_and_time(
                self.entity.location,
                hosp.location,
                float(self.env.now),
            )
            if math.isinf(leg_s):
                if active_res is not None and self.reservation_manager is not None:
                    self.reservation_manager.release(active_res.reservation_id, reason="NO_ROUTE_T2")
                tried.add(hosp.id)
                continue

            self.entity.assigned_hospital = hosp.id
            self.entity.active_reservation_id = active_res.reservation_id if active_res else None
            self.entity.route = route
            self.entity.eta = leg_s

            if mode == "FALLBACK_NEAREST":
                self._transition(AmbulanceState.FALLBACK_NEAREST, eta_s=round(leg_s, 2))
            elif mode == "EMERGENCY_NEAREST_ED":
                self._transition(AmbulanceState.EMERGENCY_NEAREST_ED, eta_s=round(leg_s, 2))
            else:
                self._transition(AmbulanceState.EN_ROUTE, eta_s=round(leg_s, 2))

            # Travel en route (with periodic U-second updates for P1 and P2)
            rerouted_mid_leg = False
            if (is_protocol or is_optimised) and self.protocol_cfg is not None and mode == "RESERVED":
                remaining_s = leg_s
                update_step = self.protocol_cfg.update_interval_s
                elapsed_leg_s = 0.0
                while remaining_s > 0.0:
                    step_s = min(remaining_s, update_step)
                    yield self.env.timeout(step_s)
                    elapsed_leg_s += step_s
                    remaining_s -= step_s

                    if self._cancelled_event:
                        break

                    # Update approximate location along route as progress advances
                    if len(route) >= 2 and leg_s > 0:
                        frac = min(1.0, elapsed_leg_s / leg_s)
                        node_idx = min(len(route) - 1, int(frac * (len(route) - 1)))
                        self.entity.location = self.routing.node_location(route[node_idx])

                    # P3: Cardiac arrest en route -> abort optimisation, go to nearest ED
                    if patient.arrested:
                        if active_res is not None and self.reservation_manager is not None:
                            self.reservation_manager.release(active_res.reservation_id, reason="ARREST_P3")
                            self.entity.active_reservation_id = None
                        total_patient_travel_s += elapsed_leg_s
                        ed_hosp, ed_tt = select_nearest_ed(
                            self.entity.location,
                            self.hospitals,
                            self.routing,
                            float(self.env.now),
                            max_candidates=self.protocol_cfg.max_candidates,
                        )
                        if ed_hosp is not None and not math.isinf(ed_tt):
                            self.entity.assigned_hospital = ed_hosp.id
                            self._transition(
                                AmbulanceState.EMERGENCY_NEAREST_ED,
                                pre_alert=True,
                                eta_s=round(ed_tt, 2),
                            )
                            yield self.env.timeout(ed_tt)
                            total_patient_travel_s += ed_tt
                            hosp = ed_hosp
                            mode = "EMERGENCY_NEAREST_ED"
                            active_res = None
                        rerouted_mid_leg = False
                        break

                    # Check if reservation was revoked (R6) or expired (R2)
                    if active_res is not None and self.reservation_manager is not None:
                        cur_res = self.reservation_manager.get(active_res.reservation_id)
                        if cur_res is not None and cur_res.state in {
                            ReservationState.EXPIRED,
                            ReservationState.RELEASED,
                        }:
                            # R2: try renewal if expired while hospital still OPEN
                            renewed = None
                            if cur_res.state == ReservationState.EXPIRED:
                                renewed = self.reservation_manager.hold(
                                    hosp.id,
                                    patient.required_resources,
                                    remaining_s + self.protocol_cfg.hold_eta_buffer_s,
                                    request_id=cur_res.request_id,
                                    ambulance_id=self.id,
                                )
                                if renewed is not None:
                                    renewed = self.reservation_manager.confirm(
                                        renewed.reservation_id,
                                        new_ttl=remaining_s + self.protocol_cfg.hold_eta_buffer_s,
                                    )
                            if renewed is not None:
                                active_res = renewed
                                self.entity.active_reservation_id = renewed.reservation_id
                            else:
                                # Re-select (R2/R6)
                                total_patient_travel_s += elapsed_leg_s
                                reroutes += 1
                                tried.add(hosp.id)
                                self.entity.active_reservation_id = None
                                self.metrics.log(
                                    "PATIENT_REROUTED",
                                    entity_type="ambulance",
                                    entity_id=self.id,
                                    patient_id=patient.id,
                                    from_hospital=hosp.id,
                                    reason="HOLD_LOST_EN_ROUTE",
                                    reroute_count=reroutes,
                                )
                                self._transition(AmbulanceState.REROUTING, from_hospital=hosp.id)
                                rerouted_mid_leg = True
                                break

                    if remaining_s > 0.0:
                        # C7: If ambulance lost connectivity AFTER confirming, continue to confirmed hospital
                        if self.protocol_bus is not None and not self.protocol_bus.is_connected(self.id):
                            self.metrics.log(
                                "EN_ROUTE_OFFLINE_CONTINUE_C7",
                                entity_type="ambulance",
                                entity_id=self.id,
                                hospital_id=hosp.id,
                            )
                            continue

                        # Check for T1 ETA jump or P1/P2/P5 en-route re-evaluation
                        recomputed_eta = self.routing.travel_time(
                            self.entity.location,
                            hosp.location,
                            float(self.env.now),
                        )
                        if math.isinf(recomputed_eta):
                            total_patient_travel_s += elapsed_leg_s
                            reroutes += 1
                            tried.add(hosp.id)
                            if active_res is not None and self.reservation_manager is not None:
                                self.reservation_manager.release(active_res.reservation_id, reason="NO_ROUTE_T2")
                                self.entity.active_reservation_id = None
                            self._transition(AmbulanceState.REROUTING, from_hospital=hosp.id)
                            rerouted_mid_leg = True
                            break

                        # Detect T1 road disruption slowing current route significantly
                        eta_jump = recomputed_eta - remaining_s
                        need_reeval = self._en_route_reeval_reason is not None or eta_jump > 120.0
                        if need_reeval and self.protocol_bus is not None and self.decision_module is not None:
                            reason_tag = self._en_route_reeval_reason or "TRAFFIC_CHANGE_T1"
                            sev_up = self._en_route_severity_upgraded
                            self._en_route_reeval_reason = None
                            self._en_route_severity_upgraded = False

                            # Make-before-break: query alternatives while keeping active_res intact
                            req_re = RequestMessage(
                                request_id=self._next_request_id(),
                                ambulance_id=self.id,
                                timestamp=float(self.env.now),
                                location=self.entity.location,
                                severity=self.decision_module.effective_severity(patient),
                                condition_class=patient.condition_class,
                                required_resources=patient.required_resources,
                                confidence=1.0 if patient.confidence is None else patient.confidence,
                                response_deadline=float(self.env.now) + self.protocol_cfg.response_window_s,
                            )
                            re_res = yield from self.protocol_bus.broadcast_request(
                                req_re,
                                excluded_hospital_ids=tried | {hosp.id},
                            )
                            _, cand_score, _ = self.decision_module.select_detailed(
                                re_res.responses,
                                patient,
                                float(self.env.now),
                                origin=self.entity.location,
                                excluded_hospital_ids=tried | {hosp.id},
                            )
                            current_valid = set(patient.required_resources).issubset(hosp.entity.capabilities)
                            cur_exp = max(remaining_s, recomputed_eta) + hosp.entity.door_to_treatment_s
                            should_switch = cand_score is not None and (
                                not current_valid
                                or self.decision_module.should_switch_en_route(
                                    hosp.id,
                                    cur_exp,
                                    cand_score,
                                    severity_upgraded=sev_up,
                                )
                            )
                            if should_switch and cand_score is not None:
                                new_confirmed = self.protocol_bus.confirm_and_release_others(
                                    cand_score.response,
                                    re_res.responses,
                                    ambulance_id=self.id,
                                    eta_seconds=cand_score.travel_time_s,
                                )
                                if new_confirmed is not None:
                                    # Make-before-break: release old hold ONLY AFTER new hold is confirmed
                                    old_hosp_id = hosp.id
                                    if active_res is not None and self.reservation_manager is not None:
                                        self.reservation_manager.release(
                                            active_res.reservation_id,
                                            reason=f"MAKE_BEFORE_BREAK_{reason_tag}",
                                        )
                                    active_res = new_confirmed
                                    hosp = self.hospitals_by_id[new_confirmed.hospital_id]
                                    route, new_leg_s = self.routing.route_and_time(
                                        self.entity.location,
                                        hosp.location,
                                        float(self.env.now),
                                    )
                                    total_patient_travel_s += elapsed_leg_s
                                    elapsed_leg_s = 0.0
                                    leg_s = new_leg_s
                                    remaining_s = new_leg_s
                                    self.entity.assigned_hospital = hosp.id
                                    self.entity.active_reservation_id = new_confirmed.reservation_id
                                    self.entity.route = route
                                    self.entity.eta = remaining_s
                                    self._transition(
                                        AmbulanceState.REROUTING,
                                        from_hospital=old_hosp_id,
                                        to_hospital=hosp.id,
                                        reason=reason_tag,
                                    )
                                    self._transition(AmbulanceState.EN_ROUTE, eta_s=round(remaining_s, 2))
                                    continue
                            # Release any unused candidate holds if keeping current hospital
                            for r in re_res.responses:
                                if r.reservation_id and self.reservation_manager is not None:
                                    self.reservation_manager.release(r.reservation_id, reason="KEEP_CURRENT")

                        self.entity.eta = remaining_s
                        upd = EnRouteUpdateMessage(
                            request_id=active_res.request_id if active_res else self._next_request_id(),
                            ambulance_id=self.id,
                            hospital_id=hosp.id,
                            reservation_id=active_res.reservation_id if active_res else None,
                            timestamp=float(self.env.now),
                            eta_seconds=max(0.0, remaining_s),
                            severity=(
                                self.decision_module.effective_severity(patient)
                                if self.decision_module is not None
                                else patient.true_severity
                            ),
                            condition_class=patient.condition_class,
                            arrest=patient.arrested,
                        )
                        self.metrics.log(
                            "EN_ROUTE_UPDATE",
                            entity_type="ambulance",
                            entity_id=self.id,
                            hospital_id=hosp.id,
                            eta_seconds=round(upd.eta_seconds, 2),
                            severity=upd.severity.value,
                        )

                if not rerouted_mid_leg and mode == "RESERVED":
                    total_patient_travel_s += elapsed_leg_s
            else:
                yield self.env.timeout(leg_s)
                total_patient_travel_s += leg_s

            if self._cancelled_event:
                self._transition(AmbulanceState.CANCELLED, reason="PATIENT_CANCELLED")
                break
            if rerouted_mid_leg:
                continue

            self.entity.location = hosp.location
            self._transition(AmbulanceState.ARRIVED, leg_travel_s=round(leg_s, 2))

            # Attempt admission on arrival
            if active_res is not None and self.reservation_manager is not None:
                admitted_ok = self.reservation_manager.consume(
                    active_res.reservation_id,
                    patient_id=patient.id,
                    check_reliability=True,
                )
                self.entity.active_reservation_id = None
            elif mode == "EMERGENCY_NEAREST_ED":
                admitted_ok = hosp.admit_direct(
                    patient.required_resources,
                    patient_id=patient.id,
                    check_reliability=False,
                )
                if not admitted_ok and ResourceType.GENERAL_ER_BED in hosp.entity.capabilities:
                    # Stabilise at nearest ED (P3/T3)
                    hosp.admit_direct(
                        [ResourceType.GENERAL_ER_BED],
                        patient_id=patient.id,
                        check_reliability=False,
                    )
                    self.metrics.log(
                        "PATIENT_STABILISED",
                        entity_type="patient",
                        entity_id=patient.id,
                        hospital_id=hosp.id,
                        ambulance_id=self.id,
                        pre_alert=True,
                    )
                    admitted_ok = True
            else:
                # B0 / B1 / B2 / CONDITIONAL / FALLBACK_NEAREST direct admission
                admitted_ok = hosp.admit_direct(
                    patient.required_resources,
                    patient_id=patient.id,
                    check_reliability=(self.strategy == "B2" or mode == "CONDITIONAL"),
                )

            if admitted_ok:
                admitted = True
                door_s = hosp.entity.door_to_treatment_s
                if door_s > 0:
                    yield self.env.timeout(door_s)
                ttt_s = float(self.env.now) - loaded_time
                extra_delay_s = max(0.0, total_patient_travel_s - nearest_baseline_s)
                self.metrics.log(
                    "TREATMENT_STARTED",
                    entity_type="patient",
                    entity_id=patient.id,
                    incident_id=incident.incident_id,
                    hospital_id=hosp.id,
                    ambulance_id=self.id,
                    strategy=self.strategy,
                    true_severity=patient.true_severity.value,
                    predicted_severity=(
                        patient.predicted_severity.value
                        if patient.predicted_severity is not None
                        else patient.true_severity.value
                    ),
                    condition_class=patient.condition_class.value,
                    ttt_s=round(ttt_s, 2),
                    travel_s=round(total_patient_travel_s, 2),
                    extra_distance_s=round(extra_delay_s, 2),
                    reroutes=reroutes,
                )
                self._transition(AmbulanceState.HANDED_OVER)
                break

            # Failed admission -> re-route
            tried.add(hosp.id)
            reroutes += 1
            self.metrics.log(
                "PATIENT_REROUTED",
                entity_type="ambulance",
                entity_id=self.id,
                patient_id=patient.id,
                from_hospital=hosp.id,
                reroute_count=reroutes,
            )
            self._transition(AmbulanceState.REROUTING, from_hospital=hosp.id)

        # 4. Return to home base and become IDLE
        if admitted or self.entity.state != AmbulanceState.CANCELLED:
            _, return_s = self.routing.route_and_time(
                self.entity.location,
                self.home_location,
                float(self.env.now),
            )
            self.entity.assigned_hospital = None
            self.entity.patient_id = None
            self.entity.eta = return_s if not math.isinf(return_s) else 0.0
            self._transition(AmbulanceState.RETURNING)
            if not math.isinf(return_s) and return_s > 0:
                yield self.env.timeout(return_s)
            self.entity.location = self.home_location

        self._reset_to_idle()

    def _nearest_any_travel_time(self, origin: Location, now: float) -> float:
        hosp, tt = select_b0_nearest(
            origin,
            self.hospitals,
            self.routing,
            now,
            max_candidates=self.protocol_cfg.max_candidates if self.protocol_cfg else None,
        )
        if hosp is None or math.isinf(tt):
            return 0.0
        return tt

    def _reset_to_idle(self) -> None:
        self._active_patient = None
        self.entity.patient_id = None
        self.entity.assigned_hospital = None
        self.entity.active_reservation_id = None
        self.entity.route = []
        self.entity.eta = None
        self._busy = False
        self._transition(AmbulanceState.IDLE)
        if self.on_idle_callback is not None:
            self.on_idle_callback(self)
