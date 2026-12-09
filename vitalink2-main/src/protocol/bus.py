"""SimPy protocol transport and broadcast/window manager (Sections 7 & 9).

Handles candidate filtering, message loss with single retry (C6), response window W
and single W/2 extension (C1), late-response hold release (C4), duplicate/conflicting
responses (C5, C8), rate limiting (S4), and CONFIRM/RELEASE orchestration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import simpy

from src.agents.hospital import HospitalAgent
from src.decision.baselines import limit_hospital_candidates
from src.metrics.collector import MetricsCollector
from src.protocol.messages import (
    ConfirmMessage,
    HospitalStatus,
    ReasonCode,
    ReleaseMessage,
    RequestMessage,
    RequestState,
    Reservation,
    ResponseDecision,
    ResponseMessage,
)
from src.protocol.reservation import ReservationManager
from src.sim.routing import RoadRoutingService
from src.sim.scenario import ProtocolConfig


@dataclass
class BroadcastResult:
    """Outcome of a single ambulance request broadcast window."""

    request: RequestMessage
    responses: list[ResponseMessage]
    timed_out_hospitals: list[str]
    extended_window: bool
    latency_s: float


class ProtocolBus:
    """Simulated decentralised hospital query/hold/confirm protocol bus."""

    def __init__(
        self,
        env: simpy.Environment,
        routing: RoadRoutingService,
        hospitals: dict[str, HospitalAgent],
        reservation_manager: ReservationManager,
        protocol_cfg: ProtocolConfig,
        metrics: MetricsCollector,
        rng: np.random.Generator,
    ) -> None:
        self.env = env
        self.routing = routing
        self.hospitals = hospitals
        self.reservation_manager = reservation_manager
        self.cfg = protocol_cfg
        self.metrics = metrics
        self.rng = rng
        self._last_request_time: dict[str, float] = {}
        self._connectivity_down_ambulances: set[str] = set()

    def set_ambulance_connectivity(self, ambulance_id: str, connected: bool) -> None:
        """Test/fault-injection hook for C7 connectivity loss."""
        if connected:
            self._connectivity_down_ambulances.discard(ambulance_id)
        else:
            self._connectivity_down_ambulances.add(ambulance_id)

    def is_connected(self, ambulance_id: str) -> bool:
        return ambulance_id not in self._connectivity_down_ambulances

    def filter_candidates(
        self,
        request: RequestMessage,
        *,
        radius_s: float | None = None,
        excluded_hospital_ids: set[str] | None = None,
    ) -> list[tuple[HospitalAgent, float]]:
        """Section 7 step 2: hospitals within radius_s with all capabilities and status != CLOSED."""
        candidates, _ = self._filter_candidates_with_counts(
            request,
            radius_s=radius_s,
            excluded_hospital_ids=excluded_hospital_ids,
        )
        return candidates

    def _filter_candidates_with_counts(
        self,
        request: RequestMessage,
        *,
        radius_s: float | None = None,
        excluded_hospital_ids: set[str] | None = None,
    ) -> tuple[list[tuple[HospitalAgent, float]], int]:
        max_r = self.cfg.candidate_radius_s if radius_s is None else radius_s
        excluded = excluded_hospital_ids or set()
        needed = set(request.required_resources)
        now = float(self.env.now)

        candidates: list[tuple[HospitalAgent, float]] = []
        for hid in sorted(self.hospitals.keys()):
            if hid in excluded:
                continue
            hosp = self.hospitals[hid]
            if hosp.entity.status == HospitalStatus.CLOSED:
                continue
            if not needed.issubset(hosp.entity.capabilities):
                continue
            tt = self.routing.travel_time(request.location, hosp.location, now)
            if math.isinf(tt) or tt > max_r:
                continue
            candidates.append((hosp, tt))
        eligible_count = len(candidates)
        return (
            limit_hospital_candidates(candidates, self.cfg.max_candidates),
            eligible_count,
        )

    def broadcast_request(
        self,
        request: RequestMessage,
        *,
        radius_s: float | None = None,
        excluded_hospital_ids: set[str] | None = None,
    ):
        """SimPy generator running broadcast + response window W (with C1, C4, C5, C6, C8, S4)."""
        start_t = float(self.env.now)

        # S4: Rate limit per ambulance
        last_t = self._last_request_time.get(request.ambulance_id)
        if last_t is not None and (start_t - last_t) < self.cfg.rate_limit_min_interval_s:
            wait_s = self.cfg.rate_limit_min_interval_s - (start_t - last_t)
            yield self.env.timeout(wait_s)
            start_t = float(self.env.now)
        self._last_request_time[request.ambulance_id] = start_t

        # C7: Ambulance offline before broadcasting/confirming
        if not self.is_connected(request.ambulance_id):
            self.metrics.log(
                "REQUEST_STATE_CHANGE",
                entity_type="request",
                entity_id=request.request_id,
                state=RequestState.ESCALATED.value,
                reason="CONNECTIVITY_LOST_C7",
            )
            return BroadcastResult(
                request=request,
                responses=[],
                timed_out_hospitals=[],
                extended_window=False,
                latency_s=0.0,
            )

        candidates, eligible_candidate_count = self._filter_candidates_with_counts(
            request,
            radius_s=radius_s,
            excluded_hospital_ids=excluded_hospital_ids,
        )
        self.metrics.log(
            "REQUEST_BROADCAST",
            entity_type="request",
            entity_id=request.request_id,
            ambulance_id=request.ambulance_id,
            candidate_count=len(candidates),
            eligible_candidate_count=eligible_candidate_count,
            candidates=[h.id for h, _ in candidates],
        )

        if not candidates:
            return BroadcastResult(
                request=request,
                responses=[],
                timed_out_hospitals=[],
                extended_window=False,
                latency_s=0.0,
            )

        window_open = {"active": True}
        collected: dict[str, ResponseMessage] = {}
        all_replied_event = self.env.event()
        pending_count = {"n": len(candidates)}

        def deliver_one(hosp: HospitalAgent):
            # C6: Message loss on request or response -> retry once, then NO_RESPONSE
            lost_twice = False
            for attempt in range(2):
                if float(self.rng.random()) < self.cfg.p_loss:
                    self.metrics.log(
                        "MESSAGE_LOST",
                        entity_type="request",
                        entity_id=request.request_id,
                        hospital_id=hosp.id,
                        attempt=attempt + 1,
                    )
                    yield self.env.timeout(1.0)
                    if attempt == 1:
                        lost_twice = True
                else:
                    break

            if lost_twice:
                resp = ResponseMessage(
                    request_id=request.request_id,
                    hospital_id=hosp.id,
                    decision=ResponseDecision.NO_RESPONSE,
                    reason_code=ReasonCode.TIMEOUT,
                    version=request.version,
                    timestamp=float(self.env.now),
                )
            else:
                delay_s = hosp._sample_response_delay_s()
                yield self.env.timeout(delay_s)
                resp = hosp.handle_request(request)

            if not window_open["active"]:
                # C4: Late response arrives after window -> ignore for selection, release any hold
                self.metrics.log(
                    "LATE_RESPONSE_IGNORED",
                    entity_type="request",
                    entity_id=request.request_id,
                    hospital_id=hosp.id,
                    decision=resp.decision.value,
                    reservation_id=resp.reservation_id,
                )
                if resp.reservation_id is not None:
                    self.reservation_manager.release(
                        resp.reservation_id,
                        reason="LATE_RESPONSE_C4",
                    )
                return

            # C8: Conflicting responses from the same hospital -> latest version wins
            prev = collected.get(hosp.id)
            if prev is not None:
                self.metrics.log(
                    "RESPONSE_CONFLICT_LOGGED",
                    entity_type="request",
                    entity_id=request.request_id,
                    hospital_id=hosp.id,
                    prev_version=prev.version,
                    new_version=resp.version,
                )
                if resp.version < prev.version:
                    if resp.reservation_id is not None:
                        self.reservation_manager.release(resp.reservation_id, reason="STALE_VERSION_C8")
                    return
                if prev.reservation_id is not None and prev.reservation_id != resp.reservation_id:
                    self.reservation_manager.release(prev.reservation_id, reason="SUPERSEDED_C8")

            collected[hosp.id] = resp
            self.metrics.log(
                "RESPONSE_RECEIVED",
                entity_type="request",
                entity_id=request.request_id,
                hospital_id=hosp.id,
                decision=resp.decision.value,
                reason_code=resp.reason_code.value,
                reservation_id=resp.reservation_id,
            )
            pending_count["n"] -= 1
            if pending_count["n"] == 0 and not all_replied_event.triggered:
                all_replied_event.succeed()

        for hosp, _ in candidates:
            self.env.process(deliver_one(hosp))

        # Wait up to W, or until all candidates reply
        w_timer = self.env.timeout(self.cfg.response_window_s)
        yield all_replied_event | w_timer

        extended = False
        # C1: No hospital responds within W -> extend once by W/2
        if not collected and not all_replied_event.triggered:
            extended = True
            ext_s = self.cfg.response_window_s * self.cfg.response_window_extension_factor
            if ext_s > 0:
                self.metrics.log(
                    "RESPONSE_WINDOW_EXTENDED",
                    entity_type="request",
                    entity_id=request.request_id,
                    extension_s=ext_s,
                )
                yield all_replied_event | self.env.timeout(ext_s)

        window_open["active"] = False
        timed_out = [h.id for h, _ in candidates if h.id not in collected]
        latency_s = float(self.env.now) - start_t
        return BroadcastResult(
            request=request,
            responses=list(collected.values()),
            timed_out_hospitals=timed_out,
            extended_window=extended,
            latency_s=latency_s,
        )

    def confirm_and_release_others(
        self,
        chosen_response: ResponseMessage,
        all_responses: list[ResponseMessage],
        *,
        ambulance_id: str,
        eta_seconds: float,
    ) -> Reservation | None:
        """Confirm chosen hospital hold (or acquire for CONDITIONAL) and release all others."""
        now = float(self.env.now)
        confirmed_res: Reservation | None = None
        new_ttl = eta_seconds + self.cfg.hold_eta_buffer_s

        if not self.is_connected(ambulance_id):
            # C7: lost connectivity before confirming -> release any holds we received
            for resp in all_responses:
                if resp.reservation_id is not None:
                    self.reservation_manager.release(resp.reservation_id, reason="CONNECTIVITY_LOST_C7")
            return None

        if chosen_response.decision == ResponseDecision.ACCEPT and chosen_response.reservation_id:
            try:
                confirmed_res = self.reservation_manager.confirm(
                    chosen_response.reservation_id,
                    new_ttl=new_ttl,
                )
                msg = ConfirmMessage(
                    request_id=chosen_response.request_id,
                    reservation_id=confirmed_res.reservation_id,
                    ambulance_id=ambulance_id,
                    hospital_id=chosen_response.hospital_id,
                    timestamp=now,
                    eta_seconds=eta_seconds,
                )
                self.metrics.log(
                    "CONFIRM_SENT",
                    entity_type="reservation",
                    entity_id=msg.reservation_id,
                    hospital_id=msg.hospital_id,
                    ambulance_id=msg.ambulance_id,
                    eta_seconds=round(eta_seconds, 2),
                )
            except (KeyError, ValueError):
                confirmed_res = None
        elif chosen_response.decision == ResponseDecision.CONDITIONAL:
            # CONDITIONAL had no prior hold; try acquiring now if resources became free
            held_res = self.reservation_manager.hold(
                chosen_response.hospital_id,
                chosen_response.resources_offered,
                new_ttl,
                request_id=chosen_response.request_id,
                ambulance_id=ambulance_id,
            )
            if held_res is not None:
                confirmed_res = self.reservation_manager.confirm(
                    held_res.reservation_id,
                    new_ttl=new_ttl,
                )
                self.metrics.log(
                    "CONFIRM_SENT",
                    entity_type="reservation",
                    entity_id=confirmed_res.reservation_id,
                    hospital_id=chosen_response.hospital_id,
                    ambulance_id=ambulance_id,
                    eta_seconds=round(eta_seconds, 2),
                )

        # Release all other holds created during the broadcast
        for resp in all_responses:
            if resp.reservation_id is None:
                continue
            if confirmed_res is not None and resp.reservation_id == confirmed_res.reservation_id:
                continue
            if resp.hospital_id == chosen_response.hospital_id and confirmed_res is not None:
                continue
            self.reservation_manager.release(resp.reservation_id, reason="NOT_SELECTED")
            rel_msg = ReleaseMessage(
                request_id=resp.request_id,
                reservation_id=resp.reservation_id,
                ambulance_id=ambulance_id,
                hospital_id=resp.hospital_id,
                timestamp=now,
            )
            self.metrics.log(
                "RELEASE_SENT",
                entity_type="reservation",
                entity_id=rel_msg.reservation_id,
                hospital_id=rel_msg.hospital_id,
                ambulance_id=rel_msg.ambulance_id,
            )

        return confirmed_res
