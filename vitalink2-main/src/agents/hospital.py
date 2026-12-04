"""Hospital agent managing resource units, background load dynamics, and admissions.

Implements Sections 4, 5, 6, 10, and 13. Request handling (Step 6) delegates holds
to ReservationManager so resource conservation invariants hold at every event.
"""

from __future__ import annotations

import heapq
from typing import TYPE_CHECKING

import numpy as np
import simpy

from src.metrics.collector import MetricsCollector
from src.protocol.messages import (
    HospitalEntity,
    HospitalStatus,
    Location,
    ReasonCode,
    RequestMessage,
    ResourceType,
    ResponseDecision,
    ResponseMessage,
    check_hospital_invariants,
)
from src.sim.scenario import HospitalSpec, HospitalsGlobalConfig

if TYPE_CHECKING:
    from src.protocol.reservation import ReservationManager


def hospital_entity_from_spec(spec: HospitalSpec) -> HospitalEntity:
    """Create an initialized HospitalEntity from a validated HospitalSpec."""
    totals = {res: int(cnt) for res, cnt in spec.total_resources.items() if cnt > 0}
    return HospitalEntity(
        id=spec.id,
        name=spec.name,
        lat=spec.lat,
        lon=spec.lon,
        capabilities=set(totals.keys()),
        total=dict(totals),
        available=dict(totals),
        held={res: 0 for res in totals},
        occupied={res: 0 for res in totals},
        turnover={res: 0 for res in totals},
        queue_len={res: 0 for res in totals},
        ready_time={res: 0.0 for res in totals},
        reliability=spec.reliability,
        door_to_treatment_s=spec.door_to_treatment_s,
        status=spec.status,
    )


class HospitalAgent:
    """Discrete-event hospital agent managing resources, queues, and background load."""

    def __init__(
        self,
        spec: HospitalSpec,
        global_cfg: HospitalsGlobalConfig,
        env: simpy.Environment,
        metrics: MetricsCollector,
        rng: np.random.Generator,
        *,
        reservation_manager: ReservationManager | None = None,
        conditional_wait_max_s: float = 900.0,
        hold_duration_s: float = 600.0,
        use_reservations: bool = True,
    ) -> None:
        self.spec = spec
        self.global_cfg = global_cfg
        self.env = env
        self.metrics = metrics
        self.rng = rng  # background-load stream: arrivals + their lengths of stay only
        # Strategy-dependent draws (response delays, reliability checks, length of stay of
        # ambulance patients) come from a separate child stream. Sharing one stream let the number
        # of ambulance admissions shift the background arrival process, so B0/B1/B2/P1 saw
        # different hospital load for the same seed and the "paired" runs were not truly paired.
        seed_seq = getattr(rng.bit_generator, "seed_seq", None)
        self.protocol_rng: np.random.Generator = (
            np.random.default_rng(seed_seq.spawn(1)[0]) if seed_seq is not None else rng
        )
        self.reservation_manager = reservation_manager
        self.conditional_wait_max_s = conditional_wait_max_s
        self.hold_duration_s = hold_duration_s
        self.use_reservations = use_reservations
        self.entity = hospital_entity_from_spec(spec)
        self._occupancy_end_heaps: dict[ResourceType, list[float]] = {
            res: [] for res in self.entity.capabilities
        }
        self._admissions_count: int = 0
        self._failed_admissions_count: int = 0
        self._seen_requests: dict[str, tuple[int, ResponseMessage]] = {}
        self._conflicting_requests: list[tuple[str, int, int]] = []

    @property
    def id(self) -> str:
        return self.entity.id

    @property
    def location(self) -> Location:
        return Location(lat=self.entity.lat, lon=self.entity.lon, node_id=self.entity.node_id)

    def start_background_load(self) -> simpy.Process:
        """Start SimPy process generating Poisson background patient arrivals."""
        return self.env.process(self._background_arrival_loop())

    def _sample_los_s(self, rng: np.random.Generator | None = None) -> float:
        gen = self.rng if rng is None else rng
        return float(
            gen.lognormal(
                mean=self.global_cfg.los_lognormal_mu,
                sigma=self.global_cfg.los_lognormal_sigma,
            )
        )

    def _sample_response_delay_s(self) -> float:
        val = self.protocol_rng.normal(
            loc=self.spec.response_delay_mean_s,
            scale=max(0.01, self.spec.response_delay_std_s),
        )
        return float(max(0.1, val))

    def _refresh_ready_times(self) -> None:
        now = float(self.env.now)
        for res in self.entity.capabilities:
            if self.entity.available.get(res, 0) > 0:
                self.entity.ready_time[res] = 0.0
                continue
            heap = self._occupancy_end_heaps[res]
            while heap and heap[0] <= now:
                heapq.heappop(heap)
            if heap:
                self.entity.ready_time[res] = max(0.0, heap[0] - now)
            else:
                self.entity.ready_time[res] = self.global_cfg.turnover_time_s

    def current_load_ratio(self) -> float:
        """Fraction of total units currently non-available (held + occupied + turnover)."""
        total_units = sum(self.entity.total.values())
        if total_units <= 0:
            return 1.0
        busy = sum(
            self.entity.held.get(r, 0)
            + self.entity.occupied.get(r, 0)
            + self.entity.turnover.get(r, 0)
            for r in self.entity.capabilities
        )
        return float(busy / total_units)

    def can_treat_now(self, resources: list[ResourceType]) -> bool:
        """Check whether hospital is OPEN, owns all resources, and has >=1 unit available each."""
        if self.entity.status != HospitalStatus.OPEN:
            return False
        if not set(resources).issubset(self.entity.capabilities):
            return False
        return all(self.entity.available.get(r, 0) >= 1 for r in resources)

    def has_capabilities(self, resources: list[ResourceType]) -> bool:
        return set(resources).issubset(self.entity.capabilities)

    def _occupy_and_schedule_release(
        self,
        resources: list[ResourceType],
        los_s: float,
        *,
        source: str,
        patient_id: str | None = None,
    ) -> None:
        """Move 1 unit per resource from AVAILABLE -> OCCUPIED and schedule turnover."""
        now = float(self.env.now)
        turnover_s = self.global_cfg.turnover_time_s
        finish_t = now + los_s + turnover_s
        for r in resources:
            self.entity.available[r] -= 1
            self.entity.occupied[r] += 1
            heapq.heappush(self._occupancy_end_heaps[r], finish_t)
        self._refresh_ready_times()
        check_hospital_invariants(self.entity)
        self.metrics.log(
            "HOSPITAL_RESOURCES_OCCUPIED",
            entity_type="hospital",
            entity_id=self.id,
            source=source,
            patient_id=patient_id,
            resources=[r.value for r in resources],
            los_s=round(los_s, 2),
        )
        self.env.process(self._release_after_stay(resources, los_s, turnover_s, source=source))

    def _release_after_stay(
        self,
        resources: list[ResourceType],
        los_s: float,
        turnover_s: float,
        *,
        source: str,
    ):
        yield self.env.timeout(los_s)
        for r in resources:
            self.entity.occupied[r] -= 1
            self.entity.turnover[r] += 1
        self._refresh_ready_times()
        check_hospital_invariants(self.entity)
        self.metrics.log(
            "HOSPITAL_RESOURCES_TURNOVER",
            entity_type="hospital",
            entity_id=self.id,
            source=source,
            resources=[r.value for r in resources],
        )

        if turnover_s > 0:
            yield self.env.timeout(turnover_s)
        for r in resources:
            self.entity.turnover[r] -= 1
            self.entity.available[r] += 1
        self._refresh_ready_times()
        check_hospital_invariants(self.entity)
        self.metrics.log(
            "HOSPITAL_RESOURCES_AVAILABLE",
            entity_type="hospital",
            entity_id=self.id,
            source=source,
            resources=[r.value for r in resources],
        )

    def admit_direct(
        self,
        resources: list[ResourceType],
        *,
        patient_id: str,
        check_reliability: bool = False,
    ) -> bool:
        """Attempt direct admission (used by B0/B1/B2/fallback without a reservation)."""
        if not self.can_treat_now(resources):
            self._failed_admissions_count += 1
            self.metrics.log(
                "HOSPITAL_ADMISSION_FAILED",
                entity_type="hospital",
                entity_id=self.id,
                patient_id=patient_id,
                reason="NO_CAPACITY_OR_CAPABILITY",
                resources=[r.value for r in resources],
            )
            return False

        if check_reliability and float(self.protocol_rng.random()) > self.entity.reliability:
            self._failed_admissions_count += 1
            self.metrics.log(
                "HOSPITAL_ADMISSION_FAILED",
                entity_type="hospital",
                entity_id=self.id,
                patient_id=patient_id,
                reason="STALE_AVAILABILITY_CLAIM",
                resources=[r.value for r in resources],
            )
            return False

        self._admissions_count += 1
        los_s = self._sample_los_s(self.protocol_rng)
        self._occupy_and_schedule_release(
            resources,
            los_s,
            source="ambulance",
            patient_id=patient_id,
        )
        return True

    def _background_arrival_loop(self):
        rate_per_h = self.global_cfg.background_arrival_rates_per_hour[
            self.global_cfg.load_scenario
        ]
        if rate_per_h <= 0.0 or not self.entity.capabilities:
            return
        rate_per_s = rate_per_h / 3600.0
        cap_list = sorted(self.entity.capabilities, key=lambda r: r.value)
        weights = np.array([self.entity.total[r] for r in cap_list], dtype=float)
        weights = weights / weights.sum()

        while True:
            interarrival = float(self.rng.exponential(1.0 / rate_per_s))
            yield self.env.timeout(interarrival)
            if self.entity.status == HospitalStatus.CLOSED:
                continue
            res = cap_list[int(self.rng.choice(len(cap_list), p=weights))]
            # Draw the length of stay unconditionally so the stream stays aligned across strategies
            # (whether the resource is free depends on how many ambulance patients were admitted).
            los_s = self._sample_los_s()
            if self.entity.available.get(res, 0) >= 1:
                self._occupy_and_schedule_release([res], los_s, source="background")
            else:
                self.entity.queue_len[res] += 1
                self.metrics.log(
                    "BACKGROUND_PATIENT_QUEUED",
                    entity_type="hospital",
                    entity_id=self.id,
                    resource=res.value,
                    queue_len=self.entity.queue_len[res],
                )

    def handle_request(self, request: RequestMessage) -> ResponseMessage:
        """Evaluate an anonymised RequestMessage and return a ResponseMessage (Sections 7 & 13).

        Enforces idempotency on (request_id, version) (C5) and delegates atomic holds
        to ReservationManager (single source of truth).
        """
        now = float(self.env.now)
        cached = self._seen_requests.get(request.request_id)
        if cached is not None:
            prev_version, prev_resp = cached
            if request.version <= prev_version:
                self.metrics.log(
                    "REQUEST_DUPLICATE_IGNORED",
                    entity_type="hospital",
                    entity_id=self.id,
                    request_id=request.request_id,
                    version=request.version,
                    cached_version=prev_version,
                )
                return prev_resp

        self._refresh_ready_times()
        needed = list(dict.fromkeys(request.required_resources))

        if self.entity.status != HospitalStatus.OPEN:
            resp = ResponseMessage(
                request_id=request.request_id,
                hospital_id=self.id,
                decision=ResponseDecision.DECLINE,
                reason_code=ReasonCode.DIVERTED_OR_CLOSED,
                version=request.version,
                timestamp=now,
            )
            self._seen_requests[request.request_id] = (request.version, resp)
            return resp

        if not self.has_capabilities(needed):
            resp = ResponseMessage(
                request_id=request.request_id,
                hospital_id=self.id,
                decision=ResponseDecision.DECLINE,
                reason_code=ReasonCode.NO_CAPACITY,
                version=request.version,
                timestamp=now,
            )
            self._seen_requests[request.request_id] = (request.version, resp)
            return resp

        if all(self.entity.available.get(r, 0) >= 1 for r in needed):
            # Capture ready_time BEFORE placing the hold: all needed resources are available now (0.0s).
            ready_s = max(self.entity.ready_time.get(r, 0.0) for r in needed)
            if not self.use_reservations:
                resp = ResponseMessage(
                    request_id=request.request_id,
                    hospital_id=self.id,
                    decision=ResponseDecision.ACCEPT,
                    resources_offered=needed,
                    estimated_ready_time=float(ready_s),
                    hold_expires_at=None,
                    reservation_id=None,
                    reason_code=ReasonCode.OK,
                    version=request.version,
                    timestamp=now,
                )
                self._seen_requests[request.request_id] = (request.version, resp)
                return resp
            if self.reservation_manager is None:
                raise RuntimeError("HospitalAgent requires ReservationManager to handle ACCEPT holds")
            res = self.reservation_manager.hold(
                self.id,
                needed,
                self.hold_duration_s,
                request_id=request.request_id,
                ambulance_id=request.ambulance_id,
            )
            if res is not None:
                resp = ResponseMessage(
                    request_id=request.request_id,
                    hospital_id=self.id,
                    decision=ResponseDecision.ACCEPT,
                    resources_offered=needed,
                    estimated_ready_time=float(ready_s),
                    hold_expires_at=res.expires_at,
                    reservation_id=res.reservation_id,
                    reason_code=ReasonCode.OK,
                    version=request.version,
                    timestamp=now,
                )
                self._seen_requests[request.request_id] = (request.version, resp)
                return resp

            resp = ResponseMessage(
                request_id=request.request_id,
                hospital_id=self.id,
                decision=ResponseDecision.DECLINE,
                reason_code=ReasonCode.CONTENTION_LOST,
                version=request.version,
                timestamp=now,
            )
            self._seen_requests[request.request_id] = (request.version, resp)
            return resp

        # R5: Partial resources — some free now, others free within conditional_wait_max_s.
        # Per spec choice: place no hold on CONDITIONAL until CONFIRM.
        some_free = any(self.entity.available.get(r, 0) >= 1 for r in needed)
        missing_within_wait = all(
            self.entity.available.get(r, 0) >= 1
            or self.entity.ready_time.get(r, float("inf")) <= self.conditional_wait_max_s
            for r in needed
        )
        if some_free and missing_within_wait:
            est_ready = max(self.entity.ready_time.get(r, 0.0) for r in needed)
            resp = ResponseMessage(
                request_id=request.request_id,
                hospital_id=self.id,
                decision=ResponseDecision.CONDITIONAL,
                resources_offered=needed,
                estimated_ready_time=float(est_ready),
                hold_expires_at=None,
                reservation_id=None,
                reason_code=ReasonCode.PARTIAL_CAPACITY,
                version=request.version,
                timestamp=now,
            )
            self._seen_requests[request.request_id] = (request.version, resp)
            return resp

        resp = ResponseMessage(
            request_id=request.request_id,
            hospital_id=self.id,
            decision=ResponseDecision.DECLINE,
            reason_code=ReasonCode.NO_CAPACITY,
            version=request.version,
            timestamp=now,
        )
        self._seen_requests[request.request_id] = (request.version, resp)
        return resp

    def set_status(self, new_status: HospitalStatus, *, reason: str = "STATUS_CHANGE") -> list:
        """Update hospital status; revoke active holds if diverted or closed (R6)."""
        old_status = self.entity.status
        self.entity.status = new_status
        self.metrics.log(
            "HOSPITAL_STATUS_CHANGE",
            entity_type="hospital",
            entity_id=self.id,
            old_status=old_status.value,
            new_status=new_status.value,
            reason=reason,
        )
        if new_status in {HospitalStatus.DIVERTED, HospitalStatus.CLOSED} and self.reservation_manager is not None:
            reason_code = (
                ReasonCode.REVOKED_DIVERSION
                if new_status == HospitalStatus.DIVERTED
                else ReasonCode.DIVERTED_OR_CLOSED
            )
            return self.reservation_manager.revoke_hospital_holds(self.id, reason_code=reason_code)
        return []

    def override_hold_for_emergency(self, reservation_id: str, *, reason: str = "WALKIN_EMERGENCY") -> bool:
        """Override an active hold for a documented walk-in emergency and notify immediately (R3)."""
        if self.reservation_manager is None:
            return False
        rec = self.reservation_manager.get(reservation_id)
        if rec is None or rec.hospital_id != self.id:
            return False
        self.reservation_manager.release(reservation_id, reason=ReasonCode.REVOKED_EMERGENCY.value)
        if self.reservation_manager.on_revoke_callback is not None:
            self.reservation_manager.on_revoke_callback(rec)
        self.metrics.log(
            "HOLD_OVERRIDDEN_EMERGENCY_R3",
            entity_type="reservation",
            entity_id=reservation_id,
            hospital_id=self.id,
            ambulance_id=rec.ambulance_id,
            reason=reason,
        )
        return True
