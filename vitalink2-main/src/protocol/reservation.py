"""Single-source-of-truth ReservationManager (Sections 4, 6, 7, 9, 13, 15).

Manages atomic holds, confirmations, releases, consumptions, revocations,
and periodic TTL expiry sweeps while enforcing resource conservation invariants.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING

import simpy

from src.metrics.collector import MetricsCollector
from src.protocol.messages import (
    TERMINAL_RESERVATION_STATES,
    HospitalStatus,
    ReasonCode,
    Reservation,
    ReservationState,
    ResourceType,
    RevokeMessage,
    check_hospital_invariants,
    is_valid_reservation_transition,
)

if TYPE_CHECKING:
    from src.agents.hospital import HospitalAgent


class ReservationManager:
    """Single source of truth for holds, confirmations, releases, and expiries."""

    def __init__(
        self,
        env: simpy.Environment,
        hospitals: dict[str, HospitalAgent],
        metrics: MetricsCollector,
        *,
        overbooking_factor: float = 1.0,
        sweeper_interval_s: float = 10.0,
        on_expire_callback: Callable[[Reservation], None] | None = None,
        on_revoke_callback: Callable[[Reservation], None] | None = None,
    ) -> None:
        self.env = env
        self.hospitals = hospitals
        self.metrics = metrics
        self.overbooking_factor = overbooking_factor
        self.sweeper_interval_s = sweeper_interval_s
        self.on_expire_callback = on_expire_callback
        self.on_revoke_callback = on_revoke_callback

        self._reservations: dict[str, Reservation] = {}
        self._overbooked_ids: set[str] = set()
        self._seq_counter = 0

    def get(self, reservation_id: str) -> Reservation | None:
        return self._reservations.get(reservation_id)

    def all_reservations(self) -> list[Reservation]:
        return list(self._reservations.values())

    def active_reservations(self, hospital_id: str | None = None) -> list[Reservation]:
        active = {ReservationState.HELD, ReservationState.CONFIRMED}
        return [
            r
            for r in self._reservations.values()
            if r.state in active and (hospital_id is None or r.hospital_id == hospital_id)
        ]

    def start_sweeper(self) -> simpy.Process:
        """Start periodic SimPy sweeper ensuring no hold outlives its TTL (R7)."""
        return self.env.process(self._sweeper_loop())

    def _sweeper_loop(self):
        while True:
            yield self.env.timeout(self.sweeper_interval_s)
            self.expire_due_holds()

    def _next_ids(self) -> tuple[str, int]:
        self._seq_counter += 1
        return f"RES-{self._seq_counter:06d}", self._seq_counter

    def hold(
        self,
        hospital_id: str,
        resources: list[ResourceType],
        ttl: float,
        *,
        request_id: str = "",
        ambulance_id: str | None = None,
    ) -> Reservation | None:
        """Attempt an atomic hold on all requested resources for ttl seconds."""
        hosp = self.hospitals.get(hospital_id)
        if hosp is None or hosp.entity.status != HospitalStatus.OPEN or not resources:
            return None
        if ttl < 0.0:
            return None

        # Deduplicate preserving order
        unique_res = list(dict.fromkeys(resources))
        if not set(unique_res).issubset(hosp.entity.capabilities):
            return None

        # Check availability (strict holds by default; optional overbooking factor R8)
        needs_overbook = False
        for res in unique_res:
            avail = hosp.entity.available.get(res, 0)
            if self.overbooking_factor <= 1.0:
                if avail < 1:
                    return None
            else:
                if avail < 1:
                    total_cap = hosp.entity.total.get(res, 0)
                    max_allowed = int(total_cap * self.overbooking_factor)
                    current_committed = (
                        hosp.entity.held.get(res, 0)
                        + hosp.entity.occupied.get(res, 0)
                        + hosp.entity.turnover.get(res, 0)
                        + sum(
                            1
                            for oid in self._overbooked_ids
                            if (r := self._reservations.get(oid)) is not None
                            and r.hospital_id == hospital_id
                            and r.state in {ReservationState.HELD, ReservationState.CONFIRMED}
                            and res in r.resources
                        )
                    )
                    if current_committed >= max_allowed:
                        return None
                    needs_overbook = True

        now = float(self.env.now)
        res_id, seq_no = self._next_ids()
        if not needs_overbook:
            for res in unique_res:
                hosp.entity.available[res] -= 1
                hosp.entity.held[res] += 1
        else:
            self._overbooked_ids.add(res_id)
        hosp._refresh_ready_times()
        check_hospital_invariants(hosp.entity)

        record = Reservation(
            reservation_id=res_id,
            request_id=request_id or f"req-{seq_no}",
            hospital_id=hospital_id,
            ambulance_id=ambulance_id,
            resources=unique_res,
            created_at=now,
            expires_at=now + ttl,
            state=ReservationState.HELD,
            sequence_no=seq_no,
        )
        self._reservations[res_id] = record
        self.metrics.log(
            "RESERVATION_HELD",
            entity_type="reservation",
            entity_id=res_id,
            hospital_id=hospital_id,
            ambulance_id=ambulance_id,
            request_id=record.request_id,
            resources=[r.value for r in unique_res],
            expires_at=round(record.expires_at, 2),
            sequence_no=seq_no,
        )
        return record

    def confirm(self, reservation_id: str, *, new_ttl: float | None = None) -> Reservation:
        """Confirm an active HELD reservation and optionally extend expiry to ETA + buffer."""
        record = self._reservations.get(reservation_id)
        if record is None:
            raise KeyError(f"Unknown reservation_id: {reservation_id}")
        if not is_valid_reservation_transition(record.state, ReservationState.CONFIRMED):
            raise ValueError(
                f"Cannot confirm reservation {reservation_id} in state {record.state.value}"
            )
        now = float(self.env.now)
        if record.expires_at <= now:
            self._expire_single(record)
            raise ValueError(f"Reservation {reservation_id} expired before confirmation")

        record.state = ReservationState.CONFIRMED
        if new_ttl is not None and new_ttl > 0.0:
            record.expires_at = max(record.expires_at, now + new_ttl)
        self.metrics.log(
            "RESERVATION_CONFIRMED",
            entity_type="reservation",
            entity_id=reservation_id,
            hospital_id=record.hospital_id,
            ambulance_id=record.ambulance_id,
            expires_at=round(record.expires_at, 2),
        )
        return record

    def release(self, reservation_id: str, *, reason: str = "RELEASED") -> Reservation:
        """Release a HELD or CONFIRMED reservation back to AVAILABLE."""
        record = self._reservations.get(reservation_id)
        if record is None:
            raise KeyError(f"Unknown reservation_id: {reservation_id}")
        if record.state in {ReservationState.RELEASED, ReservationState.EXPIRED}:
            return record
        if not is_valid_reservation_transition(record.state, ReservationState.RELEASED):
            raise ValueError(
                f"Cannot release reservation {reservation_id} in state {record.state.value}"
            )

        hosp = self.hospitals[record.hospital_id]
        if reservation_id not in self._overbooked_ids:
            for res in record.resources:
                hosp.entity.held[res] -= 1
                hosp.entity.available[res] += 1
        record.state = ReservationState.RELEASED
        hosp._refresh_ready_times()
        check_hospital_invariants(hosp.entity)
        self.metrics.log(
            "RESERVATION_RELEASED",
            entity_type="reservation",
            entity_id=reservation_id,
            hospital_id=record.hospital_id,
            ambulance_id=record.ambulance_id,
            reason=reason,
        )
        return record

    def consume(
        self,
        reservation_id: str,
        *,
        patient_id: str | None = None,
        check_reliability: bool = True,
    ) -> bool:
        """Consume a CONFIRMED reservation on arrival (CONFIRMED -> CONSUMED).

        Returns False (and releases hold) if hospital reliability check fails (R4)
        or if the reservation is no longer valid/active.
        """
        record = self._reservations.get(reservation_id)
        if record is None:
            return False
        now = float(self.env.now)
        if record.state == ReservationState.HELD:
            # Must be confirmed before consumption; fail cleanly if not
            return False
        if record.state != ReservationState.CONFIRMED:
            return False
        if record.expires_at < now:
            self._expire_single(record)
            return False

        hosp = self.hospitals[record.hospital_id]
        if hosp.entity.status != HospitalStatus.OPEN:
            self.release(reservation_id, reason="HOSPITAL_NOT_OPEN")
            return False

        # R4: Stale or wrong claim modelled by reliability parameter
        if check_reliability and float(hosp.protocol_rng.random()) > hosp.entity.reliability:
            hosp._failed_admissions_count += 1
            self.release(reservation_id, reason="STALE_AVAILABILITY_CLAIM")
            self.metrics.log(
                "HOSPITAL_ADMISSION_FAILED",
                entity_type="hospital",
                entity_id=hosp.id,
                patient_id=patient_id,
                reservation_id=reservation_id,
                reason="STALE_AVAILABILITY_CLAIM",
                resources=[r.value for r in record.resources],
            )
            return False

        # Transition CONFIRMED -> CONSUMED and HELD -> OCCUPIED
        if reservation_id in self._overbooked_ids:
            # R8 overbooked reservation must verify physical availability on arrival
            if not all(hosp.entity.available.get(r, 0) >= 1 for r in record.resources):
                hosp._failed_admissions_count += 1
                self.release(reservation_id, reason="OVERBOOK_NO_CAPACITY_R8")
                self.metrics.log(
                    "HOSPITAL_ADMISSION_FAILED",
                    entity_type="hospital",
                    entity_id=hosp.id,
                    patient_id=patient_id,
                    reservation_id=reservation_id,
                    reason="OVERBOOK_NO_CAPACITY_R8",
                    resources=[r.value for r in record.resources],
                )
                return False
        else:
            for res in record.resources:
                hosp.entity.held[res] -= 1
                hosp.entity.available[res] += 1
        record.state = ReservationState.CONSUMED
        hosp._admissions_count += 1
        los_s = hosp._sample_los_s(hosp.protocol_rng)
        # _occupy_and_schedule_release moves available -> occupied and logs
        hosp._occupy_and_schedule_release(
            record.resources,
            los_s,
            source="ambulance_reserved",
            patient_id=patient_id,
        )
        self.metrics.log(
            "RESERVATION_CONSUMED",
            entity_type="reservation",
            entity_id=reservation_id,
            hospital_id=hosp.id,
            ambulance_id=record.ambulance_id,
            patient_id=patient_id,
        )
        return True

    def _expire_single(self, record: Reservation) -> None:
        if record.state in TERMINAL_RESERVATION_STATES:
            return
        hosp = self.hospitals[record.hospital_id]
        if record.reservation_id not in self._overbooked_ids:
            for res in record.resources:
                hosp.entity.held[res] -= 1
                hosp.entity.available[res] += 1
        record.state = ReservationState.EXPIRED
        hosp._refresh_ready_times()
        check_hospital_invariants(hosp.entity)
        self.metrics.log(
            "RESERVATION_EXPIRED",
            entity_type="reservation",
            entity_id=record.reservation_id,
            hospital_id=record.hospital_id,
            ambulance_id=record.ambulance_id,
        )
        if self.on_expire_callback is not None:
            self.on_expire_callback(record)

    def expire_due_holds(self, now: float | None = None) -> list[Reservation]:
        """Expire all HELD/CONFIRMED reservations whose expires_at <= now (R7)."""
        check_t = float(self.env.now) if now is None else now
        expired: list[Reservation] = []
        for record in list(self._reservations.values()):
            if record.state in {ReservationState.HELD, ReservationState.CONFIRMED}:
                if record.expires_at <= check_t:
                    self._expire_single(record)
                    expired.append(record)
        return expired

    def revoke_hospital_holds(
        self,
        hospital_id: str,
        *,
        reason_code: ReasonCode = ReasonCode.REVOKED_DIVERSION,
    ) -> list[RevokeMessage]:
        """Revoke all active holds at a hospital (e.g., on diversion/closure R6 or emergency R3)."""
        now = float(self.env.now)
        notifications: list[RevokeMessage] = []
        for record in self.active_reservations(hospital_id=hospital_id):
            self.release(record.reservation_id, reason=reason_code.value)
            if self.on_revoke_callback is not None:
                self.on_revoke_callback(record)
            if record.ambulance_id is not None:
                msg = RevokeMessage(
                    request_id=record.request_id,
                    reservation_id=record.reservation_id,
                    hospital_id=hospital_id,
                    ambulance_id=record.ambulance_id,
                    timestamp=now,
                    reason_code=reason_code,
                )
                notifications.append(msg)
                self.metrics.log(
                    "HOLD_REVOKED",
                    entity_type="reservation",
                    entity_id=record.reservation_id,
                    hospital_id=hospital_id,
                    ambulance_id=record.ambulance_id,
                    reason_code=reason_code.value,
                )
        return notifications

    def finalize_all_active(self, *, reason: str = "SIMULATION_ENDED") -> None:
        """Ensure every reservation reaches a terminal state at simulation end (Section 6 & 15)."""
        for record in self.active_reservations():
            if record.expires_at <= float(self.env.now):
                self._expire_single(record)
            else:
                self.release(record.reservation_id, reason=reason)

    def verify_invariants(self) -> None:
        """Verify no double allocation, no leaked holds, and exact held counts."""
        now = float(self.env.now)
        expected_held: dict[tuple[str, ResourceType], int] = defaultdict(int)
        for record in self._reservations.values():
            if record.state in {ReservationState.HELD, ReservationState.CONFIRMED}:
                # Note: allow small slack <= sweeper_interval_s during active sim before sweep
                if record.expires_at + self.sweeper_interval_s < now:
                    raise ValueError(
                        f"Reservation leak (R7): {record.reservation_id} outlived expiry "
                        f"({record.expires_at} < {now})"
                    )
                if record.reservation_id not in self._overbooked_ids:
                    for res in record.resources:
                        expected_held[(record.hospital_id, res)] += 1

        for hid, hosp in self.hospitals.items():
            check_hospital_invariants(hosp.entity)
            for res in hosp.entity.capabilities:
                actual = hosp.entity.held.get(res, 0)
                exp = expected_held.get((hid, res), 0)
                if actual != exp:
                    raise ValueError(
                        f"Held count mismatch at {hid}:{res.value}: entity.held={actual} vs active={exp}"
                    )
