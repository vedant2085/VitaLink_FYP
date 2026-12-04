"""Baseline hospital selection strategies B0, B1, and B2 (Section 14).

- B0: nearest hospital (Step 4)
- B1: nearest hospital with required capability, static knowledge (Step 7)
- B2: nearest hospital with live availability, no reservations (Step 7)
"""

from __future__ import annotations

import math

from src.agents.hospital import HospitalAgent
from src.protocol.messages import HospitalStatus, Location, ResourceType
from src.sim.routing import RoadRoutingService


def select_b0_nearest(
    origin: Location,
    hospitals: list[HospitalAgent],
    routing: RoadRoutingService,
    now: float,
    *,
    excluded_hospital_ids: set[str] | None = None,
) -> tuple[HospitalAgent | None, float]:
    """B0: Select the nearest non-closed hospital by current road travel time."""
    excluded = excluded_hospital_ids or set()
    best_hosp: HospitalAgent | None = None
    best_time = math.inf

    for hosp in sorted(hospitals, key=lambda h: h.id):
        if hosp.id in excluded:
            continue
        if hosp.entity.status == HospitalStatus.CLOSED:
            continue
        tt = routing.travel_time(origin, hosp.location, now)
        if math.isinf(tt):
            continue
        if tt < best_time:  # strict '<': ties keep the first hospital in id order
            best_hosp = hosp
            best_time = tt

    return best_hosp, best_time


def select_b1_capable(
    origin: Location,
    hospitals: list[HospitalAgent],
    routing: RoadRoutingService,
    now: float,
    required_resources: list[ResourceType],
    *,
    excluded_hospital_ids: set[str] | None = None,
) -> tuple[HospitalAgent | None, float]:
    """B1: Select nearest non-closed hospital owning all required capabilities (static knowledge)."""
    excluded = excluded_hospital_ids or set()
    best_hosp: HospitalAgent | None = None
    best_time = math.inf

    for hosp in sorted(hospitals, key=lambda h: h.id):
        if hosp.id in excluded:
            continue
        if hosp.entity.status == HospitalStatus.CLOSED:
            continue
        if not hosp.has_capabilities(required_resources):
            continue
        tt = routing.travel_time(origin, hosp.location, now)
        if math.isinf(tt):
            continue
        if tt < best_time:  # strict '<': ties keep the first hospital in id order
            best_hosp = hosp
            best_time = tt

    return best_hosp, best_time


def select_b2_live_available(
    origin: Location,
    hospitals: list[HospitalAgent],
    routing: RoadRoutingService,
    now: float,
    required_resources: list[ResourceType],
    *,
    excluded_hospital_ids: set[str] | None = None,
) -> tuple[HospitalAgent | None, float]:
    """B2: Select nearest OPEN hospital with live availability right now, without reservations."""
    excluded = excluded_hospital_ids or set()
    best_hosp: HospitalAgent | None = None
    best_time = math.inf

    for hosp in sorted(hospitals, key=lambda h: h.id):
        if hosp.id in excluded:
            continue
        if not hosp.can_treat_now(required_resources):
            continue
        tt = routing.travel_time(origin, hosp.location, now)
        if math.isinf(tt):
            continue
        if tt < best_time:  # strict '<': ties keep the first hospital in id order
            best_hosp = hosp
            best_time = tt

    return best_hosp, best_time


def select_nearest_ed(
    origin: Location,
    hospitals: list[HospitalAgent],
    routing: RoadRoutingService,
    now: float,
    *,
    excluded_hospital_ids: set[str] | None = None,
) -> tuple[HospitalAgent | None, float]:
    """Safety floor / emergency ED fallback: nearest OPEN hospital with GENERAL_ER_BED."""
    excluded = excluded_hospital_ids or set()
    best_hosp: HospitalAgent | None = None
    best_time = math.inf

    for hosp in sorted(hospitals, key=lambda h: h.id):
        if hosp.id in excluded:
            continue
        if hosp.entity.status != HospitalStatus.OPEN:
            continue
        if ResourceType.GENERAL_ER_BED not in hosp.entity.capabilities:
            continue
        tt = routing.travel_time(origin, hosp.location, now)
        if math.isinf(tt):
            continue
        if tt < best_time:  # strict '<': ties keep the first hospital in id order
            best_hosp = hosp
            best_time = tt

    if best_hosp is None:
        return select_b0_nearest(origin, hospitals, routing, now, excluded_hospital_ids=excluded)
    return best_hosp, best_time
