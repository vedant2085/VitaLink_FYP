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


def limit_hospital_candidates(
    candidates: list[tuple[HospitalAgent, float]],
    max_candidates: int | None,
) -> list[tuple[HospitalAgent, float]]:
    """Keep the nearest eligible hospitals, using hospital id for deterministic ties."""
    ranked = sorted(candidates, key=lambda item: (item[1], item[0].id))
    return ranked if max_candidates is None else ranked[:max_candidates]


def select_b0_nearest(
    origin: Location,
    hospitals: list[HospitalAgent],
    routing: RoadRoutingService,
    now: float,
    *,
    excluded_hospital_ids: set[str] | None = None,
    max_candidates: int | None = None,
) -> tuple[HospitalAgent | None, float]:
    """B0: Select the nearest non-closed hospital by current road travel time."""
    excluded = excluded_hospital_ids or set()
    candidates: list[tuple[HospitalAgent, float]] = []
    for hosp in sorted(hospitals, key=lambda h: h.id):
        if hosp.id in excluded:
            continue
        if hosp.entity.status == HospitalStatus.CLOSED:
            continue
        tt = routing.travel_time(origin, hosp.location, now)
        if math.isinf(tt):
            continue
        candidates.append((hosp, tt))
    limited = limit_hospital_candidates(candidates, max_candidates)
    return limited[0] if limited else (None, math.inf)


def select_b1_capable(
    origin: Location,
    hospitals: list[HospitalAgent],
    routing: RoadRoutingService,
    now: float,
    required_resources: list[ResourceType],
    *,
    excluded_hospital_ids: set[str] | None = None,
    max_candidates: int | None = None,
) -> tuple[HospitalAgent | None, float]:
    """B1: Select nearest non-closed hospital owning all required capabilities (static knowledge)."""
    excluded = excluded_hospital_ids or set()
    candidates: list[tuple[HospitalAgent, float]] = []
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
        candidates.append((hosp, tt))
    limited = limit_hospital_candidates(candidates, max_candidates)
    return limited[0] if limited else (None, math.inf)


def select_b2_live_available(
    origin: Location,
    hospitals: list[HospitalAgent],
    routing: RoadRoutingService,
    now: float,
    required_resources: list[ResourceType],
    *,
    excluded_hospital_ids: set[str] | None = None,
    max_candidates: int | None = None,
) -> tuple[HospitalAgent | None, float]:
    """B2: Select nearest OPEN hospital with live availability right now, without reservations."""
    excluded = excluded_hospital_ids or set()
    candidates: list[tuple[HospitalAgent, float]] = []
    for hosp in sorted(hospitals, key=lambda h: h.id):
        if hosp.id in excluded:
            continue
        if not hosp.can_treat_now(required_resources):
            continue
        tt = routing.travel_time(origin, hosp.location, now)
        if math.isinf(tt):
            continue
        candidates.append((hosp, tt))
    limited = limit_hospital_candidates(candidates, max_candidates)
    return limited[0] if limited else (None, math.inf)


def select_nearest_ed(
    origin: Location,
    hospitals: list[HospitalAgent],
    routing: RoadRoutingService,
    now: float,
    *,
    excluded_hospital_ids: set[str] | None = None,
    max_candidates: int | None = None,
) -> tuple[HospitalAgent | None, float]:
    """Safety floor / emergency ED fallback: nearest OPEN hospital with GENERAL_ER_BED."""
    excluded = excluded_hospital_ids or set()
    candidates: list[tuple[HospitalAgent, float]] = []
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
        candidates.append((hosp, tt))

    limited = limit_hospital_candidates(candidates, max_candidates)
    if limited:
        return limited[0]
    return select_b0_nearest(
        origin,
        hospitals,
        routing,
        now,
        excluded_hospital_ids=excluded,
        max_candidates=max_candidates,
    )
