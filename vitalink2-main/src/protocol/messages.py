"""Frozen domain enums, state machines, entity contracts, and protocol messages.

All clinical mappings and thresholds here are research-simulation assumptions
and NOT validated medical rules. Items marked VERIFY require clinician review.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Privacy guard (V1, V2)
# ---------------------------------------------------------------------------

FORBIDDEN_PII_FIELDS: frozenset[str] = frozenset(
    {
        "name",
        "patient_name",
        "full_name",
        "first_name",
        "last_name",
        "phone",
        "phone_number",
        "mobile",
        "email",
        "address",
        "home_address",
        "aadhaar",
        "ssn",
        "passport",
        "dob",
        "date_of_birth",
    }
)


def assert_no_pii_keys(payload: dict[str, Any]) -> None:
    """Reject any dictionary containing personal identifier keys (V1, V2)."""
    lowered = {k.lower() for k in payload}
    found = lowered & FORBIDDEN_PII_FIELDS
    if found:
        raise ValueError(f"Privacy violation (V1/V2): forbidden PII keys {sorted(found)}")


# ---------------------------------------------------------------------------
# Core domain enums (Sections 3, 5, 6, 7)
# ---------------------------------------------------------------------------


class Severity(str, Enum):
    """Patient criticality classification."""

    STABLE = "STABLE"
    MODERATE = "MODERATE"
    CRITICAL = "CRITICAL"


class ConditionClass(str, Enum):
    """Broad emergency condition categories."""

    CARDIAC = "CARDIAC"
    STROKE = "STROKE"
    TRAUMA = "TRAUMA"
    RESPIRATORY = "RESPIRATORY"
    MINOR = "MINOR"


class ResourceType(str, Enum):
    """Limited hospital resource capabilities."""

    ICU_BED = "ICU_BED"
    VENTILATOR = "VENTILATOR"
    CATH_LAB = "CATH_LAB"
    CT_SCANNER = "CT_SCANNER"
    OPERATING_THEATRE = "OPERATING_THEATRE"
    TRAUMA_BAY = "TRAUMA_BAY"
    CARDIOLOGIST_ON_CALL = "CARDIOLOGIST_ON_CALL"
    NEUROLOGIST_ON_CALL = "NEUROLOGIST_ON_CALL"
    GENERAL_ER_BED = "GENERAL_ER_BED"


# ASSUMPTION, VERIFY with a clinician (Section 5)
CONDITION_REQUIRED_RESOURCES: dict[ConditionClass, tuple[ResourceType, ...]] = {
    ConditionClass.CARDIAC: (
        ResourceType.CATH_LAB,
        ResourceType.ICU_BED,
        ResourceType.CARDIOLOGIST_ON_CALL,
    ),
    ConditionClass.STROKE: (
        ResourceType.CT_SCANNER,
        ResourceType.NEUROLOGIST_ON_CALL,
        ResourceType.ICU_BED,
    ),
    ConditionClass.TRAUMA: (
        ResourceType.TRAUMA_BAY,
        ResourceType.OPERATING_THEATRE,
    ),
    ConditionClass.RESPIRATORY: (
        ResourceType.VENTILATOR,
        ResourceType.ICU_BED,
    ),
    ConditionClass.MINOR: (ResourceType.GENERAL_ER_BED,),
}


class HospitalStatus(str, Enum):
    OPEN = "OPEN"
    DIVERTED = "DIVERTED"
    CLOSED = "CLOSED"


class ResourceUnitState(str, Enum):
    """Hospital resource unit lifecycle (Section 6)."""

    AVAILABLE = "AVAILABLE"
    HELD = "HELD"
    OCCUPIED = "OCCUPIED"
    TURNOVER = "TURNOVER"


class AmbulanceState(str, Enum):
    """Ambulance agent state machine (Section 6)."""

    IDLE = "IDLE"
    DISPATCHED = "DISPATCHED"
    ON_SCENE = "ON_SCENE"
    PATIENT_LOADED = "PATIENT_LOADED"
    BROADCASTING = "BROADCASTING"
    AWAITING_RESPONSES = "AWAITING_RESPONSES"
    SELECTING = "SELECTING"
    EN_ROUTE = "EN_ROUTE"
    REROUTING = "REROUTING"
    FALLBACK_NEAREST = "FALLBACK_NEAREST"
    EMERGENCY_NEAREST_ED = "EMERGENCY_NEAREST_ED"
    ARRIVED = "ARRIVED"
    HANDED_OVER = "HANDED_OVER"
    RETURNING = "RETURNING"
    CANCELLED = "CANCELLED"


class RequestState(str, Enum):
    """Request lifecycle state machine (Section 6)."""

    CREATED = "CREATED"
    BROADCAST = "BROADCAST"
    COLLECTING = "COLLECTING"
    DECIDED = "DECIDED"
    CONFIRMED = "CONFIRMED"
    COMPLETED = "COMPLETED"
    EXPIRED = "EXPIRED"
    ESCALATED = "ESCALATED"
    CANCELLED = "CANCELLED"


TERMINAL_REQUEST_STATES: frozenset[RequestState] = frozenset(
    {
        RequestState.COMPLETED,
        RequestState.EXPIRED,
        RequestState.ESCALATED,
        RequestState.CANCELLED,
    }
)


class ReservationState(str, Enum):
    """Reservation lifecycle state machine (Section 6)."""

    REQUESTED = "REQUESTED"
    HELD = "HELD"
    CONFIRMED = "CONFIRMED"
    CONSUMED = "CONSUMED"
    EXPIRED = "EXPIRED"
    RELEASED = "RELEASED"
    REJECTED = "REJECTED"


TERMINAL_RESERVATION_STATES: frozenset[ReservationState] = frozenset(
    {
        ReservationState.CONSUMED,
        ReservationState.EXPIRED,
        ReservationState.RELEASED,
        ReservationState.REJECTED,
    }
)

VALID_RESERVATION_TRANSITIONS: dict[ReservationState, frozenset[ReservationState]] = {
    ReservationState.REQUESTED: frozenset({ReservationState.HELD, ReservationState.REJECTED}),
    ReservationState.HELD: frozenset(
        {
            ReservationState.CONFIRMED,
            ReservationState.EXPIRED,
            ReservationState.RELEASED,
        }
    ),
    ReservationState.CONFIRMED: frozenset(
        {
            ReservationState.CONSUMED,
            ReservationState.RELEASED,
            ReservationState.EXPIRED,
        }
    ),
    ReservationState.CONSUMED: frozenset(),
    ReservationState.EXPIRED: frozenset(),
    ReservationState.RELEASED: frozenset(),
    ReservationState.REJECTED: frozenset(),
}


class ResponseDecision(str, Enum):
    ACCEPT = "ACCEPT"
    CONDITIONAL = "CONDITIONAL"
    DECLINE = "DECLINE"
    NO_RESPONSE = "NO_RESPONSE"


class ReasonCode(str, Enum):
    OK = "OK"
    DIVERTED_OR_CLOSED = "DIVERTED_OR_CLOSED"
    NO_CAPACITY = "NO_CAPACITY"
    PARTIAL_CAPACITY = "PARTIAL_CAPACITY"
    HOLD_EXPIRED = "HOLD_EXPIRED"
    CONTENTION_LOST = "CONTENTION_LOST"
    RATE_LIMITED = "RATE_LIMITED"
    TIMEOUT = "TIMEOUT"
    REVOKED_DIVERSION = "REVOKED_DIVERSION"
    REVOKED_EMERGENCY = "REVOKED_EMERGENCY"
    INVALID_REQUEST = "INVALID_REQUEST"


class SelectionOutcome(str, Enum):
    """Special outcomes returned by decision.select alongside hospital_id."""

    FALLBACK = "FALLBACK"
    FALLBACK_NEAREST = "FALLBACK_NEAREST"
    EMERGENCY_NEAREST_ED = "EMERGENCY_NEAREST_ED"


# ---------------------------------------------------------------------------
# Value objects and protocol messages (Sections 5, 7, 9)
# ---------------------------------------------------------------------------


class Location(BaseModel):
    """Geographic location and optional road graph node identifier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    node_id: int | None = None


class VitalsReading(BaseModel):
    """Single simulated observation; contains no patient identifiers."""

    model_config = ConfigDict(extra="forbid")

    timestamp: float = Field(..., ge=0.0)
    heart_rate: float = Field(..., gt=0.0)
    spo2: float = Field(..., ge=0.0, le=100.0)
    systolic_bp: float = Field(..., gt=0.0)
    diastolic_bp: float = Field(..., gt=0.0)
    respiratory_rate: float = Field(..., ge=0.0)
    temperature_c: float = Field(..., gt=20.0, lt=46.0)
    ecg_abnormal: bool = False


class RequestMessage(BaseModel):
    """Anonymised hospital capability request sent by an ambulance (V1, V2)."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    ambulance_id: str = Field(..., min_length=1)
    timestamp: float = Field(..., ge=0.0)
    location: Location
    severity: Severity
    condition_class: ConditionClass
    required_resources: list[ResourceType] = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    response_deadline: float = Field(..., ge=0.0)
    version: int = Field(default=1, ge=1)
    signed: bool = Field(default=True, description="Simulated auth flag (V2)")

    @field_validator("required_resources")
    @classmethod
    def deduplicate_preserve_order(cls, v: list[ResourceType]) -> list[ResourceType]:
        seen: set[ResourceType] = set()
        out: list[ResourceType] = []
        for item in v:
            if item not in seen:
                seen.add(item)
                out.append(item)
        return out


class ResponseMessage(BaseModel):
    """Hospital reply to a RequestMessage (Section 5)."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    hospital_id: str = Field(..., min_length=1)
    decision: ResponseDecision
    resources_offered: list[ResourceType] = Field(default_factory=list)
    estimated_ready_time: float = Field(
        default=0.0,
        ge=0.0,
        description="Simulated seconds until offered resources can be used.",
    )
    hold_expires_at: float | None = Field(default=None, ge=0.0)
    reservation_id: str | None = None
    reason_code: ReasonCode = ReasonCode.OK
    version: int = Field(default=1, ge=1)
    timestamp: float = Field(default=0.0, ge=0.0)
    signed: bool = Field(default=True, description="Simulated auth flag (V2)")


class Reservation(BaseModel):
    """Single-source-of-truth reservation record (Section 5 & 6)."""

    model_config = ConfigDict(extra="forbid")

    reservation_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    hospital_id: str = Field(..., min_length=1)
    ambulance_id: str | None = None
    resources: list[ResourceType] = Field(..., min_length=1)
    created_at: float = Field(..., ge=0.0)
    expires_at: float = Field(..., ge=0.0)
    state: ReservationState = ReservationState.REQUESTED
    sequence_no: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_expiry(self) -> Reservation:
        if self.expires_at < self.created_at:
            raise ValueError("expires_at cannot be earlier than created_at")
        return self


class EnRouteUpdateMessage(BaseModel):
    """Periodic ETA and severity update sent every U seconds en route (Section 7)."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    ambulance_id: str = Field(..., min_length=1)
    hospital_id: str = Field(..., min_length=1)
    reservation_id: str | None = None
    timestamp: float = Field(..., ge=0.0)
    eta_seconds: float = Field(..., ge=0.0)
    severity: Severity
    condition_class: ConditionClass
    arrest: bool = False
    version: int = Field(default=1, ge=1)
    signed: bool = True


class ConfirmMessage(BaseModel):
    """Confirmation sent by ambulance to the chosen hospital."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    reservation_id: str = Field(..., min_length=1)
    ambulance_id: str = Field(..., min_length=1)
    hospital_id: str = Field(..., min_length=1)
    timestamp: float = Field(..., ge=0.0)
    eta_seconds: float = Field(..., ge=0.0)
    signed: bool = True


class ReleaseMessage(BaseModel):
    """Release message sent to non-selected hospitals or on cancellation."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    reservation_id: str = Field(..., min_length=1)
    ambulance_id: str = Field(..., min_length=1)
    hospital_id: str = Field(..., min_length=1)
    timestamp: float = Field(..., ge=0.0)
    reason: str = "NOT_SELECTED"
    signed: bool = True


class RevokeMessage(BaseModel):
    """Notification sent by hospital to ambulance if a hold is revoked mid-route."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1)
    reservation_id: str = Field(..., min_length=1)
    hospital_id: str = Field(..., min_length=1)
    ambulance_id: str = Field(..., min_length=1)
    timestamp: float = Field(..., ge=0.0)
    reason_code: ReasonCode
    signed: bool = True


# ---------------------------------------------------------------------------
# Entity models & invariant validators (Sections 5, 6, 15)
# ---------------------------------------------------------------------------


class SyntheticPatient(BaseModel):
    """Synthetic patient entity with opaque identifier (V1)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, description="Opaque anonymous identifier")
    age_band: str = Field(..., min_length=1)
    vitals_series: list[VitalsReading] = Field(default_factory=list)
    condition_class: ConditionClass
    true_severity: Severity
    predicted_severity: Severity | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    required_resources: list[ResourceType] = Field(default_factory=list)
    deterioration_model: str = "static"
    arrested: bool = False


class AmbulanceEntity(BaseModel):
    """Ambulance entity snapshot (Section 5)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    location: Location
    state: AmbulanceState = AmbulanceState.IDLE
    patient_id: str | None = None
    assigned_hospital: str | None = None
    active_reservation_id: str | None = None
    route: list[int] = Field(default_factory=list)
    eta: float | None = Field(default=None, ge=0.0)
    last_update_time: float = Field(default=0.0, ge=0.0)


class HospitalEntity(BaseModel):
    """Hospital entity tracking resource conservation invariants (Sections 5 & 6)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    node_id: int | None = None
    capabilities: set[ResourceType] = Field(default_factory=set)
    total: dict[ResourceType, int] = Field(default_factory=dict)
    available: dict[ResourceType, int] = Field(default_factory=dict)
    held: dict[ResourceType, int] = Field(default_factory=dict)
    occupied: dict[ResourceType, int] = Field(default_factory=dict)
    turnover: dict[ResourceType, int] = Field(default_factory=dict)
    queue_len: dict[ResourceType, int] = Field(default_factory=dict)
    ready_time: dict[ResourceType, float] = Field(default_factory=dict)
    reliability: float = Field(default=0.9, ge=0.0, le=1.0)
    door_to_treatment_s: float = Field(default=300.0, ge=0.0)
    status: HospitalStatus = HospitalStatus.OPEN

    @model_validator(mode="after")
    def verify_invariants_on_init(self) -> HospitalEntity:
        check_hospital_invariants(self)
        return self


def check_hospital_invariants(hospital: HospitalEntity) -> None:
    """Enforce Section 6 invariant: available + held + occupied + turnover == total, no negatives."""
    for res, total_count in hospital.total.items():
        if total_count < 0:
            raise ValueError(f"{hospital.id}:{res.value} total={total_count} < 0")
        avail = hospital.available.get(res, 0)
        held = hospital.held.get(res, 0)
        occ = hospital.occupied.get(res, 0)
        turn = hospital.turnover.get(res, 0)
        qlen = hospital.queue_len.get(res, 0)
        if min(avail, held, occ, turn, qlen) < 0:
            raise ValueError(
                f"Invariant violated at {hospital.id}:{res.value}: negative count "
                f"(avail={avail}, held={held}, occ={occ}, turn={turn}, queue={qlen})"
            )
        if avail + held + occ + turn != total_count:
            raise ValueError(
                f"Conservation violated at {hospital.id}:{res.value}: "
                f"{avail}+{held}+{occ}+{turn} != {total_count}"
            )


def is_valid_reservation_transition(
    current: ReservationState, target: ReservationState
) -> bool:
    """Check whether a reservation state transition is permitted by Section 6."""
    return target in VALID_RESERVATION_TRANSITIONS[current]
