"""Unit tests for frozen Step 3 schemas, state machines, invariants, and privacy guards."""

import pytest
from pydantic import ValidationError

from src.protocol.messages import (
    CONDITION_REQUIRED_RESOURCES,
    TERMINAL_RESERVATION_STATES,
    AmbulanceEntity,
    AmbulanceState,
    ConditionClass,
    HospitalEntity,
    HospitalStatus,
    Location,
    ReasonCode,
    RequestMessage,
    Reservation,
    ReservationState,
    ResourceType,
    ResponseDecision,
    ResponseMessage,
    Severity,
    check_hospital_invariants,
    is_valid_reservation_transition,
)


def test_condition_required_resources_completeness() -> None:
    assert set(CONDITION_REQUIRED_RESOURCES.keys()) == set(ConditionClass)
    assert set(CONDITION_REQUIRED_RESOURCES[ConditionClass.CARDIAC]) == {
        ResourceType.CATH_LAB,
        ResourceType.ICU_BED,
        ResourceType.CARDIOLOGIST_ON_CALL,
    }
    assert set(CONDITION_REQUIRED_RESOURCES[ConditionClass.STROKE]) == {
        ResourceType.CT_SCANNER,
        ResourceType.NEUROLOGIST_ON_CALL,
        ResourceType.ICU_BED,
    }
    assert set(CONDITION_REQUIRED_RESOURCES[ConditionClass.TRAUMA]) == {
        ResourceType.TRAUMA_BAY,
        ResourceType.OPERATING_THEATRE,
    }
    assert set(CONDITION_REQUIRED_RESOURCES[ConditionClass.RESPIRATORY]) == {
        ResourceType.VENTILATOR,
        ResourceType.ICU_BED,
    }
    assert set(CONDITION_REQUIRED_RESOURCES[ConditionClass.MINOR]) == {
        ResourceType.GENERAL_ER_BED,
    }


def test_request_message_forbids_extra_and_pii() -> None:
    loc = Location(lat=24.81, lon=92.79)
    req = RequestMessage(
        request_id="req-1",
        ambulance_id="amb-1",
        timestamp=120.0,
        location=loc,
        severity=Severity.CRITICAL,
        condition_class=ConditionClass.CARDIAC,
        required_resources=[ResourceType.CATH_LAB, ResourceType.CATH_LAB, ResourceType.ICU_BED],
        confidence=0.92,
        response_deadline=150.0,
    )
    assert req.required_resources == [ResourceType.CATH_LAB, ResourceType.ICU_BED]
    assert req.signed is True

    with pytest.raises(ValidationError):
        RequestMessage(
            request_id="req-2",
            ambulance_id="amb-1",
            timestamp=120.0,
            location=loc,
            severity=Severity.CRITICAL,
            condition_class=ConditionClass.CARDIAC,
            required_resources=[ResourceType.CATH_LAB],
            confidence=0.92,
            response_deadline=150.0,
            patient_name="John Doe",  # type: ignore[call-arg]
        )


def test_response_and_reservation_contracts() -> None:
    resp = ResponseMessage(
        request_id="req-1",
        hospital_id="H1",
        decision=ResponseDecision.ACCEPT,
        resources_offered=[ResourceType.ICU_BED],
        estimated_ready_time=60.0,
        hold_expires_at=720.0,
        reservation_id="res-1",
        reason_code=ReasonCode.OK,
    )
    assert resp.decision == ResponseDecision.ACCEPT

    res = Reservation(
        reservation_id="res-1",
        request_id="req-1",
        hospital_id="H1",
        ambulance_id="amb-1",
        resources=[ResourceType.ICU_BED],
        created_at=120.0,
        expires_at=720.0,
        state=ReservationState.HELD,
    )
    assert is_valid_reservation_transition(res.state, ReservationState.CONFIRMED)
    assert is_valid_reservation_transition(res.state, ReservationState.EXPIRED)
    assert not is_valid_reservation_transition(res.state, ReservationState.CONSUMED)
    for terminal in TERMINAL_RESERVATION_STATES:
        for nxt in ReservationState:
            assert not is_valid_reservation_transition(terminal, nxt)

    with pytest.raises(ValidationError):
        Reservation(
            reservation_id="res-bad",
            request_id="req-1",
            hospital_id="H1",
            resources=[ResourceType.ICU_BED],
            created_at=200.0,
            expires_at=100.0,
        )


def test_hospital_resource_conservation_invariant() -> None:
    hosp = HospitalEntity(
        id="H1",
        name="Test Hospital",
        lat=24.8,
        lon=92.8,
        capabilities={ResourceType.ICU_BED},
        total={ResourceType.ICU_BED: 5},
        available={ResourceType.ICU_BED: 3},
        held={ResourceType.ICU_BED: 1},
        occupied={ResourceType.ICU_BED: 1},
        turnover={ResourceType.ICU_BED: 0},
        queue_len={ResourceType.ICU_BED: 0},
        ready_time={ResourceType.ICU_BED: 0.0},
        status=HospitalStatus.OPEN,
    )
    check_hospital_invariants(hosp)

    hosp.available[ResourceType.ICU_BED] = 4
    with pytest.raises(ValueError, match="Conservation violated"):
        check_hospital_invariants(hosp)

    hosp.available[ResourceType.ICU_BED] = -1
    hosp.held[ResourceType.ICU_BED] = 5
    with pytest.raises(ValueError, match="negative count"):
        check_hospital_invariants(hosp)


def test_ambulance_entity_defaults() -> None:
    amb = AmbulanceEntity(id="amb-1", location=Location(lat=24.8, lon=92.8))
    assert amb.state == AmbulanceState.IDLE
