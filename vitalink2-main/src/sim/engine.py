"""Discrete-event simulation engine (SimPy, Sections 4, 10, 13, 15).

Coordinates seeded RNG streams, road routing, hospital load dynamics,
criticality classifier, reservation manager, protocol bus, decision module,
incident arrivals, ambulance dispatch, and per-event invariant checking.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from collections import deque
from dataclasses import dataclass

import numpy as np
import simpy

from src.agents.ambulance import AmbulanceAgent
from src.agents.hospital import HospitalAgent
from src.decision.baselines import select_nearest_ed
from src.decision.optimiser import MultiAmbulanceOptimiser, OptimiserDemand
from src.decision.scoring import DecisionModule
from src.metrics.collector import MetricsCollector
from src.ml.classifier import CriticalityClassifier
from src.ml.ktas import KtasVitalsSampler
from src.ml.mimic import MimicCriticalityClassifier, MimicVitalsSampler
from src.ml.vitals_gen import generate_vitals_window
from src.protocol.bus import ProtocolBus
from src.protocol.messages import (
    CONDITION_REQUIRED_RESOURCES,
    AmbulanceEntity,
    ConditionClass,
    Location,
    Reservation,
    Severity,
    SyntheticPatient,
    check_hospital_invariants,
)
from src.protocol.reservation import ReservationManager
from src.sim.routing import RoadRoutingService
from src.sim.scenario import VitaLinkConfig, make_rng_streams

AGE_BANDS: tuple[str, ...] = ("18-34", "35-49", "50-64", "65-79", "80+")
logger = logging.getLogger(__name__)

# ASSUMPTION: condition-conditioned true severity priors for synthetic incidents
CONDITION_SEVERITY_PROBS: dict[ConditionClass, tuple[float, float, float]] = {
    # (STABLE, MODERATE, CRITICAL)
    ConditionClass.CARDIAC: (0.15, 0.35, 0.50),
    ConditionClass.STROKE: (0.10, 0.40, 0.50),
    ConditionClass.TRAUMA: (0.25, 0.40, 0.35),
    ConditionClass.RESPIRATORY: (0.25, 0.45, 0.30),
    ConditionClass.MINOR: (0.80, 0.18, 0.02),
}


@dataclass(frozen=True)
class IncidentRecord:
    """Synthetic EMS incident waiting for or assigned to an ambulance."""

    incident_id: str
    created_at: float
    location: Location
    patient: SyntheticPatient


class SimulationEngine:
    """SimPy simulation engine driving VitaLink v2 scenarios."""

    def __init__(
        self,
        config: VitaLinkConfig,
        metrics: MetricsCollector,
        *,
        strategy: str = "B0",
        routing: RoadRoutingService | None = None,
        use_criticality: bool = True,
        use_reliability: bool = True,
        use_reservations: bool = True,
    ) -> None:
        self.config = config
        self.metrics = metrics
        self.strategy = strategy
        self.env = simpy.Environment()
        self.metrics.attach_clock(lambda: float(self.env.now))

        self.rngs = make_rng_streams(
            config.seed,
            ["incidents", "traffic", "ambulances", "hospitals", "vitals", "comms"],
        )
        self.routing = routing or RoadRoutingService(config.region, config.traffic)
        self.routing.configure_incident_weights(
            config.incidents.location_weighting,
            config.incidents.node_weights_file,
        )
        if config.vitals.source == "mimic_holdout":
            self.classifier = MimicCriticalityClassifier(config.vitals.classifier_path)
            self.vitals_sampler = MimicVitalsSampler.from_artifact(
                config.vitals.mimic_data_dir,
                config.vitals.classifier_path,
            )
        elif config.vitals.source == "ktas":
            logger.warning(
                "Using KTAS-derived triage vitals with the existing synthetic-trained "
                "simulation classifier; this is a research simulation, not model validation."
            )
            self.classifier = CriticalityClassifier(model_type="rf", seed=config.seed)
            self.vitals_sampler = KtasVitalsSampler.from_csv(config.vitals.ktas_data_path)
        else:
            logger.warning(
                "Using explicitly configured synthetic vitals and synthetic-trained classifier; "
                "this is not a real-data model run."
            )
            self.classifier = CriticalityClassifier(model_type="rf", seed=config.seed)
            self.vitals_sampler = None

        # Build hospitals deterministically in sorted spec order
        self.hospitals: list[HospitalAgent] = []
        self.hospitals_by_id: dict[str, HospitalAgent] = {}
        hosp_rngs = make_rng_streams(config.seed + 1000, [h.id for h in config.hospitals])
        for spec in config.hospitals:
            agent = HospitalAgent(
                spec=spec,
                global_cfg=config.hospitals_config,
                env=self.env,
                metrics=self.metrics,
                rng=hosp_rngs[spec.id],
                conditional_wait_max_s=config.protocol.conditional_wait_max_s,
                hold_duration_s=config.protocol.hold_duration_s,
                use_reservations=use_reservations,
            )
            self.routing.snap_hospital(agent.entity)
            self.hospitals.append(agent)
            self.hospitals_by_id[agent.id] = agent

        # ReservationManager, ProtocolBus, DecisionModule
        self.reservation_manager = ReservationManager(
            self.env,
            self.hospitals_by_id,
            self.metrics,
            overbooking_factor=config.protocol.overbooking_factor,
            sweeper_interval_s=config.protocol.sweeper_interval_s,
            on_expire_callback=self._on_reservation_expired,
            on_revoke_callback=self._on_reservation_expired,
        )
        for agent in self.hospitals:
            agent.reservation_manager = self.reservation_manager

        self.protocol_bus = ProtocolBus(
            self.env,
            self.routing,
            self.hospitals_by_id,
            self.reservation_manager,
            config.protocol,
            self.metrics,
            self.rngs["comms"],
        )
        self.decision_module = DecisionModule(
            self.hospitals_by_id,
            self.routing,
            config.protocol,
            use_criticality=use_criticality,
            use_reliability=use_reliability,
        )
        self.optimiser = MultiAmbulanceOptimiser(
            self.hospitals_by_id,
            self.routing,
            self.decision_module,
            config.protocol,
            method="milp",
        )
        self._p2_pending: list[tuple[AmbulanceAgent, SyntheticPatient, set[str], simpy.Event]] = []
        self._p2_batch_scheduled = False

        # Build ambulances deterministically, stationed across hospital hubs or road nodes
        self.ambulances: list[AmbulanceAgent] = []
        self.ambulances_by_id: dict[str, AmbulanceAgent] = {}
        amb_ids = [f"AMB-{i + 1:02d}" for i in range(config.ambulances.count)]
        amb_rngs = make_rng_streams(config.seed + 2000, amb_ids)
        for idx, amb_id in enumerate(amb_ids):
            if self.hospitals:
                home_hosp = self.hospitals[idx % len(self.hospitals)]
                home_loc = home_hosp.location
            else:
                home_loc = self.routing.sample_node_location(self.rngs["ambulances"])
            entity = AmbulanceEntity(id=amb_id, location=home_loc)
            amb = AmbulanceAgent(
                entity=entity,
                home_location=home_loc,
                env=self.env,
                routing=self.routing,
                hospitals=self.hospitals,
                amb_cfg=config.ambulances,
                metrics=self.metrics,
                rng=amb_rngs[amb_id],
                strategy=strategy,
                protocol_cfg=config.protocol,
                protocol_bus=self.protocol_bus,
                reservation_manager=self.reservation_manager,
                decision_module=self.decision_module,
                optimiser_submit_fn=self._submit_p2_demand,
                on_idle_callback=self._on_ambulance_idle,
            )
            self.ambulances.append(amb)
            self.ambulances_by_id[amb_id] = amb

        self._incident_queue: deque[IncidentRecord] = deque()
        self._incident_counter = 0

        if config.logging.check_invariants_every_event:
            self.metrics.set_invariant_hook(self.verify_invariants)

    def verify_invariants(self) -> None:
        """Verify resource conservation, non-negativity, and reservation invariants."""
        self.reservation_manager.verify_invariants()
        for hosp in self.hospitals:
            check_hospital_invariants(hosp.entity)

    def _submit_p2_demand(
        self,
        ambulance: AmbulanceAgent,
        patient: SyntheticPatient,
        excluded: set[str],
    ) -> simpy.Event:
        """Queue an ambulance demand for short-window batch conflict-free P2 assignment."""
        ev = self.env.event()
        self._p2_pending.append((ambulance, patient, set(excluded), ev))
        if not self._p2_batch_scheduled:
            self._p2_batch_scheduled = True
            self.env.process(self._run_p2_batch())
        return ev

    def _run_p2_batch(self):
        # Collect simultaneous requests arriving within a 5s coordination window
        yield self.env.timeout(5.0)
        batch = list(self._p2_pending)
        self._p2_pending.clear()
        self._p2_batch_scheduled = False
        if not batch:
            return

        now = float(self.env.now)
        demands = [
            OptimiserDemand(
                ambulance_id=amb.id,
                origin=amb.entity.location,
                patient=pat,
                excluded_hospital_ids=frozenset(excl),
            )
            for amb, pat, excl, _ in batch
        ]
        assignments = self.optimiser.assign_batch(demands, now)
        candidate_counts = {}
        for demand in demands:
            eligible, selected = self.optimiser.candidate_counts(demand, now)
            candidate_counts[demand.ambulance_id] = {
                "eligible_candidate_count": eligible,
                "candidate_count": selected,
            }
        self.metrics.log(
            "OPTIMISER_BATCH_ASSIGNED",
            entity_type="optimiser",
            entity_id=f"batch-{int(now)}",
            batch_size=len(batch),
            assignments={k: (v.value if hasattr(v, "value") else v) for k, v in assignments.items()},
            candidate_counts=candidate_counts,
        )

        for amb, pat, excl, ev in batch:
            outcome = assignments.get(amb.id)
            if isinstance(outcome, str) and outcome in self.hospitals_by_id:
                hosp = self.hospitals_by_id[outcome]
                tt = self.routing.travel_time(amb.entity.location, hosp.location, now)
                ttl = tt + self.config.protocol.hold_eta_buffer_s
                res = self.reservation_manager.hold(
                    hosp.id,
                    pat.required_resources,
                    ttl,
                    request_id=amb._next_request_id(),
                    ambulance_id=amb.id,
                )
                if res is not None:
                    confirmed = self.reservation_manager.confirm(res.reservation_id, new_ttl=ttl)
                    ev.succeed((hosp, confirmed, "RESERVED", tt))
                    continue
            fb_hosp, fb_tt = select_nearest_ed(
                amb.entity.location,
                self.hospitals,
                self.routing,
                now,
                excluded_hospital_ids=excl,
                max_candidates=self.config.protocol.max_candidates,
            )
            ev.succeed((fb_hosp, None, "FALLBACK_NEAREST", fb_tt))

    def _on_reservation_expired(self, reservation: Reservation) -> None:
        if reservation.ambulance_id and reservation.ambulance_id in self.ambulances_by_id:
            self.ambulances_by_id[reservation.ambulance_id].notify_hold_revoked(
                reservation.reservation_id
            )

    def _on_ambulance_idle(self, ambulance: AmbulanceAgent) -> None:
        if self._incident_queue and float(self.env.now) < self.config.simulation.duration_s:
            incident = self._incident_queue.popleft()
            ambulance.dispatch(incident)

    def _sample_condition_and_severity(self) -> tuple[ConditionClass, Severity]:
        rng = self.rngs["incidents"]
        dist = self.config.incidents.condition_distribution
        classes = sorted(dist.keys(), key=lambda c: c.value)
        probs = np.array([dist[c] for c in classes], dtype=float)
        probs = probs / probs.sum()
        cond = classes[int(rng.choice(len(classes), p=probs))]

        sev_probs = CONDITION_SEVERITY_PROBS[cond]
        severities = (Severity.STABLE, Severity.MODERATE, Severity.CRITICAL)
        sev = severities[int(rng.choice(3, p=sev_probs))]
        return cond, sev

    def _build_patient(self, seq: int) -> SyntheticPatient:
        rng = self.rngs["incidents"]
        vitals_rng = self.rngs["vitals"]
        cond, sev = self._sample_condition_and_severity()
        age_band = AGE_BANDS[int(rng.integers(0, len(AGE_BANDS)))]
        if self.config.vitals.source == "ktas":
            vitals = self.vitals_sampler.sample(
                sev,
                vitals_rng,
                start_time=float(self.env.now),
            )
        elif self.vitals_sampler is None:
            vitals = generate_vitals_window(
                sev,
                cond,
                vitals_rng,
                start_time=float(self.env.now),
                num_samples=6,
            )
        else:
            vitals = self.vitals_sampler.sample(
                vitals_rng,
                start_time=float(self.env.now),
            )
        # Store the RAW classifier output. The conservative low-confidence escalation (P4) is
        # applied exactly once, in DecisionModule.effective_severity; applying it here as well
        # escalated low-confidence patients by two levels (e.g. STABLE -> CRITICAL).
        raw_pred, confidence = self.classifier.predict(vitals)
        return SyntheticPatient(
            id=f"PAT-{seq:05d}",
            age_band=age_band,
            vitals_series=vitals,
            condition_class=cond,
            true_severity=sev,
            predicted_severity=raw_pred,
            confidence=confidence,
            required_resources=list(CONDITION_REQUIRED_RESOURCES[cond]),
        )

    def _dispatch_or_queue(self, incident: IncidentRecord) -> None:
        now = float(self.env.now)
        idle_ambs = [a for a in self.ambulances if a.is_idle]
        if not idle_ambs:
            self._incident_queue.append(incident)
            self.metrics.log(
                "INCIDENT_QUEUED",
                entity_type="incident",
                entity_id=incident.incident_id,
                queue_depth=len(self._incident_queue),
            )
            return

        # Deterministic nearest idle ambulance (tie-break by ambulance id, S5)
        best_amb: AmbulanceAgent | None = None
        best_tt = math.inf
        for amb in sorted(idle_ambs, key=lambda a: a.id):
            tt = self.routing.travel_time(amb.entity.location, incident.location, now)
            if tt < best_tt or (tt == best_tt and best_amb is not None and amb.id < best_amb.id):
                best_amb = amb
                best_tt = tt

        if best_amb is None:
            best_amb = sorted(idle_ambs, key=lambda a: a.id)[0]
        best_amb.dispatch(incident)

    def _incident_arrival_loop(self):
        rate_per_h = self.config.incidents.lambda_per_hour
        if rate_per_h <= 0.0:
            return
        rate_per_s = rate_per_h / 3600.0
        rng = self.rngs["incidents"]

        while True:
            interarrival = float(rng.exponential(1.0 / rate_per_s))
            yield self.env.timeout(interarrival)
            now = float(self.env.now)
            if now >= self.config.simulation.duration_s:
                break
            self._incident_counter += 1
            seq = self._incident_counter
            loc = self.routing.sample_incident_location(rng)
            patient = self._build_patient(seq)
            incident = IncidentRecord(
                incident_id=f"INC-{seq:05d}",
                created_at=now,
                location=loc,
                patient=patient,
            )
            self.metrics.log(
                "INCIDENT_CREATED",
                entity_type="incident",
                entity_id=incident.incident_id,
                patient_id=patient.id,
                condition_class=patient.condition_class.value,
                true_severity=patient.true_severity.value,
                predicted_severity=(
                    patient.predicted_severity.value
                    if patient.predicted_severity is not None
                    else patient.true_severity.value
                ),
                confidence=round(patient.confidence or 0.0, 4),
            )
            self._dispatch_or_queue(incident)

    def _traffic_disruption_loop(self):
        prob_per_h = self.config.traffic.disruption_prob_per_hour
        if prob_per_h <= 0.0:
            return
        rng = self.rngs["traffic"]
        step_s = 3600.0
        while True:
            yield self.env.timeout(step_s)
            now = float(self.env.now)
            self.routing.clear_expired_disruptions(now)
            if float(rng.random()) < prob_per_h:
                disruption = self.routing.sample_random_disruption(rng, now)
                if disruption is not None:
                    self.metrics.log(
                        "ROAD_DISRUPTION_STARTED",
                        entity_type="road",
                        entity_id=f"{disruption.u}->{disruption.v}",
                        multiplier=round(disruption.multiplier, 2),
                        end_time=round(disruption.end_time, 2),
                    )

    def run(self, progress_callback: Callable[[float], None] | None = None) -> None:
        """Execute the simulation, optionally reporting each completed simulated hour."""
        self.metrics.log(
            "SIMULATION_STARTED",
            entity_type="simulation",
            entity_id=self.config.simulation.run_id,
            strategy=self.strategy,
            duration_s=self.config.simulation.duration_s,
            num_hospitals=len(self.hospitals),
            num_ambulances=len(self.ambulances),
        )
        self.reservation_manager.start_sweeper()
        for hosp in self.hospitals:
            hosp.start_background_load()
        self.env.process(self._incident_arrival_loop())
        self.env.process(self._traffic_disruption_loop())

        duration_s = self.config.simulation.duration_s
        if progress_callback is None:
            self.env.run(until=duration_s)
        else:
            next_report_s = 3600.0

            def report_through(sim_time_s: float) -> None:
                nonlocal next_report_s
                while next_report_s <= sim_time_s and next_report_s <= duration_s:
                    progress_callback(next_report_s / 3600.0)
                    next_report_s += 3600.0

            while self.env.peek() < duration_s:
                self.env.step()
                report_through(float(self.env.now))
            self.env.run(until=duration_s)
            report_through(min(duration_s, float(self.env.now)))

        self.reservation_manager.finalize_all_active()
        self.verify_invariants()
        self.metrics.log(
            "SIMULATION_FINISHED",
            entity_type="simulation",
            entity_id=self.config.simulation.run_id,
            strategy=self.strategy,
            incidents_created=self._incident_counter,
        )
