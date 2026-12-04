"""Offline metrics computation from structured simulation event logs (Sections 13 & 14)."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from src.metrics.collector import MetricsCollector
from src.ml.classifier import evaluate_classifier
from src.protocol.messages import Severity


def gini_coefficient(values: list[float]) -> float:
    """Compute Gini coefficient in [0, 1] for non-negative loads; 0.0 if empty or all zero."""
    if not values:
        return 0.0
    arr = np.sort(np.asarray(values, dtype=float))
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    n = len(arr)
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * arr) / (n * total)) - (n + 1.0) / n)


def _quantile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    return float(np.quantile(np.asarray(vals, dtype=float), q))


def compute_metrics_from_events(
    events: list[dict[str, Any]],
    *,
    hospital_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Recompute Section 14 primary and secondary metrics from structured event logs."""
    incidents_created = 0
    y_true_sev: list[Severity] = []
    y_pred_sev: list[Severity] = []
    treatments: list[dict[str, Any]] = []
    unserved_count = 0
    failed_admissions = 0
    rerouted_patients: set[str] = set()
    reroute_events = 0
    hospital_admissions: Counter[str] = Counter({hid: 0 for hid in (hospital_ids or [])})

    protocol_latencies: list[float] = []
    total_messages = 0
    holds_created = 0
    holds_expired = 0
    travel_leg_total_s = 0.0

    for ev in events:
        etype = ev["event_type"]
        payload = ev["payload"]
        if etype == "INCIDENT_CREATED":
            incidents_created += 1
            if "true_severity" in payload and "predicted_severity" in payload:
                y_true_sev.append(Severity(payload["true_severity"]))
                y_pred_sev.append(Severity(payload["predicted_severity"]))
        elif etype == "TREATMENT_STARTED":
            treatments.append(payload)
            hid = payload.get("hospital_id")
            if hid is not None:
                hospital_admissions[str(hid)] += 1
        elif etype == "PATIENT_UNSERVED":
            unserved_count += 1
        elif etype == "HOSPITAL_ADMISSION_FAILED":
            failed_admissions += 1
        elif etype == "PATIENT_REROUTED":
            reroute_events += 1
            pid = payload.get("patient_id")
            if pid is not None:
                rerouted_patients.add(str(pid))
        elif etype == "AMBULANCE_STATE_CHANGE":
            leg_s = payload.get("leg_travel_s")
            if leg_s is not None:
                travel_leg_total_s += float(leg_s)
            scene_travel_s = payload.get("travel_to_scene_s")
            if scene_travel_s is not None:
                travel_leg_total_s += float(scene_travel_s)
        elif etype == "PROTOCOL_DECISION":
            lat = payload.get("latency_s")
            if lat is not None:
                protocol_latencies.append(float(lat))
        elif etype in {"REQUEST_BROADCAST", "RESPONSE_RECEIVED", "CONFIRM_SENT", "RELEASE_SENT"}:
            total_messages += 1
        elif etype == "RESERVATION_HELD":
            holds_created += 1
        elif etype == "RESERVATION_EXPIRED":
            holds_expired += 1

    critical_ttts = [
        float(t["ttt_s"]) for t in treatments if t.get("true_severity") == "CRITICAL"
    ]
    all_ttts = [float(t["ttt_s"]) for t in treatments]
    stable_extras = [
        float(t.get("extra_distance_s", 0.0))
        for t in treatments
        if t.get("true_severity") == "STABLE"
    ]

    treated_count = len(treatments)
    total_attempts = treated_count + failed_admissions
    cases_denom = max(1, treated_count + unserved_count)

    cls_metrics = (
        evaluate_classifier(y_true_sev, y_pred_sev)
        if y_true_sev
        else {"macro_f1": 0.0, "critical_recall": 0.0}
    )

    return {
        "incidents_created": incidents_created,
        "patients_treated": treated_count,
        "patients_unserved": unserved_count,
        "critical_count": len(critical_ttts),
        "critical_ttt_median_s": _quantile(critical_ttts, 0.50),
        "critical_ttt_p90_s": _quantile(critical_ttts, 0.90),
        "critical_ttt_p95_s": _quantile(critical_ttts, 0.95),
        "overall_ttt_median_s": _quantile(all_ttts, 0.50),
        "overall_ttt_p90_s": _quantile(all_ttts, 0.90),
        "reroute_events": reroute_events,
        "rerouted_patients": len(rerouted_patients),
        "reroute_rate": len(rerouted_patients) / cases_denom if (treated_count + unserved_count) > 0 else 0.0,
        "failed_admissions": failed_admissions,
        "failed_admission_rate": failed_admissions / total_attempts if total_attempts > 0 else 0.0,
        "total_ambulance_travel_s": round(travel_leg_total_s, 2),
        "protocol_latency_mean_s": float(np.mean(protocol_latencies)) if protocol_latencies else 0.0,
        "messages_per_case": total_messages / cases_denom if (treated_count + unserved_count) > 0 else 0.0,
        "hold_expiry_rate": holds_expired / holds_created if holds_created > 0 else 0.0,
        "stable_extra_distance_mean_s": float(np.mean(stable_extras)) if stable_extras else 0.0,
        "stable_extra_distance_max_s": float(np.max(stable_extras)) if stable_extras else 0.0,
        "gini_hospital_load": gini_coefficient([float(v) for v in hospital_admissions.values()]),
        "classifier_macro_f1": cls_metrics["macro_f1"],
        "classifier_critical_recall": cls_metrics["critical_recall"],
        "hospital_admissions": dict(sorted(hospital_admissions.items())),
    }


def compute_metrics(
    collector: MetricsCollector,
    *,
    hospital_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch all logged events from MetricsCollector and compute Section 14 metrics."""
    return compute_metrics_from_events(collector.fetch_events(), hospital_ids=hospital_ids)
