"""Synthetic vitals time-series generator (Sections 11 & 12).

Generates strictly synthetic vitals windows with severity-conditioned ranges,
Gaussian measurement noise, and deterioration/improvement trends.
# VERIFY: All physiological ranges are synthetic modelling assumptions, not clinical data.
"""

from __future__ import annotations

import numpy as np

from src.protocol.messages import ConditionClass, Severity, VitalsReading

# ASSUMPTION, VERIFY clinically: synthetic baseline distributions (mean, std) per severity
_SEVERITY_VITALS_PARAMS: dict[Severity, dict[str, tuple[float, float]]] = {
    Severity.STABLE: {
        "heart_rate": (78.0, 9.0),
        "spo2": (97.5, 1.2),
        "systolic_bp": (120.0, 10.0),
        "diastolic_bp": (78.0, 7.0),
        "respiratory_rate": (16.0, 2.5),
        "temperature_c": (36.8, 0.35),
    },
    Severity.MODERATE: {
        "heart_rate": (106.0, 14.0),
        "spo2": (92.5, 2.2),
        "systolic_bp": (102.0, 14.0),
        "diastolic_bp": (66.0, 9.0),
        "respiratory_rate": (23.0, 3.5),
        "temperature_c": (37.8, 0.7),
    },
    Severity.CRITICAL: {
        "heart_rate": (132.0, 18.0),
        "spo2": (85.0, 4.0),
        "systolic_bp": (82.0, 13.0),
        "diastolic_bp": (52.0, 10.0),
        "respiratory_rate": (30.0, 4.5),
        "temperature_c": (38.5, 1.1),
    },
}


def generate_vitals_window(
    severity: Severity,
    condition: ConditionClass,
    rng: np.random.Generator,
    *,
    start_time: float = 0.0,
    num_samples: int = 6,
    sample_interval_s: float = 10.0,
    trend: str = "static",
) -> list[VitalsReading]:
    """Generate a synthetic vitals window for a patient.

    Args:
        severity: True patient severity.
        condition: Condition category (modulates condition-specific features like SpO2/ECG).
        rng: Deterministic numpy Generator.
        start_time: Simulation timestamp of first reading.
        num_samples: Number of readings in the window.
        sample_interval_s: Seconds between readings.
        trend: 'static', 'worsening', or 'improving'.
    """
    params = _SEVERITY_VITALS_PARAMS[severity]
    base_hr = float(rng.normal(*params["heart_rate"]))
    base_spo2 = float(rng.normal(*params["spo2"]))
    base_sbp = float(rng.normal(*params["systolic_bp"]))
    base_dbp = float(rng.normal(*params["diastolic_bp"]))
    base_rr = float(rng.normal(*params["respiratory_rate"]))
    base_temp = float(rng.normal(*params["temperature_c"]))

    # Condition-specific synthetic modulation (ASSUMPTION, VERIFY)
    if condition == ConditionClass.RESPIRATORY and severity != Severity.STABLE:
        base_spo2 -= 3.0
        base_rr += 3.0
    elif condition == ConditionClass.STROKE and severity != Severity.STABLE:
        base_sbp += 38.0  # hypertensive response
        base_dbp += 18.0
    elif condition == ConditionClass.TRAUMA and severity == Severity.CRITICAL:
        base_sbp -= 6.0  # haemorrhagic hypotension

    ecg_prob = 0.05
    if condition == ConditionClass.CARDIAC:
        ecg_prob = 0.85 if severity == Severity.CRITICAL else (0.55 if severity == Severity.MODERATE else 0.15)
    elif severity == Severity.CRITICAL:
        ecg_prob = 0.35
    ecg_flag = bool(rng.random() < ecg_prob)

    trend_sign = 0.0
    if trend == "worsening":
        trend_sign = 1.0
    elif trend == "improving":
        trend_sign = -1.0

    readings: list[VitalsReading] = []
    for i in range(max(1, num_samples)):
        frac = i / max(1, num_samples - 1)
        hr = base_hr + trend_sign * 10.0 * frac + float(rng.normal(0.0, 2.5))
        spo2 = base_spo2 - trend_sign * 3.0 * frac + float(rng.normal(0.0, 0.7))
        sbp = base_sbp - trend_sign * 8.0 * frac + float(rng.normal(0.0, 3.0))
        dbp = base_dbp - trend_sign * 5.0 * frac + float(rng.normal(0.0, 2.0))
        rr = base_rr + trend_sign * 3.0 * frac + float(rng.normal(0.0, 1.0))
        temp = base_temp + trend_sign * 0.2 * frac + float(rng.normal(0.0, 0.1))

        sbp_clamped = float(np.clip(sbp, 45.0, 230.0))
        dbp_clamped = float(np.clip(dbp, 25.0, min(140.0, sbp_clamped - 10.0)))
        readings.append(
            VitalsReading(
                timestamp=float(start_time + i * sample_interval_s),
                heart_rate=float(np.clip(hr, 30.0, 210.0)),
                spo2=float(np.clip(spo2, 60.0, 100.0)),
                systolic_bp=sbp_clamped,
                diastolic_bp=dbp_clamped,
                respiratory_rate=float(np.clip(rr, 6.0, 50.0)),
                temperature_c=float(np.clip(temp, 33.0, 42.5)),
                ecg_abnormal=ecg_flag,
            )
        )
    return readings


def generate_labelled_vitals_dataset(
    n_samples: int,
    rng: np.random.Generator,
    *,
    window_size: int = 6,
) -> tuple[list[list[VitalsReading]], list[Severity], list[ConditionClass]]:
    """Generate balanced/realistic synthetic labelled vitals windows for training/eval."""
    severities = (Severity.STABLE, Severity.MODERATE, Severity.CRITICAL)
    sev_weights = (0.40, 0.35, 0.25)
    conditions = tuple(ConditionClass)
    trends = ("static", "worsening", "improving")

    windows: list[list[VitalsReading]] = []
    labels: list[Severity] = []
    conds: list[ConditionClass] = []
    for _ in range(n_samples):
        sev = severities[int(rng.choice(len(severities), p=sev_weights))]
        cond = conditions[int(rng.integers(0, len(conditions)))]
        trend = trends[int(rng.choice(3, p=(0.6, 0.25, 0.15)))]
        win = generate_vitals_window(sev, cond, rng, num_samples=window_size, trend=trend)
        windows.append(win)
        labels.append(sev)
        conds.append(cond)
    return windows, labels, conds
