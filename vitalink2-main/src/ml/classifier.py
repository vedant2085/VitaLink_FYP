"""Criticality classifier baselines and conservative confidence rule (Sections 8, 11, 13).

# VERIFY: NEWS2-style early-warning score thresholds and ML classifier outputs are
# research simulation baselines only and make no clinical validity claims.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src.ml.vitals_gen import generate_labelled_vitals_dataset
from src.protocol.messages import Severity, VitalsReading

_SEVERITY_ORDER: tuple[Severity, ...] = (Severity.STABLE, Severity.MODERATE, Severity.CRITICAL)
_DEFAULT_MODEL_CACHE: dict[tuple[str, int, int], object] = {}


def escalate_severity(severity: Severity) -> Severity:
    """Move severity one level higher (STABLE -> MODERATE -> CRITICAL)."""
    if severity == Severity.STABLE:
        return Severity.MODERATE
    return Severity.CRITICAL


def apply_conservative_rule(
    severity: Severity,
    confidence: float,
    low_confidence_threshold: float = 0.6,
) -> Severity:
    """Section 8 / P4 conservative rule: upgrade one level if confidence < threshold."""
    if confidence < low_confidence_threshold:
        return escalate_severity(severity)
    return severity


def extract_vitals_features(vitals_window: list[VitalsReading]) -> np.ndarray:
    """Extract deterministic fixed-length feature vector from a non-empty vitals window."""
    if not vitals_window:
        raise ValueError("vitals_window must contain at least one VitalsReading")

    hrs = np.array([v.heart_rate for v in vitals_window], dtype=float)
    spo2s = np.array([v.spo2 for v in vitals_window], dtype=float)
    sbps = np.array([v.systolic_bp for v in vitals_window], dtype=float)
    dbps = np.array([v.diastolic_bp for v in vitals_window], dtype=float)
    rrs = np.array([v.respiratory_rate for v in vitals_window], dtype=float)
    temps = np.array([v.temperature_c for v in vitals_window], dtype=float)
    ecgs = np.array([1.0 if v.ecg_abnormal else 0.0 for v in vitals_window], dtype=float)

    feats: list[float] = []
    for arr in (hrs, spo2s, sbps, dbps, rrs, temps):
        feats.extend(
            [
                float(arr[-1]),
                float(np.mean(arr)),
                float(np.min(arr)),
                float(np.max(arr)),
                float(arr[-1] - arr[0]),
            ]
        )
    # Pulse pressure & shock index (HR / SBP)
    pulse_pressure = float(sbps[-1] - dbps[-1])
    shock_index = float(hrs[-1] / max(1.0, sbps[-1]))
    feats.extend([pulse_pressure, shock_index, float(np.mean(ecgs)), float(ecgs[-1])])
    return np.asarray(feats, dtype=float)


def _round_half_up(value: float) -> int:
    """Round to the nearest integer, halves upwards (avoids banker's rounding of Python's round)."""
    return int(math.floor(value + 0.5))


def _news2_subscores(reading: VitalsReading) -> tuple[int, int]:
    """Compute simplified NEWS2-style aggregate score and max single-parameter score.

    The band table below is defined on whole-number readings (temperature to 0.1 C), but the
    synthetic vitals are continuous. Readings are therefore rounded to monitor resolution first;
    otherwise a fractional value (e.g. SpO2 91.5) falls between two closed integer bands and
    silently scores 0.

    # VERIFY: Thresholds adapted as a simplified simulation table; verify clinically.
    """
    subscores: list[int] = []

    # Respiratory rate
    rr = _round_half_up(reading.respiratory_rate)
    if rr <= 8 or rr >= 25:
        subscores.append(3)
    elif 21 <= rr <= 24:
        subscores.append(2)
    elif 9 <= rr <= 11:
        subscores.append(1)
    else:
        subscores.append(0)

    # SpO2
    spo2 = _round_half_up(reading.spo2)
    if spo2 <= 91:
        subscores.append(3)
    elif 92 <= spo2 <= 93:
        subscores.append(2)
    elif 94 <= spo2 <= 95:
        subscores.append(1)
    else:
        subscores.append(0)

    # Systolic BP (also flag severe hypertension >= 190 as simulation ASSUMPTION for stroke)
    sbp = _round_half_up(reading.systolic_bp)
    if sbp <= 90 or sbp >= 200:
        subscores.append(3)
    elif 91 <= sbp <= 100 or 180 <= sbp < 200:
        subscores.append(2)
    elif 101 <= sbp <= 110:
        subscores.append(1)
    else:
        subscores.append(0)

    # Heart rate
    hr = _round_half_up(reading.heart_rate)
    if hr <= 40 or hr >= 131:
        subscores.append(3)
    elif 111 <= hr <= 130:
        subscores.append(2)
    elif 41 <= hr <= 50 or 91 <= hr <= 110:
        subscores.append(1)
    else:
        subscores.append(0)

    # Temperature
    temp_tenths = _round_half_up(reading.temperature_c * 10.0)  # integer tenths of a degree C
    if temp_tenths <= 350:
        subscores.append(3)
    elif temp_tenths >= 391:
        subscores.append(2)
    elif 351 <= temp_tenths <= 360 or 381 <= temp_tenths <= 390:
        subscores.append(1)
    else:
        subscores.append(0)

    if reading.ecg_abnormal:
        subscores.append(2)

    return sum(subscores), max(subscores)


class RuleBasedNEWS2Classifier:
    """Baseline 1: Rule-based early-warning score classifier (Section 8, VERIFY)."""

    def predict(self, vitals_window: list[VitalsReading]) -> tuple[Severity, float]:
        if not vitals_window:
            return Severity.MODERATE, 0.5
        latest = vitals_window[-1]
        total_score, max_sub = _news2_subscores(latest)

        # Standard NEWS2-inspired aggregate thresholds (VERIFY clinically)
        if total_score >= 7 or (max_sub == 3 and total_score >= 6):
            confidence = min(0.98, 0.70 + 0.03 * max(0, total_score - 7))
            return Severity.CRITICAL, float(confidence)
        if total_score >= 3:
            dist_from_edge = min(abs(total_score - 2.5), abs(total_score - 6.5))
            confidence = float(np.clip(0.55 + 0.12 * dist_from_edge, 0.50, 0.90))
            return Severity.MODERATE, confidence
        confidence = float(np.clip(0.92 - 0.12 * total_score, 0.55, 0.96))
        return Severity.STABLE, confidence


class CriticalityClassifier:
    """ML criticality classifier implementing Section 13 predict(vitals_window) -> (severity, confidence)."""

    def __init__(
        self,
        *,
        model_type: str = "rf",
        seed: int = 42,
        n_train_samples: int = 800,
    ) -> None:
        self.model_type = model_type
        self.seed = seed
        self._rule_fallback = RuleBasedNEWS2Classifier()
        if model_type == "rule":
            self._estimator = None
            return

        cache_key = (model_type, seed, n_train_samples)
        if cache_key in _DEFAULT_MODEL_CACHE:
            self._estimator = _DEFAULT_MODEL_CACHE[cache_key]
            return

        if model_type == "rf":
            self._estimator = RandomForestClassifier(
                n_estimators=80,
                max_depth=10,
                class_weight={0: 1.0, 1: 1.2, 2: 2.0},
                random_state=seed,
            )
        elif model_type == "gb":
            self._estimator = GradientBoostingClassifier(
                n_estimators=80,
                max_depth=4,
                random_state=seed,
            )
        else:
            raise ValueError(f"Unsupported classifier model_type: {model_type}")

        self.fit_synthetic(n_samples=n_train_samples, seed=seed)
        _DEFAULT_MODEL_CACHE[cache_key] = self._estimator

    def fit_synthetic(self, *, n_samples: int = 1500, seed: int = 42) -> None:
        """Train ML classifier on deterministic synthetic labelled vitals windows."""
        if self._estimator is None:
            return
        rng = np.random.default_rng(seed)
        windows, labels, _ = generate_labelled_vitals_dataset(n_samples, rng)
        self.fit(windows, labels)

    def fit(self, windows: list[list[VitalsReading]], labels: list[Severity]) -> None:
        if self._estimator is None:
            return
        x = np.vstack([extract_vitals_features(w) for w in windows])
        y = np.array([_SEVERITY_ORDER.index(lbl) for lbl in labels], dtype=int)
        self._estimator.fit(x, y)

    def predict(self, vitals_window: list[VitalsReading]) -> tuple[Severity, float]:
        """Classify a vitals window into (Severity, confidence in [0, 1])."""
        if not vitals_window:
            return Severity.MODERATE, 0.5
        if self._estimator is None:
            return self._rule_fallback.predict(vitals_window)

        feats = extract_vitals_features(vitals_window).reshape(1, -1)
        probs = self._estimator.predict_proba(feats)[0]
        pred_idx = int(np.argmax(probs))
        return _SEVERITY_ORDER[pred_idx], float(probs[pred_idx])


def evaluate_classifier(
    y_true: list[Severity],
    y_pred: list[Severity],
) -> dict[str, float]:
    """Compute macro-F1, CRITICAL recall, and accuracy (Sections 8 & 14)."""
    idx_true = [_SEVERITY_ORDER.index(s) for s in y_true]
    idx_pred = [_SEVERITY_ORDER.index(s) for s in y_pred]
    macro_f1 = float(f1_score(idx_true, idx_pred, labels=[0, 1, 2], average="macro", zero_division=0))
    recalls = recall_score(idx_true, idx_pred, labels=[0, 1, 2], average=None, zero_division=0)
    acc = float(accuracy_score(idx_true, idx_pred))
    return {
        "macro_f1": macro_f1,
        "critical_recall": float(recalls[2]),
        "moderate_recall": float(recalls[1]),
        "stable_recall": float(recalls[0]),
        "accuracy": acc,
    }
