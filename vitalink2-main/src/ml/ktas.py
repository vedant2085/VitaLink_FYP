"""In-memory KTAS vitals pools for research simulation sampling.

Each source patient contributes one triage reading. Six simulated readings reuse
that reading with seeded measurement jitter; this is a simulation assumption,
not an observed longitudinal trajectory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.protocol.messages import Severity, VitalsReading

_VITAL_COLUMNS = {
    "heart_rate": "HR",
    "spo2": "Saturation",
    "systolic_bp": "SBP",
    "diastolic_bp": "DBP",
    "respiratory_rate": "RR",
    "temperature_c": "BT",
}
_VITAL_RANGES = {
    "heart_rate": (20.0, 250.0),
    "spo2": (50.0, 100.0),
    "systolic_bp": (40.0, 300.0),
    "diastolic_bp": (20.0, 200.0),
    "respiratory_rate": (3.0, 70.0),
    "temperature_c": (30.0, 43.0),
}
_JITTER_SD = {
    "heart_rate": 1.0,
    "spo2": 0.5,
    "systolic_bp": 1.0,
    "diastolic_bp": 1.0,
    "respiratory_rate": 0.5,
    "temperature_c": 0.05,
}
_PLACEHOLDERS = ("??", "#BOÞ!", "#BOÞ", "")


def _read_ktas_table(path: Path) -> pd.DataFrame:
    errors: list[UnicodeDecodeError] = []
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            frame = pd.read_csv(
                path,
                sep=None,
                engine="python",
                encoding=encoding,
                dtype=str,
            )
            frame.columns = [str(column).strip() for column in frame.columns]
            return frame
        except UnicodeDecodeError as exc:
            errors.append(exc)
    raise ValueError(f"Could not decode KTAS CSV {path}") from errors[-1]


class KtasVitalsSampler:
    """Sample triage vitals matching a requested KTAS-derived severity."""

    def __init__(self, pools: dict[Severity, np.ndarray]) -> None:
        self._pools = pools
        self.class_counts = {severity.value: len(rows) for severity, rows in pools.items()}
        missing = [severity.value for severity, rows in pools.items() if not len(rows)]
        if missing:
            raise ValueError(
                "KTAS vitals data has no examples for severity class(es): "
                + ", ".join(sorted(missing))
            )

    @classmethod
    def from_csv(cls, path: str | Path) -> KtasVitalsSampler:
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"KTAS vitals CSV not found: {source}")
        frame = _read_ktas_table(source)
        required = {"KTAS_expert", *_VITAL_COLUMNS.values()}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(
                f"KTAS vitals CSV is missing required columns: {', '.join(missing)}"
            )

        target_text = frame["KTAS_expert"].astype("string").str.strip()
        targets = pd.to_numeric(target_text.replace(_PLACEHOLDERS, pd.NA), errors="coerce")
        valid_target = targets.between(1, 5) & targets.mod(1).eq(0)
        targets = targets.loc[valid_target].astype(int)

        cleaned: dict[str, pd.Series] = {}
        for feature, column in _VITAL_COLUMNS.items():
            values = frame.loc[valid_target, column].astype("string").str.strip()
            values = values.replace(_PLACEHOLDERS, pd.NA).str.replace(",", ".", regex=False)
            numeric = pd.to_numeric(values, errors="coerce")
            lower, upper = _VITAL_RANGES[feature]
            cleaned[feature] = numeric.where(numeric.between(lower, upper))
        vitals = pd.DataFrame(cleaned, index=targets.index)
        medians = vitals.median()
        if medians.isna().any():
            missing_features = sorted(medians[medians.isna()].index)
            raise ValueError(
                "KTAS vitals data has no usable values for: "
                + ", ".join(missing_features)
            )
        vitals = vitals.fillna(medians)

        severity_labels = targets.map(
            lambda ktas: (
                Severity.CRITICAL
                if ktas in (1, 2)
                else (Severity.MODERATE if ktas == 3 else Severity.STABLE)
            )
        )
        pools: dict[Severity, np.ndarray] = {}
        for severity in Severity:
            selected = vitals.loc[severity_labels == severity]
            pools[severity] = selected[list(_VITAL_COLUMNS)].to_numpy(dtype=float)
        return cls(pools)

    def sample(
        self,
        severity: Severity,
        rng: np.random.Generator,
        *,
        start_time: float,
        num_samples: int = 6,
        sample_interval_s: float = 10.0,
        trend: str = "static",
    ) -> list[VitalsReading]:
        """Return a noisy six-reading window sampled from the requested severity pool.

        Optional trends use the same simple synthetic increments as the existing
        vitals generator; the default repeats a single KTAS reading without a trend.
        """
        if num_samples < 1:
            raise ValueError("num_samples must be at least one")
        if trend not in {"static", "worsening", "improving"}:
            raise ValueError(f"Unsupported KTAS vitals trend {trend!r}")
        pool = self._pools.get(severity)
        if pool is None or not len(pool):
            raise ValueError(f"KTAS vitals data has no examples for {severity.value}")

        source = pool[int(rng.integers(0, len(pool)))]
        trend_sign = 1.0 if trend == "worsening" else (-1.0 if trend == "improving" else 0.0)
        readings: list[VitalsReading] = []
        for index in range(num_samples):
            fraction = index / max(1, num_samples - 1)
            values: dict[str, float] = {}
            for position, feature in enumerate(_VITAL_COLUMNS):
                values[feature] = float(
                    source[position]
                    + rng.normal(0.0, _JITTER_SD[feature])
                )
            values["heart_rate"] += trend_sign * 10.0 * fraction
            values["spo2"] -= trend_sign * 3.0 * fraction
            values["systolic_bp"] -= trend_sign * 8.0 * fraction
            values["diastolic_bp"] -= trend_sign * 5.0 * fraction
            values["respiratory_rate"] += trend_sign * 3.0 * fraction
            values["temperature_c"] += trend_sign * 0.2 * fraction

            clipped = {
                feature: float(np.clip(values[feature], *_VITAL_RANGES[feature]))
                for feature in _VITAL_COLUMNS
            }
            clipped["diastolic_bp"] = min(
                clipped["diastolic_bp"],
                clipped["systolic_bp"] - 10.0,
            )
            readings.append(
                VitalsReading(
                    timestamp=float(start_time + index * sample_interval_s),
                    heart_rate=clipped["heart_rate"],
                    spo2=clipped["spo2"],
                    systolic_bp=clipped["systolic_bp"],
                    diastolic_bp=clipped["diastolic_bp"],
                    respiratory_rate=clipped["respiratory_rate"],
                    temperature_c=clipped["temperature_c"],
                    ecg_abnormal=False,
                )
            )
        return readings
