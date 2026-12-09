"""Local-only MIMIC-IV-ED extraction, patient-level model training, and vitals sampling.

The loader never writes source rows or identifiers. MIMIC data must be obtained and
processed locally under the applicable data-use agreement.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from src.protocol.messages import Severity, VitalsReading

VITAL_COLUMNS = {
    "heart_rate": "heartrate",
    "spo2": "o2sat",
    "systolic_bp": "sbp",
    "diastolic_bp": "dbp",
    "respiratory_rate": "resprate",
    "temperature_c": "temperature",
}
VITAL_RANGES = {
    "heart_rate": (20.0, 250.0),
    "spo2": (50.0, 100.0),
    "systolic_bp": (40.0, 300.0),
    "diastolic_bp": (20.0, 200.0),
    "respiratory_rate": (3.0, 70.0),
    "temperature_c": (30.0, 43.0),
}
SEVERITIES = (Severity.STABLE, Severity.MODERATE, Severity.CRITICAL)
_CLASS_NAMES = tuple(severity.value for severity in SEVERITIES)
_FEATURE_COLUMNS = tuple(
    f"{vital}_{stat}"
    for vital in VITAL_COLUMNS
    for stat in ("last", "mean", "min", "max", "delta")
) + ("pulse_pressure", "shock_index", "ecg_mean", "ecg_last")


@dataclass(frozen=True)
class MimicStay:
    """One ED stay's first-window vitals and triage acuity, kept in memory only."""

    subject_id: str
    stay_id: str
    acuity: int
    readings: tuple[dict[str, float], ...]


@dataclass(frozen=True)
class MimicDataset:
    stays: tuple[MimicStay, ...]
    features: np.ndarray
    labels: np.ndarray
    groups: np.ndarray


def _require_columns(frame: pd.DataFrame, required: set[str], filename: str) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{filename} is missing required columns: {', '.join(sorted(missing))}")


def _clean_vitals(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = pd.DataFrame(index=frame.index)
    for feature, source in VITAL_COLUMNS.items():
        values = pd.to_numeric(frame[source], errors="coerce")
        low, high = VITAL_RANGES[feature]
        cleaned[feature] = values.where(values.between(low, high))
    return cleaned


def _feature_vector(readings: tuple[dict[str, float], ...]) -> np.ndarray:
    if not readings:
        raise ValueError("A MIMIC stay must contain at least one vitals reading")
    values: dict[str, np.ndarray] = {
        name: np.asarray([reading[name] for reading in readings], dtype=float)
        for name in VITAL_COLUMNS
    }
    features: list[float] = []
    for series in values.values():
        features.extend(
            [
                float(series[-1]),
                float(np.nanmean(series)) if not np.isnan(series).all() else math.nan,
                float(np.nanmin(series)) if not np.isnan(series).all() else math.nan,
                float(np.nanmax(series)) if not np.isnan(series).all() else math.nan,
                float(series[-1] - series[0])
                if math.isfinite(series[-1]) and math.isfinite(series[0])
                else math.nan,
            ]
        )
    sbp, dbp, heart_rate = values["systolic_bp"][-1], values["diastolic_bp"][-1], values["heart_rate"][-1]
    features.extend(
        [
            float(sbp - dbp) if math.isfinite(sbp) and math.isfinite(dbp) else math.nan,
            float(heart_rate / sbp) if math.isfinite(heart_rate) and math.isfinite(sbp) and sbp > 0 else math.nan,
            0.0,
            0.0,
        ]
    )
    return np.asarray(features, dtype=float)


def load_mimic_iv_ed(
    data_dir: str | Path,
    *,
    window_minutes: int = 30,
) -> MimicDataset:
    """Load triage-labeled stays and vitals charted within 30 minutes of ED arrival."""
    root = Path(data_dir)
    required_files = ("edstays.csv", "triage.csv", "vitalsign.csv")
    missing_files = [name for name in required_files if not (root / name).is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"MIMIC-IV-ED files not found in {root}: {', '.join(missing_files)}"
        )

    id_types = {"subject_id": "string", "stay_id": "string"}
    stays_frame = pd.read_csv(
        root / "edstays.csv",
        usecols=["subject_id", "stay_id", "intime"],
        dtype=id_types,
    )
    triage = pd.read_csv(root / "triage.csv", dtype=id_types)
    vitals = pd.read_csv(root / "vitalsign.csv", dtype={"stay_id": "string"})
    _require_columns(triage, {"subject_id", "stay_id", "acuity", *VITAL_COLUMNS.values()}, "triage.csv")
    _require_columns(
        vitals,
        {"stay_id", "charttime", *VITAL_COLUMNS.values()},
        "vitalsign.csv",
    )

    stays_frame = stays_frame.dropna(subset=["stay_id", "subject_id", "intime"])
    triage = triage.dropna(subset=["stay_id", "subject_id"])
    vitals = vitals.dropna(subset=["stay_id"])
    stays_frame["stay_id"] = stays_frame["stay_id"].astype(str)
    stays_frame["subject_id"] = stays_frame["subject_id"].astype(str)
    triage["stay_id"] = triage["stay_id"].astype(str)
    triage["subject_id"] = triage["subject_id"].astype(str)
    vitals["stay_id"] = vitals["stay_id"].astype(str)
    if stays_frame["stay_id"].duplicated().any() or triage["stay_id"].duplicated().any():
        raise ValueError("MIMIC-IV-ED stay identifiers must be unique in edstays.csv and triage.csv")

    joined = triage.merge(
        stays_frame,
        on=["subject_id", "stay_id"],
        how="inner",
        validate="one_to_one",
    )
    joined["acuity"] = pd.to_numeric(joined["acuity"], errors="coerce")
    joined = joined[joined["acuity"].isin([1, 2, 3, 4, 5])].copy()
    joined["intime"] = pd.to_datetime(joined["intime"], errors="coerce")
    vitals["charttime"] = pd.to_datetime(vitals["charttime"], errors="coerce")
    vitals = vitals.dropna(subset=["charttime"])
    cleaned_vitals = _clean_vitals(vitals)
    for feature in VITAL_COLUMNS:
        vitals[feature] = cleaned_vitals[feature].to_numpy()

    stays: list[MimicStay] = []
    window = pd.Timedelta(minutes=window_minutes)
    triage_vitals = _clean_vitals(joined)
    for row_index, stay in joined.iterrows():
        start = stay["intime"]
        if pd.isna(start):
            continue
        observations = vitals[
            (vitals["stay_id"] == stay["stay_id"])
            & (vitals["charttime"] >= start)
            & (vitals["charttime"] <= start + window)
        ].sort_values("charttime")
        selected = observations[list(VITAL_COLUMNS)].to_dict(orient="records")
        if not selected:
            selected = [triage_vitals.loc[row_index].to_dict()]
        readings = tuple(
            {
                feature: (
                    float(observation[feature])
                    if pd.notna(observation[feature])
                    else math.nan
                )
                for feature in VITAL_COLUMNS
            }
            for observation in selected
        )
        stays.append(
            MimicStay(
                subject_id=str(stay["subject_id"]),
                stay_id=str(stay["stay_id"]),
                acuity=int(stay["acuity"]),
                readings=readings,
            )
        )

    if not stays:
        raise ValueError("No MIMIC-IV-ED stays with valid triage acuity and arrival time were found")
    return MimicDataset(
        stays=tuple(stays),
        features=np.vstack([_feature_vector(stay.readings) for stay in stays]),
        labels=np.asarray(
            [2 if stay.acuity in (1, 2) else (1 if stay.acuity == 3 else 0) for stay in stays],
            dtype=int,
        ),
        groups=np.asarray([stay.subject_id for stay in stays], dtype=str),
    )


def patient_level_split(
    dataset: MimicDataset,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split patients into train, calibration, and held-out evaluation partitions."""
    classes = set(np.unique(dataset.labels))
    if classes != {0, 1, 2}:
        raise ValueError("MIMIC training requires all three acuity-derived severity classes")
    for attempt in range(500):
        train_calibration, evaluation = next(
            GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + attempt).split(
                dataset.features, dataset.labels, dataset.groups
            )
        )
        train_relative, calibration_relative = next(
            GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + attempt).split(
                dataset.features[train_calibration],
                dataset.labels[train_calibration],
                dataset.groups[train_calibration],
            )
        )
        training = train_calibration[train_relative]
        calibration = train_calibration[calibration_relative]
        partitions = (training, calibration, evaluation)
        if all(set(np.unique(dataset.labels[index])) == classes for index in partitions):
            group_sets = [set(dataset.groups[index]) for index in partitions]
            if not (group_sets[0] & group_sets[1] or group_sets[0] & group_sets[2] or group_sets[1] & group_sets[2]):
                return partitions
    raise ValueError(
        "Could not create patient-disjoint train/calibration/evaluation splits containing all classes; "
        "more labeled patients may be needed"
    )


class CalibratedMimicEstimator:
    """Random forest with a held-out multinomial-logistic probability calibrator."""

    def __init__(self, base_estimator: Pipeline, calibrator: LogisticRegression) -> None:
        self.base_estimator = base_estimator
        self.calibrator = calibrator
        self.classes_ = np.asarray([0, 1, 2], dtype=int)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        probabilities = self.base_estimator.predict_proba(features)
        log_probabilities = np.log(np.clip(probabilities, 1e-8, 1.0))
        return self.calibrator.predict_proba(log_probabilities)


def train_mimic_classifier(
    data_dir: str | Path,
    *,
    model_path: str | Path,
    metrics_path: str | Path,
    seed: int = 42,
) -> dict[str, float]:
    """Train and calibrate using only local MIMIC rows; write aggregate metrics and model metadata."""
    dataset = load_mimic_iv_ed(data_dir)
    train_idx, calibration_idx, evaluation_idx = patient_level_split(dataset, seed=seed)
    base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    min_samples_leaf=2,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    base.fit(dataset.features[train_idx], dataset.labels[train_idx])
    calibration_logits = np.log(
        np.clip(base.predict_proba(dataset.features[calibration_idx]), 1e-8, 1.0)
    )
    calibrator = LogisticRegression(max_iter=1000, random_state=seed)
    calibrator.fit(calibration_logits, dataset.labels[calibration_idx])
    model = CalibratedMimicEstimator(base, calibrator)

    eval_probabilities = model.predict_proba(dataset.features[evaluation_idx])
    eval_predictions = eval_probabilities.argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(dataset.labels[evaluation_idx], eval_predictions)),
        "macro_f1": float(f1_score(dataset.labels[evaluation_idx], eval_predictions, average="macro")),
        "critical_recall": float(
            recall_score(dataset.labels[evaluation_idx], eval_predictions, labels=[2], average=None)[0]
        ),
    }
    raw_medians = _training_vital_medians(dataset, train_idx)
    metadata = {
        "source": "MIMIC-IV-ED",
        "target": "triage.acuity mapped 1-2=CRITICAL, 3=MODERATE, 4-5=STABLE",
        "window_minutes": 30,
        "features": list(_FEATURE_COLUMNS),
        "class_names": list(_CLASS_NAMES),
        "seed": seed,
        "stay_count": len(dataset.stays),
        "patient_count": len(set(dataset.groups)),
        "partition_stay_counts": [len(train_idx), len(calibration_idx), len(evaluation_idx)],
        "patient_ids_saved": False,
        "raw_patient_rows_saved": False,
        "research_only": True,
    }
    model_file = Path(model_path)
    metrics_file = Path(metrics_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata, "raw_vital_medians": raw_medians}, model_file)
    metrics_file.write_text(json.dumps({"metadata": metadata, **metrics}, indent=2), encoding="utf-8")
    return metrics


def _training_vital_medians(dataset: MimicDataset, train_idx: np.ndarray) -> dict[str, float]:
    values = {feature: [] for feature in VITAL_COLUMNS}
    for index in train_idx:
        for reading in dataset.stays[int(index)].readings:
            for feature in VITAL_COLUMNS:
                value = reading[feature]
                if math.isfinite(value):
                    values[feature].append(value)
    medians: dict[str, float] = {}
    for feature, entries in values.items():
        if not entries:
            raise ValueError(f"No training values available to impute MIMIC feature {feature}")
        medians[feature] = float(np.median(entries))
    return medians


class MimicVitalsSampler:
    """In-memory sampler of real vitals from the patient-held-out evaluation partition."""

    def __init__(
        self,
        stays: tuple[MimicStay, ...],
        evaluation_indices: np.ndarray,
        medians: dict[str, float],
    ) -> None:
        self._windows = [stays[int(index)].readings for index in evaluation_indices]
        self._medians = medians
        if not self._windows:
            raise ValueError("The MIMIC evaluation partition contains no vitals windows")

    @classmethod
    def from_artifact(
        cls,
        data_dir: str | Path,
        model_path: str | Path,
    ) -> MimicVitalsSampler:
        artifact = joblib.load(model_path)
        dataset = load_mimic_iv_ed(data_dir)
        _, _, evaluation_idx = patient_level_split(dataset, seed=int(artifact["metadata"]["seed"]))
        return cls(dataset.stays, evaluation_idx, artifact["raw_vital_medians"])

    def sample(self, rng: np.random.Generator, *, start_time: float) -> list[VitalsReading]:
        window = self._windows[int(rng.integers(0, len(self._windows)))]
        readings: list[VitalsReading] = []
        for index, values in enumerate(window):
            cleaned = {
                key: value if math.isfinite(value) else self._medians[key]
                for key, value in values.items()
            }
            readings.append(
                VitalsReading(
                    timestamp=float(start_time + index * 60.0),
                    heart_rate=max(20.0, cleaned["heart_rate"]),
                    spo2=float(np.clip(cleaned["spo2"], 0.0, 100.0)),
                    systolic_bp=max(1.0, cleaned["systolic_bp"]),
                    diastolic_bp=max(1.0, cleaned["diastolic_bp"]),
                    respiratory_rate=max(0.0, cleaned["respiratory_rate"]),
                    temperature_c=float(np.clip(cleaned["temperature_c"], 20.01, 45.99)),
                    ecg_abnormal=False,
                )
            )
        return readings


class MimicCriticalityClassifier:
    """Adapter matching the simulator's ``predict(vitals_window)`` classifier contract."""

    def __init__(self, model_path: str | Path) -> None:
        artifact = joblib.load(model_path)
        self._model: CalibratedMimicEstimator = artifact["model"]

    def predict(self, vitals_window: list[VitalsReading]) -> tuple[Severity, float]:
        if not vitals_window:
            return Severity.MODERATE, 0.5
        from src.ml.classifier import extract_vitals_features

        features = extract_vitals_features(vitals_window).reshape(1, -1)
        probabilities = self._model.predict_proba(features)[0]
        index = int(np.argmax(probabilities))
        return SEVERITIES[index], float(probabilities[index])
