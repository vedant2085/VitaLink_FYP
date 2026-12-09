"""Tests for schema-only MIMIC extraction, patient splits, calibration, and sampling."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.ml.mimic import (
    MimicCriticalityClassifier,
    MimicVitalsSampler,
    load_mimic_iv_ed,
    patient_level_split,
    train_mimic_classifier,
)


def _write_mimic_fixture(root: Path, subjects_per_class: int = 20) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "edstays.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["subject_id", "stay_id", "intime", "outtime"])
        writer.writeheader()
        for index in range(subjects_per_class * 3):
            writer.writerow(
                {
                    "subject_id": f"S{index}",
                    "stay_id": f"E{index}",
                    "intime": "2200-01-01 10:00:00",
                    "outtime": "2200-01-01 14:00:00",
                }
            )

    vital_columns = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]
    with (root / "triage.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["subject_id", "stay_id", "acuity", *vital_columns]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index in range(subjects_per_class * 3):
            acuity = (1, 3, 4)[index % 3]
            writer.writerow(
                {
                    "subject_id": f"S{index}",
                    "stay_id": f"E{index}",
                    "acuity": acuity,
                    "temperature": 36.5 + acuity * 0.3,
                    "heartrate": 70 + acuity * 20,
                    "resprate": 14 + acuity * 4,
                    "o2sat": 99 - acuity * 4,
                    "sbp": 130 - acuity * 15,
                    "dbp": 80 - acuity * 8,
                }
            )

    with (root / "vitalsign.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["stay_id", "charttime", *vital_columns])
        writer.writeheader()
        for index in range(subjects_per_class * 3):
            acuity = (1, 3, 4)[index % 3]
            writer.writerow(
                {
                    "stay_id": f"E{index}",
                    "charttime": "2200-01-01 10:10:00",
                    "temperature": 36.5 + acuity * 0.3,
                    "heartrate": 70 + acuity * 20,
                    "resprate": 14 + acuity * 4,
                    "o2sat": 99 - acuity * 4,
                    "sbp": 130 - acuity * 15,
                    "dbp": 80 - acuity * 8,
                }
            )


def test_mimic_training_is_patient_disjoint_and_sampler_uses_heldout_data(tmp_path: Path) -> None:
    data_dir = tmp_path / "mimic"
    _write_mimic_fixture(data_dir)
    dataset = load_mimic_iv_ed(data_dir)
    training, calibration, evaluation = patient_level_split(dataset, seed=13)

    patient_groups = [set(dataset.groups[idx]) for idx in (training, calibration, evaluation)]
    assert not (patient_groups[0] & patient_groups[1])
    assert not (patient_groups[0] & patient_groups[2])
    assert not (patient_groups[1] & patient_groups[2])

    model_path = tmp_path / "classifier.joblib"
    metrics_path = tmp_path / "summary.json"
    metrics = train_mimic_classifier(
        data_dir,
        model_path=model_path,
        metrics_path=metrics_path,
        seed=13,
    )
    assert set(metrics) == {"accuracy", "macro_f1", "critical_recall"}
    metadata = json.loads(metrics_path.read_text(encoding="utf-8"))["metadata"]
    assert metadata["patient_ids_saved"] is False
    assert metadata["raw_patient_rows_saved"] is False

    sampler = MimicVitalsSampler.from_artifact(data_dir, model_path)
    sampled = sampler.sample(np.random.default_rng(42), start_time=123.0)
    assert sampled
    assert sampled[0].timestamp == 123.0
    assert all(np.isfinite(value) for reading in sampled for value in (
        reading.heart_rate,
        reading.spo2,
        reading.systolic_bp,
        reading.diastolic_bp,
        reading.respiratory_rate,
        reading.temperature_c,
    ))
    prediction, confidence = MimicCriticalityClassifier(model_path).predict(sampled)
    assert prediction.value in {"STABLE", "MODERATE", "CRITICAL"}
    assert 0.0 <= confidence <= 1.0
