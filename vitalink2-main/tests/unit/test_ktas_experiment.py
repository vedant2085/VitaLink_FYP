from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts.evaluate_ktas_classifiers import (
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    ProgressReporter,
    make_targets,
    prepare_dataset,
    select_feature_columns,
)
from scripts.train_real_classifier import has_needed_columns


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Sex": ["1", "2"],
            "Age": ["40", "65"],
            "Arrival mode": ["2", "1"],
            "Injury": ["1", "2"],
            "Mental": ["1", "2"],
            "Pain": ["0", "1"],
            "NRS_pain": ["??", "8"],
            "SBP": ["120", "20"],
            "DBP": ["80", "70"],
            "HR": ["70", "90"],
            "RR": ["16", "20"],
            "BT": ["36.5", "37.2"],
            "Saturation": ["#BOÞ!", "96"],
            "KTAS_expert": ["1", "3"],
            "KTAS_RN": ["5", "4"],
            "Diagnosis in ED": ["leak", "leak"],
            "Disposition": ["leak", "leak"],
            "Length of stay_min": ["1", "1"],
            "KTAS duration_min": ["1", "1"],
            "mistriage": ["1", "1"],
            "Error_group": ["1", "1"],
            "Chief_complain": ["free text", "free text"],
        }
    )


def test_prepare_dataset_uses_expert_target_and_keeps_missing_values() -> None:
    X, y5 = prepare_dataset(_sample_frame())

    assert y5.tolist() == [0, 2]
    assert list(X.columns) == list(CATEGORICAL_FEATURES + NUMERIC_FEATURES)
    assert set(X.columns).isdisjoint(LEAKAGE_COLUMNS)
    assert "Chief_complain" not in X.columns
    assert pd.isna(X.loc[0, "Saturation"])
    assert pd.isna(X.loc[0, "NRS_pain"])
    assert pd.isna(X.loc[1, "SBP"])


def test_three_class_mapping_groups_ktas_one_and_two_as_critical() -> None:
    targets = make_targets(np.array([0, 1, 2, 3, 4]))

    assert targets["5class"].tolist() == [0, 1, 2, 3, 4]
    assert targets["3class"].tolist() == [0, 0, 1, 2, 2]


def test_ambulance_available_feature_set_excludes_triage_context() -> None:
    frame = _sample_frame()
    features = select_feature_columns(frame, "ambulance_available")
    X, y5 = prepare_dataset(frame, features)

    assert list(X.columns) == [
        "Sex",
        "Age",
        "SBP",
        "DBP",
        "HR",
        "RR",
        "BT",
        "Saturation",
    ]
    assert y5.tolist() == [0, 2]


def test_legacy_ktas_loader_requires_expert_target_not_nurse_label() -> None:
    columns = {
        "HR": ["70"],
        "Saturation": ["98"],
        "SBP": ["120"],
        "DBP": ["80"],
        "RR": ["16"],
        "BT": ["36.5"],
        "KTAS_RN": ["1"],
    }

    assert not has_needed_columns(pd.DataFrame(columns))
    columns["KTAS_expert"] = ["2"]
    assert has_needed_columns(pd.DataFrame(columns))


def test_progress_reporter_persists_percentage_and_prints_status(tmp_path, capsys) -> None:
    progress_file = tmp_path / "training_progress.json"
    reporter = ProgressReporter(total=4, progress_file=progress_file)

    reporter.advance(1, "completed fold")

    assert json.loads(progress_file.read_text()) == {
        "completed": 1,
        "total": 4,
        "percentage": 25.0,
        "description": "completed fold",
    }
    assert "25.0%" in capsys.readouterr().out
