"""Tests for the heuristic Bengaluru hospital pre-filter."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.prefilter_hospitals import build_review_sheet, create_review_sheet


def test_prefilter_flags_duplicates_and_non_hospitals_without_dropping_rows() -> None:
    hospitals = pd.DataFrame(
        [
            {
                "id": "osm_node_2",
                "name": "City General Hospital",
                "lat": 12.97001,
                "lon": 77.59001,
                "osm_id": "node/2",
            },
            {
                "id": "osm_way_1",
                "name": "City Hospital",
                "lat": 12.97000,
                "lon": 77.59000,
                "osm_id": "way/1",
            },
            {
                "id": "eye_hospital",
                "name": "Sparsh Eye Hospital",
                "lat": 12.971,
                "lon": 77.591,
                "osm_id": "node/3",
            },
            {
                "id": "ayurvedic_centre",
                "name": "Ayushman Ayurvedic Therapy Centre",
                "lat": 12.9715,
                "lon": 77.5915,
                "osm_id": "node/8",
            },
            {
                "id": "sparsh",
                "name": "Sparsh Hospital for Advanced Surgeries",
                "lat": 12.972,
                "lon": 77.592,
                "osm_id": "way/4",
            },
            {
                "id": "vydehi",
                "name": "Vydehi Hospital",
                "lat": 12.973,
                "lon": 77.593,
                "osm_id": "way/5",
            },
            {
                "id": "nimhans",
                "name": "NIMHANS",
                "lat": 12.974,
                "lon": 77.594,
                "osm_id": "way/6",
            },
            {
                "id": "unnamed",
                "name": "Unnamed hospital (node/7)",
                "lat": 12.975,
                "lon": 77.595,
                "osm_id": "node/7",
            },
        ]
    )

    review = build_review_sheet(hospitals).set_index("id")

    assert len(review) == len(hospitals)
    assert review.loc["osm_way_1", "flag"] == ""
    assert review.loc["osm_node_2", "flag"] == "duplicate_of:osm_way_1"
    assert review.loc["eye_hospital", "flag"] == "non_hospital?"
    assert review.loc["ayurvedic_centre", "flag"] == "non_hospital?"
    assert review.loc["unnamed", "flag"] == "unnamed"
    assert review.loc["sparsh", "flag"] == ""
    assert review.loc["vydehi", "flag"] == ""
    assert review.loc["nimhans", "flag"] == ""
    assert review["tier"].eq("").all()
    assert review["evidence_type"].eq("").all()
    assert review["retrieved_on"].eq("").all()


def test_review_sheet_creation_does_not_overwrite_manual_work(tmp_path) -> None:
    input_path = tmp_path / "hospitals.csv"
    output_path = tmp_path / "hospital_review.csv"
    pd.DataFrame(
        [
            {
                "id": "h1",
                "name": "Example Hospital",
                "lat": 12.97,
                "lon": 77.59,
                "osm_id": "way/1",
            }
        ]
    ).to_csv(input_path, index=False)
    output_path.write_text("manual edits\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="use --force"):
        create_review_sheet(input_path, output_path)
    assert output_path.read_text(encoding="utf-8") == "manual edits\n"


def test_repeated_osm_object_is_duplicate_even_when_coordinates_differ() -> None:
    hospitals = pd.DataFrame(
        [
            {
                "id": "repeated_a",
                "name": "City Hospital",
                "lat": 12.97,
                "lon": 77.59,
                "osm_id": "node/42",
            },
            {
                "id": "repeated_b",
                "name": "Different label",
                "lat": 13.10,
                "lon": 77.70,
                "osm_id": "node/42",
            },
        ]
    )

    review = build_review_sheet(hospitals).set_index("id")

    assert review.loc["repeated_b", "flag"] == "duplicate_of:repeated_a"
