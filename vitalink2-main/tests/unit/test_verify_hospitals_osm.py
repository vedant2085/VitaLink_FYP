"""Offline tests for the manually invoked OpenStreetMap hospital checker."""

import csv
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from data.processed import verify_hospitals_osm


class MockResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_fetch_checks_osm_object_and_handles_missing_id(monkeypatch) -> None:
    def urlopen(request, timeout):
        assert timeout == 20
        assert request.full_url.endswith("/node/123.json")
        return MockResponse(
            {"elements": [{"visible": True, "tags": {"amenity": "hospital"}}]}
        )

    monkeypatch.setattr(verify_hospitals_osm.urllib.request, "urlopen", urlopen)
    assert verify_hospitals_osm.fetch("node/123")["tags"]["amenity"] == "hospital"

    def missing_urlopen(_request, **_kwargs):
        raise HTTPError("https://api.openstreetmap.org/", 410, "gone", {}, None)

    monkeypatch.setattr(verify_hospitals_osm.urllib.request, "urlopen", missing_urlopen)
    assert verify_hospitals_osm.fetch("way/456") is None


def test_verify_file_keeps_manual_verified_flag_and_reports_osm_status(
    tmp_path: Path,
    monkeypatch,
) -> None:
    input_path = tmp_path / "hospitals.csv"
    output_path = tmp_path / "hospitals_checked.csv"
    input_path.write_text(
        "id,name,osm_id,verified\n"
        "H1,City Hospital,node/1,false\n"
        "H2,Old Hospital,way/2,false\n",
        encoding="utf-8",
    )

    elements = {
        "node/1": {"visible": True, "tags": {"amenity": "hospital", "name": "City Hospital"}},
        "way/2": {"visible": True, "tags": {"amenity": "clinic", "name": "Old Hospital"}},
    }

    monkeypatch.setattr(verify_hospitals_osm, "fetch", lambda osm_id: elements[osm_id])
    hospital_count, checked_count = verify_hospitals_osm.verify_file(
        input_path,
        output_path,
        delay_seconds=0,
    )

    assert (hospital_count, checked_count) == (1, 2)
    with output_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert rows[0]["verified"] == "false"
    assert rows[0]["osm_check_status"] == "hospital_tag_present"
    assert rows[0]["osm_name_match"] == "true"
    assert rows[1]["osm_check_status"] == "not_tagged_as_hospital"


def test_verify_file_resumes_from_completed_checkpoint(
    tmp_path: Path,
    monkeypatch,
) -> None:
    input_path = tmp_path / "hospitals.csv"
    output_path = tmp_path / "hospitals_checked.csv"
    input_path.write_text(
        "id,name,osm_id,verified\n"
        "H1,City Hospital,node/1,false\n"
        "H2,Second Hospital,way/2,false\n",
        encoding="utf-8",
    )

    fetched: list[str] = []

    def interrupt_on_second(osm_id: str):
        fetched.append(osm_id)
        if osm_id == "way/2":
            raise KeyboardInterrupt
        return {"visible": True, "tags": {"amenity": "hospital", "name": "City Hospital"}}

    monkeypatch.setattr(verify_hospitals_osm, "fetch", interrupt_on_second)
    with pytest.raises(KeyboardInterrupt):
        verify_hospitals_osm.verify_file(input_path, output_path, delay_seconds=0)

    def finish_second(osm_id: str):
        fetched.append(osm_id)
        return {"visible": True, "tags": {"healthcare": "hospital", "name": "Second Hospital"}}

    monkeypatch.setattr(verify_hospitals_osm, "fetch", finish_second)
    result = verify_hospitals_osm.verify_file(input_path, output_path, delay_seconds=0)

    assert fetched == ["node/1", "way/2", "way/2"]
    assert result == (2, 2)


def test_fetch_rejects_malformed_osm_ids() -> None:
    with pytest.raises(ValueError, match="Invalid OSM ID"):
        verify_hospitals_osm.fetch("https://example.com/")
