"""Check hospital CSV OSM IDs against the live OpenStreetMap API."""

from __future__ import annotations

import csv
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
INPUT_PATH = HERE / "hospitals_bengaluru_core.csv"
OUTPUT_PATH = HERE / "hospitals_bengaluru_core_osm_checked.csv"
HEADERS = {"User-Agent": "VitalLink-FYP-verifier/1.0 (student project)"}
REQUIRED_COLUMNS = {"id", "name", "osm_id", "verified"}
OSM_TYPES = {"node", "way", "relation"}
CHECK_STATUSES = {
    "hospital_tag_present",
    "missing_or_deleted",
    "not_tagged_as_hospital",
}


def fetch(osm_id: str) -> dict[str, Any] | None:
    parts = osm_id.split("/")
    if len(parts) != 2 or parts[0] not in OSM_TYPES or not parts[1].isdigit():
        raise ValueError(f"Invalid OSM ID {osm_id!r}; expected type/numeric-id")

    element_type, element_id = parts
    url = f"https://api.openstreetmap.org/api/0.6/{element_type}/{element_id}.json"
    request = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            element = json.load(response)["elements"][0]
            return element if element.get("visible", True) else None
    except urllib.error.HTTPError as error:
        if error.code in {404, 410}:
            return None
        raise


def _is_hospital(tags: dict[str, Any]) -> bool:
    return tags.get("amenity") == "hospital" or tags.get("healthcare") == "hospital"


def _normalise_name(name: str) -> str:
    return " ".join(name.casefold().split())


def _write_checkpoint(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def _load_checkpoint(path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or not {"id", "osm_id", "osm_check_status"} <= set(
            reader.fieldnames
        ):
            raise ValueError(f"Checkpoint {path} is missing required OSM status columns")
        return {
            (row["id"], row["osm_id"], row["name"]): row
            for row in reader
            if row["osm_check_status"] in CHECK_STATUSES
        }


def verify_file(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    *,
    delay_seconds: float = 1.0,
) -> tuple[int, int]:
    with input_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV {input_path} is missing its header")
        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"CSV {input_path} is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    for column in ("osm_check_status", "osm_name_match"):
        if column not in fieldnames:
            fieldnames.append(column)

    checkpoint = _load_checkpoint(output_path)
    for row in rows:
        previous = checkpoint.get((row["id"], row["osm_id"], row["name"]))
        if previous is not None:
            row["osm_check_status"] = previous["osm_check_status"]
            row["osm_name_match"] = previous.get("osm_name_match", "")

    completed = sum(row.get("osm_check_status") in CHECK_STATUSES for row in rows)
    print(f"OSM checks already complete: {completed}/{len(rows)}", flush=True)
    for index, row in enumerate(rows, start=1):
        if row.get("osm_check_status") in CHECK_STATUSES:
            continue

        print(f"Checking {index}/{len(rows)}: {row['name']} ({row['osm_id']})", flush=True)
        try:
            element = fetch(row["osm_id"])
        except (urllib.error.URLError, TimeoutError) as error:
            _write_checkpoint(output_path, fieldnames, rows)
            detail = getattr(error, "code", str(error))
            raise RuntimeError(
                f"OSM request failed for {row['osm_id']} ({detail}). "
                f"Completed checks are saved in {output_path}; rerun to resume."
            ) from error

        tags = (element or {}).get("tags", {})
        row["osm_name_match"] = ""

        if element is None:
            row["osm_check_status"] = "missing_or_deleted"
        elif not _is_hospital(tags):
            row["osm_check_status"] = "not_tagged_as_hospital"
        else:
            row["osm_check_status"] = "hospital_tag_present"
            osm_name = tags.get("name", "")
            if osm_name and not row["name"].startswith("Unnamed hospital ("):
                name_matches = _normalise_name(row["name"]) == _normalise_name(osm_name)
                row["osm_name_match"] = str(name_matches).lower()

        completed += 1
        _write_checkpoint(output_path, fieldnames, rows)
        if delay_seconds > 0 and completed < len(rows):
            time.sleep(delay_seconds)

    checked_count = sum(row.get("osm_check_status") in CHECK_STATUSES for row in rows)
    hospital_tag_count = sum(
        row.get("osm_check_status") == "hospital_tag_present" for row in rows
    )
    report: list[tuple[str, str, str]] = []
    for row in rows:
        if row["osm_check_status"] != "hospital_tag_present":
            report.append((row["id"], row["name"], row["osm_check_status"]))
        elif row["osm_name_match"] == "false":
            report.append((row["id"], row["name"], "OSM name differs"))

    print(
        f"OSM hospital tag present: {hospital_tag_count}/{checked_count}. "
        "The existing verified column was not changed."
    )
    for hospital_id, name, status in report:
        print("REVIEW:", hospital_id, name, status)
    print(f"Saved OSM check results to {output_path}")
    return hospital_tag_count, checked_count


if __name__ == "__main__":
    try:
        verify_file()
    except KeyboardInterrupt:
        print(f"\nInterrupted. Completed checks are saved to {OUTPUT_PATH}; rerun to resume.")
        raise SystemExit(130)
