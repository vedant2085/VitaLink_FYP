#!/usr/bin/env python
"""Flag likely duplicate/non-hospital OSM rows and create a manual review sheet."""

from __future__ import annotations

import argparse
import math
import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = REPO_ROOT / "data/processed/hospitals_bengaluru_core.csv"
OUTPUT_PATH = REPO_ROOT / "data/processed/hospital_review_bengaluru.csv"
REQUIRED_COLUMNS = {"id", "name", "lat", "lon", "osm_id"}
REVIEW_FIELDS = (
    "official_name",
    "official_address",
    "source_url",
    "retrieved_on",
    "evidence_type",
    "status",
    "er_24x7",
    "icu_beds",
    "ventilators",
    "cath_lab",
    "er_beds",
    "tier",
    "notes",
)

NON_HOSPITAL = re.compile(
    r"\b(?:eye|netralaya|lasik|retina|maternity|pregnancy|ayurved\w*|siddha|unani|"
    r"homoeo|homeopathy|veterinary|diagnostic|diagnostics|blood bank|lab|clinic|"
    r"physiotherapy|dental|kidney stones?|ortho|orthopaedic|care centre|vaidya|"
    r"screening|opd|mr-pet|nbrc|rich care)\b",
    re.IGNORECASE,
)
UNNAMED = re.compile(r"^(?:unnamed|clinic$|hospital$)", re.IGNORECASE)
_REMOVE_NAME_PARTS = re.compile(
    r"bengaluru urban|bangalore|pvt\.?\s*ltd|private limited|\([^)]*\)|"
    r"\b(hospitals?|general|multispeciality|multi speciality|super speciality|"
    r"superspeciality)\b",
    re.IGNORECASE,
)


def normalize_name(value: object) -> str:
    """Normalize common name variants for approximate duplicate detection."""
    text = "" if pd.isna(value) else str(value).casefold()
    text = _REMOVE_NAME_PARTS.sub(" ", text)
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text).split())


def distance_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Haversine distance between (latitude, longitude) pairs."""
    radius_m = 6_371_000.0
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    hav = (
        math.sin(delta_lat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2.0) ** 2
    )
    return 2.0 * radius_m * math.asin(math.sqrt(min(1.0, hav)))


def _osm_rank(osm_id: object) -> int:
    text = "" if pd.isna(osm_id) else str(osm_id).casefold()
    object_type = text.split("/", maxsplit=1)[0]
    if object_type == "relation":
        return 0
    if object_type == "way":
        return 1
    if object_type == "node":
        return 2
    return 3


def build_review_sheet(hospitals: pd.DataFrame) -> pd.DataFrame:
    """Return a review table with rough flags; no source rows are removed or edited."""
    missing = REQUIRED_COLUMNS - set(hospitals.columns)
    if missing:
        raise ValueError(f"Hospital CSV is missing columns: {', '.join(sorted(missing))}")

    df = hospitals.copy()
    df["name"] = df["name"].fillna("").astype(str)
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["norm"] = df["name"].map(normalize_name)
    df["flag"] = ""
    non_hospital = df["name"].str.contains(NON_HOSPITAL, na=False)
    df.loc[non_hospital, "flag"] = "non_hospital?"
    unnamed = df["name"].str.contains(UNNAMED, na=False)
    df.loc[unnamed, "flag"] = "unnamed"
    invalid_coordinates = (
        df["lat"].isna()
        | df["lon"].isna()
        | ~df["lat"].between(-90.0, 90.0)
        | ~df["lon"].between(-180.0, 180.0)
    )
    df.loc[invalid_coordinates, "flag"] = "invalid_coordinates"
    df["invalid_coordinates"] = invalid_coordinates
    df["rank"] = df["osm_id"].map(_osm_rank)
    df = df.sort_values(["rank", "id"], kind="stable").reset_index(drop=True)

    survivors: list[int] = []
    for row_index, row in df.iterrows():
        duplicate_of: str | None = None
        if not row["invalid_coordinates"]:
            for survivor_index in survivors:
                survivor = df.loc[survivor_index]
                same_osm_object = (
                    pd.notna(row["osm_id"])
                    and pd.notna(survivor["osm_id"])
                    and str(row["osm_id"]) == str(survivor["osm_id"])
                )
                if same_osm_object:
                    duplicate_of = str(survivor["id"])
                    break
                close = distance_m(
                    (float(row["lat"]), float(row["lon"])),
                    (float(survivor["lat"]), float(survivor["lon"])),
                )
                similarity = SequenceMatcher(None, row["norm"], survivor["norm"]).ratio()
                if (close < 300.0 and similarity > 0.7) or (close < 60.0 and similarity > 0.5):
                    duplicate_of = str(survivor["id"])
                    break

        if duplicate_of is not None:
            df.loc[row_index, "flag"] = f"duplicate_of:{duplicate_of}"
        elif not row["flag"]:
            survivors.append(row_index)

    review = df[["id", "name", "lat", "lon", "osm_id", "flag"]].copy()
    for column in REVIEW_FIELDS:
        review[column] = ""
    return review


def create_review_sheet(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    *,
    force: bool = False,
) -> pd.DataFrame:
    """Create an editable review CSV, protecting an existing sheet from accidental overwrite."""
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Review sheet already exists at {output_path}; use --force to replace it."
        )
    review = build_review_sheet(pd.read_csv(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    review.to_csv(output_path, index=False)
    return review


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing review sheet (this discards its manual edits)",
    )
    args = parser.parse_args()

    review = create_review_sheet(args.input, args.output, force=args.force)
    categories = review["flag"].str.split(":").str[0].replace("", "candidate")
    print(f"Wrote {len(review)} rows to {args.output}")
    print("Review flags:")
    print(categories.value_counts().sort_index().to_string())
    print("All flags are heuristics; inspect and correct them before removing any rows.")


if __name__ == "__main__":
    main()
