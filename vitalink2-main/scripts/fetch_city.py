"""Download a bounded OSM drive graph and hospital features for a city."""

from __future__ import annotations

import argparse
import csv
import inspect
import math
import re
from pathlib import Path
from typing import Any

import networkx as nx

HOSPITAL_COLUMNS = ("id", "name", "lat", "lon", "tier", "osm_id", "source", "verified")
DEDUPLICATION_DISTANCE_M = 100.0
FEATURE_TAGS = [{"amenity": "hospital"}, {"healthcare": "hospital"}]


def _function(module: Any, name: str) -> Any:
    function = getattr(module, name, None)
    if function is not None:
        return function
    for namespace_name in ("graph", "features", "geometries"):
        namespace = getattr(module, namespace_name, None)
        function = getattr(namespace, name, None)
        if function is not None:
            return function
    raise AttributeError(f"Installed osmnx does not provide {name}")


def _graph_from_area(ox: Any, place: str, bbox: tuple[float, float, float, float] | None):
    if bbox is None:
        return _function(ox, "graph_from_place")(place, network_type="drive")

    graph_from_bbox = _function(ox, "graph_from_bbox")
    if "bbox" in inspect.signature(graph_from_bbox).parameters:
        return graph_from_bbox(bbox, network_type="drive")
    west, south, east, north = bbox
    return graph_from_bbox(north, south, east, west, network_type="drive")


def _features_from_area(
    ox: Any,
    place: str,
    bbox: tuple[float, float, float, float] | None,
    tags: dict[str, str],
):
    function_name = "features_from_bbox" if bbox is not None else "features_from_place"
    try:
        function = _function(ox, function_name)
    except AttributeError:
        legacy_name = "geometries_from_bbox" if bbox is not None else "geometries_from_place"
        function = _function(ox, legacy_name)

    if bbox is None:
        return function(place, tags=tags)
    if "bbox" in inspect.signature(function).parameters:
        return function(bbox, tags=tags)
    west, south, east, north = bbox
    return function(north, south, east, west, tags)


def _largest_strong_component(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    components = list(nx.strongly_connected_components(graph))
    if not components:
        raise ValueError("OSM drive graph contains no nodes")
    largest = min(
        components,
        key=lambda component: (
            -len(component),
            min(str(node) for node in component),
        ),
    )
    return graph.subgraph(largest).copy()


def _text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if math.isnan(value):
            return ""
    except TypeError:
        pass
    return str(value).strip()


def _normalised_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.casefold()).strip()


def _distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    mean_lat = math.radians((lat1 + lat2) / 2.0)
    north_m = (lat2 - lat1) * 111_320.0
    east_m = (lon2 - lon1) * 111_320.0 * math.cos(mean_lat)
    return math.hypot(north_m, east_m)


def _feature_identity(index: Any, row: Any) -> tuple[str, str]:
    if isinstance(index, tuple) and len(index) >= 2:
        return str(index[0]), str(index[1])
    element = _text(row.get("element_type")) or _text(row.get("type")) or "unknown"
    osm_id = _text(row.get("osmid")) or str(index)
    return element, osm_id


def _feature_records(feature_frames: list[Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_osm_objects: set[tuple[str, str]] = set()

    for frame in feature_frames:
        if frame is None:
            continue
        for index, row in frame.iterrows():
            element, osm_id = _feature_identity(index, row)
            object_key = (element, osm_id)
            if object_key in seen_osm_objects:
                continue
            seen_osm_objects.add(object_key)

            geometry = row.get("geometry")
            if geometry is None or geometry.is_empty:
                continue
            centroid = geometry.centroid
            lat, lon = float(centroid.y), float(centroid.x)
            name = _text(row.get("name")) or f"Unnamed hospital ({element}/{osm_id})"
            records.append(
                {
                    "id": f"osm_{element}_{osm_id}",
                    "name": name,
                    "lat": lat,
                    "lon": lon,
                    "tier": "UNKNOWN",
                    "osm_id": f"{element}/{osm_id}",
                    "source": f"https://www.openstreetmap.org/{element}/{osm_id}",
                    "verified": "false",
                    "_element": element,
                }
            )

    type_priority = {"relation": 0, "way": 1, "node": 2}
    records.sort(
        key=lambda record: (
            _normalised_name(record["name"]),
            type_priority.get(record["_element"], 3),
            record["osm_id"],
        )
    )
    deduplicated: list[dict[str, Any]] = []
    named_locations: dict[str, list[tuple[float, float]]] = {}
    for record in records:
        normalised_name = _normalised_name(record["name"])
        existing_locations = named_locations.get(normalised_name, [])
        if any(
            _distance_m(record["lat"], record["lon"], lat, lon)
            <= DEDUPLICATION_DISTANCE_M
            for lat, lon in existing_locations
        ):
            continue
        deduplicated.append(record)
        named_locations.setdefault(normalised_name, []).append((record["lat"], record["lon"]))
    return deduplicated


def _write_hospitals(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=HOSPITAL_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow({column: record[column] for column in HOSPITAL_COLUMNS})


def _hospital_row_count(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as csv_file:
        return max(sum(1 for _ in csv.reader(csv_file)) - 1, 0)


def fetch_city(
    *,
    place: str,
    name: str,
    bbox: tuple[float, float, float, float] | None = None,
    radius_km: float | None = None,
    center_lat: float | None = None,
    center_lon: float | None = None,
    include_clinics: bool = False,
    force: bool = False,
    data_dir: Path = Path("data"),
    ox_module: Any | None = None,
) -> tuple[Path, Path, int]:
    """Fetch and cache a city's largest drive-graph component and hospital CSV."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("name must be a lowercase filename-safe slug")
    if bbox is not None and radius_km is not None:
        raise ValueError("Choose either bbox or radius_km, not both")
    if radius_km is not None:
        if center_lat is None or center_lon is None:
            raise ValueError("center_lat and center_lon are required with radius_km")
        if radius_km <= 0.0 or not -90.0 <= center_lat <= 90.0 or not -180.0 <= center_lon <= 180.0:
            raise ValueError("Invalid center coordinates or radius_km")
        lat_delta = radius_km / 111.32
        lon_delta = radius_km / (111.32 * math.cos(math.radians(center_lat)))
        bbox = (
            center_lon - lon_delta,
            center_lat - lat_delta,
            center_lon + lon_delta,
            center_lat + lat_delta,
        )
    if bbox is not None:
        west, south, east, north = bbox
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            raise ValueError("bbox must be west,south,east,north within WGS-84 bounds")

    graph_path = data_dir / "cached" / f"{name}_drive.graphml"
    hospitals_path = data_dir / "processed" / f"hospitals_{name}.csv"
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    hospitals_path.parent.mkdir(parents=True, exist_ok=True)

    need_graph = force or not graph_path.exists()
    need_hospitals = force or not hospitals_path.exists()
    if not need_graph and not need_hospitals:
        print(f"Using cached OSM graph and hospital list for {name}")
        return graph_path, hospitals_path, _hospital_row_count(hospitals_path)

    if ox_module is None:
        import osmnx as ox_module

    if need_graph:
        graph = _graph_from_area(ox_module, place, bbox)
        largest = _largest_strong_component(graph)
        _function(ox_module, "save_graphml")(largest, graph_path)
        print(f"Saved largest strongly connected drive component to {graph_path}")

    hospital_records: list[dict[str, Any]] = []
    if need_hospitals:
        tags_to_fetch = list(FEATURE_TAGS)
        if include_clinics:
            tags_to_fetch.append({"amenity": "clinic"})
        frames = [
            _features_from_area(ox_module, place, bbox, tags)
            for tags in tags_to_fetch
        ]
        hospital_records = _feature_records(frames)
        _write_hospitals(hospitals_path, hospital_records)
        print(f"Wrote {len(hospital_records)} deduplicated OSM hospitals to {hospitals_path}")
    count = len(hospital_records) if need_hospitals else _hospital_row_count(hospitals_path)
    return graph_path, hospitals_path, count


def _parse_bbox(values: list[float] | None) -> tuple[float, float, float, float] | None:
    return tuple(values) if values is not None else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--place", required=True, help="OSM/Nominatim place name")
    parser.add_argument("--name", required=True, help="lowercase city slug")
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        help="bounded WGS-84 rectangle",
    )
    parser.add_argument("--radius-km", "--radius_km", type=float)
    parser.add_argument("--center-lat", type=float)
    parser.add_argument("--center-lon", type=float)
    parser.add_argument(
        "--include-clinics",
        action="store_true",
        help="also include amenity=clinic features",
    )
    parser.add_argument("--force", action="store_true", help="replace cached graph and CSV")
    args = parser.parse_args(argv)
    fetch_city(
        place=args.place,
        name=args.name,
        bbox=_parse_bbox(args.bbox),
        radius_km=args.radius_km,
        center_lat=args.center_lat,
        center_lon=args.center_lon,
        include_clinics=args.include_clinics,
        force=args.force,
    )


if __name__ == "__main__":
    main()
