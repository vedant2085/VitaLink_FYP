"""Offline tests for the manually invoked OpenStreetMap city fetcher."""

import csv
from pathlib import Path

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import Point, Polygon

from scripts.fetch_city import fetch_city


def _features(rows: list[tuple[str, int, str, object]]) -> gpd.GeoDataFrame:
    index = pd.MultiIndex.from_tuples(
        [(element, osm_id) for element, osm_id, _, _ in rows],
        names=["element", "osmid"],
    )
    return gpd.GeoDataFrame(
        {
            "name": [name for _, _, name, _ in rows],
            "geometry": [geometry for _, _, _, geometry in rows],
        },
        index=index,
        crs="EPSG:4326",
    )


class MockOsmnx:
    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()
        self.graph.add_edges_from([(1, 2), (2, 1), (2, 3), (3, 2)])
        self.graph.add_node(99)
        self.feature_queries: list[dict[str, str]] = []
        self.saved_graph: nx.MultiDiGraph | None = None

    def graph_from_bbox(self, bbox, *, network_type: str):
        assert network_type == "drive"
        self.bbox = bbox
        return self.graph

    def features_from_bbox(self, bbox, *, tags):
        assert bbox == self.bbox
        self.feature_queries.append(tags)
        if tags == {"amenity": "hospital"}:
            return _features(
                [
                    (
                        "way",
                        20,
                        "City Hospital",
                        Polygon(
                            [
                                (77.5900, 12.9700),
                                (77.5902, 12.9700),
                                (77.5902, 12.9702),
                                (77.5900, 12.9702),
                            ]
                        ),
                    )
                ]
            )
        return _features(
            [
                ("node", 10, "City Hospital", Point(77.5901, 12.9701)),
                ("node", 11, "Second Hospital", Point(77.6000, 12.9800)),
            ]
        )

    def save_graphml(self, graph: nx.MultiDiGraph, path: Path) -> None:
        self.saved_graph = graph.copy()
        path.write_text("mock graph", encoding="utf-8")


def test_fetch_city_saves_largest_component_and_deduplicated_osm_csv(tmp_path: Path) -> None:
    ox = MockOsmnx()
    bbox = (77.45, 12.83, 77.79, 13.15)

    graph_path, hospitals_path, count = fetch_city(
        place="Bengaluru, India",
        name="bengaluru",
        bbox=bbox,
        data_dir=tmp_path / "data",
        ox_module=ox,
    )

    assert graph_path.is_file()
    assert hospitals_path.is_file()
    assert ox.saved_graph is not None
    assert set(ox.saved_graph.nodes) == {1, 2, 3}
    assert ox.feature_queries == [{"amenity": "hospital"}, {"healthcare": "hospital"}]
    assert count == 2
    with hospitals_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert [row["name"] for row in rows] == ["City Hospital", "Second Hospital"]
    assert rows[0]["osm_id"] == "way/20"
    assert rows[0]["tier"] == "UNKNOWN"
    assert rows[0]["verified"] == "false"
    assert rows[0]["source"] == "https://www.openstreetmap.org/way/20"


def test_fetch_city_uses_cached_outputs_without_osmnx(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    graph_path = data_dir / "cached" / "bengaluru_drive.graphml"
    hospitals_path = data_dir / "processed" / "hospitals_bengaluru.csv"
    graph_path.parent.mkdir(parents=True)
    hospitals_path.parent.mkdir(parents=True)
    graph_path.write_text("cached graph", encoding="utf-8")
    hospitals_path.write_text(
        "id,name,lat,lon,tier,osm_id,source,verified\n"
        "osm_node_1,Hospital,12.97,77.59,UNKNOWN,node/1,https://www.openstreetmap.org/node/1,false\n",
        encoding="utf-8",
    )

    result = fetch_city(
        place="Bengaluru, India",
        name="bengaluru",
        data_dir=data_dir,
    )

    assert result == (graph_path, hospitals_path, 1)


def test_fetch_city_counts_cached_hospitals_when_refreshing_only_graph(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    hospitals_path = data_dir / "processed" / "hospitals_bengaluru.csv"
    hospitals_path.parent.mkdir(parents=True)
    hospitals_path.write_text(
        "id,name,lat,lon,tier,osm_id,source,verified\n"
        "osm_node_1,Hospital,12.97,77.59,UNKNOWN,node/1,https://www.openstreetmap.org/node/1,false\n",
        encoding="utf-8",
    )

    graph_path, returned_hospitals_path, count = fetch_city(
        place="Bengaluru, India",
        name="bengaluru",
        bbox=(77.45, 12.83, 77.79, 13.15),
        data_dir=data_dir,
        ox_module=MockOsmnx(),
    )

    assert graph_path.is_file()
    assert returned_hospitals_path == hospitals_path
    assert count == 1


def test_fetch_city_can_include_clinics_when_requested(tmp_path: Path) -> None:
    ox = MockOsmnx()
    original_features_from_bbox = ox.features_from_bbox

    def features_with_clinic(bbox, *, tags):
        if tags == {"amenity": "clinic"}:
            ox.feature_queries.append(tags)
            return _features([("node", 12, "Clinic", Point(77.61, 12.99))])
        return original_features_from_bbox(bbox, tags=tags)

    ox.features_from_bbox = features_with_clinic
    _, _, count = fetch_city(
        place="Bengaluru, India",
        name="bengaluru",
        bbox=(77.45, 12.83, 77.79, 13.15),
        include_clinics=True,
        data_dir=tmp_path / "data",
        ox_module=ox,
    )

    assert count == 3
    assert {"amenity": "clinic"} in ox.feature_queries
