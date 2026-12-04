"""Road routing service using OpenStreetMap (osmnx + networkx) or synthetic fallback.

Supports cached GraphML loading, offline synthetic grid generation for CI/tests,
time-of-day traffic multipliers, and seeded random road disruptions (Section 10 & 13).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import networkx as nx
import numpy as np

from src.protocol.messages import HospitalEntity, Location
from src.sim.scenario import RegionConfig, TrafficConfig


class RoutingServiceProtocol(Protocol):
    """Core routing interface from Section 13."""

    def travel_time(self, origin: Location, destination: Location, t: float) -> float:
        """Return estimated travel time in simulated seconds at time t."""
        ...


@dataclass(frozen=True)
class RoadDisruption:
    """Active temporary disruption slowing or closing a road edge."""

    u: int
    v: int
    key: int
    multiplier: float
    start_time: float
    end_time: float


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two WGS-84 coordinates."""
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _parse_maxspeed_kmh(raw: object, default_kmh: float) -> float:
    """Parse OSM maxspeed attribute (scalar, string, or list) into km/h."""
    if raw is None:
        return default_kmh
    if isinstance(raw, list) and raw:
        vals = [_parse_maxspeed_kmh(item, default_kmh) for item in raw]
        return sum(vals) / len(vals)
    if isinstance(raw, (int, float)):
        return float(raw) if raw > 0 else default_kmh
    text = str(raw).strip().lower()
    if not text:
        return default_kmh
    is_mph = "mph" in text
    digits = "".join(ch for ch in text if ch.isdigit() or ch == ".")
    if not digits:
        return default_kmh
    try:
        val = float(digits)
    except ValueError:
        return default_kmh
    if val <= 0:
        return default_kmh
    return val * 1.60934 if is_mph else val


def build_synthetic_grid_graph(
    *,
    center_lat: float = 24.81,
    center_lon: float = 92.795,
    rows: int = 12,
    cols: int = 12,
    spacing_m: float = 750.0,
    default_speed_kmh: float = 30.0,
) -> nx.MultiDiGraph:
    """Build a deterministic bidirectional road grid around Silchar for offline tests/CI."""
    g = nx.MultiDiGraph()
    g.graph["crs"] = "EPSG:4326"
    deg_lat = spacing_m / 111_320.0
    deg_lon = spacing_m / (111_320.0 * math.cos(math.radians(center_lat)))

    def node_id(r: int, c: int) -> int:
        return r * cols + c + 1

    for r in range(rows):
        for c in range(cols):
            nid = node_id(r, c)
            lat = center_lat + (r - (rows - 1) / 2.0) * deg_lat
            lon = center_lon + (c - (cols - 1) / 2.0) * deg_lon
            g.add_node(nid, y=lat, x=lon)

    for r in range(rows):
        for c in range(cols):
            u = node_id(r, c)
            u_lat = g.nodes[u]["y"]
            u_lon = g.nodes[u]["x"]
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    v = node_id(nr, nc)
                    dist = haversine_m(u_lat, u_lon, g.nodes[v]["y"], g.nodes[v]["x"])
                    g.add_edge(u, v, length=dist, maxspeed=default_speed_kmh)
    return g


class RoadRoutingService:
    """OpenStreetMap / NetworkX road routing with traffic multipliers and disruptions."""

    def __init__(
        self,
        region: RegionConfig,
        traffic: TrafficConfig,
        *,
        graph: nx.MultiDiGraph | None = None,
        allow_synthetic_fallback: bool = True,
    ) -> None:
        self.region = region
        self.traffic = traffic
        self.graph = self._load_or_build_graph(
            graph=graph,
            allow_synthetic_fallback=allow_synthetic_fallback,
        )
        self._prepare_graph()
        self._parsed_tod = self._parse_time_of_day_bands(traffic.time_of_day_multipliers)
        self._active_disruptions: dict[tuple[int, int, int], RoadDisruption] = {}
        self._closed_edges: set[tuple[int, int, int]] = set()
        self._node_ids = sorted(self.graph.nodes)
        self._node_lats = np.array([float(self.graph.nodes[n]["y"]) for n in self._node_ids])
        self._node_lons = np.array([float(self.graph.nodes[n]["x"]) for n in self._node_ids])

    def _load_or_build_graph(
        self,
        *,
        graph: nx.MultiDiGraph | None,
        allow_synthetic_fallback: bool,
    ) -> nx.MultiDiGraph:
        if graph is not None:
            return graph.copy()
        cache_path = Path(self.region.graph_cache_path)
        if cache_path.exists():
            import osmnx as ox

            loaded = ox.load_graphml(cache_path)
            return self._largest_strong_component(loaded)
        if not allow_synthetic_fallback:
            raise FileNotFoundError(f"Cached OSM graph not found at {cache_path}")
        return build_synthetic_grid_graph(default_speed_kmh=self.region.default_speed_kmh)

    @staticmethod
    def _largest_strong_component(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
        if len(graph.nodes) == 0:
            return graph
        sccs = list(nx.strongly_connected_components(graph))
        largest = max(sccs, key=len)
        if len(largest) == len(graph.nodes):
            return graph
        return graph.subgraph(largest).copy()

    def _prepare_graph(self) -> None:
        default_kmh = self.region.default_speed_kmh
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            length_m = float(data.get("length", 0.0) or 0.0)
            if length_m <= 0.0:
                length_m = max(
                    1.0,
                    haversine_m(
                        float(self.graph.nodes[u]["y"]),
                        float(self.graph.nodes[u]["x"]),
                        float(self.graph.nodes[v]["y"]),
                        float(self.graph.nodes[v]["x"]),
                    ),
                )
                data["length"] = length_m
            speed_kmh = _parse_maxspeed_kmh(data.get("maxspeed"), default_kmh)
            speed_mps = max(0.5, speed_kmh * (1000.0 / 3600.0))
            data["base_travel_time_s"] = length_m / speed_mps

    @staticmethod
    def _parse_time_of_day_bands(raw: dict[str, float]) -> list[tuple[int, int, float]]:
        bands: list[tuple[int, int, float]] = []
        for span, mult in raw.items():
            start_str, end_str = span.split("-", maxsplit=1)
            bands.append((int(start_str), int(end_str), float(mult)))
        return bands

    def time_of_day_multiplier(self, t: float) -> float:
        """Return traffic multiplier at simulated time t (seconds)."""
        if not self._parsed_tod:
            return 1.0
        hour = (t / 3600.0) % 24.0
        for start_h, end_h, mult in self._parsed_tod:
            if start_h <= hour < end_h:
                return mult
        return 1.0

    def nearest_node(self, loc: Location) -> int:
        """Snap a Location to the nearest graph node id deterministically."""
        if loc.node_id is not None and loc.node_id in self.graph:
            return loc.node_id
        dlat = np.radians(self._node_lats - loc.lat)
        dlon = np.radians(self._node_lons - loc.lon)
        lat1 = math.radians(loc.lat)
        lat2 = np.radians(self._node_lats)
        a = np.sin(dlat / 2.0) ** 2 + math.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
        idx = int(np.argmin(a))
        return int(self._node_ids[idx])

    def node_location(self, node_id: int) -> Location:
        data = self.graph.nodes[node_id]
        return Location(lat=float(data["y"]), lon=float(data["x"]), node_id=int(node_id))

    def snap_hospital(self, hospital: HospitalEntity) -> HospitalEntity:
        """Assign the nearest graph node_id to a HospitalEntity."""
        nid = self.nearest_node(Location(lat=hospital.lat, lon=hospital.lon, node_id=hospital.node_id))
        hospital.node_id = nid
        return hospital

    def sample_node_location(self, rng: np.random.Generator) -> Location:
        """Sample a deterministic road-graph node Location for an incident."""
        idx = int(rng.integers(0, len(self._node_ids)))
        return self.node_location(self._node_ids[idx])

    def add_disruption(
        self,
        u: int,
        v: int,
        key: int,
        *,
        multiplier: float,
        start_time: float,
        end_time: float,
    ) -> RoadDisruption:
        disruption = RoadDisruption(
            u=u,
            v=v,
            key=key,
            multiplier=multiplier,
            start_time=start_time,
            end_time=end_time,
        )
        self._active_disruptions[(u, v, key)] = disruption
        return disruption

    def close_edge(self, u: int, v: int, key: int = 0) -> None:
        """Mark an edge as closed (T1/T2 edge cases)."""
        self._closed_edges.add((u, v, key))

    def reopen_edge(self, u: int, v: int, key: int = 0) -> None:
        self._closed_edges.discard((u, v, key))

    def clear_expired_disruptions(self, now: float) -> list[RoadDisruption]:
        expired = [d for d in self._active_disruptions.values() if d.end_time <= now]
        for d in expired:
            self._active_disruptions.pop((d.u, d.v, d.key), None)
        return expired

    def sample_random_disruption(self, rng: np.random.Generator, now: float) -> RoadDisruption | None:
        """Sample one random edge disruption of 15-45 min duration."""
        edges = list(self.graph.edges(keys=True))
        if not edges:
            return None
        u, v, key = edges[int(rng.integers(0, len(edges)))]
        mult = float(
            rng.uniform(self.traffic.disruption_multiplier_min, self.traffic.disruption_multiplier_max)
        )
        duration = float(rng.uniform(900.0, 2700.0))
        return self.add_disruption(
            int(u),
            int(v),
            int(key),
            multiplier=mult,
            start_time=now,
            end_time=now + duration,
        )

    def _edge_weight(self, u: int, v: int, key: int, data: dict[str, object], t: float) -> float | None:
        if (u, v, key) in self._closed_edges:
            return None
        base_s = float(data["base_travel_time_s"])
        mult = self.time_of_day_multiplier(t)
        disruption = self._active_disruptions.get((u, v, key))
        if disruption is not None and disruption.start_time <= t < disruption.end_time:
            mult *= disruption.multiplier
        return base_s * mult

    def route_and_time(
        self,
        origin: Location,
        destination: Location,
        t: float,
    ) -> tuple[list[int], float]:
        """Compute shortest path node list and travel time in seconds, or ([], inf) if unreachable."""
        orig_node = self.nearest_node(origin)
        dest_node = self.nearest_node(destination)
        if orig_node == dest_node:
            return [orig_node], 0.0

        def weight_fn(u: int, v: int, edge_attrs: dict[int, dict[str, object]]) -> float | None:
            best: float | None = None
            for key, data in edge_attrs.items():
                w = self._edge_weight(int(u), int(v), int(key), data, t)
                if w is not None and (best is None or w < best):
                    best = w
            return best

        try:
            path = nx.shortest_path(self.graph, orig_node, dest_node, weight=weight_fn)
        except nx.NetworkXNoPath:
            return [], math.inf

        total_s = 0.0
        for u, v in zip(path[:-1], path[1:]):
            edge_attrs = self.graph.get_edge_data(u, v) or {}
            best = min(
                w
                for key, data in edge_attrs.items()
                if (w := self._edge_weight(int(u), int(v), int(key), data, t)) is not None
            )
            total_s += best
        return [int(n) for n in path], float(total_s)

    def travel_time(self, origin: Location, destination: Location, t: float) -> float:
        """Return estimated travel time in simulated seconds at time t (Section 13)."""
        _, seconds = self.route_and_time(origin, destination, t)
        return seconds
