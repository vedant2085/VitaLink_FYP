#!/usr/bin/env python
"""Compare cached hospital ETA estimates with exact routing on a city graph."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.protocol.messages import Location
from src.sim.routing import RoadRoutingService
from src.sim.scenario import RegionConfig, TrafficConfig, _deep_merge


def _read_city_config(city: str | None) -> dict[str, Any]:
    config = yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))
    if city:
        overlay_path = Path("config/cities") / f"{city}.yaml"
        overlay = yaml.safe_load(overlay_path.read_text(encoding="utf-8"))
        config = _deep_merge(config, overlay)
    return config


def _hospital_locations(config: dict[str, Any]) -> list[Location]:
    hospitals_file = config.get("hospitals_file")
    if hospitals_file:
        with Path(hospitals_file).open(newline="", encoding="utf-8") as csv_file:
            return [
                Location(lat=float(row["lat"]), lon=float(row["lon"]))
                for row in csv.DictReader(csv_file)
            ]
    return [
        Location(lat=float(row["lat"]), lon=float(row["lon"]))
        for row in config.get("hospitals", [])
    ]


def benchmark_travel_times(
    routing: RoadRoutingService,
    hospital_locations: list[Location],
    *,
    n_pairs: int = 100,
    seed: int = 42,
    timestamp_s: float = 10 * 3600.0,
) -> dict[str, int | float]:
    """Measure exact versus cached times on deterministic random origin/hospital pairs."""
    if n_pairs <= 0:
        raise ValueError("n_pairs must be greater than zero")
    if not routing._node_ids:
        raise ValueError("Cannot benchmark an empty road graph")
    if not hospital_locations:
        raise ValueError("No hospital locations are configured for this city")
    rng = np.random.default_rng(seed)
    origins = rng.choice(routing._node_ids, size=n_pairs, replace=True)
    destinations = [
        routing.nearest_node(hospital_locations[int(rng.integers(len(hospital_locations)))])
        for _ in range(n_pairs)
    ]
    precompute_start = time.perf_counter()
    for destination in set(destinations):
        routing.precompute_destination(destination)
    precompute_elapsed = time.perf_counter() - precompute_start

    exact_times: list[float] = []
    start = time.perf_counter()
    for origin_node, destination_node in zip(origins, destinations):
        _, seconds = routing.route_and_time(
            routing.node_location(int(origin_node)),
            routing.node_location(destination_node),
            timestamp_s,
        )
        exact_times.append(seconds)
    exact_elapsed = time.perf_counter() - start

    fast_times: list[float] = []
    start = time.perf_counter()
    for origin_node, destination_node in zip(origins, destinations):
        fast_times.append(
            routing.travel_time(
                routing.node_location(int(origin_node)),
                routing.node_location(destination_node),
                timestamp_s,
            )
        )
    fast_elapsed = time.perf_counter() - start

    errors = [
        abs(fast - exact)
        for fast, exact in zip(fast_times, exact_times)
        if math.isfinite(fast) and math.isfinite(exact)
    ]
    exact_per_pair = exact_elapsed / n_pairs
    cached_per_pair = fast_elapsed / n_pairs
    return {
        "pairs": n_pairs,
        "unique_destinations": len(set(destinations)),
        "exact_seconds": exact_elapsed,
        "precompute_seconds": precompute_elapsed,
        "cached_seconds": fast_elapsed,
        "speedup": exact_elapsed / fast_elapsed if fast_elapsed else math.inf,
        "break_even_pairs": (
            precompute_elapsed / (exact_per_pair - cached_per_pair)
            if exact_per_pair > cached_per_pair
            else math.inf
        ),
        "amortized_speedup": (
            exact_elapsed / (precompute_elapsed + fast_elapsed)
            if precompute_elapsed + fast_elapsed
            else math.inf
        ),
        "max_absolute_error_s": max(errors, default=0.0),
        "mean_absolute_error_s": float(np.mean(errors)) if errors else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", help="City overlay name under config/cities/")
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = _read_city_config(args.city)
    region = RegionConfig.model_validate(config["region"])
    traffic = TrafficConfig.model_validate(config["traffic"])
    routing = RoadRoutingService(
        region,
        traffic,
        allow_synthetic_fallback=False,
    )
    result = benchmark_travel_times(
        routing,
        _hospital_locations(config),
        n_pairs=args.pairs,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
