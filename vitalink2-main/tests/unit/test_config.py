"""Unit tests for YAML config loading, scenario overrides, and deterministic RNG."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.sim.routing import RoadRoutingService, build_synthetic_grid_graph
from src.sim.scenario import (
    LoadScenario,
    RegionConfig,
    TrafficConfig,
    VitalsConfig,
    load_config,
    make_rng_streams,
)
from src.protocol.messages import HospitalEntity, ResourceType


def test_load_default_config() -> None:
    cfg = load_config("config/default.yaml")
    assert cfg.seed == 42
    assert cfg.simulation.duration_s == 86400.0
    assert cfg.protocol.response_window_s == 30.0
    assert cfg.protocol.candidate_radius_s == 1800.0
    assert cfg.protocol.update_interval_s == 60.0
    assert cfg.protocol.reroute_threshold_s == 180.0
    assert cfg.protocol.low_confidence_threshold == 0.6
    assert cfg.protocol.hospital_reliability == 0.9
    assert cfg.protocol.p_loss == 0.02
    assert cfg.hospitals_config.load_scenario == LoadScenario.NORMAL
    assert cfg.vitals.source == "synthetic"
    assert cfg.protocol.max_candidates is None
    assert len(cfg.hospitals) == 4


def test_ktas_vitals_source_is_explicitly_selectable() -> None:
    assert VitalsConfig().source == "synthetic"
    assert VitalsConfig(source="ktas").source == "ktas"


def test_load_city_overlay_on_default_config(tmp_path: Path) -> None:
    city_path = tmp_path / "city.yaml"
    city_path.write_text(
        yaml.safe_dump(
            {
                "region": {"name": "Test City"},
                "protocol": {"max_candidates": 3},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config("config/default.yaml", city_path=city_path)
    assert cfg.region.name == "Test City"
    assert cfg.protocol.max_candidates == 3
    assert len(cfg.hospitals) == 4


@pytest.mark.parametrize(
    ("scenario_file", "expected_load"),
    [
        ("config/scenarios/low.yaml", LoadScenario.LOW),
        ("config/scenarios/normal.yaml", LoadScenario.NORMAL),
        ("config/scenarios/high.yaml", LoadScenario.HIGH),
        ("config/scenarios/surge.yaml", LoadScenario.SURGE),
    ],
)
def test_load_scenario_overrides(scenario_file: str, expected_load: LoadScenario) -> None:
    cfg = load_config("config/default.yaml", scenario_path=scenario_file, seed_override=99)
    assert cfg.hospitals_config.load_scenario == expected_load
    assert cfg.seed == 99


def test_deterministic_rng_streams() -> None:
    s1 = make_rng_streams(123, ["incidents", "traffic", "comms"])
    s2 = make_rng_streams(123, ["incidents", "traffic", "comms"])
    s3 = make_rng_streams(124, ["incidents", "traffic", "comms"])

    assert np.allclose(s1["incidents"].random(5), s2["incidents"].random(5))
    assert not np.allclose(s1["incidents"].random(5), s3["incidents"].random(5))


def _file_config(
    tmp_path: Path,
    hospitals_csv: str,
    *,
    overrides_yaml: str | None = None,
) -> Path:
    csv_path = tmp_path / "hospitals.csv"
    csv_path.write_text(hospitals_csv, encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_data = yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))
    config_data.pop("hospitals")
    config_data["hospitals_file"] = str(csv_path)
    if overrides_yaml is not None:
        overrides_path = tmp_path / "overrides.yaml"
        overrides_path.write_text(overrides_yaml, encoding="utf-8")
        config_data["hospital_overrides_file"] = str(overrides_path)
    config_path.write_text(yaml.safe_dump(config_data), encoding="utf-8")
    return config_path


HOSPITAL_CSV_HEADER = "id,name,lat,lon,tier,osm_id,source,verified\n"
VALID_HOSPITAL_ROW = "X1,Example Hospital,24.81,92.79,T2,123,OSM,false\n"


def test_load_hospitals_from_csv_and_apply_sourced_override(tmp_path) -> None:
    config_path = _file_config(
        tmp_path,
        HOSPITAL_CSV_HEADER + VALID_HOSPITAL_ROW,
        overrides_yaml=(
            "X1:\n"
            "  total_resources:\n"
            "    ICU_BED:\n"
            "      value: 8\n"
            "      source: https://example.org/hospital-stats\n"
            "  reliability:\n"
            "    value: 0.95\n"
            "    source: https://example.org/reliability-study\n"
        ),
    )

    cfg = load_config(config_path)

    assert len(cfg.hospitals) == 1
    hospital = cfg.hospitals[0]
    assert hospital.name == "Example Hospital"
    assert hospital.tier == "T2"
    assert hospital.osm_id == "123"
    assert hospital.source == "OSM"
    assert hospital.verified is False
    assert hospital.total_resources[ResourceType.ICU_BED] == 8
    assert hospital.total_resources[ResourceType.GENERAL_ER_BED] == 14
    assert hospital.reliability == 0.95


def test_unknown_tier_uses_t3_defaults_without_marking_hospital_verified(tmp_path) -> None:
    config_path = _file_config(
        tmp_path,
        HOSPITAL_CSV_HEADER
        + "X1,Overridden Hospital,24.81,92.79,UNKNOWN,123,OSM,false\n"
        + "X2,Unverified Hospital,24.82,92.80,UNKNOWN,124,OSM,false\n",
        overrides_yaml=(
            "X1:\n"
            "  total_resources:\n"
            "    ICU_BED:\n"
            "      value: 36\n"
            "      source: https://example.org/hospital-stats\n"
        ),
    )

    cfg = load_config(config_path)

    overridden_hospital, other_hospital = cfg.hospitals
    assert overridden_hospital.tier == "UNKNOWN"
    assert overridden_hospital.verified is False
    assert overridden_hospital.total_resources[ResourceType.GENERAL_ER_BED] == 10
    assert overridden_hospital.total_resources[ResourceType.ICU_BED] == 36
    assert other_hospital.tier == "UNKNOWN"
    assert other_hospital.verified is False
    assert other_hospital.total_resources == {
        ResourceType.GENERAL_ER_BED: 10,
    }
    assert cfg.hospital_scope == "all_with_assumptions"
    assert cfg.hospital_verified_count == 0
    assert cfg.hospital_total_count == 2


def test_hospital_scope_verified_only_keeps_verified_hospitals(tmp_path) -> None:
    rows = [HOSPITAL_CSV_HEADER.rstrip()]
    rows.extend(
        f"X{i},Hospital {i},24.81,92.79,T2,{i},OSM,{'true' if i < 6 else 'false'}"
        for i in range(1, 7)
    )
    config_path = _file_config(tmp_path, "\n".join(rows) + "\n")

    cfg = load_config(config_path, hospital_scope="verified_only")

    assert len(cfg.hospitals) == 5
    assert all(hospital.verified for hospital in cfg.hospitals)
    assert cfg.hospital_scope == "verified_only"
    assert cfg.hospital_verified_count == 5
    assert cfg.hospital_total_count == 6


def test_hospital_scope_verified_only_fails_below_five(tmp_path) -> None:
    config_path = _file_config(
        tmp_path,
        HOSPITAL_CSV_HEADER + "X1,Unverified,24.81,92.79,UNKNOWN,1,OSM,false\n",
    )

    with pytest.raises(
        ValueError,
        match=r"requires at least 5 verified hospitals; found 0 of 1",
    ):
        load_config(config_path, hospital_scope="verified_only")


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("X1,First Hospital,24.81,92.79,T2,1,OSM,false\nX1,Duplicate,24.82,92.80,T2,2,OSM,false\n", "Duplicate"),
        ("X1,No Latitude,,92.79,T2,1,OSM,false\n", "No Latitude"),
        ("X1,Unknown Tier,24.81,92.79,T4,1,OSM,false\n", "Unknown Tier"),
    ],
)
def test_hospital_csv_rejects_invalid_rows(tmp_path, row: str, message: str) -> None:
    config_path = _file_config(tmp_path, HOSPITAL_CSV_HEADER + row)
    with pytest.raises(ValueError, match=message):
        load_config(config_path)


def test_hospital_csv_requires_source_for_each_override(tmp_path) -> None:
    config_path = _file_config(
        tmp_path,
        HOSPITAL_CSV_HEADER + VALID_HOSPITAL_ROW,
        overrides_yaml="X1:\n  reliability:\n    value: 0.95\n",
    )
    with pytest.raises(ValueError, match="non-empty source"):
        load_config(config_path)


def test_hospitals_file_conflicts_with_inline_hospitals(tmp_path) -> None:
    config_path = _file_config(tmp_path, HOSPITAL_CSV_HEADER + VALID_HOSPITAL_ROW)
    config_path.write_text(
        config_path.read_text(encoding="utf-8")
        + "\nhospitals:\n  - id: inline\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="either inline hospitals or hospitals_file"):
        load_config(config_path)


def test_city_overlay_can_explicitly_replace_inline_hospitals(tmp_path) -> None:
    config_path = _file_config(tmp_path, HOSPITAL_CSV_HEADER + VALID_HOSPITAL_ROW)
    city_config = tmp_path / "city.yaml"
    city_config.write_text(
        f"hospitals_file: {tmp_path / 'hospitals.csv'}\nhospitals: null\n",
        encoding="utf-8",
    )

    cfg = load_config("config/default.yaml", scenario_path=city_config)

    assert [hospital.id for hospital in cfg.hospitals] == ["X1"]


def test_hospital_cannot_be_snapped_to_empty_graph_names_hospital() -> None:
    region = RegionConfig(
        name="empty",
        osm_place="empty",
        graph_cache_path="missing.graphml",
    )
    routing = RoadRoutingService(
        region,
        TrafficConfig(),
        graph=build_synthetic_grid_graph(rows=0, cols=0),
    )
    hospital = HospitalEntity(
        id="X1",
        name="Unsnappable Hospital",
        lat=24.81,
        lon=92.79,
        capabilities=set(),
        total={},
        available={},
        held={},
        occupied={},
        turnover={},
        queue_len={},
        ready_time={},
    )

    with pytest.raises(ValueError, match="Unsnappable Hospital"):
        routing.snap_hospital(hospital)
