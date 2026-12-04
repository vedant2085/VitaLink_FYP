"""Unit tests for YAML config loading, scenario overrides, and deterministic RNG."""

import numpy as np
import pytest

from src.sim.scenario import LoadScenario, load_config, make_rng_streams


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
