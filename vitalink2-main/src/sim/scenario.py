"""Config-driven scenario specification and deterministic seed management.

All simulation parameters are loaded from YAML, validated via Pydantic, and
every random stream is derived deterministically from the single master seed.
"""

from __future__ import annotations

from copy import deepcopy
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.protocol.messages import ConditionClass, HospitalStatus, ResourceType


class LoadScenario(str, Enum):
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    SURGE = "SURGE"


class SimulationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    duration_s: float = Field(default=86400.0, gt=0.0)
    resolution_s: float = Field(default=1.0, gt=0.0)
    run_id: str = Field(default="default", min_length=1)


class RegionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    osm_place: str = Field(..., min_length=1)
    graph_cache_path: str = Field(..., min_length=1)
    default_speed_kmh: float = Field(default=30.0, gt=0.0)


class TrafficConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_of_day_multipliers: dict[str, float] = Field(default_factory=dict)
    disruption_prob_per_hour: float = Field(default=0.05, ge=0.0, le=1.0)
    disruption_multiplier_min: float = Field(default=1.5, ge=1.0)
    disruption_multiplier_max: float = Field(default=2.5, ge=1.0)


class ProtocolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    response_window_s: float = Field(default=30.0, gt=0.0)
    response_window_extension_factor: float = Field(default=0.5, ge=0.0)
    hold_duration_s: float = Field(default=600.0, gt=0.0)
    hold_eta_buffer_s: float = Field(default=180.0, ge=0.0)
    candidate_radius_s: float = Field(default=1800.0, gt=0.0)
    expanded_radius_factor: float = Field(default=1.5, ge=1.0)
    update_interval_s: float = Field(default=60.0, gt=0.0)
    reroute_threshold_s: float = Field(default=180.0, ge=0.0)
    low_confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    hospital_reliability: float = Field(default=0.9, ge=0.0, le=1.0)
    p_loss: float = Field(default=0.02, ge=0.0, le=1.0)
    conditional_wait_max_s: float = Field(default=900.0, ge=0.0)
    stable_extra_distance_cap_s: float = Field(default=600.0, ge=0.0)
    reroute_penalty_s: float = Field(default=600.0, ge=0.0)
    moderate_load_penalty_weight_s: float = Field(default=120.0, ge=0.0)
    critical_stabilise_first_limit_s: float = Field(default=2400.0, gt=0.0)
    rate_limit_min_interval_s: float = Field(default=5.0, ge=0.0)
    overbooking_factor: float = Field(default=1.0, ge=1.0)
    sweeper_interval_s: float = Field(default=10.0, gt=0.0)


class IncidentsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lambda_per_hour: float = Field(default=3.0, ge=0.0)
    condition_distribution: dict[ConditionClass, float]

    @model_validator(mode="after")
    def validate_distribution(self) -> IncidentsConfig:
        total = sum(self.condition_distribution.values())
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(f"condition_distribution must sum to 1.0, got {total}")
        return self


class AmbulancesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int = Field(default=10, ge=0)
    scene_time_mean_s: float = Field(default=420.0, ge=0.0)
    scene_time_std_s: float = Field(default=120.0, ge=0.0)
    loading_time_mean_s: float = Field(default=180.0, ge=0.0)
    loading_time_std_s: float = Field(default=60.0, ge=0.0)


class HospitalsGlobalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    load_scenario: LoadScenario = LoadScenario.NORMAL
    background_arrival_rates_per_hour: dict[LoadScenario, float]
    los_lognormal_mu: float = Field(default=8.5, gt=0.0)
    los_lognormal_sigma: float = Field(default=0.6, ge=0.0)
    turnover_time_s: float = Field(default=300.0, ge=0.0)


class HospitalSpec(BaseModel):
    """Synthetic hospital specification loaded from config."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    reliability: float = Field(default=0.9, ge=0.0, le=1.0)
    response_delay_mean_s: float = Field(default=4.0, ge=0.0)
    response_delay_std_s: float = Field(default=1.5, ge=0.0)
    door_to_treatment_s: float = Field(default=300.0, ge=0.0)
    status: HospitalStatus = HospitalStatus.OPEN
    total_resources: dict[ResourceType, int]

    @model_validator(mode="after")
    def validate_resource_counts(self) -> HospitalSpec:
        for res, count in self.total_resources.items():
            if count < 0:
                raise ValueError(f"{self.id}:{res.value} cannot be negative ({count})")
        return self


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: str = Field(default="sqlite")
    db_path: str = Field(default="data/processed/events.db")
    check_invariants_every_event: bool = True

    @model_validator(mode="after")
    def validate_backend(self) -> LoggingConfig:
        if self.backend not in {"sqlite", "memory"}:
            raise ValueError(f"Unsupported logging backend: {self.backend}")
        return self


class VitaLinkConfig(BaseModel):
    """Root validated configuration contract for VitaLink v2."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0)
    simulation: SimulationConfig
    region: RegionConfig
    traffic: TrafficConfig
    protocol: ProtocolConfig
    incidents: IncidentsConfig
    ambulances: AmbulancesConfig
    hospitals_config: HospitalsGlobalConfig
    hospitals: list[HospitalSpec] = Field(default_factory=list)
    logging: LoggingConfig


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(
    config_path: str | Path = "config/default.yaml",
    scenario_path: str | Path | None = None,
    seed_override: int | None = None,
) -> VitaLinkConfig:
    """Load, merge, and validate YAML configuration into a VitaLinkConfig."""
    base_data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    if scenario_path is not None:
        override_data = yaml.safe_load(Path(scenario_path).read_text(encoding="utf-8")) or {}
        base_data = _deep_merge(base_data, override_data)
    if seed_override is not None:
        base_data["seed"] = seed_override
    return VitaLinkConfig.model_validate(base_data)


def make_rng_streams(master_seed: int, names: list[str]) -> dict[str, np.random.Generator]:
    """Create independent deterministic numpy RNG streams from a single master seed."""
    root_ss = np.random.SeedSequence(master_seed)
    children = root_ss.spawn(len(names))
    return {name: np.random.default_rng(child) for name, child in zip(names, children)}
