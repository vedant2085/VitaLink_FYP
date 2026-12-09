"""Config-driven scenario specification and deterministic seed management.

All simulation parameters are loaded from YAML, validated via Pydantic, and
every random stream is derived deterministically from the single master seed.
"""

from __future__ import annotations

import csv
from copy import deepcopy
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.protocol.messages import ConditionClass, HospitalStatus, ResourceType


class LoadScenario(str, Enum):
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    SURGE = "SURGE"


HospitalScope = Literal["all_with_assumptions", "verified_only"]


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
    max_candidates: int | None = Field(default=None, ge=1)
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
    location_weighting: Literal["uniform", "road_class", "density"] = "uniform"
    node_weights_file: str | None = None

    @model_validator(mode="after")
    def validate_location_weighting(self) -> IncidentsConfig:
        if self.location_weighting == "density" and not self.node_weights_file:
            raise ValueError("node_weights_file is required for density location weighting")
        if self.location_weighting != "density" and self.node_weights_file is not None:
            raise ValueError("node_weights_file is only valid with density location weighting")
        return self

    @model_validator(mode="after")
    def validate_distribution(self) -> IncidentsConfig:
        total = sum(self.condition_distribution.values())
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(f"condition_distribution must sum to 1.0, got {total}")
        return self


class VitalsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["synthetic", "mimic_holdout", "ktas"] = "synthetic"
    mimic_data_dir: str = "data/raw/mimic-iv-ed"
    classifier_path: str = "models/mimic_iv_ed_classifier.joblib"
    ktas_data_path: str = "data/raw/ktas_ed_triage.csv"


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
    tier: str | None = None
    osm_id: str | None = None
    source: str | None = None
    verified: bool | None = None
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
    vitals: VitalsConfig = Field(default_factory=VitalsConfig)
    ambulances: AmbulancesConfig
    hospitals_config: HospitalsGlobalConfig
    hospitals: list[HospitalSpec] = Field(default_factory=list)
    hospitals_file: str | None = None
    hospital_overrides_file: str | None = None
    hospital_scope: HospitalScope = "all_with_assumptions"
    hospital_verified_count: int = Field(default=0, ge=0)
    hospital_total_count: int = Field(default=0, ge=0)
    logging: LoggingConfig


def hospital_assumption_label(verified_count: int, total_count: int) -> str:
    return (
        "Hospital tiers/capacities are UNVERIFIED ASSUMPTIONS; "
        f"{verified_count} of {total_count} hospitals verified."
    )


HOSPITAL_CSV_COLUMNS = {
    "id",
    "name",
    "lat",
    "lon",
    "tier",
    "osm_id",
    "source",
    "verified",
}
HOSPITAL_OVERRIDE_FIELDS = {
    "reliability",
    "response_delay_mean_s",
    "response_delay_std_s",
    "door_to_treatment_s",
    "total_resources",
}


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def _load_hospitals_from_csv(
    hospitals_path: Path,
    overrides_path: Path | None,
) -> list[dict[str, Any]]:
    tier_path = Path(__file__).resolve().parents[2] / "config" / "tiers.yaml"
    tier_templates = _read_yaml(tier_path)
    overrides = _read_yaml(overrides_path) if overrides_path is not None else {}

    hospitals: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with hospitals_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"Hospital CSV {hospitals_path} is missing its header")
        missing_columns = HOSPITAL_CSV_COLUMNS - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"Hospital CSV {hospitals_path} is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

        for row_number, row in enumerate(reader, start=2):
            name = (row.get("name") or "").strip() or f"CSV row {row_number}"
            hospital_id = (row.get("id") or "").strip()
            if not hospital_id:
                raise ValueError(f"Hospital {name!r} is missing an id")
            if hospital_id in seen_ids:
                raise ValueError(f"Duplicate hospital id {hospital_id!r} for {name!r}")
            seen_ids.add(hospital_id)

            for coordinate in ("lat", "lon"):
                if not (row.get(coordinate) or "").strip():
                    raise ValueError(f"Hospital {name!r} is missing {coordinate}")

            tier = (row.get("tier") or "").strip()
            template_tier = "T3" if tier == "UNKNOWN" else tier
            if template_tier not in tier_templates:
                raise ValueError(f"Hospital {name!r} has unknown tier {tier!r}")

            try:
                latitude = float(row["lat"])
                longitude = float(row["lon"])
            except ValueError as exc:
                raise ValueError(f"Hospital {name!r} has invalid coordinates") from exc

            verified_text = (row.get("verified") or "").strip().lower()
            if verified_text not in {"true", "false"}:
                raise ValueError(
                    f"Hospital {name!r} has invalid verified value {verified_text!r}; "
                    "expected true or false"
                )

            template = tier_templates[template_tier]
            hospital: dict[str, Any] = {
                "id": hospital_id,
                "name": name,
                "lat": latitude,
                "lon": longitude,
                "tier": tier,
                "osm_id": (row.get("osm_id") or "").strip() or None,
                "source": (row.get("source") or "").strip() or None,
                "verified": verified_text == "true",
                **deepcopy(template),
            }
            _apply_hospital_overrides(hospital, overrides.get(hospital_id, {}))
            hospitals.append(hospital)

    unknown_override_ids = set(overrides) - seen_ids
    if unknown_override_ids:
        raise ValueError(
            "Hospital overrides refer to unknown ids: "
            + ", ".join(sorted(unknown_override_ids))
        )
    return hospitals


def _apply_hospital_overrides(hospital: dict[str, Any], raw_overrides: Any) -> None:
    if not isinstance(raw_overrides, dict):
        raise ValueError(f"Overrides for hospital {hospital['name']!r} must be a mapping")
    unknown_fields = set(raw_overrides) - HOSPITAL_OVERRIDE_FIELDS
    if unknown_fields:
        raise ValueError(
            f"Hospital {hospital['name']!r} has unsupported overrides: "
            f"{', '.join(sorted(unknown_fields))}"
        )

    for field, entry in raw_overrides.items():
        if field == "total_resources":
            if not isinstance(entry, dict):
                raise ValueError(
                    f"Resource overrides for hospital {hospital['name']!r} must be a mapping"
                )
            for resource, override in entry.items():
                _apply_sourced_override(
                    hospital,
                    "total_resources",
                    resource,
                    override,
                )
        else:
            _apply_sourced_override(hospital, field, None, entry)


def _apply_sourced_override(
    hospital: dict[str, Any],
    field: str,
    resource: str | None,
    override: Any,
) -> None:
    label = f"{hospital['name']!r} {field}"
    if resource is not None:
        label += f".{resource}"
    if (
        not isinstance(override, dict)
        or "value" not in override
        or not isinstance(override.get("source"), str)
        or not override["source"].strip()
    ):
        raise ValueError(f"Override for {label} must include value and a non-empty source")

    if resource is None:
        hospital[field] = override["value"]
    else:
        hospital[field][resource] = override["value"]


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
    *,
    city_path: str | Path | None = None,
    hospital_scope: HospitalScope | None = None,
) -> VitaLinkConfig:
    """Load, merge, and validate YAML configuration into a VitaLinkConfig."""
    base_data = _read_yaml(Path(config_path))
    if city_path is not None:
        base_data = _deep_merge(base_data, _read_yaml(Path(city_path)))
    if scenario_path is not None:
        override_data = _read_yaml(Path(scenario_path))
        base_data = _deep_merge(base_data, override_data)
    if seed_override is not None:
        base_data["seed"] = seed_override
    if hospital_scope is not None:
        base_data["hospital_scope"] = hospital_scope
    hospitals_path = base_data.get("hospitals_file")
    if hospitals_path is not None:
        if base_data.get("hospitals") is not None:
            raise ValueError("Set either inline hospitals or hospitals_file, not both")
        base_data.pop("hospitals", None)
        overrides_path = base_data.get("hospital_overrides_file")
        base_data["hospitals"] = _load_hospitals_from_csv(
            Path(hospitals_path),
            Path(overrides_path) if overrides_path is not None else None,
        )
    elif base_data.get("hospital_overrides_file") is not None:
        raise ValueError("hospital_overrides_file requires hospitals_file")

    hospital_scope_value = base_data.get("hospital_scope", "all_with_assumptions")
    hospitals = base_data.get("hospitals") or []
    hospital_total_count = len(hospitals)
    hospital_verified_count = sum(
        isinstance(hospital, dict) and hospital.get("verified") is True
        for hospital in hospitals
    )
    if hospital_scope_value == "verified_only":
        if hospital_verified_count < 5:
            raise ValueError(
                "hospital_scope=verified_only requires at least 5 verified hospitals; "
                f"found {hospital_verified_count} of {hospital_total_count}."
            )
        base_data["hospitals"] = [
            hospital
            for hospital in hospitals
            if isinstance(hospital, dict) and hospital.get("verified") is True
        ]
    base_data["hospital_verified_count"] = hospital_verified_count
    base_data["hospital_total_count"] = hospital_total_count
    return VitaLinkConfig.model_validate(base_data)


def make_rng_streams(master_seed: int, names: list[str]) -> dict[str, np.random.Generator]:
    """Create independent deterministic numpy RNG streams from a single master seed."""
    root_ss = np.random.SeedSequence(master_seed)
    children = root_ss.spawn(len(names))
    return {name: np.random.default_rng(child) for name, child in zip(names, children)}
