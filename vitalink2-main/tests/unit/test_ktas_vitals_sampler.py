from __future__ import annotations

import numpy as np

from src.ml.ktas import KtasVitalsSampler
from src.protocol.messages import Severity


def _write_ktas_fixture(path) -> None:
    path.write_text(
        "Sex;Age;SBP;DBP;HR;RR;BT;Saturation;KTAS_expert;KTAS_RN;Chief_complain\n"
        "1;20;120;80;70;16;36.5;98;1;5;fixture\n"
        "2;40;110;70;90;20;37.0;96;2;5;fixture\n"
        "1;60;100;65;100;??;37.5;94;3;1;fixture\n"
        "2;70;130;80;80;18;36.8;97;4;1;fixture\n"
        "1;80;140;85;75;15;36.6;99;5;1;fixture\n",
        encoding="cp1252",
    )


def test_ktas_sampler_maps_expert_labels_and_repeats_one_reading_with_seeded_noise(
    tmp_path,
) -> None:
    data_path = tmp_path / "ktas_fixture.csv"
    _write_ktas_fixture(data_path)
    sampler = KtasVitalsSampler.from_csv(data_path)

    assert sampler.class_counts == {"STABLE": 2, "MODERATE": 1, "CRITICAL": 2}
    first = sampler.sample(
        Severity.CRITICAL,
        np.random.default_rng(42),
        start_time=100.0,
    )
    second = sampler.sample(
        Severity.CRITICAL,
        np.random.default_rng(42),
        start_time=100.0,
    )

    assert first == second
    assert len(first) == 6
    assert [reading.timestamp for reading in first] == [100, 110, 120, 130, 140, 150]
    assert all(
        np.isfinite(value)
        for reading in first
        for value in (
            reading.heart_rate,
            reading.spo2,
            reading.systolic_bp,
            reading.diastolic_bp,
            reading.respiratory_rate,
            reading.temperature_c,
        )
    )


def test_ktas_sampler_keeps_explicit_synthetic_trend_option(tmp_path) -> None:
    data_path = tmp_path / "ktas_fixture.csv"
    _write_ktas_fixture(data_path)
    sampler = KtasVitalsSampler.from_csv(data_path)
    rng_a = np.random.default_rng(19)
    rng_b = np.random.default_rng(19)

    static = sampler.sample(Severity.MODERATE, rng_a, start_time=0.0)
    worsening = sampler.sample(
        Severity.MODERATE,
        rng_b,
        start_time=0.0,
        trend="worsening",
    )

    assert worsening[-1].heart_rate > static[-1].heart_rate
    assert worsening[-1].spo2 < static[-1].spo2
