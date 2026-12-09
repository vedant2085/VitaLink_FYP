"""Experiment suite E1–E6 runner, 95% CI statistics, and plotting (Sections 14 & 16).

Runs paired multi-seed experiments (>=30 seeds) across load scenarios, fleet sizes,
hospital reliability, response windows, failure injection, and ablations, outputting
CSV summary tables and publication-ready Matplotlib figures to `results/`.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.metrics.analysis import compute_metrics
from src.metrics.collector import MetricsCollector
from src.protocol.messages import HospitalStatus
from src.sim.engine import SimulationEngine
from src.sim.routing import RoadRoutingService, build_synthetic_grid_graph
from src.sim.scenario import (
    HospitalScope,
    VitaLinkConfig,
    hospital_assumption_label,
    load_config,
)


@dataclass(frozen=True)
class RunSpec:
    """Single deterministic simulation run specification."""

    experiment: str
    variant: str
    strategy: str
    seed: int
    scenario_path: str | None = None
    city_path: str | None = None
    ambulance_count: int | None = None
    reliability: float | None = None
    response_window_s: float | None = None
    p_loss: float | None = None
    divert_h1_at_s: float | None = None
    use_criticality: bool = True
    use_reliability: bool = True
    use_reservations: bool = True
    duration_s: float | None = None
    hospital_scope: HospitalScope = "all_with_assumptions"


def _execute_single_run(spec: RunSpec) -> dict[str, Any]:
    cfg: VitaLinkConfig = load_config(
        "config/default.yaml",
        scenario_path=spec.scenario_path,
        seed_override=spec.seed,
        city_path=spec.city_path,
        hospital_scope=spec.hospital_scope,
    )
    cfg.logging.backend = "memory"
    if spec.duration_s is not None:
        cfg.simulation.duration_s = spec.duration_s
    if spec.ambulance_count is not None:
        cfg.ambulances.count = spec.ambulance_count
    if spec.reliability is not None:
        cfg.protocol.hospital_reliability = spec.reliability
        for h in cfg.hospitals:
            h.reliability = spec.reliability
    if spec.response_window_s is not None:
        cfg.protocol.response_window_s = spec.response_window_s
    if spec.p_loss is not None:
        cfg.protocol.p_loss = spec.p_loss

    collector = MetricsCollector(
        ":memory:",
        run_id=f"{spec.experiment}-{spec.variant}-{spec.strategy}-{spec.seed}",
        seed=spec.seed,
    )
    # Build routing explicitly so cached graph or grid fallback is deterministic
    routing = RoadRoutingService(cfg.region, cfg.traffic)
    engine = SimulationEngine(
        cfg,
        collector,
        strategy=spec.strategy,
        routing=routing,
        use_criticality=spec.use_criticality,
        use_reliability=spec.use_reliability,
        use_reservations=spec.use_reservations,
    )
    if spec.divert_h1_at_s is not None and "H1" in engine.hospitals_by_id:
        def _divert_process():
            yield engine.env.timeout(spec.divert_h1_at_s)
            engine.hospitals_by_id["H1"].set_status(
                HospitalStatus.DIVERTED,
                reason="INJECTED_FAILURE_E5",
            )
            yield engine.env.timeout(3600.0)
            engine.hospitals_by_id["H1"].set_status(
                HospitalStatus.OPEN,
                reason="RECOVERED_E5",
            )

        engine.env.process(_divert_process())

    engine.run()
    metrics = compute_metrics(collector, hospital_ids=[h.id for h in cfg.hospitals])
    collector.close()

    return {
        "city": "bengaluru" if spec.city_path else "silchar",
        "experiment": spec.experiment,
        "variant": spec.variant,
        "strategy": spec.strategy,
        "seed": spec.seed,
        "hospital_scope": cfg.hospital_scope,
        "hospitals_verified": cfg.hospital_verified_count,
        "hospitals_total": cfg.hospital_total_count,
        "hospital_assumption_label": hospital_assumption_label(
            cfg.hospital_verified_count,
            cfg.hospital_total_count,
        ),
        "incidents_created": metrics["incidents_created"],
        "patients_treated": metrics["patients_treated"],
        "patients_unserved": metrics["patients_unserved"],
        "critical_count": metrics["critical_count"],
        "critical_ttt_median_s": metrics["critical_ttt_median_s"],
        "critical_ttt_p90_s": metrics["critical_ttt_p90_s"],
        "critical_ttt_p95_s": metrics["critical_ttt_p95_s"],
        "overall_ttt_median_s": metrics["overall_ttt_median_s"],
        "reroute_rate": metrics["reroute_rate"],
        "failed_admission_rate": metrics["failed_admission_rate"],
        "total_ambulance_travel_s": metrics["total_ambulance_travel_s"],
        "protocol_latency_mean_s": metrics["protocol_latency_mean_s"],
        "messages_per_case": metrics["messages_per_case"],
        "hold_expiry_rate": metrics["hold_expiry_rate"],
        "stable_extra_distance_mean_s": metrics["stable_extra_distance_mean_s"],
        "gini_hospital_load": metrics["gini_hospital_load"],
    }


def build_experiment_specs(
    seeds: list[int],
    *,
    experiments: set[str] | None = None,
    duration_s: float | None = None,
    city_path: str | None = None,
    hospital_scope: HospitalScope = "all_with_assumptions",
) -> list[RunSpec]:
    """Build deterministic RunSpecs for E1–E6 across the given seeds."""
    exps = experiments or {"E1", "E2", "E3", "E4", "E5", "E6"}
    specs: list[RunSpec] = []

    if "E1" in exps:
        for load_name, path in [
            ("LOW", "config/scenarios/low.yaml"),
            ("NORMAL", "config/scenarios/normal.yaml"),
            ("HIGH", "config/scenarios/high.yaml"),
            ("SURGE", "config/scenarios/surge.yaml"),
        ]:
            for strat in ("B0", "B1", "B2", "P1"):
                for s in seeds:
                    specs.append(
                        RunSpec(
                            experiment="E1",
                            variant=load_name,
                            strategy=strat,
                            seed=s,
                            scenario_path=path,
                            duration_s=duration_s,
                        )
                    )

    if "E2" in exps:
        for n_amb in (5, 10, 15, 20):
            for strat in ("B0", "P1"):
                for s in seeds:
                    specs.append(
                        RunSpec(
                            experiment="E2",
                            variant=f"N={n_amb}",
                            strategy=strat,
                            seed=s,
                            scenario_path="config/scenarios/normal.yaml",
                            ambulance_count=n_amb,
                            duration_s=duration_s,
                        )
                    )

    if "E3" in exps:
        for rel in (0.6, 0.7, 0.8, 0.9, 1.0):
            for strat in ("B0", "P1"):
                for s in seeds:
                    specs.append(
                        RunSpec(
                            experiment="E3",
                            variant=f"rel={rel:.1f}",
                            strategy=strat,
                            seed=s,
                            scenario_path="config/scenarios/normal.yaml",
                            reliability=rel,
                            duration_s=duration_s,
                        )
                    )

    if "E4" in exps:
        for w in (10.0, 20.0, 30.0, 60.0):
            for s in seeds:
                specs.append(
                    RunSpec(
                        experiment="E4",
                        variant=f"W={int(w)}s",
                        strategy="P1",
                        seed=s,
                        scenario_path="config/scenarios/normal.yaml",
                        response_window_s=w,
                        duration_s=duration_s,
                    )
                )

    if "E5" in exps:
        for label, p_loss, divert_t in [
            ("p_loss=0.00", 0.0, None),
            ("p_loss=0.02", 0.02, None),
            ("p_loss=0.10", 0.10, None),
            ("p_loss=0.20", 0.20, None),
            ("H1_divert_1h", 0.02, 21600.0),
        ]:
            for strat in ("B0", "P1"):
                for s in seeds:
                    specs.append(
                        RunSpec(
                            experiment="E5",
                            variant=label,
                            strategy=strat,
                            seed=s,
                            scenario_path="config/scenarios/normal.yaml",
                            p_loss=p_loss,
                            divert_h1_at_s=divert_t,
                            duration_s=duration_s,
                        )
                    )

    if "E6" in exps:
        ablations = [
            ("P1_FULL", "P1", True, True, True),
            ("NO_RESERVATION", "P1", True, True, False),
            ("NO_CRITICALITY", "P1", False, True, True),
            ("NO_RELIABILITY", "P1", True, False, True),
        ]
        for label, strat, use_crit, use_rel, use_res in ablations:
            for s in seeds:
                specs.append(
                    RunSpec(
                        experiment="E6",
                        variant=label,
                        strategy=strat,
                        seed=s,
                        scenario_path="config/scenarios/high.yaml",
                        use_criticality=use_crit,
                        use_reliability=use_rel,
                        use_reservations=use_res,
                        duration_s=duration_s,
                    )
                )

    return [
        replace(spec, city_path=city_path, hospital_scope=hospital_scope)
        for spec in specs
    ]


def _mean_ci95(values: pd.Series) -> tuple[float, float]:
    clean = values.dropna().astype(float)
    n = len(clean)
    if n == 0:
        return float("nan"), float("nan")
    mean = float(clean.mean())
    if n == 1:
        return mean, 0.0
    se = float(clean.std(ddof=1)) / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return mean, t_crit * se


def summarize_with_ci(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, 95% CI, and paired delta vs B0 per (experiment, variant, strategy)."""
    metric_cols = [
        "critical_ttt_median_s",
        "critical_ttt_p90_s",
        "critical_ttt_p95_s",
        "reroute_rate",
        "failed_admission_rate",
        "stable_extra_distance_mean_s",
        "gini_hospital_load",
        "protocol_latency_mean_s",
        "messages_per_case",
    ]
    rows: list[dict[str, Any]] = []
    for (exp, var, strat), grp in df.groupby(["experiment", "variant", "strategy"], sort=False):
        row: dict[str, Any] = {
            "experiment": exp,
            "variant": var,
            "strategy": strat,
            "n_seeds": int(len(grp)),
        }
        for col in metric_cols:
            mean, ci = _mean_ci95(grp[col])
            row[f"{col}_mean"] = round(mean, 4) if not math.isnan(mean) else None
            row[f"{col}_ci95"] = round(ci, 4) if not math.isnan(ci) else None

        # Paired comparison against B0 within same (experiment, variant)
        b0_grp = df[(df["experiment"] == exp) & (df["variant"] == var) & (df["strategy"] == "B0")]
        if not b0_grp.empty and strat != "B0":
            merged = grp.merge(b0_grp, on="seed", suffixes=("", "_b0"))
            for col in ("critical_ttt_median_s", "critical_ttt_p90_s", "reroute_rate"):
                diff = (merged[col] - merged[f"{col}_b0"]).dropna()
                d_mean, d_ci = _mean_ci95(diff)
                row[f"{col}_delta_vs_b0"] = round(d_mean, 4) if not math.isnan(d_mean) else None
                row[f"{col}_delta_ci95"] = round(d_ci, 4) if not math.isnan(d_ci) else None
        rows.append(row)

    return pd.DataFrame(rows)


def generate_figures(summary_df: pd.DataFrame, fig_dir: Path) -> list[Path]:
    """Generate PNG figures for E1–E6 from summary statistics."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    assumption_label = (
        str(summary_df["hospital_assumption_label"].iloc[0])
        if "hospital_assumption_label" in summary_df and not summary_df.empty
        else "Hospital tiers/capacities are UNVERIFIED ASSUMPTIONS; 0 of 0 hospitals verified."
    )

    def _save_grouped_bar(exp: str, order: list[str], title: str, fname: str) -> None:
        sub = summary_df[summary_df["experiment"] == exp].copy()
        if sub.empty:
            return
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        strategies = list(dict.fromkeys(sub["strategy"].tolist()))
        x = np.arange(len(order))
        width = 0.78 / max(1, len(strategies))

        metrics_info = [
            ("critical_ttt_median_s", "CRITICAL TTT Median (s)"),
            ("critical_ttt_p90_s", "CRITICAL TTT p90 (s)"),
            ("reroute_rate", "Re-route Rate"),
        ]
        for ax, (col, ylabel) in zip(axes, metrics_info):
            for idx, strat in enumerate(strategies):
                s_df = sub[sub["strategy"] == strat].set_index("variant")
                vals = [float(s_df.loc[v, f"{col}_mean"]) if v in s_df.index else 0.0 for v in order]
                errs = [float(s_df.loc[v, f"{col}_ci95"] or 0.0) if v in s_df.index else 0.0 for v in order]
                offset = (idx - (len(strategies) - 1) / 2.0) * width
                ax.bar(x + offset, vals, width, yerr=errs, capsize=3, label=strat)
            ax.set_xticks(x)
            ax.set_xticklabels(order, rotation=20, ha="right")
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.3)
        axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"{title}\n{assumption_label}", fontsize=10)
        fig.tight_layout()
        out_path = fig_dir / fname
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        saved.append(out_path)

    _save_grouped_bar("E1", ["LOW", "NORMAL", "HIGH", "SURGE"], "E1: Hospital Load Scenarios", "e1_load_levels.png")
    _save_grouped_bar("E2", ["N=5", "N=10", "N=15", "N=20"], "E2: Ambulance Fleet Size Sweep", "e2_ambulances.png")
    _save_grouped_bar("E3", ["rel=0.6", "rel=0.7", "rel=0.8", "rel=0.9", "rel=1.0"], "E3: Hospital Reliability Sweep", "e3_reliability.png")
    _save_grouped_bar("E4", ["W=10s", "W=20s", "W=30s", "W=60s"], "E4: Response Window Sweep (P1)", "e4_response_window.png")
    _save_grouped_bar(
        "E5",
        ["p_loss=0.00", "p_loss=0.02", "p_loss=0.10", "p_loss=0.20", "H1_divert_1h"],
        "E5: Failure Injection (Message Loss & Diversion)",
        "e5_failures.png",
    )
    _save_grouped_bar(
        "E6",
        ["P1_FULL", "NO_RESERVATION", "NO_CRITICALITY", "NO_RELIABILITY"],
        "E6: Protocol Ablations (HIGH Load)",
        "e6_ablations.png",
    )
    return saved


def run_experiments(
    *,
    num_seeds: int = 30,
    base_seed: int = 42,
    out_dir: str | Path | None = None,
    experiments: set[str] | None = None,
    max_workers: int | None = None,
    duration_s: float | None = None,
    city: str | None = None,
    hospital_scope: HospitalScope = "all_with_assumptions",
) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    """Run E1–E6 across num_seeds, save raw + summary CSVs and PNG figures."""
    seeds = list(range(base_seed, base_seed + num_seeds))
    city_path = None if city in (None, "silchar") else f"config/cities/{city}.yaml"
    preview_config = load_config(
        "config/default.yaml",
        city_path=city_path,
        hospital_scope=hospital_scope,
    )
    specs = build_experiment_specs(
        seeds,
        experiments=experiments,
        duration_s=duration_s,
        city_path=city_path,
        hospital_scope=hospital_scope,
    )

    if max_workers == 1:
        records = [_execute_single_run(sp) for sp in specs]
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            records = list(pool.map(_execute_single_run, specs))

    raw_df = pd.DataFrame(records)
    summary_df = summarize_with_ci(raw_df)
    metadata = {
        "hospital_scope": preview_config.hospital_scope,
        "hospitals_verified": preview_config.hospital_verified_count,
        "hospitals_total": preview_config.hospital_total_count,
        "hospital_assumption_label": hospital_assumption_label(
            preview_config.hospital_verified_count,
            preview_config.hospital_total_count,
        ),
    }
    for frame in (raw_df, summary_df):
        for column, value in metadata.items():
            frame[column] = value

    if out_dir is not None:
        out_path = Path(out_dir)
    elif city is not None:
        out_path = Path("results") / city
    else:
        out_path = Path("results")
    out_path.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(out_path / "all_runs.csv", index=False)
    summary_df.to_csv(out_path / "summary_ci95.csv", index=False)
    for exp_name, sub_df in summary_df.groupby("experiment"):
        sub_df.to_csv(out_path / f"{str(exp_name).lower()}_summary.csv", index=False)

    figs = generate_figures(summary_df, out_path / "figures")
    return raw_df, summary_df, figs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VitaLink v2 E1-E6 experiments.")
    parser.add_argument("--seeds", type=int, default=30, help="Number of seeds per scenario (>=30).")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--city", choices=("silchar", "bengaluru"), default="silchar")
    parser.add_argument(
        "--hospital-scope",
        choices=("all_with_assumptions", "verified_only"),
        default="all_with_assumptions",
    )
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="Subset of experiments (e.g. E1 E2 E3 E4 E5 E6).",
    )
    args = parser.parse_args()
    exp_set = set(args.experiments) if args.experiments else None
    _, summary_df, figs = run_experiments(
        num_seeds=args.seeds,
        base_seed=args.base_seed,
        out_dir=args.out,
        experiments=exp_set,
        max_workers=args.workers,
        city=args.city,
        hospital_scope=args.hospital_scope,
    )
    output_dir = args.out or f"results/{args.city}"
    print(f"Completed {len(summary_df)} summary rows and {len(figs)} figures in {output_dir}/")


if __name__ == "__main__":
    main()
