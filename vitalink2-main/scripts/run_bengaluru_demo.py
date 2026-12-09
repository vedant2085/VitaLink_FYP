#!/usr/bin/env python3
"""Run one labelled, reproducible Bengaluru presentation simulation."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.dashboard.app import run_replayable_scenario
from src.sim.scenario import hospital_assumption_label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("LOW", "NORMAL", "HIGH", "SURGE"), default="NORMAL")
    parser.add_argument("--strategy", choices=("B0", "B1", "B2", "P1", "P2"), default="P1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration-hours", type=float, default=24.0)
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument(
        "--hospital-scope",
        choices=("all_with_assumptions", "verified_only"),
        default="all_with_assumptions",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    date_tag = datetime.now().astimezone().strftime("%Y-%m-%d")
    duration_tag = f"{args.duration_hours:g}h"
    hospital_scope_tag = args.hospital_scope.replace("_with_assumptions", "-assumptions")
    candidate_tag = (
        f"maxc{args.max_candidates}" if args.max_candidates is not None else "maxcall"
    )
    output_dir = args.out or Path(
        "results/bengaluru/"
        f"demo_{date_tag}_{args.scenario.lower()}_{args.strategy.lower()}_"
        f"{duration_tag}_{hospital_scope_tag}_{candidate_tag}_seed{args.seed}_ktas"
    )

    started = time.perf_counter()

    def report_progress(simulated_hours: float) -> None:
        elapsed_s = time.perf_counter() - started
        print(
            f"Progress: simulated_time={simulated_hours:g}h "
            f"elapsed_wall={elapsed_s:.2f}s",
            flush=True,
        )

    cfg, events, metrics = run_replayable_scenario(
        scenario=args.scenario,
        strategy=args.strategy,
        seed=args.seed,
        duration_s=args.duration_hours * 3600.0,
        city="bengaluru",
        hospital_scope=args.hospital_scope,
        max_candidates=args.max_candidates,
        progress_callback=report_progress if args.progress else None,
    )
    runtime_s = time.perf_counter() - started
    if cfg.vitals.source != "ktas":
        raise RuntimeError(
            f"Bengaluru demo expected KTAS vitals but loaded {cfg.vitals.source!r}"
        )

    label = hospital_assumption_label(
        cfg.hospital_verified_count,
        cfg.hospital_total_count,
    )
    metadata = {
        "city": "Bengaluru",
        "scenario": args.scenario,
        "strategy": args.strategy,
        "seed": args.seed,
        "duration_hours": args.duration_hours,
        "vitals_source": cfg.vitals.source,
        "classifier": "synthetic-trained simulation classifier",
        "hospital_scope": cfg.hospital_scope,
        "protocol_max_candidates": cfg.protocol.max_candidates,
        "hospitals_verified": cfg.hospital_verified_count,
        "hospitals_total": cfg.hospital_total_count,
        "hospital_assumption_label": label,
        "simulation_events": len(events),
        "runtime_seconds": round(runtime_s, 3),
        "patient_rows_saved": False,
        "presentation_label": (
            f"1 seed, {args.duration_hours:g} simulated hours, "
            "UNVERIFIED hospital assumptions"
        ),
        "vitals_source_label": (
            "KTAS vitals feed the simulation; the KTAS classifier is evaluated separately."
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{**metrics, **metadata}]).to_csv(output_dir / "metrics.csv", index=False)
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(label)
    print(
        f"Completed {args.scenario}/{args.strategy}, seed={args.seed}, "
        f"vitals={cfg.vitals.source} in {runtime_s:.2f}s."
    )
    print(f"Saved aggregate results: {output_dir / 'metrics.csv'}")
    print(f"Saved run metadata: {output_dir / 'run_metadata.json'}")


if __name__ == "__main__":
    main()
