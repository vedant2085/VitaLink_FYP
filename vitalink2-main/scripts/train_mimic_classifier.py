#!/usr/bin/env python
"""Train the research-only MIMIC-IV-ED classifier from locally available CSV tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.ml.mimic import train_mimic_classifier  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw/mimic-iv-ed")
    parser.add_argument("--model-out", default="models/mimic_iv_ed_classifier.joblib")
    parser.add_argument("--metrics-out", default="results/mimic_iv_ed/training_summary.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    metrics = train_mimic_classifier(
        args.data_dir,
        model_path=args.model_out,
        metrics_path=args.metrics_out,
        seed=args.seed,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f"Saved model: {args.model_out}")
    print(f"Saved aggregate metrics (no patient rows/IDs): {args.metrics_out}")


if __name__ == "__main__":
    main()
