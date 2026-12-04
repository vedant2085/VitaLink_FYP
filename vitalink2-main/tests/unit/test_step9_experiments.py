"""Unit tests for Step 9 experiment runner (E1–E6), 95% CI computation, and figure output."""

from __future__ import annotations

from pathlib import Path

from src.metrics.experiments import run_experiments


def test_step9_experiments_e1_to_e6_outputs_tables_and_figures(tmp_path: Path) -> None:
    raw_df, summary_df, figs = run_experiments(
        num_seeds=2,
        base_seed=42,
        out_dir=tmp_path,
        max_workers=1,
        duration_s=7200.0,
    )
    assert not raw_df.empty
    assert set(summary_df["experiment"].unique()) == {"E1", "E2", "E3", "E4", "E5", "E6"}
    assert (tmp_path / "all_runs.csv").exists()
    assert (tmp_path / "summary_ci95.csv").exists()
    for exp in ("e1", "e2", "e3", "e4", "e5", "e6"):
        assert (tmp_path / f"{exp}_summary.csv").exists()
    assert len(figs) == 6
    for f in figs:
        assert f.exists() and f.stat().st_size > 0
