"""H23 atom-resolved soft-column Lancet surgery acceptance tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sml.cli import main
from sml.surgery.pareto import run_h23_atom_column_lancet_benchmark


def _assert_acceptance(summary: dict) -> None:
    assert summary["col_norm_nullspace_leak"] < 1e-5
    assert summary["row_norm_nullspace_leak"] > 1e-3
    assert summary["soft_gate_projection_error"] < 1e-5
    assert summary["ally_column_drift"] == 0.0
    assert summary["router_weight_drift"] == 0.0
    assert summary["h23_target_suppression"] > summary["libershift_hard_topk90_suppression"]
    assert summary["h23_anchor_collateral_kl"] <= (0.80 * summary["h21_row_uniform_collateral_kl"])
    assert summary["kl_reduction_vs_row_uniform_pct"] >= 20.0
    assert summary["h23_acceptance_passed"] is True


@pytest.mark.parametrize("quant_snap", [True, False])
def test_h23_benchmark_acceptance(quant_snap: bool) -> None:
    summary = run_h23_atom_column_lancet_benchmark(quant_snap=quant_snap)
    _assert_acceptance(summary)
    assert summary["quant_snap"] is quant_snap


def test_verify_h23_cli(tmp_path: Path) -> None:
    assert main(["verify-h23", "--output-dir", str(tmp_path)]) == 0
    summary_path = tmp_path / "h23_atom_column_lancet" / "h23_summary.json"
    assert summary_path.is_file()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    _assert_acceptance(payload)


def test_run_h23_cli(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    assert (
        main(
            [
                "run",
                "--config",
                "experiments/h23_atom_column_lancet.yaml",
                "--output-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    summary_path = out_dir / "h23_atom_column_lancet" / "h23_summary.json"
    assert summary_path.is_file()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    _assert_acceptance(payload)
