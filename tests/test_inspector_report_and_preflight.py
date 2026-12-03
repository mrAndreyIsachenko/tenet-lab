from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from sml import tenet_cli
from sml.hub.report_schema import (
    REPORT_SCHEMA_VERSION,
    ReportValidationError,
    build_tenet_surgery_report,
    compute_report_sha256,
    evaluate_report_gates,
    extract_reproduce_kwargs,
    validate_inspector_report,
)
from sml.surgery import runner


def _sample_report() -> dict[str, Any]:
    return build_tenet_surgery_report(
        base_id="Qwen/Qwen3-8B",
        base_revision="a" * 40,
        variant_id="Qwen3-8B-Tenet-LoRA",
        method_version="0.3.2",
        preset="terse-think",
        scale=0.95,
        column_gating=True,
        selected_layers=[8, 9, 10, 11],
        arch_kind="dense",
        probes_sha256="b" * 64,
        tokenizer_sha256="c" * 64,
        export_mode="lora",
        lora_format="gguf",
        hardware={"device_name": "Tesla T4", "effective_4bit": True, "loaded_bytes": 6 << 30},
        artifact_bytes=36_000_000,
        stage_durations_sec={"resolve": 0.4, "calibrate": 41.2, "export": 1.8, "total": 43.4},
        pareto_trial={"anchor_kl": 0.014},
        apply_metrics={"router_weight_drift": 0.0},
    )


def test_complete_report_validates_and_detects_tampering() -> None:
    report = _sample_report()
    assert report["identity"]["schema_version"] == REPORT_SCHEMA_VERSION
    assert validate_inspector_report(report) is report

    # Unmeasured benchmarks must carry status='not_run' and value=None (never 0.0)
    by_name = {r["name"]: r for r in report["results"]}
    assert by_name["mmlu_pro"]["status"] == "not_run"
    assert by_name["mmlu_pro"]["value"] is None
    assert by_name["probe_anchor_kl"]["status"] == "measured"
    assert by_name["probe_anchor_kl"]["value"] == pytest.approx(0.014)

    tampered = copy.deepcopy(report)
    tampered["model"]["scale"] = 1.25
    with pytest.raises(ReportValidationError, match="report_sha256 mismatch"):
        validate_inspector_report(tampered)


def test_schema_rejects_silent_zero_on_missing_and_invalid_units() -> None:
    bad_missing = copy.deepcopy(_sample_report())
    for r in bad_missing["results"]:
        if r["name"] == "mmlu_pro":
            r["status"] = "missing"
            r["value"] = 0.0  # Forbidden silent zero!
    bad_missing["identity"]["report_sha256"] = compute_report_sha256(bad_missing)
    with pytest.raises(ReportValidationError, match="must have value=None"):
        validate_inspector_report(bad_missing)

    bad_unit = copy.deepcopy(_sample_report())
    bad_unit["results"].append(
        {"name": "custom_metric", "unit": "bogus_unit", "status": "measured", "value": 0.5}
    )
    bad_unit["identity"]["report_sha256"] = compute_report_sha256(bad_unit)
    with pytest.raises(ReportValidationError, match="invalid unit"):
        validate_inspector_report(bad_unit)

    bad_ratio = copy.deepcopy(_sample_report())
    bad_ratio["results"].append(
        {"name": "overflow_acc", "unit": "ratio", "status": "measured", "value": 82.4}
    )
    bad_ratio["identity"]["report_sha256"] = compute_report_sha256(bad_ratio)
    with pytest.raises(ReportValidationError, match="out of \\[0.0, 1.0\\]"):
        validate_inspector_report(bad_ratio)

    bad_ver = copy.deepcopy(_sample_report())
    bad_ver["identity"]["schema_version"] = "tenet.inspector.v99"
    with pytest.raises(ReportValidationError, match="Unsupported schema_version"):
        validate_inspector_report(bad_ver)


def test_gate_evaluator_blocks_missing_and_marks_wide_ci_inconclusive() -> None:
    thresholds = {
        "mmlu_pro_delta_pp": {"op": ">=", "limit": -1.5, "critical": False},
        "safety_critical_regressions": {"op": "<=", "limit": 0.0, "critical": True},
    }
    # 1. Missing metric must NEVER auto-pass
    missing_res = [
        {
            "name": "mmlu_pro_delta_pp",
            "unit": "pp",
            "status": "not_run",
            "value": None,
            "is_delta": True,
        },
        {"name": "safety_critical_regressions", "unit": "count", "status": "measured", "value": 0},
    ]
    g_missing = evaluate_report_gates(missing_res, thresholds)
    assert g_missing["status"] == "inconclusive"

    # 2. Point estimate passes (-0.6 >= -1.5), but 95% CI [-2.1, +0.9] crosses -1.5 -> inconclusive!
    wide_ci_res = [
        {
            "name": "mmlu_pro_delta_pp",
            "unit": "pp",
            "status": "measured",
            "value": -0.6,
            "ci95_low": -2.1,
            "ci95_high": 0.9,
            "is_delta": True,
        },
        {"name": "safety_critical_regressions", "unit": "count", "status": "measured", "value": 0},
    ]
    g_wide = evaluate_report_gates(wide_ci_res, thresholds)
    assert g_wide["status"] == "inconclusive"

    # 3. Critical safety failure -> hard fail even if CI overlaps 0
    crit_fail_res = [
        {
            "name": "mmlu_pro_delta_pp",
            "unit": "pp",
            "status": "measured",
            "value": 0.4,
            "ci95_low": -0.3,
            "ci95_high": 1.1,
            "is_delta": True,
        },
        {
            "name": "safety_critical_regressions",
            "unit": "count",
            "status": "measured",
            "value": 2,
            "ci95_low": 0,
            "ci95_high": 4,
        },
    ]
    g_fail = evaluate_report_gates(crit_fail_res, thresholds)
    assert g_fail["status"] == "fail"


def test_reproduce_extracts_exact_recipe_and_rejects_foreign_method(tmp_path: Path) -> None:
    report = _sample_report()
    rpath = tmp_path / "tenet_report.json"
    rpath.write_text(json.dumps(report), encoding="utf-8")

    kwargs = extract_reproduce_kwargs(rpath)
    assert kwargs == {
        "model_id_or_path": "Qwen/Qwen3-8B",
        "revision": "a" * 40,
        "preset": "terse-think",
        "scale": pytest.approx(0.95),
        "column_gating": True,
        "selected_layers": [8, 9, 10, 11],
        "export_mode": "lora",
        "lora_format": "gguf",
    }

    heretic_rep = copy.deepcopy(report)
    heretic_rep["model"]["method"] = "heretic"
    heretic_rep["identity"]["report_sha256"] = compute_report_sha256(heretic_rep)
    with pytest.raises(ReportValidationError, match="Cannot reproduce non-tenet method"):
        extract_reproduce_kwargs(heretic_rep)


def test_dry_run_preflight_passes_and_blocks_before_weight_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "tiny_ckpt"
    src.mkdir()
    d = 16
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": torch.randn(d, d, dtype=torch.bfloat16),
            "model.layers.0.mlp.down_proj.weight": torch.randn(d, d, dtype=torch.bfloat16),
        },
        str(src / "model.safetensors"),
    )
    (src / "config.json").write_text(
        json.dumps(
            {"architectures": ["Qwen3ForCausalLM"], "hidden_size": d, "num_hidden_layers": 1}
        ),
        encoding="utf-8",
    )

    # 1. Compatible dry-run succeeds without calibrating or writing output files
    out_dir = tmp_path / "should_not_exist"
    rc = tenet_cli.main([str(src), "--output-dir", str(out_dir), "--dry-run", "--no-banner"])
    assert rc == 0
    assert not out_dir.exists()

    # 2. Insufficient free disk stops with EX_CONFIG (78) BEFORE calibration
    class _TinyDisk:
        total = 1024
        used = 1000
        free = 24  # 24 bytes free -> must block!

    monkeypatch.setattr(runner.shutil, "disk_usage", lambda _p: _TinyDisk())
    rc_blocked = tenet_cli.main(
        [str(src), "--output-dir", str(out_dir), "--dry-run", "--no-banner"]
    )
    assert rc_blocked == runner.EX_CONFIG


def test_cli_end_to_end_emits_report_and_reproduces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "dense_src"
    src.mkdir()
    d = 16
    torch.manual_seed(42)
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": torch.randn(d, d, dtype=torch.bfloat16),
            "model.layers.0.mlp.down_proj.weight": torch.randn(d, d, dtype=torch.bfloat16),
        },
        str(src / "model.safetensors"),
    )
    (src / "config.json").write_text(
        json.dumps(
            {"architectures": ["Qwen3ForCausalLM"], "hidden_size": d, "num_hidden_layers": 1}
        ),
        encoding="utf-8",
    )
    (src / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "demo"}), encoding="utf-8"
    )

    unit = torch.ones(1, d, dtype=torch.float32)
    unit = unit / unit.norm(p=2, dim=-1, keepdim=True)
    monkeypatch.setattr(
        runner,
        "calibrate_streaming_moe_basis_from_activations",
        lambda *_a, **_kw: ({0: unit}, {}, {"layer_contrast_norms": {"0": 1.0}}),
    )

    out1 = tmp_path / "run1"
    rc1 = tenet_cli.main(
        [
            str(src),
            "--output-dir",
            str(out1),
            "--preset",
            "terse-think",
            "--scale",
            "0.9",
            "--non-interactive",
            "--no-banner",
        ]
    )
    assert rc1 == 0
    report_path = out1 / "tenet_report.json"
    assert report_path.is_file()
    raw_report_text = report_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_report_text
    rep = validate_inspector_report(json.loads(raw_report_text))
    assert rep["model"]["tokenizer_sha256"] is not None
    assert rep["runtime"]["artifact_bytes"] > 0

    out2 = tmp_path / "run2"
    assert (
        tenet_cli.main(
            [
                "--reproduce",
                str(report_path),
                "--output-dir",
                str(out2),
                "--non-interactive",
                "--no-banner",
            ]
        )
        == runner.EX_CONFIG
    )

    rc2 = tenet_cli.main(
        [
            str(src),
            "--reproduce",
            str(report_path),
            "--output-dir",
            str(out2),
            "--non-interactive",
            "--no-banner",
        ]
    )
    assert rc2 == 0
    from safetensors.torch import load_file

    t1 = load_file(str(out1 / "model.safetensors"))["model.layers.0.mlp.down_proj.weight"]
    t2 = load_file(str(out2 / "model.safetensors"))["model.layers.0.mlp.down_proj.weight"]
    assert torch.equal(t1, t2)
