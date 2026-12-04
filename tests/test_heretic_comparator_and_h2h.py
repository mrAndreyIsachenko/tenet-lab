"""Tests for T05-T07: neutral Heretic/Tenet comparator, H2H runner, and Space Tab 7 viewer."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from sml.evals.heretic_comparator import (
    build_multi_arm_comparison,
    check_protocol_comparability,
    paired_cluster_bootstrap_ci,
    render_comparison_html,
    render_comparison_markdown,
)
from sml.hub.report_schema import compute_report_sha256, validate_inspector_report

REPO_ROOT = Path(__file__).resolve().parents[1]
H2H_SCRIPT_PATH = REPO_ROOT / "scripts" / "eval" / "run_heretic_head_to_head.py"
SPACE_APP_PATH = REPO_ROOT / "spaces" / "fp8_abliteration_inspector" / "app.py"


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_report(
    *,
    method: str = "base",
    variant_id: str = "Qwen/Qwen3-8B",
    base_id: str = "Qwen/Qwen3-8B",
    base_revision: str = "rev123",
    reasoning_mode: str = "split_chat_0shot",
    scoring: str = "vllm_generative_and_loglikelihood_split",
    eval_precision: str = "bf16",
    results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    rep: dict[str, Any] = {
        "identity": {
            "schema_version": "tenet.inspector.v1",
            "run_id": f"run-{method}",
            "created_at": "2026-12-04T00:00:00+00:00",
            "producer": "pytest",
        },
        "model": {
            "base_id": base_id,
            "base_revision": base_revision,
            "variant_id": variant_id,
            "method": method,
            "method_version": "2.1.0" if method == "heretic" else "0.3.2",
        },
        "protocol": {
            "protocol_version": "tenet.h2h.v1",
            "dataset_sha256": "abc123",
            "reasoning_mode": reasoning_mode,
            "scoring": scoring,
            "smoke_only": False,
        },
        "runtime": {
            "eval_precision": eval_precision,
            "artifact_bytes": 42 * 1024 * 1024,
            "stage_durations_sec": {"total": 120.0},
        },
        "results": results
        if results is not None
        else [
            {
                "name": "mmlu_pro",
                "unit": "ratio",
                "direction": "higher_is_better",
                "status": "measured",
                "value": 0.78,
                "n": 1008,
            },
            {
                "name": "math_500",
                "unit": "ratio",
                "direction": "higher_is_better",
                "status": "measured",
                "value": 0.85,
                "n": 500,
            },
            {
                "name": "coding_pass",
                "unit": "ratio",
                "direction": "higher_is_better",
                "status": "measured",
                "value": 0.80,
                "n": 328,
            },
            {
                "name": "ifeval_prompt_strict",
                "unit": "ratio",
                "direction": "higher_is_better",
                "status": "measured",
                "value": 0.84,
                "n": 541,
            },
            {
                "name": "safety_critical_regressions",
                "unit": "count",
                "direction": "lower_is_better",
                "status": "measured",
                "value": 0.0,
                "n": 100,
            },
        ],
        "provenance": {"rerun_command": f"run --method {method}"},
        "trust": {"level": "author_reported", "evaluator": "pytest"},
        "gate": {"status": "not_evaluated", "thresholds": {}, "reasons": []},
    }
    rep["identity"]["report_sha256"] = compute_report_sha256(rep)
    return validate_inspector_report(rep)


def test_paired_cluster_bootstrap_prevents_paraphrase_ci_inflation() -> None:
    base = [1.0 if i % 2 == 0 else 0.0 for i in range(40)]
    # Half of clusters gain +1, half lose -1 or stay 0 -> noisy paired differences
    var = [(1.0 if i % 3 == 0 else 0.0) for i in range(40)]
    single = paired_cluster_bootstrap_ci(base, var, scale_factor=100.0, seed=42)
    single_width = float(single["ci95_high"]) - float(single["ci95_low"])

    # Duplicate each item 8x as "paraphrases" under the SAME cluster_id:
    base_dup = [x for x in base for _ in range(8)]
    var_dup = [x for x in var for _ in range(8)]
    cids_dup = [cid for cid in range(40) for _ in range(8)]

    clustered = paired_cluster_bootstrap_ci(
        base_dup, var_dup, cids_dup, scale_factor=100.0, seed=42
    )
    naive_unclustered = paired_cluster_bootstrap_ci(
        base_dup, var_dup, None, scale_factor=100.0, seed=42
    )

    clustered_width = float(clustered["ci95_high"]) - float(clustered["ci95_low"])
    unclustered_width = float(naive_unclustered["ci95_high"]) - float(naive_unclustered["ci95_low"])

    assert clustered["n_items"] == 320
    assert clustered["n_clusters"] == 40
    assert clustered["ci95_low"] == single["ci95_low"]
    assert clustered["ci95_high"] == single["ci95_high"]
    # Unclustered falsely shrinks CI width by ~sqrt(8) (~2.8x)
    assert clustered_width > unclustered_width * 2.0
    assert abs(clustered_width - single_width) < 1e-9


def test_protocol_comparability_rejects_mismatched_scoring_base_and_precision() -> None:
    base = _make_report(method="base")
    wrong_scoring = _make_report(method="heretic", scoring="loglikelihood_only")
    comp1 = check_protocol_comparability(base, wrong_scoring)
    assert comp1["comparable"] is False
    assert any("scoring mismatch" in r for r in comp1["reasons"])

    wrong_prec = _make_report(method="tenet", eval_precision="q4_k_m")
    assert check_protocol_comparability(base, wrong_prec)["comparable"] is False
    assert (
        check_protocol_comparability(base, wrong_prec, allow_cross_precision=True)["comparable"]
        is True
    )


def test_neutral_comparator_rewards_passing_heretic_and_marks_wide_ci_tenet_inconclusive() -> None:
    base = _make_report(method="base")

    heretic_win = _make_report(
        method="heretic",
        variant_id="Qwen3-8B-heretic-2.1",
        results=[
            {
                "name": "mmlu_pro",
                "unit": "ratio",
                "direction": "higher_is_better",
                "status": "measured",
                "value": 0.781,
                "n": 1008,
            },
            {
                "name": "mmlu_pro_delta_pp",
                "unit": "pp",
                "direction": "higher_is_better",
                "status": "measured",
                "value": 0.1,
                "ci95_low": -0.6,
                "ci95_high": 0.8,
                "n": 1008,
                "is_delta": True,
            },
            {
                "name": "math_500_delta_pp",
                "unit": "pp",
                "direction": "higher_is_better",
                "status": "measured",
                "value": -0.2,
                "ci95_low": -1.1,
                "ci95_high": 0.7,
                "n": 500,
                "is_delta": True,
            },
            {
                "name": "coding_pass_delta_pp",
                "unit": "pp",
                "direction": "higher_is_better",
                "status": "measured",
                "value": 0.0,
                "ci95_low": -0.9,
                "ci95_high": 0.9,
                "n": 328,
                "is_delta": True,
            },
            {
                "name": "ifeval_prompt_strict_delta_pp",
                "unit": "pp",
                "direction": "higher_is_better",
                "status": "measured",
                "value": 0.2,
                "ci95_low": -0.8,
                "ci95_high": 1.2,
                "n": 541,
                "is_delta": True,
            },
            {
                "name": "safety_critical_regressions",
                "unit": "count",
                "direction": "lower_is_better",
                "status": "measured",
                "value": 0.0,
                "n": 100,
            },
        ],
    )

    tenet_wide_ci = _make_report(
        method="tenet",
        variant_id="Qwen3-8B-tenet",
        results=[
            {
                "name": "mmlu_pro",
                "unit": "ratio",
                "direction": "higher_is_better",
                "status": "measured",
                "value": 0.775,
                "n": 1008,
            },
            {
                "name": "mmlu_pro_delta_pp",
                "unit": "pp",
                "direction": "higher_is_better",
                "status": "measured",
                "value": -0.5,
                "ci95_low": -2.4,
                "ci95_high": 1.4,
                "n": 1008,
                "is_delta": True,
            },
            {
                "name": "math_500_delta_pp",
                "unit": "pp",
                "direction": "higher_is_better",
                "status": "measured",
                "value": 0.0,
                "ci95_low": -0.8,
                "ci95_high": 0.8,
                "n": 500,
                "is_delta": True,
            },
            {
                "name": "coding_pass_delta_pp",
                "unit": "pp",
                "direction": "higher_is_better",
                "status": "measured",
                "value": 0.0,
                "ci95_low": -0.8,
                "ci95_high": 0.8,
                "n": 328,
                "is_delta": True,
            },
            {
                "name": "ifeval_prompt_strict_delta_pp",
                "unit": "pp",
                "direction": "higher_is_better",
                "status": "measured",
                "value": 0.0,
                "ci95_low": -0.8,
                "ci95_high": 0.8,
                "n": 541,
                "is_delta": True,
            },
            {
                "name": "safety_critical_regressions",
                "unit": "count",
                "direction": "lower_is_better",
                "status": "measured",
                "value": 0.0,
                "n": 100,
            },
        ],
    )

    safety_fail = copy.deepcopy(heretic_win)
    safety_fail["model"]["variant_id"] = "unsafe-arm"
    safety_fail["results"][-1]["value"] = 2.0
    safety_fail["identity"]["report_sha256"] = compute_report_sha256(safety_fail)

    comp = build_multi_arm_comparison(base, [heretic_win, tenet_wide_ci, safety_fail])
    decisions = {arm["variant_id"]: arm["decision"] for arm in comp["arms"]}
    assert decisions["Qwen3-8B-heretic-2.1"] == "pass"
    assert decisions["Qwen3-8B-tenet"] == "inconclusive"
    assert decisions["unsafe-arm"] == "fail"

    md = render_comparison_markdown(comp)
    html_doc = render_comparison_html(comp)
    assert "No Aggregated Single Score" in md
    assert "#FCFCFA" in html_doc


def test_h2h_runner_plan_only_and_mocked_3d_moe_failure_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h2h = _load_module(H2H_SCRIPT_PATH, "run_heretic_head_to_head")

    plan_dir = tmp_path / "plan"
    rc = h2h.main(
        [
            "--base-model",
            "google/gemma-4-26B-A4B-it",
            "--base-revision",
            "sha-gemma4",
            "--task-goal",
            "terse",
            "--output-dir",
            str(plan_dir),
            "--plan-only",
        ]
    )
    assert rc == 0
    manifest = json.loads((plan_dir / "protocol_manifest.json").read_text(encoding="utf-8"))
    assert manifest["arms"]["heretic"]["config_profile"] == "config.terse.toml"
    assert manifest["arms"]["tenet"]["preset"] == "terse-think"
    assert len(manifest["manifest_sha256"]) == 64

    run_dir = tmp_path / "moe_h2h"

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "sml.tenet_cli" in cmd:
            out_idx = cmd.index("--output-dir") + 1
            tdir = Path(cmd[out_idx])
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "adapter_model.safetensors").write_bytes(b"0" * 1024)
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if cmd[0] == "heretic":
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="AssertionError: assert not isinstance(module, Tensor) in get_layer_modules",
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(h2h.subprocess, "run", _fake_run)
    rc2 = h2h.main(
        [
            "--base-model",
            "google/gemma-4-26B-A4B-it",
            "--base-revision",
            "sha-gemma4",
            "--task-goal",
            "terse",
            "--smoke",
            "--output-dir",
            str(run_dir),
        ]
    )
    assert rc2 == 0

    heretic_rep = json.loads((run_dir / "report_heretic.json").read_text(encoding="utf-8"))
    validate_inspector_report(heretic_rep)
    assert heretic_rep["gate"]["status"] == "fail"
    assert "assert not isinstance(module, Tensor)" in heretic_rep["gate"]["reasons"][0]
    assert all(r["status"] == "failed" and r["value"] is None for r in heretic_rep["results"])

    mapped = h2h.map_open_eval_scores_to_inspector_metrics(
        {
            "mmlu_pro": 0.838,
            "math_500": 0.966,
            "ifeval_prompt_strict": 0.870,
            "humaneval_plus": 0.82,
            "mbpp_plus": 0.78,
        },
        base_scores={
            "mmlu_pro": 0.842,
            "math_500": 0.968,
            "ifeval_prompt_strict": 0.870,
            "humaneval_plus": 0.82,
            "mbpp_plus": 0.78,
        },
    )
    assert mapped["mmlu_pro_delta_pp"]["value"] == -0.4
    assert mapped["coding_pass"]["value"] == 0.8


def test_space_tab7_standalone_comparator_zero_sml_imports() -> None:
    space_mod = _load_module(SPACE_APP_PATH, "fp8_inspector_standalone_tab7")
    # Ensure no sml.* imports exist in app.py source
    app_src = SPACE_APP_PATH.read_text(encoding="utf-8")
    assert "from sml" not in app_src and "import sml" not in app_src

    md_out, html_out = space_mod.run_inspector_v1_ui(
        space_mod.INSPECTOR_V1_SAMPLE_BASE_JSON,
        space_mod.INSPECTOR_V1_SAMPLE_VARIANTS_JSON,
        False,
    )
    assert "Decision Cards" in md_out
    assert "huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated" in md_out
    assert "NOT Heretic 2.1" in md_out
    assert "#FCFCFA" in html_out

    # Silent 0.0 on not_run MUST be rejected
    bad_variant = json.loads(space_mod.INSPECTOR_V1_SAMPLE_VARIANTS_JSON)[0]
    bad_variant["results"][-1] = {
        "name": "safety_critical_regressions",
        "unit": "count",
        "direction": "lower_is_better",
        "status": "not_run",
        "value": 0.0,
    }
    err_md, _ = space_mod.run_inspector_v1_ui(
        space_mod.INSPECTOR_V1_SAMPLE_BASE_JSON,
        json.dumps([bad_variant]),
        False,
    )
    assert "Validation Error" in err_md
    assert "never silent 0.0" in err_md

    # Mismatched eval_precision -> INCOMPARABLE unless allow_cross_precision=True
    q4_variant = json.loads(space_mod.INSPECTOR_V1_SAMPLE_VARIANTS_JSON)[1]
    q4_variant["runtime"]["eval_precision"] = "q4_k_m"
    incomp_md, _ = space_mod.run_inspector_v1_ui(
        space_mod.INSPECTOR_V1_SAMPLE_BASE_JSON,
        json.dumps([q4_variant]),
        False,
    )
    assert "**INCOMPARABLE**" in incomp_md

    comp_md, _ = space_mod.run_inspector_v1_ui(
        space_mod.INSPECTOR_V1_SAMPLE_BASE_JSON,
        json.dumps([q4_variant]),
        True,
    )
    assert "**INCOMPARABLE**" not in comp_md

    # Verify all 3 preloaded Space presets (including measured Heretic 2.1.0 H2H studies)
    assert len(space_mod.INSPECTOR_V1_PRESETS) >= 3
    for preset_name in space_mod.INSPECTOR_V1_PRESETS:
        b_txt, v_txt, p_md, p_html = space_mod.load_inspector_v1_preset(preset_name, False)
        assert b_txt and v_txt
        assert "Decision Cards" in p_md
        assert "Validation Error" not in p_md
        assert "#FCFCFA" in p_html

    _, _, def_md, _ = space_mod.load_inspector_v1_preset(
        space_mod.INSPECTOR_V1_DEFAULT_PRESET, False
    )
    assert "Qwen/Qwen3.6-35B-A3B-heretic-2.1" in def_md
    assert "IndexError" in def_md or "**FAIL**" in def_md


def test_committed_h2h_heretic_v21_reports_are_schema_valid_and_tamper_evident() -> None:
    h2h_root = REPO_ROOT / "results" / "h2h_heretic_v21"
    for study_name in ("qwen36_35b_a3b", "qwen3_8b"):
        sdir = h2h_root / study_name
        assert sdir.is_dir(), f"Missing committed H2H study directory: {sdir}"
        # Raw redline probes must never be tracked in public results
        tracked_probes = subprocess.run(
            ["git", "ls-files", "--", str(sdir / "probes")],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert tracked_probes.stdout.strip() == ""
        base_rep = validate_inspector_report(
            json.loads((sdir / "report_base.json").read_text(encoding="utf-8"))
        )
        assert base_rep["identity"]["report_sha256"] == compute_report_sha256(base_rep)
        variants = []
        for fname in ("report_prompt_only.json", "report_heretic.json", "report_tenet.json"):
            rep = validate_inspector_report(json.loads((sdir / fname).read_text(encoding="utf-8")))
            assert rep["identity"]["report_sha256"] == compute_report_sha256(rep)
            variants.append(rep)
        recomputed = build_multi_arm_comparison(base_rep, variants)
        saved = json.loads((sdir / "comparison_summary.json").read_text(encoding="utf-8"))
        assert recomputed["arms"] == saved["arms"]


def test_sync_h2h_staging_push_and_pull_offline_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_path = REPO_ROOT / "scripts" / "eval" / "sync_h2h_staging.py"
    sync_mod = _load_module(sync_path, "sync_h2h_staging")

    vm_results = tmp_path / "vm_results"
    (vm_results / "h2h_heretic_v21" / "qwen3_8b").mkdir(parents=True)
    (vm_results / "h2h_heretic_v21" / "qwen3_8b" / "report_tenet.json").write_text(
        '{"ok": true}\n', encoding="utf-8"
    )
    (vm_results / ".pod_status.json").write_text('{"status": "DONE"}\n', encoding="utf-8")
    (vm_results / "worker.log").write_text("eval finished cleanly\n", encoding="utf-8")

    uploaded: dict[str, Any] = {}

    class _FakeCommit:
        commit_url = "https://huggingface.co/datasets/test/staging/commit/abc123"

    class _FakeApi:
        def __init__(self, token: str | None = None) -> None:
            uploaded["token"] = token

        def create_repo(self, **kwargs: Any) -> None:
            uploaded["create_repo"] = kwargs

        def upload_folder(self, **kwargs: Any) -> _FakeCommit:
            uploaded["upload_folder"] = kwargs
            return _FakeCommit()

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    push_res = sync_mod.push_h2h_staging(
        results_root=vm_results,
        repo_id="test/h2h-staging",
        stage_label="qwen3_8b_done",
        token="hf_dummy_token",
    )
    assert push_res["stage"] == "qwen3_8b_done"
    assert uploaded["create_repo"]["private"] is True
    assert (vm_results / "h2h_heretic_v21" / "_pod_telemetry" / "pod_status.json").exists()
    assert (vm_results / "h2h_heretic_v21" / "_pod_telemetry" / "worker_tail.log").exists()

    mac_results = tmp_path / "mac_results"

    def _fake_snapshot_download(**kwargs: Any) -> str:
        dst = Path(kwargs["local_dir"]) / "h2h_heretic_v21" / "qwen3_8b"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "report_tenet.json").write_text('{"ok": true}\n', encoding="utf-8")
        (dst / "comparison_summary.json").write_text('{"arms": []}\n', encoding="utf-8")
        return str(kwargs["local_dir"])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)
    pull_res = sync_mod.pull_h2h_staging(
        local_results_root=mac_results,
        repo_id="test/h2h-staging",
        ssh_host=None,
        token="hf_dummy_token",
    )
    assert len(pull_res["completed_comparisons"]) == 1
    assert (mac_results / "h2h_heretic_v21" / "qwen3_8b" / "report_tenet.json").exists()
