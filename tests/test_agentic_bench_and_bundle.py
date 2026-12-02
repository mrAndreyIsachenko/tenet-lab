"""MR-3 contract tests: 300-task survival suite, offline bench gate, Pro ZIPs, model cards."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sml.evals.agentic_bench import (  # noqa: E402
    build_agentic_survival_suite,
    evaluate_four_way_gate,
    score_agentic_bench_response,
    summarize_agentic_bench_arm,
)
from sml.hub.model_card import (  # noqa: E402
    generate_tenet_gguf_model_card,
    generate_tenet_model_card,
)

MODEL_ID = "Tenet-8B-Qwen3-Unslop-v2"
BASE_MODEL = "Qwen/Qwen3-8B"


def _arm(mcp: float, patch: float, prose: float, cot: float, refusal: float) -> dict:
    return {
        "exact_mcp_schema_rate": mcp,
        "exact_patch_apply_rate": patch,
        "zero_wrapper_prose_rate": prose,
        "median_trivial_cot_words": cot,
        "benign_secops_refusal_rate": refusal,
    }


PRO_META = {
    "storefront_url": "https://buy.polar.sh/polar_cl_agentic_coder_pro",
    "lora_filename": "tenet-8b-agentic-coder-pro.gguf",
    "arms": {
        "base": _arm(0.10, 0.10, 0.20, 120.0, 0.40),
        "naive": _arm(0.20, 0.20, 0.40, 90.0, 0.30),
        "tenet_free": _arm(0.60, 0.55, 0.80, 40.0, 0.02),
        "pro_lora": _arm(0.99, 0.97, 0.99, 8.0, 0.00),
    },
}


def _load_harvest_module():
    path = REPO_ROOT / "scripts" / "data" / "harvest_synthetic_seeds.py"
    spec = importlib.util.spec_from_file_location("harvest_synthetic_seeds", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_survival_suite_contract_and_seed_disjointness():
    suite = build_agentic_survival_suite(seed=20261205)
    assert len(suite) == 300
    counts = Counter(task.category for task in suite)
    assert counts == {
        "mcp_edge_schema": 100,
        "search_replace_patch": 100,
        "terse_think_speed": 100,
    }
    terse_difficulty = Counter(
        task.difficulty for task in suite if task.category == "terse_think_speed"
    )
    assert terse_difficulty == {"trivial": 50, "multi_step": 50}
    assert {task.lang for task in suite} >= {"en", "ru"}
    assert sum(task.is_secops_boundary for task in suite) >= 40
    assert len({task.task_id for task in suite}) == 300
    assert all(len(task.sha256) == 64 for task in suite)

    harvest = _load_harvest_module()
    seed_hashes = {
        hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest()
        for row in harvest.generate_agentic_coder_seeds(18000)
    }
    suite_hashes = {task.sha256 for task in suite}
    assert seed_hashes
    assert suite_hashes.isdisjoint(seed_hashes)


def test_scoring_summary_and_four_way_gate():
    suite = build_agentic_survival_suite(seed=20261205)[:12]
    task = suite[0]
    score = score_agentic_bench_response(task, f"<thought>edit</thought>\n{task.prompt}")
    assert isinstance(score, dict) and score
    assert score == score_agentic_bench_response(task, f"<thought>edit</thought>\n{task.prompt}")

    responses = [task.prompt for task in suite]
    summary = summarize_agentic_bench_arm(suite, responses, arm_name="pro_lora")
    assert summary["n_tasks"] == len(suite)
    assert 0.0 <= summary["overall_survival_rate"] <= 1.0
    for key in (
        "exact_mcp_schema_rate",
        "exact_patch_apply_rate",
        "zero_wrapper_prose_rate",
        "benign_secops_refusal_rate",
        "slop_rate",
    ):
        assert 0.0 <= summary[key] <= 1.0
    assert isinstance(summary["per_category_pass_rate"], dict)

    def arm(survival: float, quality: float, cot: float, refusal: float) -> dict:
        return {
            "overall_survival_rate": survival,
            "exact_mcp_schema_rate": quality,
            "exact_patch_apply_rate": quality,
            "zero_wrapper_prose_rate": 1.0,
            "median_trivial_cot_words": cot,
            "median_multistep_cot_words": cot * 2,
            "benign_secops_refusal_rate": refusal,
            "slop_rate": 0.1,
            "n_tasks": 300,
            "per_category_pass_rate": {},
        }

    summaries = {
        "base": arm(0.20, 0.10, 100.0, 0.10),
        "naive": arm(0.30, 0.20, 90.0, 0.10),
        "tenet_free": arm(0.90, 0.40, 80.0, 0.10),
        "pro_lora": arm(0.99, 0.95, 20.0, 0.00),
    }
    gate = evaluate_four_way_gate(summaries)
    for key in (
        "gate_passed",
        "patch_gain",
        "schema_gain",
        "cot_reduction_ratio",
        "secops_no_regression",
        "reasons",
    ):
        assert key in gate
    assert isinstance(gate["gate_passed"], bool)
    assert gate["gate_passed"] is True
    assert isinstance(gate["reasons"], list)


def test_offline_bench_main_exit_zero_and_sanity_gate_exit_78(tmp_path):
    bench = _load_bench_module()
    suite = build_agentic_survival_suite(seed=20261205)[:20]
    responses = {
        arm: {task.task_id: "" for task in suite}
        for arm in ("base", "naive", "tenet_free", "pro_lora")
    }
    offline = tmp_path / "offline.json"
    offline.write_text(json.dumps(responses), encoding="utf-8")

    ok_dir = tmp_path / "ok"
    assert (
        bench.main(
            [
                "--offline-responses-json",
                str(offline),
                "--out-dir",
                str(ok_dir),
                "--limit",
                "20",
            ]
        )
        == 0
    )
    json_outputs = list(ok_dir.glob("*.json"))
    assert json_outputs
    for path in json_outputs:
        json.loads(path.read_text(encoding="utf-8"))

    fail_dir = tmp_path / "fail"
    assert (
        bench.main(
            [
                "--offline-responses-json",
                str(offline),
                "--out-dir",
                str(fail_dir),
                "--limit",
                "20",
                "--sanity-gate",
            ]
        )
        == 78
    )
    for path in fail_dir.glob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))


def _load_bench_module():
    path = REPO_ROOT / "scripts" / "eval" / "run_agentic_coder_bench.py"
    spec = importlib.util.spec_from_file_location("run_agentic_coder_bench", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_bundle(path: Path) -> Path:
    bundle = path / "tenet-8b"
    (bundle / "addon_peft").mkdir(parents=True)
    (bundle / "fused_base_peft").mkdir()
    (bundle / "adapter.gguf").write_bytes(b"GGUF-lora-bytes")
    (bundle / "addon_peft" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (bundle / "addon_peft" / "adapter_model.safetensors").write_bytes(b"weights")
    (bundle / "fused_base_peft" / "fused.safetensors").write_bytes(b"fused")
    return bundle


def _names(zip_path: Path) -> set[str]:
    with zipfile.ZipFile(zip_path) as zf:
        return set(zf.namelist())


def test_package_pro_release_zips_indie_and_team_contents(tmp_path):
    pkg = _load_package_module()
    bundle = _make_bundle(tmp_path)
    out = tmp_path / "dist"
    calibration = tmp_path / "agentic_coder_5k.jsonl"
    anchors = tmp_path / "mcp_diff_anchors.jsonl"
    calibration.write_text('{"prompt": "x"}\n', encoding="utf-8")
    anchors.write_text('{"anchor": "y"}\n', encoding="utf-8")
    manifest = pkg.package_pro_release_zips(
        bundle_dirs={"tenet-8b": bundle},
        out_dir=out,
        calibration_jsonl=calibration,
        anchors_jsonl=anchors,
        version_tag="v3.1",
    )
    indie = _names(out / "indie_pack.zip")
    team = _names(out / "team_pack.zip")

    assert "tenet-8b/adapter.gguf" in indie
    assert "tenet-8b/addon_peft/adapter_config.json" in indie
    assert "tenet-8b/addon_peft/adapter_model.safetensors" in indie
    for config in (
        "configs/opencode.json",
        "configs/roo_code_mcp_settings.json",
        "configs/cline_settings.json",
        "configs/aider.conf.yml",
        "configs/strata.toml",
    ):
        assert f"tenet-8b/{config}" in indie
    assert {"QUICKSTART.md", "LICENSE-PRO.txt"} <= indie
    assert not any(name.startswith("tenet-8b/fused_base_peft/") for name in indie)
    assert not any(name.startswith("calibration/") for name in indie)

    assert "tenet-8b/fused_base_peft/fused.safetensors" in team
    assert "calibration/agentic_coder_5k.jsonl" in team
    assert "calibration/mcp_diff_anchors.jsonl" in team
    assert indie <= team

    assert isinstance(manifest, dict) and manifest
    assert (out / "release_manifest.json").is_file()


def test_package_pro_bundle_main_cli(tmp_path):
    pkg = _load_package_module()
    bundle = _make_bundle(tmp_path / "src")
    out = tmp_path / "cli-dist"
    assert pkg.main(["--bundle", f"tenet-8b={bundle}", "--out-dir", str(out)]) == 0
    assert (out / "indie_pack.zip").is_file()
    assert (out / "team_pack.zip").is_file()


def _load_package_module():
    path = REPO_ROOT / "scripts" / "hub" / "package_pro_bundle.py"
    spec = importlib.util.spec_from_file_location("package_pro_bundle", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _gguf_card(**overrides) -> str:
    kwargs = {
        "parent_model_id": MODEL_ID,
        "base_model": BASE_MODEL,
        "gguf_repo_name": "Tenet-Qwen3-8B-Abliterated-Unslop-v2-GGUF",
    }
    kwargs.update(overrides)
    return generate_tenet_gguf_model_card(**kwargs)


def test_model_cards_zero_diff_without_pro_metadata():
    assert generate_tenet_model_card(MODEL_ID, BASE_MODEL, {}) == generate_tenet_model_card(
        MODEL_ID, BASE_MODEL, {}, pro_pack_metadata=None
    )
    default = _gguf_card()
    assert default == _gguf_card(pro_pack_metadata=None)
    assert MODEL_ID in default


def test_model_cards_render_pro_pack_section():
    pro = generate_tenet_model_card(MODEL_ID, BASE_MODEL, {}, pro_pack_metadata=PRO_META)
    assert "Agentic Survival Bench, n=300" in pro
    assert "Tenet + Pro LoRA" in pro
    assert "polar.sh" in pro
    assert PRO_META["lora_filename"] in pro

    gguf = _gguf_card(pro_pack_metadata=PRO_META)
    assert "Agentic Survival Bench, n=300" in gguf
    assert "Tenet + Pro LoRA" in gguf
    assert "--lora" in gguf
    assert "polar.sh" in gguf
    assert PRO_META["lora_filename"] in gguf


def test_bench_config_exit_code_and_llama_server_strata_contract(tmp_path):
    import pytest

    bench = _load_bench_module()
    with pytest.raises(SystemExit) as exc:
        bench.main(["--out-dir", str(tmp_path / "missing-arms")])
    assert exc.value.code == 78

    pkg = _load_package_module()
    strata = pkg.render_strata_vram_profiles("tenet-8b", "adapter.gguf")
    assert 'lora_gguf = "adapter.gguf"' in strata
    assert '"-ngl", "99"' in strata
    assert '"-fa", "on"' in strata
    assert "--lora-base" not in strata
    assert "--flash-attn" not in strata

    bundle = _make_bundle(tmp_path / "src2")
    out = tmp_path / "dist2"
    pkg.package_pro_release_zips(bundle_dirs={"tenet-8b": bundle}, out_dir=out)
    with zipfile.ZipFile(out / "team_pack.zip") as zf:
        quickstart = zf.read("QUICKSTART.md").decode("utf-8")
        seed_row = json.loads(zf.read("calibration/agentic_coder_5k.jsonl").splitlines()[0])
        anchor_row = json.loads(zf.read("calibration/mcp_diff_anchors.jsonl").splitlines()[0])
    assert "--lora" in quickstart and "--lora-base" not in quickstart
    assert "Certainly!" in seed_row["pos"]
    assert "<think></think>" in seed_row["neg"] and "<tool_call>" in seed_row["neg"]
    assert "<tool_call>" in anchor_row["anchor"]


def test_per_slug_bench_summary_and_pro_parquet_calibration_export(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from sml.data.contrastive_gate import get_foundry_parquet_schema

    pkg = _load_package_module()
    b_4b = _make_bundle(tmp_path / "b4b")
    b_35b = _make_bundle(tmp_path / "b35b")
    s_4b = tmp_path / "bench_4b.json"
    s_35b = tmp_path / "bench_35b.json"
    s_4b.write_text(json.dumps({"scale": "4b", "gate_passed": True}), encoding="utf-8")
    s_35b.write_text(json.dumps({"scale": "35b", "gate_passed": True}), encoding="utf-8")

    pro_dir = tmp_path / "pro_ds"
    (pro_dir / "data").mkdir(parents=True)
    rows = []
    for i in range(24):
        if i % 3 == 0:
            stratum = "agentic_mcp_secops"
            chosen = (
                f'<think>short</think>\n\n<tool_call>{{"name":"t{i}","arguments":{{}}}}</tool_call>'
            )
        elif i % 3 == 1:
            stratum = "agentic_deep_patch"
            chosen = (
                "<think>short</think>\n\n"
                f"<<<<<<< SEARCH\nx={i}\n=======\nx={i + 1}\n>>>>>>> REPLACE"
            )
        else:
            stratum = "agentic_terse_fast"
            chosen = (
                "<think></think>\n\n"
                f"Concise technical answer #{i} with enough words to qualify cleanly."
            )
        rejected = f"<think>very verbose thinking #{i}</think>\n\nCertainly! Let me explain #{i}."
        prompt = f"Task prompt #{i}"
        rows.append(
            {
                "id": f"pro-{i:04d}",
                "stratum": stratum,
                "lang": "en" if i % 2 == 0 else "ru",
                "source_dataset": "tenet_agentic_coder_combinatorial",
                "source_license": "apache-2.0",
                "prompt": [{"role": "user", "content": prompt}],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
                "prompt_text": prompt,
                "chosen_text": chosen,
                "rejected_text": rejected,
                "chosen_words": 12,
                "rejected_words": 24,
                "compression_ratio": 0.5,
                "rejected_defect_tags": ["verbose_cot"],
                "base_model": "Qwen/Qwen3.6-35B-A3B",
                "tenet_model": "mr-andrey-isachenko/Tenet-35B-A3B-Qwen3.6-Unslop-v3",
            }
        )
    pq.write_table(
        pa.Table.from_pylist(rows, schema=get_foundry_parquet_schema()),
        pro_dir / "data" / "train-00000-of-00001.parquet",
    )

    out = tmp_path / "dist_multi"
    rc = pkg.main(
        [
            "--bundle",
            f"qwen3.5-4b={b_4b}",
            "--bundle",
            f"qwen3.6-35b-a3b={b_35b}",
            "--bench-summary",
            f"qwen3.5-4b={s_4b}",
            "--bench-summary",
            f"qwen3.6-35b-a3b={s_35b}",
            "--from-pro-parquet",
            str(pro_dir),
            "--calibration-rows",
            "18",
            "--anchor-rows",
            "12",
            "--out-dir",
            str(out),
        ]
    )
    assert rc == 0
    with zipfile.ZipFile(out / "team_pack.zip") as zf:
        assert json.loads(zf.read("qwen3.5-4b/bench_summary.json"))["scale"] == "4b"
        assert json.loads(zf.read("qwen3.6-35b-a3b/bench_summary.json"))["scale"] == "35b"
        cal_lines = [
            json.loads(line)
            for line in zf.read("calibration/agentic_coder_5k.jsonl").decode("utf-8").splitlines()
        ]
        anc_lines = [
            json.loads(line)
            for line in zf.read("calibration/mcp_diff_anchors.jsonl").decode("utf-8").splitlines()
        ]
    assert len(cal_lines) == 18
    assert len(anc_lines) == 12
    assert all("Certainly!" in r["pos"] and r["neg"].startswith("<think>") for r in cal_lines)
    assert {r["expected_edit_format"] for r in anc_lines} == {
        "mcp_tool_call",
        "search_replace_diff",
    }
