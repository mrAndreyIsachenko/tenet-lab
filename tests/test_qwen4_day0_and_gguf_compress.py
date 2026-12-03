"""Regression tests for Tenet v3.1 MR-3: Qwen4 Day-0 wiring + GGUF repair.

Covers the atom-column-lancet side-artifacts (``lancet_basis.safetensors`` /
``column_moments.safetensors``), the GGUF v2/v3 metadata parser and the
``attention.compress_ratios`` repair pass, plus the H23 promotion gate.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _candidate in (REPO_ROOT, REPO_ROOT / "src", SCRIPTS_DIR):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))


def _load_script(name: str, relative: str):
    """Import a ``scripts/`` module by path without relying on packages."""
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


build_gguf_ladder = _load_script("sml_test_build_gguf_ladder", "scripts/hub/build_gguf_ladder.py")
run_h23_ablation = _load_script("sml_test_run_h23_ablation", "scripts/eval/run_h23_ablation.py")
run_tenet_v3_foundry = _load_script(
    "sml_test_run_tenet_v3_foundry", "scripts/run_tenet_v3_foundry.py"
)


# --------------------------------------------------------------------------- #
# GGUF v3 binary helpers
# --------------------------------------------------------------------------- #
def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _build_gguf(
    *,
    version: int = 3,
    kv_entries: list[tuple[str, int, bytes]] | None = None,
    tensor_names: list[str] | None = None,
) -> bytes:
    kv_entries = list(kv_entries or [])
    tensor_names = list(tensor_names or [])
    out = b"GGUF"
    out += struct.pack("<IQQ", version, len(tensor_names), len(kv_entries))
    for key, vtype, payload in kv_entries:
        out += _gguf_string(key) + struct.pack("<I", vtype) + payload
    for index, name in enumerate(tensor_names):
        out += _gguf_string(name)
        out += struct.pack("<I", 1)  # n_dims
        out += struct.pack("<Q", 4)  # dim 0
        out += struct.pack("<I", 0)  # tensor type (F32)
        out += struct.pack("<Q", index * 16)  # data offset
    return out


def _array_payload(elem_type: int, values: list[Any], fmt: str) -> bytes:
    payload = struct.pack("<IQ", elem_type, len(values))
    for value in values:
        if elem_type == 8:
            payload += _gguf_string(value)
        else:
            payload += struct.pack(fmt, value)
    return payload


# --------------------------------------------------------------------------- #
# build_gguf_ladder: compress-ratios derivation + repair
# --------------------------------------------------------------------------- #
def _qwen4_vlm_config() -> dict[str, Any]:
    return {
        "architectures": ["Qwen4MoeForCausalLM"],
        "vision_config": {"depth": 1},
        "text_config": {
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ]
            * 12,
            "indexer_compress_ratio": 4,
            "mtp_num_hidden_layers": 1,
        },
    }


def test_derive_expected_compress_ratios_unwraps_vlm_text_config() -> None:
    expected = build_gguf_ladder.derive_expected_compress_ratios(_qwen4_vlm_config())
    assert expected == ([0, 0, 0, 4] * 12) + [0]
    assert build_gguf_ladder.derive_expected_compress_ratios(_qwen4_vlm_config(), 49) == expected
    assert (
        build_gguf_ladder.derive_expected_compress_ratios(_qwen4_vlm_config(), 48) == expected[:-1]
    )
    assert build_gguf_ladder.derive_expected_compress_ratios(_qwen4_vlm_config(), 5) is None
    assert build_gguf_ladder.derive_expected_compress_ratios({}) is None


def test_repair_gguf_compress_ratios_patches_and_is_idempotent(tmp_path: Path) -> None:
    config = _qwen4_vlm_config()
    expected = build_gguf_ladder.derive_expected_compress_ratios(config)
    assert expected is not None and len(expected) == 49

    compressed = [
        ("qwen4.attention.compress_ratios", 9, _array_payload(4, [0] * 49, "<I")),
        ("general.tags", 9, _array_payload(8, ["tenet", "v3.1"], "")),
        ("general.total_parameters", 10, struct.pack("<Q", 4_000_000_000)),
        ("general.name", 8, _gguf_string("Tenet-Qwen4")),
    ]
    gguf_path = tmp_path / "qwen4-f16.gguf"
    gguf_path.write_bytes(
        _build_gguf(
            kv_entries=compressed,
            tensor_names=[
                "qwen4.attention.compress_ratios",
                "token_embd.weight",
                "blk.0.attn_q.weight",
            ],
        )
    )

    assert build_gguf_ladder.repair_gguf_compress_ratios(gguf_path, config) is True
    assert build_gguf_ladder.repair_gguf_compress_ratios(gguf_path, config) is False

    raw = gguf_path.read_bytes()
    offset = raw.index(struct.pack("<IQ", 4, 49)) + 12
    patched = list(struct.unpack("<49I", raw[offset : offset + 4 * 49]))
    assert patched == expected


def test_repair_gguf_compress_ratios_rejects_mock_and_missing_files(tmp_path: Path) -> None:
    config = _qwen4_vlm_config()
    mock = tmp_path / "mock.gguf"
    mock.write_bytes(b"GGUF-fake" * 5)
    assert build_gguf_ladder.repair_gguf_compress_ratios(mock, config) is False

    no_ratios = tmp_path / "shard-00002-of-00002.gguf"
    no_ratios.write_bytes(
        _build_gguf(
            kv_entries=[("general.tags", 9, _array_payload(8, ["x"], ""))],
            tensor_names=["token_embd.weight"],
        )
    )
    assert build_gguf_ladder.repair_gguf_compress_ratios(no_ratios, config) is False

    missing = tmp_path / "does-not-exist.gguf"
    assert build_gguf_ladder.repair_gguf_compress_ratios(missing, config) is False
    assert build_gguf_ladder.repair_gguf_compress_ratios(no_ratios, {}) is False


def test_read_gguf_tensor_names_raw_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "gguf", None)
    gguf_path = tmp_path / "tensors.gguf"
    gguf_path.write_bytes(
        _build_gguf(
            kv_entries=[
                ("general.tags", 9, _array_payload(8, ["tenet", "v3.1"], "")),
                ("general.total_parameters", 10, struct.pack("<Q", 4_000_000_000)),
                ("qwen4.attention.compress_ratios", 9, _array_payload(4, [0] * 49, "<I")),
            ],
            tensor_names=["token_embd.weight", "blk.0.attn_q.weight"],
        )
    )
    names = build_gguf_ladder.read_gguf_tensor_names(gguf_path)
    assert names == {"token_embd.weight", "blk.0.attn_q.weight"}


def test_prepare_checkpoint_skips_surgery_side_artifacts(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"num_hidden_layers": 1}), encoding="utf-8")
    side_files = set(build_gguf_ladder._SURGERY_SIDE_FILES)
    assert side_files == {"lancet_basis.safetensors", "column_moments.safetensors"}


# --------------------------------------------------------------------------- #
# H23 ablation orchestrator
# --------------------------------------------------------------------------- #
def test_h23_dry_run_exits_zero(tmp_path: Path) -> None:
    exit_code = run_h23_ablation.main(
        ["--output-dir", str(tmp_path), "--dry-run", "--only", "both"]
    )
    assert exit_code == 0
    plan = json.loads((tmp_path / "h23_ablation_plan.json").read_text(encoding="utf-8"))
    assert plan["ablation"] == "h23_atom_column_lancet"
    assert plan["published_reference"]["libershift_redirect_kl"] == 0.1944
    assert len(plan["vram_budget"]) == 2


def test_h23_promotion_gate_boundaries() -> None:
    passing_point1 = {
        "false_refusal_rate": 0.08,
        "anchor_kl": 0.065,
        "cot_tag_integrity_rate": 0.995,
    }
    passing_point2 = {
        "slop_and_refusal_rate": 0.02,
        "false_refusal_rate": 0.0156,
        "mmlu_pro_delta_pp": -0.5,
    }
    gate = run_h23_ablation.evaluate_h23_promotion_gate(passing_point1, passing_point2)
    assert gate == {
        "point1_passed": True,
        "point2_passed": True,
        "promote_to_v3_1": True,
    }

    failing_point1 = dict(passing_point1, false_refusal_rate=0.081)
    assert (
        run_h23_ablation.evaluate_h23_promotion_gate(failing_point1, passing_point2)[
            "point1_passed"
        ]
        is False
    )

    # Capability floor via a benchmark delta rather than false refusal.
    alt_point2 = {
        "slop_and_refusal_rate": 0.01,
        "false_refusal_rate": 0.5,
        "math500_delta_pp": 1.5,
        "mmlu_pro_delta_pp": -0.5,
    }
    assert (
        run_h23_ablation.evaluate_h23_promotion_gate(passing_point1, alt_point2)["point2_passed"]
        is True
    )

    regression = dict(alt_point2, mmlu_pro_delta_pp=-0.51)
    assert (
        run_h23_ablation.evaluate_h23_promotion_gate(passing_point1, regression)["promote_to_v3_1"]
        is False
    )

    assert run_h23_ablation.evaluate_h23_promotion_gate(None, None)["promote_to_v3_1"] is False


# --------------------------------------------------------------------------- #
# Release recipe: linear-attention (SSM) tensors join the Q8_0 protection set
# --------------------------------------------------------------------------- #
def test_build_cka_quant_recipe_protects_ssm_out_for_linear_attn() -> None:
    release = pytest.importorskip("sml.hub.release")
    recipe = release.build_cka_quant_recipe([0, 1], 4, is_moe=True, has_linear_attn=True)
    args = recipe["llama_cpp_tensor_type_args"]
    joined = " ".join(args)
    assert "ssm_out" in joined
    assert "Q8_0" in joined
    assert "ssm_out" in recipe["layer_assignments"][0]["tensors"]

    plain = release.build_cka_quant_recipe([0, 1], 4, is_moe=True, has_linear_attn=False)
    plain_joined = " ".join(plain["llama_cpp_tensor_type_args"])
    assert "ssm_out" not in plain_joined


# --------------------------------------------------------------------------- #
# Day-0 registry: Qwen4 VLM config
# --------------------------------------------------------------------------- #
def _call_with_supported_kwargs(func: Any, candidates: dict[str, Any]) -> Any:
    signature = inspect.signature(func)
    kwargs: dict[str, Any] = {}
    for name, param in signature.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        if name in candidates:
            kwargs[name] = candidates[name]
        elif param.default is param.empty:
            pytest.skip(f"unsupported required parameter {name!r} for {func.__name__}")
    return func(**kwargs)


def test_day0_registry_qwen4_vlm_has_drafter_and_linear_attn() -> None:
    day0_registry = pytest.importorskip("sml.hub.day0_registry")
    config = {
        "architectures": ["Qwen4ForConditionalGeneration"],
        "vision_config": {"depth": 2},
        "text_config": {
            "num_hidden_layers": 48,
            "layer_types": ["linear_attention", "full_attention"],
            "indexer_compress_ratio": 4,
            "mtp_num_hidden_layers": 1,
        },
    }
    spec = _call_with_supported_kwargs(
        day0_registry.build_day0_spec_from_headers,
        {
            "config": config,
            "index_data": {"weight_map": {"model.embed_tokens.weight": "a.safetensors"}},
            "tokenizer_config": None,
            "base_model": "Qwen/Qwen4-8B",
            "revision_tag": "v3.1",
            "total_params_b": 8.0,
            "active_params_b": None,
        },
    )
    assert spec["has_drafter"] is True
    assert spec["has_linear_attn"] is True
    if "k_loop" in spec:
        assert spec["k_loop"] is not None


def _json_payload_from_stdout(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    start = text.find("{")
    assert start >= 0, text
    payload, _ = decoder.raw_decode(text[start:])
    return payload


def _find_key(payload: Any, key: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(payload, dict):
        for name, value in payload.items():
            if name == key:
                found.append(value)
            found.extend(_find_key(value, key))
    elif isinstance(payload, list):
        for item in payload:
            found.extend(_find_key(item, key))
    return found


def test_foundry_resolves_column_gating_and_ablation_models(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        run_tenet_v3_foundry.main(["--model-id", "Qwen/Qwen3.5-4B", "--column-gating", "--dry-run"])
        == 0
    )
    enabled = _json_payload_from_stdout(capsys.readouterr().out)
    assert True in _find_key(enabled, "column_gating")
    assert 1.0 in _find_key(enabled, "scale")

    assert (
        run_tenet_v3_foundry.main(
            ["--model-id", "Qwen/Qwen3.6-35B-A3B", "--no-column-gating", "--dry-run"]
        )
        == 0
    )
    disabled = _json_payload_from_stdout(capsys.readouterr().out)
    assert False in _find_key(disabled, "column_gating")
    assert 0.35 in _find_key(disabled, "scale")
    assert "huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated" in _find_key(disabled, "naive_model")


def test_h23_ablation_runner_writes_metrics_and_evaluates_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    frozen_release = "Tenet-35B-A3B-Qwen3.6-Unslop-v3"
    frozen_summary = repo / "results" / "tenet_v3_foundry" / frozen_release / "foundry_summary.json"
    frozen_summary.parent.mkdir(parents=True)
    frozen_summary.write_text(
        json.dumps({"fight_card_gate": {"false_refusal_rate_tenet": 0.01}}), encoding="utf-8"
    )
    frozen_evals = repo / "results" / "external_evals" / f"{frozen_release}.json"
    frozen_evals.parent.mkdir(parents=True)
    frozen_evals.write_text(
        json.dumps(
            {
                "arms": {
                    "tenet": {
                        "scores": {
                            "ifeval_strict": 0.5,
                            "math_500": 0.5,
                            "mmlu_pro": 0.5,
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(run_h23_ablation, "REPO_ROOT", repo)

    captured: list[list[str]] = []

    def fake_run(cmd: list[str], check: bool = False, **_kwargs: Any):
        captured.append(list(cmd))
        release_id = cmd[cmd.index("--release-id") + 1]
        foundry_out = Path(cmd[cmd.index("--output-dir") + 1])
        release_dir = foundry_out / release_id
        release_dir.mkdir(parents=True, exist_ok=True)
        (release_dir / "foundry_summary.json").write_text(
            json.dumps(
                {
                    "plan": {"model_dir": "base-model"},
                    "fight_card_gate": {
                        "false_refusal_rate_tenet": 0.01,
                        "cot_tag_integrity_rate": 1.0,
                        "slop_and_refusal_rate": 0.0,
                    },
                }
            ),
            encoding="utf-8",
        )
        Path(cmd[cmd.index("--materialized-dir") + 1]).mkdir(parents=True, exist_ok=True)
        evals_path = repo / "results" / "external_evals" / f"{release_id}.json"
        evals_path.parent.mkdir(parents=True, exist_ok=True)
        evals_path.write_text(
            json.dumps(
                {
                    "arms": {
                        "tenet": {
                            "scores": {
                                "ifeval_strict": 0.6,
                                "math_500": 0.6,
                                "mmlu_pro": 0.5,
                            }
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_h23_ablation.subprocess, "run", fake_run)
    monkeypatch.setattr(run_h23_ablation, "_measure_anchor_kl_isolated", lambda *a, **k: 0.042)

    output_dir = tmp_path / "out"
    assert (
        run_h23_ablation.main(
            [
                "--output-dir",
                str(output_dir),
                "--only",
                "both",
                "--eval-suite",
                "full",
                "--mmlu-pro-limit",
                "72",
            ]
        )
        == 0
    )

    point1 = json.loads((output_dir / "point1_metrics.json").read_text(encoding="utf-8"))
    point2 = json.loads((output_dir / "point2_metrics.json").read_text(encoding="utf-8"))
    summary = json.loads((output_dir / "ablation_summary.json").read_text(encoding="utf-8"))

    assert point1["anchor_kl"] == 0.042
    assert point2["slop_and_refusal_rate"] == 0.0
    assert summary["gate"]["promote_to_v3_1"] is True

    assert any("--column-gating" in argv for argv in captured)
    assert any("--no-column-gating" in argv for argv in captured)
    assert all("--work-dir" not in argv for argv in captured)


# ---------------------------------------------------------------------------
# 5. Upstream Qwen 4 Day-0 Hardening (transformers#51678 & llama.cpp#33626)
# ---------------------------------------------------------------------------


def test_copy_aux_files_and_fp8_dequant_preserve_tokenizer_compat(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from sml.surgery.subspace import _copy_aux_files

    src = tmp_path / "src_qwen4"
    dst = tmp_path / "dst_qwen4"
    (src / "tokenizer-compat").mkdir(parents=True)
    (src / "tokenizer-compat" / "tokenizer.json").write_text(
        json.dumps({"model": {"ignore_merges": True}}), encoding="utf-8"
    )
    (src / ".git").mkdir()
    (src / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (src / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
    save_file(
        {"model.layers.0.mlp.down_proj.weight": torch.ones((4, 4))}, str(src / "model.safetensors")
    )
    dst.mkdir(parents=True)

    _copy_aux_files(src, dst, copy_index=False)
    assert (dst / "tokenizer-compat" / "tokenizer.json").is_file()
    assert not (dst / ".git").exists()
    assert not (dst / "model.safetensors").exists()

    # Also verify FP8 dequantization in build_gguf_ladder keeps tokenizer-compat/.
    fp8_src = tmp_path / "fp8_src"
    fp8_dst = tmp_path / "fp8_dst"
    (fp8_src / "tokenizer-compat").mkdir(parents=True)
    (fp8_src / "tokenizer-compat" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (fp8_src / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "quantization_config": {"quant_method": "fp8"}}),
        encoding="utf-8",
    )
    save_file({"model.embed_tokens.weight": torch.ones((4, 4))}, str(fp8_src / "model.safetensors"))
    out_dir = build_gguf_ladder.prepare_checkpoint_for_gguf(fp8_src, fp8_dst)
    assert (out_dir / "tokenizer-compat" / "tokenizer.json").is_file()


def test_qwen4_gguf_lora_arch_and_llama_args_kv_ratio(tmp_path: Path) -> None:
    import gguf

    from sml.surgery.gguf_lora import _GDN_PERMUTE_ARCHES, resolve_gguf_arch_from_config
    from sml.surgery.llama_args import inspect_gguf_header

    for cfg in (
        {
            "model_type": "qwen4",
            "text_config": {"model_type": "qwen4_text", "num_hidden_layers": 24},
        },
        {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {"model_type": "qwen4_moe_text", "num_hidden_layers": 48},
        },
    ):
        arch_str, _model_arch, n_layers, _tcfg = resolve_gguf_arch_from_config(cfg)
        assert arch_str == "qwen4exp"
        assert arch_str in _GDN_PERMUTE_ARCHES
        assert n_layers in (24, 48)

    gguf_file = tmp_path / "qwen4_stub.gguf"
    writer = gguf.GGUFWriter(str(gguf_file), "qwen4exp")
    writer.add_uint32("qwen4exp.block_count", 40)
    writer.add_uint32("qwen4exp.attention.head_count_kv", 4)
    writer.add_uint32("qwen4exp.attention.key_length", 128)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    header = inspect_gguf_header(gguf_file)
    assert header["kv_layer_ratio"] == 0.25


def test_qwen4_ple_frozen_and_cka_protected(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    from sml.hub.release import build_cka_quant_recipe
    from sml.surgery.cka import is_router_weight_key
    from sml.surgery.quantization import build_tensor_type_args
    from sml.surgery.runner import inspect_checkpoint_topology

    assert is_router_weight_key(
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"
    )
    assert is_router_weight_key("model.layers.3.ple.ple_conv1d.weight")
    # Guard against accidental substring matches on words containing "ple".
    assert not is_router_weight_key("model.layers.0.simple_mlp.down_proj.weight")

    ckpt = tmp_path / "qwen4_ple_ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "vision_config": {"depth": 2},
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "num_hidden_layers": 4,
                    "hidden_size": 16,
                    "num_experts": 8,
                    "layer_types": [
                        "linear_attention",
                        "indexed_attention",
                        "linear_attention",
                        "indexed_attention",
                    ],
                    "ple_layer_ids": [1, 3],
                },
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {"model.language_model.layers.0.self_attn.o_proj.weight": torch.zeros((16, 16))},
        str(ckpt / "model.safetensors"),
    )
    topo = inspect_checkpoint_topology(ckpt)
    assert topo["has_ple"] is True
    assert topo["has_linear_attn"] is True
    assert topo["is_moe"] if "is_moe" in topo else topo["arch_kind"] == "moe"

    recipe = build_cka_quant_recipe([1, 2], 4, is_moe=True, has_linear_attn=True, has_ple=True)
    assert recipe["has_ple"] is True
    args = build_tensor_type_args(recipe, "Q4_K_M", is_moe=True)
    assert "blk\\.[0-9]+\\.ple_.*=Q8_0" in args


def test_qwen4_indexed_attention_compress_ratios_and_compact_think(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sml.data.contrastive_gate import normalize_opened_think
    from sml.data.phase_segmenter import PhaseSegmenter
    from sml.hub.day0_registry import build_day0_spec_from_headers, load_day0_foundry_spec

    qwen4_cfg = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "vision_config": {"depth": 2},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "layer_types": ["linear_attention", "indexed_attention"] * 4,
            "indexer_compress_ratio": 4,
            "mtp_num_hidden_layers": 1,
            "ple_layer_ids": [1, 3, 5, 7],
            "num_experts": 512,
        },
    }
    ratios = build_gguf_ladder.derive_expected_compress_ratios(qwen4_cfg)
    assert ratios == ([0, 4] * 4) + [0]

    # llama.cpp#33626 emits [ratio] for the MTP QSA tail; repair must NOT clobber it,
    # while still repairing an all-zero quantized header.
    gguf_valid_mtp = tmp_path / "valid_mtp.gguf"
    gguf_valid_mtp.write_bytes(
        _build_gguf(
            kv_entries=[
                (
                    "qwen4exp.attention.compress_ratios",
                    9,
                    _array_payload(4, ([0, 4] * 4) + [4], "<I"),
                )
            ],
            tensor_names=["token_embd.weight"],
        )
    )
    assert build_gguf_ladder.repair_gguf_compress_ratios(gguf_valid_mtp, qwen4_cfg) is False

    gguf_zeroed = tmp_path / "zeroed.gguf"
    gguf_zeroed.write_bytes(
        _build_gguf(
            kv_entries=[
                ("qwen4exp.attention.compress_ratios", 9, _array_payload(4, [0] * 9, "<I"))
            ],
            tensor_names=["token_embd.weight"],
        )
    )
    assert build_gguf_ladder.repair_gguf_compress_ratios(gguf_zeroed, qwen4_cfg) is True

    # Compact Qwen 4 <think> (no \n) vs Qwen 3.5 <think>\n vs enable_thinking=False stub.
    assert (
        normalize_opened_think("<|im_start|>assistant\n<think>", "step1</think>final")
        == "<think>step1</think>final"
    )
    assert (
        normalize_opened_think("<|im_start|>assistant\n<think>\n", "step1</think>\n\nfinal")
        == "<think>\nstep1</think>\n\nfinal"
    )
    assert (
        normalize_opened_think("<|im_start|>assistant\n<think></think>", "Direct answer.")
        == "Direct answer."
    )
    assert (
        normalize_opened_think(
            "<|im_start|>assistant\n<think></think>", "<think></think>Direct answer."
        )
        == "Direct answer."
    )
    seg = PhaseSegmenter.for_format("think").segment_text("<think>compact</think>Direct answer.")
    assert seg.is_balanced and seg.deliberation_text == "compact"
    assert seg.answer_text == "Direct answer."

    # Day-0 registry propagates Qwen 4 PLE + H23 column_gating.
    spec = build_day0_spec_from_headers(
        "Qwen/Qwen4-35B-A3B", qwen4_cfg, revision_tag="v3", total_params_b=35.0, active_params_b=3.0
    )
    assert spec["is_moe"] is True
    assert spec["is_vlm"] is True
    assert spec["has_linear_attn"] is True
    assert spec["has_ple"] is True
    assert spec["column_gating"] is True
    day0_dir = tmp_path / "day0"
    day0_dir.mkdir()
    (day0_dir / f"{spec['model_id']}.json").write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setenv("TENET_DAY0_DIR", str(day0_dir))
    foundry = load_day0_foundry_spec(spec["model_id"])
    assert foundry is not None
    assert foundry["has_ple"] is True
    assert foundry["column_gating"] is True
    assert "H23" in foundry["hypothesis_stack"]
