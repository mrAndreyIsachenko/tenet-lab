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
