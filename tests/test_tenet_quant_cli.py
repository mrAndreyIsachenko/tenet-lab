"""Unit tests for ``tenet quant`` CLI and ``sml.quant_cli`` (GGUF & Strata-MLX)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from sml import tenet_cli
from sml.quant_cli import (
    MLX_MANIFEST_SCHEMA,
    build_mlx_quant_manifest,
    build_quant_plan,
    build_strata_quant_predicate,
    execute_quant_plan,
    parse_strata_config,
    predicate_from_mlx_manifest,
)


class _FakeWeight:
    def __init__(self, tail: int = 256) -> None:
        self.shape = (tail, tail)


class _FakeQuantModule:
    def __init__(self, tail: int = 256) -> None:
        self.weight = _FakeWeight(tail)

    def to_quantized(self, *args: Any, **kwargs: Any) -> Any:
        return self


def _write_qwen4_tenet_bundle(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "vision_config": {"depth": 2},
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "num_hidden_layers": 8,
                    "hidden_size": 256,
                    "num_experts": 16,
                    "layer_types": ["linear_attention", "indexed_attention"] * 4,
                    "ple_layer_ids": [1, 3],
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "cka_quant_recipe.json").write_text(
        json.dumps(
            {
                "default_quant": "Q4_K_M",
                "num_hidden_layers": 8,
                "selected_layers": [2, 3, 4],
                "boundary_layers": [0, 7],
                "q8_0_layers": [0, 2, 7],
                "q6_k_layers": [3, 4],
                "is_moe": True,
                "has_ple": True,
                "protected_tensors": {
                    "llama_cpp": ["attn_output", "ssm_out", "ffn_down"],
                },
            }
        ),
        encoding="utf-8",
    )
    (root / "strata.toml").write_text(
        '[model]\nmodel_id = "Tenet-Qwen4-35B-A3B"\narch_kind = "moe"\n\n'
        '[tiers.vram_hot]\nexperts = ["layer_2.expert_0", "layer_5.expert_1"]\n',
        encoding="utf-8",
    )
    return root


def test_parse_strata_schemas_and_ple_predicate_freeze(tmp_path: Path) -> None:
    schema_a = tmp_path / "schema_a.toml"
    schema_a.write_text(
        '[model]\narch_kind = "moe"\n'
        '[tiers.vram_hot]\nexperts = ["layer_1.expert_0", "layer_4.expert_2"]\n',
        encoding="utf-8",
    )
    parsed_a = parse_strata_config(schema_a)
    assert parsed_a["is_moe"] is True
    assert parsed_a["edited_layers"] == [1, 4]

    schema_b = parse_strata_config({"strata": {"edited_layers": [2, 6], "router_bits": 8}})
    assert schema_b["edited_layers"] == [2, 6]
    assert schema_b["router_bits"] == 8

    pred = build_strata_quant_predicate(
        {"q8_0_layers": [0, 2], "q6_k_layers": [3], "has_ple": True},
        schema_a,
        is_moe=True,
    )
    mod = _FakeQuantModule(256)
    # Qwen 4 PLE, vision, HC, Engram, and default MoE router paths must freeze (False).
    for frozen_path in (
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding",
        "model.layers.2.ple.ple_conv1d",
        "model.vision_tower.blocks.0.attn.q_proj",
        "model.layers.0.hc.attn_down",
        "model.layers.2.mlp.gate",
    ):
        assert pred(frozen_path, mod) is False

    # Q8 surgical non-routed vs cold expert on Q8 layer vs Q6 layer vs default 4-bit.
    assert pred("model.layers.2.linear_attn.out_proj", mod) == {
        "group_size": 64,
        "bits": 8,
        "mode": "affine",
    }
    assert pred("model.layers.2.mlp.experts.down_proj", mod) == {
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
    }
    assert pred("model.layers.4.self_attn.q_proj", mod) == {
        "group_size": 64,
        "bits": 6,
        "mode": "affine",
    }
    # Tail dim not divisible by group_size returns False safely.
    assert pred("model.layers.6.self_attn.q_proj", _FakeQuantModule(50)) is False


def test_tenet_quant_cli_gguf_and_mlx_manifest_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt = _write_qwen4_tenet_bundle(tmp_path / "Qwen4-Tenet")
    manifest_file = tmp_path / "strata_mlx.json"

    # 1. GGUF --json + manifest export
    rc = tenet_cli.main(
        [
            "quant",
            str(ckpt),
            "--backend",
            "gguf",
            "--target-quant",
            "Q4_K_M",
            "--export-manifest",
            str(manifest_file),
            "--json",
        ]
    )
    assert rc == 0
    gguf_payload = json.loads(capsys.readouterr().out)
    assert gguf_payload["backend"] == "gguf"
    assert gguf_payload["is_moe"] is True
    assert gguf_payload["is_vlm"] is True
    assert gguf_payload["has_ple"] is True
    assert "ffn_gate_inp\\.weight=F16" in gguf_payload["tensor_type_args"]
    assert "blk\\.[0-9]+\\.ple_.*=Q8_0" in gguf_payload["tensor_type_args"]
    assert "blk\\.2\\.ssm_out\\.weight=Q8_0" in gguf_payload["tensor_type_args"]
    assert manifest_file.is_file()

    # 2. GGUF --raw-args
    rc_raw = tenet_cli.main(["quant", str(ckpt), "--raw-args"])
    assert rc_raw == 0
    raw_lines = capsys.readouterr().out.strip().splitlines()
    assert raw_lines[0] == "--tensor-type"

    # 3. MLX --json and manifest -> predicate roundtrip
    rc_mlx = tenet_cli.main(["quant", str(ckpt), "--backend", "mlx", "--bits", "4", "--json"])
    assert rc_mlx == 0
    mlx_payload = json.loads(capsys.readouterr().out)
    assert mlx_payload["mlx_manifest"]["schema"] == MLX_MANIFEST_SCHEMA
    assert mlx_payload["mlx_manifest"]["bits"] == 4
    assert isinstance(mlx_payload["mlx_manifest"]["rules"], list)
    assert any(
        r.get("pattern") == "*.ple.*" and r.get("quantize") is False
        for r in mlx_payload["mlx_manifest"]["rules"]
    )
    assert 5 in mlx_payload["mlx_manifest"]["q6_layers"]

    rebuilt_pred = predicate_from_mlx_manifest(manifest_file)
    mod = _FakeQuantModule(256)
    assert rebuilt_pred("model.layers.0.ple.ple_key", mod) is False
    assert rebuilt_pred("model.layers.2.self_attn.o_proj", mod)["bits"] == 8
    assert rebuilt_pred("model.layers.5.self_attn.q_proj", mod)["bits"] == 6


def test_tenet_quant_synthesizes_from_raw_hf_config_and_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_ckpt = tmp_path / "Raw-Qwen4"
    raw_ckpt.mkdir()
    (raw_ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4",
                "architectures": ["Qwen4ForCausalLM"],
                "num_hidden_layers": 8,
                "layer_types": ["linear_attention", "indexed_attention"] * 4,
            }
        ),
        encoding="utf-8",
    )
    in_gguf = raw_ckpt / "Raw-Qwen4-F16.gguf"
    in_gguf.write_bytes(b"GGUF")

    argv_log = tmp_path / "argv_log.txt"
    recorder_bin = tmp_path / "record_quantize"
    recorder_bin.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > '{argv_log}'\n",
        encoding="utf-8",
    )
    recorder_bin.chmod(0o755)
    plan = build_quant_plan(
        raw_ckpt,
        backend="gguf",
        target_quant="Q4_K_M",
        quantize_bin=str(recorder_bin),
    )
    assert any("ssm_out" in a for a in plan.tensor_type_args)
    assert r"ssm_beta_alpha\.weight=Q8_0" in plan.tensor_type_args
    assert (
        r"(blk\.[0-9]+\.hc_(attn|ffn)_(up|down_inject)|output_hc_(up|down))\.weight=Q8_0"
        in plan.tensor_type_args
    )
    execute_quant_plan(plan)
    recorded_argv = argv_log.read_text(encoding="utf-8").splitlines()
    assert recorded_argv[-1] == "Q4_K_M"

    # Stub mlx_lm.convert for in-process --backend mlx execution.
    mlx_calls: list[dict[str, Any]] = []
    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_mlx_lm.convert = lambda ckpt, out, **kw: mlx_calls.append({"ckpt": ckpt, "out": out, **kw})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)

    mlx_plan = build_quant_plan(raw_ckpt, backend="mlx", bits=4, output_path=tmp_path / "mlx_out")
    execute_quant_plan(mlx_plan)
    assert len(mlx_calls) == 1
    assert callable(mlx_calls[0]["quant_predicate"])
    manifest = build_mlx_quant_manifest({"q8_0_layers": [0, 7]}, {"router_bits": 8}, default_bits=4)
    assert manifest["router_bits"] == 8


def _gguf_reader(*tensors: Any) -> Any:
    return types.SimpleNamespace(fields={}, tensors=list(tensors))


def _gguf_tensor(
    name: str,
    *,
    tensor_type: int,
    shape: list[int],
    n_elements: int,
    n_bytes: int,
) -> Any:
    return types.SimpleNamespace(
        name=name,
        tensor_type=tensor_type,
        shape=shape,
        n_elements=n_elements,
        n_bytes=n_bytes,
    )


def test_inspect_hybrid_arch_findings() -> None:
    from sml.inspect_cli import _collect_hybrid_arch_findings

    def codes(findings: list[dict[str, str]]) -> set[str]:
        return {f["code"] for f in findings}

    ssm_q4 = _gguf_tensor(
        "blk.0.ssm_beta_alpha.weight",
        tensor_type=12,
        shape=[2048, 64],
        n_elements=131072,
        n_bytes=73728,
    )
    ssm_q8 = _gguf_tensor(
        "blk.0.ssm_beta_alpha.weight",
        tensor_type=8,
        shape=[2048, 64],
        n_elements=131072,
        n_bytes=139264,
    )
    assert "linear_ssm_gates_sub_q8" in codes(
        _collect_hybrid_arch_findings(_gguf_reader(ssm_q4), "qwen4", backbone_bpw=4.93)
    )
    assert "linear_ssm_gates_sub_q8" not in codes(
        _collect_hybrid_arch_findings(_gguf_reader(ssm_q8), "qwen4", backbone_bpw=4.93)
    )

    hc_tensors = (
        _gguf_tensor(
            "blk.0.hc_attn_up.weight",
            tensor_type=12,
            shape=[256, 8192],
            n_elements=2097152,
            n_bytes=1179648,
        ),
        _gguf_tensor(
            "output_hc_down.weight",
            tensor_type=12,
            shape=[256, 8192],
            n_elements=2097152,
            n_bytes=1179648,
        ),
        _gguf_tensor(
            "output_hc_norm.weight",
            tensor_type=0,
            shape=[8192],
            n_elements=8192,
            n_bytes=32768,
        ),
    )
    assert "hyper_connections_sub_q8" in codes(
        _collect_hybrid_arch_findings(_gguf_reader(*hc_tensors), "qwen4", backbone_bpw=4.93)
    )
    assert "hyper_connections_sub_q8" not in codes(
        _collect_hybrid_arch_findings(_gguf_reader(*hc_tensors), "qwen4", backbone_bpw=3.60)
    )

    emb_iq4 = _gguf_tensor(
        "token_embd.weight",
        tensor_type=20,
        shape=[4096, 151936],
        n_elements=622329856,
        n_bytes=350060544,
    )
    emb_q8 = _gguf_tensor(
        "token_embd.weight",
        tensor_type=8,
        shape=[4096, 151936],
        n_elements=622329856,
        n_bytes=661225472,
    )
    assert "token_embd_low_bpw" in codes(
        _collect_hybrid_arch_findings(
            _gguf_reader(emb_iq4),
            "qwen4",
            backbone_bpw=5.51,
            resolved_file="UD-Q4_K_XL.gguf",
        )
    )
    assert "token_embd_low_bpw" not in codes(
        _collect_hybrid_arch_findings(
            _gguf_reader(emb_iq4),
            "qwen4",
            backbone_bpw=4.93,
            resolved_file="Q4_K_M.gguf",
        )
    )
    assert "token_embd_low_bpw" not in codes(
        _collect_hybrid_arch_findings(
            _gguf_reader(emb_iq4),
            "qwen4",
            backbone_bpw=3.60,
            resolved_file="UD-Q2_K_XL.gguf",
        )
    )
    assert "token_embd_low_bpw" not in codes(
        _collect_hybrid_arch_findings(
            _gguf_reader(emb_q8),
            "qwen4",
            backbone_bpw=5.51,
            resolved_file="UD-Q4_K_XL.gguf",
        )
    )


def test_quant_plan_and_real_llama_quantize_execution_from_gguf(tmp_path: Path) -> None:
    import shutil

    import gguf
    import numpy as np

    from sml.inspect_cli import inspect_gguf_target
    from sml.quant_cli import build_quant_plan, execute_quant_plan

    src_gguf = tmp_path / "MiniLlama-BF16.gguf"
    writer = gguf.GGUFWriter(str(src_gguf), arch="llama")
    writer.add_block_count(1)
    writer.add_context_length(128)
    writer.add_embedding_length(64)
    writer.add_feed_forward_length(128)
    writer.add_head_count(2)
    writer.add_head_count_kv(2)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_tensor(
        "token_embd.weight",
        np.linspace(-0.5, 0.5, 128 * 64, dtype=np.float32).reshape(128, 64),
    )
    writer.add_tensor("blk.0.attn_norm.weight", np.ones((64,), dtype=np.float32))
    for attn_name in ("attn_q", "attn_k", "attn_v", "attn_output"):
        writer.add_tensor(
            f"blk.0.{attn_name}.weight",
            np.linspace(-0.2, 0.2, 64 * 64, dtype=np.float32).reshape(64, 64),
        )
    writer.add_tensor("blk.0.ffn_norm.weight", np.ones((64,), dtype=np.float32))
    for ffn_name, shape in (
        ("ffn_gate", (128, 64)),
        ("ffn_up", (128, 64)),
        ("ffn_down", (64, 128)),
    ):
        writer.add_tensor(
            f"blk.0.{ffn_name}.weight",
            np.linspace(-0.2, 0.2, shape[0] * shape[1], dtype=np.float32).reshape(shape),
        )
    writer.add_tensor("output_norm.weight", np.ones((64,), dtype=np.float32))
    writer.add_tensor(
        "output.weight",
        np.linspace(-0.5, 0.5, 128 * 64, dtype=np.float32).reshape(128, 64),
    )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    qbin = shutil.which("llama-quantize") or "/opt/homebrew/bin/llama-quantize"
    plan = build_quant_plan(
        src_gguf,
        backend="gguf",
        target_quant="Q4_K_M",
        quantize_bin=qbin,
        loop_safe=True,
    )
    assert plan.argv[-3] == str(src_gguf)
    assert plan.output_path == tmp_path / "MiniLlama-Q4_K_M.gguf"
    assert r"ssm_alpha\.weight=Q8_0" in plan.tensor_type_args
    assert r"loop_.*\.weight=Q8_0" in plan.tensor_type_args

    if Path(qbin).is_file():
        execute_quant_plan(plan)
        assert plan.output_path.is_file() and plan.output_path.stat().st_size > 0
        insp = inspect_gguf_target(plan.output_path)
        assert insp["architecture"] == "llama"
        assert insp["overall_bpw"] < 16.0

        dory_gguf = tmp_path / "MiniDory2-BF16.gguf"
        dw = gguf.GGUFWriter(str(dory_gguf), arch="dory2")
        dw.add_block_count(2)
        dw.add_context_length(128)
        dw.add_embedding_length(64)
        dw.add_feed_forward_length(128)
        dw.add_head_count(2)
        dw.add_tensor("blk.0.ffn_down.weight", np.ones((64, 128), dtype=np.float32))
        dw.write_header_to_file()
        dw.write_kv_data_to_file()
        dw.write_tensors_to_file()
        dw.close()

        dory_plan = build_quant_plan(
            dory_gguf,
            backend="gguf",
            target_quant="Q4_K_M",
            quantize_bin=qbin,
            loop_safe=True,
        )
        assert r"ssm_beta_alpha\.weight=Q8_0" in dory_plan.tensor_type_args
        try:
            execute_quant_plan(dory_plan)
        except RuntimeError as exc:
            assert "--quantize-bin" in str(exc)
        else:
            assert dory_plan.output_path.is_file()
