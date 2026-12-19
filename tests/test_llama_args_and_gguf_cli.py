"""Tests for ``tenet llama-args`` Strata VRAM planner and ``--lora-format gguf``."""

from __future__ import annotations

import json
import re
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from sml import tenet_cli
from sml.hub.strata_bundle import build_strata_tier_profile, render_strata_toml
from sml.surgery import runner
from sml.surgery.llama_args import (
    build_llama_offload_plan,
    inspect_gguf_header,
    parse_strata_file,
)


def _write_packed_moe_gguf(path: Path, num_layers: int = 4) -> Path:
    writer = gguf.GGUFWriter(str(path), "qwen3moe")
    writer.add_uint32("qwen3moe.block_count", num_layers)
    writer.add_uint32("qwen3moe.attention.head_count_kv", 4)
    writer.add_uint32("qwen3moe.attention.key_length", 64)
    writer.add_tensor("token_embd.weight", np.zeros((32, 16), dtype=np.float16))
    writer.add_tensor("output.weight", np.zeros((32, 16), dtype=np.float16))
    for idx in range(num_layers):
        writer.add_tensor(f"blk.{idx}.attn_output.weight", np.zeros((16, 16), dtype=np.float16))
        writer.add_tensor(f"blk.{idx}.ffn_gate_inp.weight", np.zeros((4, 16), dtype=np.float32))
        writer.add_tensor(f"blk.{idx}.ffn_down_shexp.weight", np.zeros((16, 32), dtype=np.float16))
        # ~4 MiB per layer of 3D packed routed experts so GB budgets are easy to test.
        writer.add_tensor(
            f"blk.{idx}.ffn_down_exps.weight", np.zeros((4, 512, 1024), dtype=np.float16)
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _write_unpacked_moe_gguf(path: Path, num_layers: int = 2) -> Path:
    writer = gguf.GGUFWriter(str(path), "mixtral")
    writer.add_uint32("mixtral.block_count", num_layers)
    writer.add_tensor("token_embd.weight", np.zeros((16, 16), dtype=np.float16))
    for idx in range(num_layers):
        writer.add_tensor(f"blk.{idx}.attn_output.weight", np.zeros((16, 16), dtype=np.float16))
        for exp in range(2):
            writer.add_tensor(
                f"blk.{idx}.ffn_down.{exp}.weight", np.zeros((256, 512), dtype=np.float16)
            )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_parse_all_three_strata_schemas_and_hot_layer_ranking(tmp_path: Path) -> None:
    # Schema A: Strata Engine [model] + [tiers.vram_hot]
    profiles = {
        f"layer_{layer}.expert_{exp}": {
            "activity": 0.9 if layer in (1, 3) else 0.05,
        }
        for layer in range(4)
        for exp in range(4)
    }
    cka = {key: (0.8 if "layer_3" in key else 0.01) for key in profiles}
    tier_prof = build_strata_tier_profile(profiles, cka, hot_vram_ratio=0.25)
    schema_a = tmp_path / "schema_a.toml"
    schema_a.write_text(
        render_strata_toml("Tenet-Demo", "Qwen/Demo", tier_prof, "demo-Q4_K_M.gguf"),
        encoding="utf-8",
    )
    parsed_a = parse_strata_file(schema_a)
    assert parsed_a["schema"] == "tier_engine"
    assert parsed_a["hot_counts_by_layer"][3] >= 1

    # Schema B: Workstation profiles [strata] + [strata.profile.24gb]
    schema_b = tmp_path / "schema_b.toml"
    schema_b.write_text(
        '[strata]\nmodel = "tenet-35b-a3b"\nlora_gguf = "pro-coder.gguf"\n\n'
        "[strata.profile.24gb]\ngpu_layers = 99\nctx_size = 12288\nn_batch = 512\n"
        'kv_cache_type = "q8_0"\n',
        encoding="utf-8",
    )
    parsed_b = parse_strata_file(schema_b)
    assert parsed_b["schema"] == "workstation_profiles"
    assert parsed_b["lora_gguf"] == "pro-coder.gguf"
    plan_b = build_llama_offload_plan(strata_path=schema_b, vram_gib=24.0, backend="cuda")
    assert plan_b.ctx_size == 12288
    assert plan_b.kv_quant == "q8_0"
    assert "--lora" in plan_b.server_argv
    assert "pro-coder.gguf" in plan_b.shell_command

    # Schema C: Foundry flat descriptor
    schema_c = tmp_path / "schema_c.toml"
    schema_c.write_text(
        'model_id = "Tenet-35B-A3B-Qwen3.6-Unslop-v3"\n'
        'base_model = "Qwen/Qwen3.6-35B-A3B"\n'
        "edited_layers = [10, 11, 12, 20, 21, 22]\n",
        encoding="utf-8",
    )
    parsed_c = parse_strata_file(schema_c)
    assert parsed_c["schema"] == "foundry_flat"
    assert parsed_c["edited_layers"] == [10, 11, 12, 20, 21, 22]
    plan_c = build_llama_offload_plan(strata_path=schema_c, vram_gib=12.0, backend="cuda")
    assert plan_c.is_moe is True
    assert {10, 11, 12, 20, 21, 22}.issubset(set(plan_c.hot_moe_layers))
    plan_c_tight = build_llama_offload_plan(strata_path=schema_c, vram_gib=5.5, backend="cuda")
    assert plan_c_tight.hot_moe_layers
    assert set(plan_c_tight.hot_moe_layers).issubset({10, 11, 12, 20, 21, 22})
    assert len(plan_c.override_tensor_patterns) == 1
    regex_str = plan_c.override_tensor_patterns[0].split("=")[0]
    compiled = re.compile(regex_str)
    for hot_idx in plan_c.hot_moe_layers:
        assert not compiled.search(f"blk.{hot_idx}.ffn_down_exps.weight")
    for cold_idx in plan_c.cold_moe_layers:
        assert compiled.search(f"blk.{cold_idx}.ffn_down_exps.weight")
        assert not compiled.search(f"blk.{cold_idx}.ffn_down_shexp.weight")
        assert not compiled.search(f"blk.{cold_idx}.attn_output.weight")


def test_gguf_header_inspection_packed_and_unpacked_budgets(tmp_path: Path) -> None:
    packed_gguf = _write_packed_moe_gguf(tmp_path / "packed.gguf", num_layers=4)
    meta = inspect_gguf_header(packed_gguf)
    assert meta["is_moe"] is True
    assert meta["expert_layout"] == "packed_3d"
    assert meta["num_layers"] == 4
    assert len(meta["per_layer_expert_bytes"]) == 4

    # Large VRAM fits all 4 layers with zero --override-tensor flags.
    full_plan = build_llama_offload_plan(packed_gguf, vram_gib=4.0, ctx_size=2048, backend="cuda")
    assert full_plan.override_tensor_patterns == []
    assert full_plan.cold_moe_layers == []
    assert full_plan.gpu_layers == 99

    # Tight 24 GB budget on 106B-A12B offloads cold MoE expert layers to CPU.
    tight_106b = build_llama_offload_plan("106b-a12b", vram_gib=24.0, ctx_size=8192, backend="cuda")
    assert tight_106b.gpu_layers == 99
    assert len(tight_106b.cold_moe_layers) > 0
    assert "--override-tensor" in tight_106b.server_argv
    assert "--flash-attn" not in tight_106b.server_argv
    assert "-fa" in tight_106b.server_argv

    # Unpacked 2D experts emit ffn_(gate|up|down).[0-9]+.weight regex when cold.
    unpacked_gguf = _write_unpacked_moe_gguf(tmp_path / "unpacked.gguf", num_layers=2)
    u_meta = inspect_gguf_header(unpacked_gguf)
    assert u_meta["expert_layout"] == "unpacked_2d"

    # Partial -ngl fallback when even dense 32B Q8_0 exceeds 12 GB VRAM.
    partial = build_llama_offload_plan("32b", quant="Q8_0", vram_gib=12.0, backend="cuda")
    assert 0 <= partial.gpu_layers < partial.num_layers
    assert partial.warnings


def test_tenet_llama_args_cli_modes_and_mlx(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = tenet_cli.main(["llama-args", "35b-a3b", "--vram", "24", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["is_moe"] is True
    assert payload["vram_gib"] == 24.0
    assert payload["kv_quant"] == "q8_0"

    rc_raw = tenet_cli.main(
        ["llama-args", "106b-a12b", "--vram", "24", "--binary", "raw-args", "--backend", "cuda"]
    )
    assert rc_raw == 0
    raw_lines = capsys.readouterr().out.strip().splitlines()
    assert "-ngl" in raw_lines
    assert "--override-tensor" in raw_lines

    rc_mlx = tenet_cli.main(["llama-args", "35b-a3b", "--vram", "36", "--backend", "mlx"])
    assert rc_mlx == 0
    mlx_io = capsys.readouterr()
    assert "mlx_lm.server" in mlx_io.out
    assert "Strata Hybrid Placement" in mlx_io.err

    rc_missing = tenet_cli.main(["llama-args", "--strata", str(tmp_path / "nope.toml")])
    assert rc_missing == runner.EX_CONFIG


def test_llama_args_metal_f16_kv_and_agent_concurrency_mtp_guardrails(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = tenet_cli.main(
        ["llama-args", "Qwen/Qwen3-8B", "--backend", "metal", "--vram", "24", "--json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kv_quant"] == "f16"

    rc = tenet_cli.main(
        [
            "llama-args",
            "Qwen/Qwen3-8B",
            "--backend",
            "metal",
            "--vram",
            "24",
            "--kv-quant",
            "q8_0",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert any("29-47%" in warning for warning in payload["warnings"])

    rc = tenet_cli.main(
        ["llama-args", "qwen4-16b", "--agent", "opencode", "--concurrency", "4", "--json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    argv = payload["argv"]
    assert "--jinja" in argv
    assert any(argv[idx : idx + 3] == ["-np", "4", "--kv-unified"] for idx in range(len(argv) - 2))
    assert any(
        argv[idx : idx + 6]
        == [
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            "1",
            "--n-gpu-layers-draft",
            "99",
        ]
        for idx in range(len(argv) - 5)
    )

    rc = tenet_cli.main(
        ["llama-args", "qwen4-35b", "--draft-max", "2", "--backend", "cuda", "--json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert any("#33673" in warning for warning in payload["warnings"])


def test_tenet_export_lora_format_gguf_dense_and_moe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Dense checkpoint -> native .gguf LoRA via CLI
    dense_src = tmp_path / "dense_src"
    dense_src.mkdir()
    (dense_src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
            }
        ),
        encoding="utf-8",
    )
    torch.manual_seed(5)
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": torch.randn(8, 8),
            "model.layers.0.mlp.down_proj.weight": torch.randn(8, 16),
            "model.layers.1.self_attn.o_proj.weight": torch.randn(8, 8),
            "model.layers.1.mlp.down_proj.weight": torch.randn(8, 16),
        },
        str(dense_src / "model.safetensors"),
    )

    monkeypatch.setattr(
        runner,
        "calibrate_streaming_moe_basis_from_activations",
        lambda *args, **kwargs: (
            {0: torch.eye(8)[:2], 1: torch.eye(8)[:2]},
            {},
            {"calibration_mode": "stub"},
        ),
    )
    lora_out = tmp_path / "dense_gguf_lora"
    rc = tenet_cli.main(
        [
            str(dense_src),
            "--export-lora",
            "--lora-format",
            "gguf",
            "--lora-dir",
            str(lora_out),
            "--preset",
            "refusal-only",
            "--non-interactive",
        ]
    )
    assert rc == 0
    gguf_file = lora_out / "dense_gguf_lora-f16.gguf"
    assert gguf_file.is_file()
    reader = gguf.GGUFReader(str(gguf_file))
    tensor_names = {str(t.name) for t in reader.tensors}
    assert "blk.0.attn_output.weight.lora_a" in tensor_names
    assert "blk.0.ffn_down.weight.lora_b" in tensor_names
    readme = (lora_out / "README.md").read_text(encoding="utf-8")
    assert f"--lora ./{gguf_file.name}" in readme

    # 2. 3D-packed MoE -> skips 3D routed experts, exports 2D attn + shared_expert GGUF LoRA.
    moe_src = tmp_path / "moe_src"
    moe_src.mkdir()
    (moe_src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "hidden_size": 8,
                "moe_intermediate_size": 4,
                "num_experts": 3,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_hidden_layers": 1,
                "auto_map": {"AutoModelForCausalLM": "custom.Model"},
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": torch.randn(8, 8),
            "model.layers.0.mlp.shared_expert.down_proj.weight": torch.randn(8, 6),
            "model.layers.0.mlp.experts.down_proj": torch.randn(3, 8, 4),
            "model.layers.0.mlp.experts.gate_up_proj": torch.randn(3, 8, 8),
        },
        str(moe_src / "model.safetensors"),
    )
    moe_lora_out = tmp_path / "moe_gguf_lora"
    rc_moe = tenet_cli.main(
        [
            str(moe_src),
            "--export-lora",
            "--lora-format",
            "gguf",
            "--lora-dir",
            str(moe_lora_out),
            "--preset",
            "refusal-only",
            "--non-interactive",
        ]
    )
    assert rc_moe == 0
    moe_gguf_file = moe_lora_out / "moe_gguf_lora-f16.gguf"
    assert moe_gguf_file.is_file()
    moe_reader = gguf.GGUFReader(str(moe_gguf_file))
    moe_names = {str(t.name) for t in moe_reader.tensors}
    assert "blk.0.attn_output.weight.lora_a" in moe_names
    assert "blk.0.ffn_down_shexp.weight.lora_a" in moe_names


def test_gguf_header_inspection_multishard_mtp_and_ple(tmp_path: Path) -> None:
    shard1 = tmp_path / "model-00001-of-00002.gguf"
    writer1 = gguf.GGUFWriter(str(shard1), "qwen3moe")
    writer1.add_uint32("qwen3moe.block_count", 2)
    writer1.add_uint32("qwen3moe.attention.head_count_kv", 4)
    writer1.add_uint32("qwen3moe.attention.key_length", 64)
    writer1.add_tensor("token_embd.weight", np.zeros((32, 16), dtype=np.float16))
    writer1.add_tensor("output.weight", np.zeros((32, 16), dtype=np.float16))
    for idx in range(2):
        writer1.add_tensor(f"blk.{idx}.attn_output.weight", np.zeros((16, 16), dtype=np.float16))
        writer1.add_tensor(
            f"blk.{idx}.ffn_down_exps.weight", np.zeros((4, 64, 128), dtype=np.float16)
        )
    writer1.add_tensor("mtp.0.weight", np.zeros((64, 64), dtype=np.float16))
    writer1.write_header_to_file()
    writer1.write_kv_data_to_file()
    writer1.write_tensors_to_file()
    writer1.close()

    shard2 = tmp_path / "model-00002-of-00002.gguf"
    writer2 = gguf.GGUFWriter(str(shard2), "qwen3moe")
    writer2.add_tensor("per_layer_token_embd.weight", np.zeros((64, 64), dtype=np.float16))
    writer2.write_header_to_file()
    writer2.write_kv_data_to_file()
    writer2.write_tensors_to_file()
    writer2.close()

    meta = inspect_gguf_header(shard1)
    assert meta["is_moe"] is True
    assert meta["has_mtp_head"] is True
    assert meta["mtp_bytes"] > 0
    assert meta["has_ple_engram"] is True
    assert meta["ple_bytes"] > 0


def test_llama_args_qwen4_thirdparty_mmap_moe_cache_and_mtp() -> None:
    # Large ctx forces a partial MoE VRAM budget on 16 GiB VRAM.
    plan = build_llama_offload_plan(
        "unsloth/Qwen4-35B-A3B-GGUF",
        vram_gib=16.0,
        ram_gib=32.0,
        ctx_size=262144,
        quant="UD-IQ3_XXS",
        ple_quant="BF16",
        backend="vulkan",
        mtp="on",
    )
    argv = plan.server_argv
    assert "-hf" in argv
    assert "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS" in argv
    assert any(
        argv[idx : idx + 4] == ["--load-mode", "mmap", "--lazy-mode", "auto"]
        for idx in range(len(argv) - 3)
    )
    moe_cache_idx = argv.index("--moe-cache-mib")
    assert int(argv[moe_cache_idx + 1]) > 8000
    assert any(
        argv[idx : idx + 6]
        == [
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            "3",
            "--n-gpu-layers-draft",
            "99",
        ]
        for idx in range(len(argv) - 5)
    )
    assert any(
        argv[idx : idx + 2] == ["--override-tensor", "per_layer_token_embd=CPU"]
        for idx in range(len(argv) - 1)
    )
    assert plan.lazy_mmap is True
    assert plan.has_mtp_head is True
    assert plan.mtp_draft_max == 3

    plan_big_ram = build_llama_offload_plan(
        "unsloth/Qwen4-35B-A3B-GGUF",
        vram_gib=16.0,
        ram_gib=128.0,
        ctx_size=262144,
        quant="UD-IQ3_XXS",
        ple_quant="BF16",
        backend="vulkan",
        mtp="off",
    )
    assert plan_big_ram.lazy_mmap is False
    assert "--lazy-mode" not in plan_big_ram.server_argv
    assert "--spec-type" not in plan_big_ram.server_argv
