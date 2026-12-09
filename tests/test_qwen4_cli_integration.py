"""End-to-end CLI availability tests for Qwen-4 16B / 35B and PLE split support."""

from __future__ import annotations

import json
import stat
from io import StringIO
from pathlib import Path

import gguf
import huggingface_hub
import numpy as np

from sml import tenet_cli
from sml.surgery.fit_planner import plan_hardware_fit, render_fit_plan_table
from sml.surgery.llama_args import build_llama_offload_plan, inspect_gguf_header


def _json_from(text: str) -> dict:
    decoder = json.JSONDecoder()
    idx = text.find("{")
    assert idx >= 0, text
    obj, _ = decoder.raw_decode(text[idx:])
    return obj


def _write_min_gguf(path: Path, *, arch: str = "qwen4moe") -> Path:
    """Write a tiny GGUF (backbone + MoE expert + large PLE tensor)."""
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_tensor("token_embd.weight", np.zeros((32, 32), dtype=np.float32))
    writer.add_tensor("blk.0.attn_q.weight", np.zeros((8, 8), dtype=np.float32))
    writer.add_tensor("blk.0.ffn_gate_exps.weight", np.zeros((4, 8, 8), dtype=np.float32))
    writer.add_tensor("per_layer_token_embd.weight", np.zeros((256, 64), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


QWEN4_LLAMA_TARGETS = (
    ("qwen4-16b", "12", "tenet-lab/Tenet-Qwen4-16B-"),
    ("tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF", "12", "Tenet-Qwen4-16B-"),
    ("qwen4-35b", "24", "tenet-lab/Tenet-Qwen4-35B-"),
    ("Qwen/Qwen4-35B-A3B", "24", "Tenet-Qwen4-35B-"),
    ("tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF", "24", "Tenet-Qwen4-35B-"),
)


def test_llama_args_qwen4_16b_and_35b_catalog_and_ple_offload(capsys) -> None:
    for slug, vram, repo_marker in QWEN4_LLAMA_TARGETS:
        rc = tenet_cli.main(["llama-args", slug, "--vram", vram, "--json"])
        assert rc == 0, slug
        plan = _json_from(capsys.readouterr().out)
        target = plan["gguf_target"]
        assert repo_marker in target, (slug, target)
        assert "Qwen3.6" not in target, (slug, target)
        assert "per_layer_token_embd=CPU" in plan["override_tensor_patterns"], slug
        assert "--jinja" in plan["argv"], slug

    rc = tenet_cli.main(["llama-args", "35b-a3b", "--vram", "24", "--json"])
    assert rc == 0
    legacy = _json_from(capsys.readouterr().out)
    assert "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF" in legacy["gguf_target"]
    assert "per_layer_token_embd=CPU" not in legacy["override_tensor_patterns"]


def test_llama_args_local_qwen4_gguf_excludes_ple_from_gpu_vram(tmp_path: Path) -> None:
    gguf_path = _write_min_gguf(tmp_path / "qwen4-tiny.gguf")
    meta = inspect_gguf_header(gguf_path)
    assert meta["has_ple_engram"] is True
    assert meta["ple_bytes"] > 0
    assert meta["fixed_layer_bytes"] < 1024
    assert meta["ple_bytes"] != 0 and meta["fixed_layer_bytes"] * 10 < meta["ple_bytes"]

    plan = build_llama_offload_plan(gguf_path=gguf_path, vram_gib=12.0)
    assert "per_layer_token_embd=CPU" in plan.override_tensor_patterns
    assert plan.gguf_target == str(gguf_path)


FIT_TARGETS = (
    ("qwen4-16b", 112),
    ("tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF", 112),
    ("qwen4-35b", 256),
    ("tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF", 256),
)


def test_fit_qwen4_builtin_slugs_and_gguf_repos_offline(monkeypatch, capsys) -> None:
    def _no_network(*_args, **_kwargs):
        raise AssertionError("network should not be called")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _no_network)

    plan_16b = None
    for target, expected_experts in FIT_TARGETS:
        rc = tenet_cli.main(["fit", target, "--vram", "12", "--json"])
        assert rc == 0, target
        plan = _json_from(capsys.readouterr().out)
        assert plan["has_ple_engram"] is True, target
        assert plan["ple_host_ram_gib"] > 10.0, target
        assert plan["num_experts"] == expected_experts, (target, plan["num_experts"])
        if expected_experts == 112:
            assert plan["fits_unpruned"] is True, target
            assert plan["recommended_experts"] == 112, target
            plan_16b = plan

    assert plan_16b is not None
    stream = StringIO()
    from rich.console import Console

    console = Console(file=stream, width=200, force_terminal=False, no_color=True)
    render_fit_plan_table(plan_16b, console)
    assert "per_layer_token_embd=CPU" in stream.getvalue()


def test_fit_generic_gguf_repo_base_model_readme_fallback(monkeypatch, tmp_path: Path) -> None:
    base_cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 1024,
            "num_experts_per_tok": 8,
            "num_experts": 256,
        },
    }

    def _fake_download(*, repo_id: str, filename: str, **_kwargs):
        if repo_id == "tenet-lab/Some-Custom-MoE-GGUF":
            if filename == "config.json":
                raise OSError("404")
            if filename == "README.md":
                path = tmp_path / "README.md"
                path.write_text("---\nbase_model: Qwen/SomeBase\n---\n", encoding="utf-8")
                return str(path)
            if filename == "compact_report.json":
                path = tmp_path / "compact_report.json"
                path.write_text(json.dumps({"target_experts": 96}), encoding="utf-8")
                return str(path)
        if repo_id == "Qwen/SomeBase" and filename == "config.json":
            path = tmp_path / "base_config.json"
            path.write_text(json.dumps(base_cfg), encoding="utf-8")
            return str(path)
        raise AssertionError(f"unexpected download {repo_id}/{filename}")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)
    plan = plan_hardware_fit("tenet-lab/Some-Custom-MoE-GGUF", vram_gib=12.0)
    assert plan["num_experts"] == 96
    assert plan["is_moe"] is True


def test_compact_and_quant_ple_split_cli(tmp_path: Path) -> None:
    rc = tenet_cli.main(
        [
            "compact",
            "qwen4-35b",
            "--fit-vram",
            "12",
            "--ple-split",
            "--kd-steps",
            "200",
            "--preset",
            "terse-think",
            "--dry-run",
        ]
    )
    assert rc == 0

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4MoeForCausalLM"],
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "hidden_size": 32,
                "num_hidden_layers": 1,
            }
        ),
        encoding="utf-8",
    )
    src = _write_min_gguf(tmp_path / "src.gguf")
    out = tmp_path / "model.gguf"
    script = tmp_path / "fake_quantize.sh"
    script.write_text(
        "#!/bin/sh\n"
        f'src="{src}"\n'
        'for a in "$@"; do\n'
        '  case "$a" in\n'
        '    *.gguf) if [ "$a" != "$src" ]; then cp "$src" "$a"; fi ;;\n'
        "  esac\n"
        "done\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    rc = tenet_cli.main(
        [
            "quant",
            str(ckpt_dir),
            "--input-gguf",
            str(src),
            "--output",
            str(out),
            "--quantize-bin",
            str(script),
            "--moe",
            "--ple-split",
            "--execute",
            "--json",
        ]
    )
    assert rc == 0
    assert (tmp_path / "model-00001-of-00002.gguf").is_file()
    assert (tmp_path / "model-00002-of-00002.gguf").is_file()
