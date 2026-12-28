"""Regression tests for looped KV planning, Vulkan iGPU exclusion, and Ollama repair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import gguf
import pytest
from rich.console import Console

from sml.inspect_cli import inspect_gguf_target, run_inspect_cli
from sml.surgery import llama_args
from sml.surgery.fit_planner import (
    load_model_config_zero_download,
    plan_hardware_fit,
    render_fit_plan_table,
)
from sml.surgery.llama_args import (
    build_llama_offload_plan,
    detect_local_vram_gib,
    detect_vulkan_igpu_device0,
)


def _write_config(root: Path, *, num_loops: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 2048,
        "intermediate_size": 5632,
        "num_hidden_layers": 22,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 128000,
        "num_loops": num_loops,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return root


def _console() -> Console:
    return Console(record=True, width=200, force_terminal=False)


def _sha256_digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _write_blob(root: Path, data: bytes) -> str:
    digest = _sha256_digest(data)
    root.joinpath("blobs").mkdir(parents=True, exist_ok=True)
    root.joinpath("blobs", f"sha256-{digest[7:]}").write_bytes(data)
    return digest


def _write_gguf_blob(root: Path, template: str) -> str:
    root.joinpath("blobs").mkdir(parents=True, exist_ok=True)
    pending = root / "blobs" / "gguf-pending"
    writer = gguf.GGUFWriter(str(pending), "llama")
    writer.add_architecture()
    writer.add_string("tokenizer.chat_template", template)
    writer.add_uint32("general.file_type", 15)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    data = pending.read_bytes()
    pending.unlink()
    return _write_blob(root, data)


BROKEN_QWEN_TEMPLATE = (
    "{%- if message.tool_calls %}\n"
    "{%- for tc in message.tool_calls %}\n"
    "{{- '<|tool_call|>' + tc.name + ' ' }}"
    "{{- args_value | tojson | safe if args_value is mapping"
    " or (args_value is sequence and args_value is not string)"
    " else args_value | string }}"
    "{%- endfor %}\n"
    "{%- endif %}\n"
)

CORRUPTED_GO_TEMPLATE = "{{ if .Prompt }} .Prompt }}<|im_end|>"

POISONED_PARAMS = {
    "stop": [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        " .Prompt }}<|im_end|>",
    ],
    "temperature": 0.7,
}


def _make_ollama_tree(root: Path) -> Path:
    model_digest = _write_gguf_blob(root, BROKEN_QWEN_TEMPLATE)
    template_digest = _write_blob(root, CORRUPTED_GO_TEMPLATE.encode("utf-8"))
    params_digest = _write_blob(root, json.dumps(POISONED_PARAMS).encode("utf-8"))
    layers = [
        {"mediaType": "application/vnd.ollama.image.model", "digest": model_digest},
        {
            "mediaType": "application/vnd.ollama.image.template",
            "digest": template_digest,
        },
        {"mediaType": "application/vnd.ollama.image.params", "digest": params_digest},
    ]
    config = {
        "architecture": "amd64",
        "os": "linux",
        "rootfs": {"type": "layers", "diff_ids": [d["digest"] for d in layers]},
    }
    config_digest = _write_blob(root, json.dumps(config).encode("utf-8"))
    manifest = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
        "config": {
            "mediaType": "application/vnd.ollama.image.config",
            "digest": config_digest,
        },
        "layers": layers,
    }
    man_dir = root / "manifests" / "hf.co" / "unsloth" / "Qwen3.6-35B-A3B-GGUF"
    man_dir.mkdir(parents=True, exist_ok=True)
    (man_dir / "UD-Q4_K_M").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _read_manifest(ollama_root: Path, rel: str) -> dict[str, Any]:
    return json.loads((ollama_root / "manifests" / rel).read_text(encoding="utf-8"))


def _blob_bytes(ollama_root: Path, digest: str) -> bytes:
    return ollama_root.joinpath("blobs", f"sha256-{digest[7:]}").read_bytes()


def test_fit_planner_looped_layers_doubles_kv_cache(tmp_path: Path) -> None:
    looped = _write_config(tmp_path / "looped", num_loops=2)
    plain = _write_config(tmp_path / "plain", num_loops=1)
    base = plan_hardware_fit(plain, backend="llama.cpp", ctx_size=16384)
    twice = plan_hardware_fit(looped, backend="llama.cpp", ctx_size=16384)
    assert base["num_loops"] == 1 and twice["num_loops"] == 2
    assert base["effective_kv_layers"] == 22
    assert twice["effective_kv_layers"] == 44
    assert twice["kv_cache_gib"] == pytest.approx(2.0 * base["kv_cache_gib"], rel=1e-3)
    assert [q["compacted_weights_gib"] for q in twice["quant_table"]] == [
        q["compacted_weights_gib"] for q in base["quant_table"]
    ]
    console = _console()
    render_fit_plan_table(twice, console)
    text = console.export_text()
    assert "loops=2x" in text
    assert "44 KV layers" in text


def test_vulkan_igpu_device0_detection_and_env_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drm = tmp_path / "drm"
    igpu = drm / "card0" / "device"
    igpu.mkdir(parents=True)
    (igpu / "vendor").write_text("0x1002\n", encoding="utf-8")
    (igpu / "mem_info_vram_total").write_text(str(512 * 1024 * 1024), encoding="utf-8")
    dgpu = drm / "card1" / "device"
    dgpu.mkdir(parents=True)
    (dgpu / "vendor").write_text("0x10de\n", encoding="utf-8")
    (dgpu / "mem_info_vram_total").write_text(str(16 * 1024 * 1024 * 1024), encoding="utf-8")
    monkeypatch.setattr(llama_args, "_DRM_SYSFS_ROOT", drm)
    monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising=False)
    assert detect_vulkan_igpu_device0() is True
    assert detect_local_vram_gib("vulkan") == (16.0, "vulkan")
    plan = build_llama_offload_plan("qwen4-16b", backend="vulkan")
    assert plan.shell_command.startswith("GGML_VK_VISIBLE_DEVICES=1 ")
    assert any("#33757" in w for w in plan.warnings)

    single = tmp_path / "drm-single"
    (single / "card0" / "device").mkdir(parents=True)
    (single / "card0" / "device" / "mem_info_vram_total").write_text(
        str(16 * 1024 * 1024 * 1024), encoding="utf-8"
    )
    monkeypatch.setattr(llama_args, "_DRM_SYSFS_ROOT", single)
    assert detect_vulkan_igpu_device0() is False
    plan2 = build_llama_offload_plan("qwen4-16b", backend="vulkan")
    assert not plan2.shell_command.startswith("GGML_VK_VISIBLE_DEVICES=")
    assert not any("#33757" in w for w in plan2.warnings)


def test_ollama_manifest_xray_detects_corrupted_template_and_poisoned_stops(
    tmp_path: Path,
) -> None:
    ollama_root = _make_ollama_tree(tmp_path / "ollama")
    report = inspect_gguf_target(
        "hf.co/unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M",
        ollama_dir=ollama_root,
    )
    assert report["source_kind"] == "ollama_manifest"
    assert report["verdict"] == "CRITICAL"
    codes = {f["code"] for f in report["findings"]}
    assert "ollama_corrupted_go_template" in codes
    assert "ollama_poisoned_stop_params" in codes
    assert "chat_template_python_bool_null_args" in codes
    ollama = report["ollama"]
    assert ollama["corrupted_template"] is True
    assert set(ollama["poisoned_stops"]) == set(POISONED_PARAMS["stop"])
    assert ollama["has_template_layer"] and ollama["has_params_layer"]


def test_fix_ollama_zero_copy_new_tag_preserves_model_blob_and_sha256(
    tmp_path: Path,
) -> None:
    ollama_root = _make_ollama_tree(tmp_path / "ollama")
    src_rel = "hf.co/unsloth/Qwen3.6-35B-A3B-GGUF/UD-Q4_K_M"
    src_manifest_path = ollama_root / "manifests" / src_rel
    src_before = src_manifest_path.read_bytes()
    src_model_digest = json.loads(src_before)["layers"][0]["digest"]
    rc = run_inspect_cli(
        [
            "hf.co/unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M",
            "--fix-ollama",
            "-o",
            "clean-qwen36:latest",
            "--ollama-dir",
            str(ollama_root),
        ]
    )
    assert rc == 0
    new_rel = "registry.ollama.ai/library/clean-qwen36/latest"
    new_manifest = _read_manifest(ollama_root, new_rel)
    model_layers = [lyr for lyr in new_manifest["layers"] if lyr["mediaType"].endswith(".model")]
    assert len(model_layers) == 1
    assert model_layers[0]["digest"] == src_model_digest
    assert not any(lyr["mediaType"].endswith(".template") for lyr in new_manifest["layers"])
    params_digest = next(
        lyr["digest"] for lyr in new_manifest["layers"] if lyr["mediaType"].endswith(".params")
    )
    params = json.loads(_blob_bytes(ollama_root, params_digest))
    assert params == {"temperature": 0.7}
    assert _sha256_digest(_blob_bytes(ollama_root, params_digest)) == params_digest
    config_digest = new_manifest["config"]["digest"]
    config = json.loads(_blob_bytes(ollama_root, config_digest))
    assert _sha256_digest(_blob_bytes(ollama_root, config_digest)) == config_digest
    assert sorted(config["rootfs"]["diff_ids"]) == sorted(
        lyr["digest"] for lyr in new_manifest["layers"]
    )
    assert src_manifest_path.read_bytes() == src_before
    report = inspect_gguf_target(
        "clean-qwen36:latest",
        ollama_dir=ollama_root,
    )
    ollama_findings = [f for f in report["findings"] if f["code"].startswith("ollama_")]
    assert ollama_findings == []


def _write_dory2_config(root: Path, *, kv_mode: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    full_indices = {5, 12, 19, 26, 33, 42}
    layer_types: list[str] = []
    mlp_left = 24
    for idx in range(52):
        if idx in full_indices:
            layer_types.append("full_attention")
        elif mlp_left > 0:
            layer_types.append("mlp")
            mlp_left -= 1
        else:
            layer_types.append("linear_attention")
    cfg: dict[str, Any] = {
        "architectures": ["Dory2ForCausalLM"],
        "model_type": "dory2",
        "num_hidden_layers": 52,
        "hidden_size": 3072,
        "intermediate_size": 12288,
        "hidden_act": "relu2",
        "vocab_size": 131072,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "linear_num_value_heads": 96,
        "linear_value_head_dim": 32,
        "linear_num_key_heads": 8,
        "linear_key_head_dim": 64,
        "linear_conv_kernel_dim": 4,
        "linear_num_householder": 3,
        "n_input_layers": 14,
        "n_recurrent_layers": 24,
        "n_output_layers": 14,
        "n_recurrent_loops": 4,
        "loop_conditioning_hidden_size": 256,
        "loop_adapter_rank": 256,
        "layer_types": layer_types,
    }
    if kv_mode is not None:
        cfg["recurrent_kv_cache_mode"] = kv_mode
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return root


def test_fit_planner_dory2_split_sublayer_and_looped_kv(tmp_path: Path) -> None:
    dory = _write_dory2_config(tmp_path / "dory2")
    plan = plan_hardware_fit(dory, vram_gib=24, backend="llama.cpp", quant="BF16")
    assert plan["params_before_b"] == pytest.approx(4.12, abs=0.05)
    bf16 = next(q for q in plan["quant_table"] if q["quant"] == "BF16")
    assert bf16["compacted_weights_gib"] == pytest.approx(7.68, abs=0.08)
    assert plan["num_loops"] == 4
    assert plan["effective_kv_layers"] == 15

    last_loop = _write_dory2_config(tmp_path / "dory2-last-loop", kv_mode="last_loop")
    plan_last = plan_hardware_fit(last_loop, vram_gib=24, backend="llama.cpp", quant="BF16")
    assert plan_last["effective_kv_layers"] == 6


def test_load_model_config_hf_prefix_and_readme_link_fallback(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import huggingface_hub

    base_dir = tmp_path / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = {"model_type": "dory2", "hidden_size": 3072, "num_hidden_layers": 2}
    base_cfg_path = base_dir / "config.json"
    base_cfg_path.write_text(json.dumps(base_cfg), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text(
        "See https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 for details.\n",
        encoding="utf-8",
    )
    gguf_repo = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF"
    base_repo = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"

    def fake_hf_hub_download(repo_id: str, filename: str, **kwargs: Any) -> str:
        if repo_id == gguf_repo and filename == "config.json":
            raise RuntimeError("config missing in GGUF repo")
        if repo_id == gguf_repo and filename == "README.md":
            return str(readme)
        if repo_id == base_repo and filename == "config.json":
            return str(base_cfg_path)
        raise FileNotFoundError(f"{repo_id}/{filename}")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_hub_download)
    cfg, label = load_model_config_zero_download(f"hf://{gguf_repo}")
    assert cfg == base_cfg
    assert label == gguf_repo


def test_fix_ollama_and_fix_template_in_place_rehashes_gguf_cleanly(
    tmp_path: Path,
) -> None:
    ollama_root = _make_ollama_tree(tmp_path / "ollama")
    target = "hf.co/unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M"
    rc = run_inspect_cli(
        [
            target,
            "--fix-ollama",
            "--fix-template",
            "--in-place",
            "--ollama-dir",
            str(ollama_root),
        ]
    )
    assert rc == 0
    report = inspect_gguf_target(target, ollama_dir=ollama_root)
    assert report["verdict"] == "PASS"
    assert report["findings"] == []
    manifest = _read_manifest(ollama_root, "hf.co/unsloth/Qwen3.6-35B-A3B-GGUF/UD-Q4_K_M")
    model_digest = next(
        lyr["digest"] for lyr in manifest["layers"] if lyr["mediaType"].endswith(".model")
    )
    blob_path = ollama_root / "blobs" / f"sha256-{model_digest[7:]}"
    blob_bytes = blob_path.read_bytes()
    assert hashlib.sha256(blob_bytes).hexdigest() == model_digest[7:]
    assert blob_path.name == f"sha256-{hashlib.sha256(blob_bytes).hexdigest()}"


def test_inspect_dory2_nvfp4_hybrid_scales_and_new_ggml_quants(tmp_path: Path) -> None:
    import gguf
    import numpy as np

    from sml.inspect_cli import _BUILTIN_GGML_QUANTS

    assert _BUILTIN_GGML_QUANTS[42] == ("Q2_0", (64, 18))
    assert _BUILTIN_GGML_QUANTS[43] == ("F8_E4M3", (1, 1))
    assert _BUILTIN_GGML_QUANTS[143] == ("PTQ1_0", (128, 28))

    mixed_path = tmp_path / "dory2_nvfp4_mixed.gguf"
    writer = gguf.GGUFWriter(str(mixed_path), "dory2")
    writer.add_uint32("dory2.block_count", 2)
    writer.add_uint32("dory2.num_loops", 4)
    writer.add_uint32("dory2.recurrent_layer_count", 2)
    writer.add_tensor(
        "blk.0.loop_gamma.weight",
        np.zeros((512, 144), dtype=np.uint8),
        raw_dtype=gguf.GGMLQuantizationType.NVFP4,
    )
    writer.add_tensor("blk.0.loop_gamma.scale", np.array([0.125], dtype=np.float32))
    writer.add_tensor(
        "blk.1.loop_gamma.weight",
        np.zeros((512, 256), dtype=np.uint16),
        raw_dtype=gguf.GGMLQuantizationType.BF16,
    )
    writer.add_tensor(
        "blk.0.ffn_down.weight",
        np.zeros((512, 288), dtype=np.uint8),
        raw_dtype=gguf.GGMLQuantizationType.NVFP4,
    )
    writer.add_tensor("blk.0.ffn_down.scale", np.array([0.25], dtype=np.float32))
    writer.add_tensor(
        "blk.0.attn_q.weight",
        np.zeros((512, 288), dtype=np.uint8),
        raw_dtype=gguf.GGMLQuantizationType.NVFP4,
    )
    writer.add_tensor("blk.0.attn_q.scale", np.array([0.25], dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    rep = inspect_gguf_target(mixed_path)
    assert rep["verdict"] == "PASS"
    assert rep["findings"] == []
    ffn = rep["roles"]["dense_ffn"]
    assert ffn["tensor_count"] == 1
    assert ffn["quant_types"] == ["NVFP4"]
    assert ffn["avg_bpw"] == 4.5
    assert ffn["max_bpw"] == 4.5
    assert ffn["tensor_bytes"] == 512 * 288 + 4

    uniform_path = tmp_path / "dory2_nvfp4_uniform.gguf"
    uwriter = gguf.GGUFWriter(str(uniform_path), "dory2")
    uwriter.add_uint32("dory2.block_count", 1)
    uwriter.add_uint32("dory2.num_loops", 4)
    uwriter.add_uint32("dory2.recurrent_layer_count", 1)
    uwriter.add_tensor(
        "blk.0.loop_gamma.weight",
        np.zeros((512, 144), dtype=np.uint8),
        raw_dtype=gguf.GGMLQuantizationType.NVFP4,
    )
    uwriter.add_tensor("blk.0.loop_gamma.scale", np.array([0.125], dtype=np.float32))
    uwriter.write_header_to_file()
    uwriter.write_kv_data_to_file()
    uwriter.write_tensors_to_file()
    uwriter.close()

    urep = inspect_gguf_target(uniform_path)
    assert urep["verdict"] == "WARN"
    assert [f["code"] for f in urep["findings"]] == ["looped_gates_sub_q8"]
    assert "uniform NVFP4" in urep["findings"][0]["message"]
