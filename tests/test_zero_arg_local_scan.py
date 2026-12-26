"""Tests for zero-argument local Ollama & HF GGUF scanner, fit, and llama-args."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import gguf
import pytest

from sml import tenet_cli
from sml.local_scan import scan_local_environment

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


def _write_blob(root: Path, data: bytes) -> str:
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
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


def _make_poisoned_ollama_tree(root: Path) -> Path:
    model_digest = _write_gguf_blob(root, BROKEN_QWEN_TEMPLATE)
    template_digest = _write_blob(root, CORRUPTED_GO_TEMPLATE.encode("utf-8"))
    params_digest = _write_blob(root, json.dumps(POISONED_PARAMS).encode("utf-8"))
    layers = [
        {"mediaType": "application/vnd.ollama.image.model", "digest": model_digest},
        {"mediaType": "application/vnd.ollama.image.template", "digest": template_digest},
        {"mediaType": "application/vnd.ollama.image.params", "digest": params_digest},
    ]
    config = {
        "architecture": "amd64",
        "os": "linux",
        "rootfs": {"type": "layers", "diff_ids": [layer["digest"] for layer in layers]},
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


def _write_gguf_file(path: Path, *, template: str = "{{ messages }}") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_architecture()
    writer.add_string("tokenizer.chat_template", template)
    writer.add_uint32("general.file_type", 15)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _write_hf_repo(root: Path, repo: str, files: tuple[str, ...]) -> Path:
    snapshot = root / f"models--{repo.replace('/', '--')}" / "snapshots" / "rev1"
    for filename in files:
        _write_gguf_file(snapshot / filename)
    return snapshot


def test_zero_arg_empty_cache_json_and_rich_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_ollama = tmp_path / "empty-ollama"
    empty_hf = tmp_path / "empty-hf"
    empty_ollama.mkdir()
    empty_hf.mkdir()
    monkeypatch.setenv("OLLAMA_MODELS", str(empty_ollama))
    monkeypatch.setenv("HF_HUB_CACHE", str(empty_hf))

    rc = tenet_cli.main(
        [
            "inspect",
            "--json",
            "--ollama-dir",
            str(empty_ollama),
            "--hf-cache-dir",
            str(empty_hf),
            "--vram-gib",
            "16",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == "tenet.local_scan.v1"
    assert payload["scanned_count"] == 0
    recommendations = payload["recommendations"]
    assert len(recommendations) == 3
    assert [item["slug"] for item in recommendations] == [
        "gemma-4-14b-a4b",
        "qwen4-16b-a3b",
        "qwen4-35b-a3b",
    ]
    assert all("llama-server" in item["command"] for item in recommendations)

    assert tenet_cli.main([]) == 0
    captured = capsys.readouterr()
    rendered = captured.out + captured.err
    assert "tenet-lab" in rendered
    assert "Qwen4" in rendered


def test_zero_arg_discovers_poisoned_ollama_and_emits_fix_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ollama_root = _make_poisoned_ollama_tree(tmp_path / "ollama")
    empty_hf = tmp_path / "empty-hf"
    empty_hf.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(empty_hf))

    rc = tenet_cli.main(
        [
            "inspect",
            "--json",
            "--ollama-dir",
            str(ollama_root),
            "--hf-cache-dir",
            str(empty_hf),
            "--vram-gib",
            "24",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scanned_count"] == 1
    assert payload["verdict"] == "CRITICAL"
    assert payload["fix_commands"]
    assert "--fix-ollama --in-place" in payload["fix_commands"][0]
    assert payload["launch_command"] is not None
    assert "llama-server" in payload["launch_command"]

    rc = tenet_cli.main(
        [
            "inspect",
            "--json",
            "--ollama-dir",
            str(ollama_root),
            "--hf-cache-dir",
            str(empty_hf),
            "--vram-gib",
            "24",
            "--fail-on",
            "warn",
        ]
    )
    assert rc == 1
    capsys.readouterr()


def test_zero_arg_discovers_hf_hub_cache_and_skips_mmproj_and_secondary_shards(
    tmp_path: Path,
) -> None:
    hf_root = tmp_path / "hf-cache"
    _write_hf_repo(
        hf_root,
        "acme/Demo-MoE-GGUF",
        (
            "Demo-00001-of-00002.gguf",
            "Demo-00002-of-00002.gguf",
            "mmproj-f16.gguf",
        ),
    )
    empty_ollama = tmp_path / "empty-ollama"
    empty_ollama.mkdir()

    report: dict[str, Any] = scan_local_environment(
        ollama_dir=empty_ollama,
        hf_cache_dir=hf_root,
        vram_gib=24,
        ram_gib=32,
    )
    assert report["scanned_count"] == 1
    assert report["models"][0]["label"] == "acme/Demo-MoE-GGUF/Demo-00001-of-00002.gguf"

    assert tenet_cli.main(["inspect", "--fix-ollama"]) == 78


def test_zero_arg_fit_and_llama_args_vram_routing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert tenet_cli.main(["fit", "--vram", "12", "--json"]) == 0
    fit12 = json.loads(capsys.readouterr().out)
    assert "Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF" in json.dumps(fit12)

    assert tenet_cli.main(["fit", "--vram", "24", "--json"]) == 0
    fit24 = json.loads(capsys.readouterr().out)
    assert "Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF" in json.dumps(fit24)

    assert tenet_cli.main(["llama-args", "--vram", "12", "--json"]) == 0
    args12 = json.loads(capsys.readouterr().out)
    assert "Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF" in json.dumps(args12)

    assert tenet_cli.main(["llama-args", "--vram", "36", "--json"]) == 0
    args36 = json.loads(capsys.readouterr().out)
    assert "Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF" in json.dumps(args36)
