"""Zero-mock CLI & binary-contract tests for 0-arg local scan, fit, llama-args, and completions."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import gguf
import pytest

from sml import tenet_cli
from sml.local_scan import scan_local_environment

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = str(REPO_ROOT / "src")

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


def _run_cli_subprocess(
    args: list[str],
    *,
    ollama_dir: Path,
    hf_cache_dir: Path,
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": SRC_ROOT,
        "OLLAMA_MODELS": str(ollama_dir),
        "HF_HUB_CACHE": str(hf_cache_dir),
        "TENET_NO_UPDATE_CHECK": "1",
    }
    return subprocess.run(
        [sys.executable, "-m", "sml.tenet_cli", *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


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


def _write_hf_repo(
    root: Path,
    repo: str,
    files: tuple[str, ...],
    *,
    template: str = "{{ messages }}",
) -> Path:
    snapshot = root / f"models--{repo.replace('/', '--')}" / "snapshots" / "rev1"
    for filename in files:
        _write_gguf_file(snapshot / filename, template=template)
    return snapshot


def test_zero_arg_empty_cache_json_and_real_subprocess(tmp_path: Path) -> None:
    empty_ollama = tmp_path / "empty-ollama"
    empty_hf = tmp_path / "empty-hf"
    empty_ollama.mkdir()
    empty_hf.mkdir()

    json_proc = _run_cli_subprocess(
        [
            "inspect",
            "--json",
            "--ollama-dir",
            str(empty_ollama),
            "--hf-cache-dir",
            str(empty_hf),
            "--vram-gib",
            "16",
        ],
        ollama_dir=empty_ollama,
        hf_cache_dir=empty_hf,
    )
    assert json_proc.returncode == 0
    payload = json.loads(json_proc.stdout)
    assert payload["schema_version"] == "tenet.local_scan.v1"
    assert payload["scanned_count"] == 0
    recommendations = payload["recommendations"]
    assert [item["slug"] for item in recommendations] == [
        "gemma-4-14b-a4b",
        "qwen4-16b-a3b",
        "qwen4-35b-a3b",
    ]
    assert all("llama-server" in item["command"] for item in recommendations)

    bare_proc = _run_cli_subprocess([], ollama_dir=empty_ollama, hf_cache_dir=empty_hf)
    assert bare_proc.returncode == 0
    rendered = bare_proc.stdout + bare_proc.stderr
    assert "tenet-lab" in rendered
    assert "Qwen4" in rendered


def test_zero_arg_ollama_uses_ollama_run_never_llama_server_blob(tmp_path: Path) -> None:
    ollama_root = _make_poisoned_ollama_tree(tmp_path / "ollama")
    empty_hf = tmp_path / "empty-hf"
    empty_hf.mkdir()

    proc = _run_cli_subprocess(
        [
            "inspect",
            "--json",
            "--ollama-dir",
            str(ollama_root),
            "--hf-cache-dir",
            str(empty_hf),
            "--vram-gib",
            "24",
        ],
        ollama_dir=ollama_root,
        hf_cache_dir=empty_hf,
    )
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["scanned_count"] == 1
    assert payload["verdict"] == "CRITICAL"
    assert "--fix-ollama --in-place" in payload["fix_commands"][0]
    assert payload["launch_command"] == "ollama run hf.co/unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M"
    assert "blobs/sha256-" not in payload["launch_command"]

    fail_proc = _run_cli_subprocess(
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
        ],
        ollama_dir=ollama_root,
        hf_cache_dir=empty_hf,
    )
    assert fail_proc.returncode == 1


def test_zero_arg_hf_cache_require_tools_toggle_and_shard_dedup(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    hf_root = tmp_path / "hf-cache"
    plain_chat_tpl = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
    _write_hf_repo(
        hf_root,
        "acme/Demo-MoE-GGUF",
        (
            "Demo-00001-of-00002.gguf",
            "Demo-00002-of-00002.gguf",
            "mmproj-f16.gguf",
        ),
        template=plain_chat_tpl,
    )
    empty_ollama = tmp_path / "empty-ollama"
    empty_ollama.mkdir()

    report: dict[str, Any] = scan_local_environment(
        ollama_dir=empty_ollama,
        hf_cache_dir=hf_root,
        vram_gib=24,
        ram_gib=32,
        require_tools=True,
    )
    assert report["scanned_count"] == 1
    assert report["models"][0]["label"] == "acme/Demo-MoE-GGUF/Demo-00001-of-00002.gguf"
    assert report["launch_command"] is not None
    assert report["launch_command"].startswith("llama-server -m ")
    assert "chat_template_no_tools" in report["models"][0]["finding_codes"]

    # Explicit `tenet inspect --json` WITHOUT `--require-tools` must respect require_tools=False.
    rc_no_tools = tenet_cli.main(
        [
            "inspect",
            "--json",
            "--ollama-dir",
            str(empty_ollama),
            "--hf-cache-dir",
            str(hf_root),
        ]
    )
    assert rc_no_tools == 0
    no_tools_payload = json.loads(capsys.readouterr().out)
    assert "chat_template_no_tools" not in no_tools_payload["models"][0]["finding_codes"]

    assert tenet_cli.main(["inspect", "--fix-ollama"]) == 78


def test_zero_arg_fit_llama_args_completions_and_live_llama_server_flags(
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

    assert tenet_cli.main(["completions", "zsh"]) == 0
    zsh_out = capsys.readouterr().out
    assert "'build:" in zsh_out

    assert tenet_cli.main(["completions", "fish"]) == 0
    fish_out = capsys.readouterr().out
    assert "-a 'build'" in fish_out

    svg_text = (REPO_ROOT / "assets" / "tenet-square.svg").read_text(encoding="utf-8")
    assert "--draft-max" not in svg_text

    llama_bin = shutil.which("llama-server")
    if llama_bin:
        help_proc = subprocess.run(
            [llama_bin, "--help"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        help_text = help_proc.stdout + "\n" + help_proc.stderr
        removed_flags: set[str] = set()
        for line in help_text.splitlines():
            if "has been removed" in line:
                prefix = line.split("has been removed", 1)[0]
                removed_flags.update(re.findall(r"--[a-z0-9-]+", prefix))
        svg_cmd_match = re.search(r"(llama-server\s+[^<]+)", svg_text)
        assert svg_cmd_match is not None
        for cmd in (args12["command"], args36["command"], svg_cmd_match.group(1)):
            for tok in shlex.split(cmd):
                if tok.startswith("--"):
                    flag = tok.split("=", 1)[0]
                    assert flag not in removed_flags, f"removed llama-server flag {flag} in {cmd}"
                    assert flag in help_text, f"unknown llama-server flag {flag} in {cmd}"
