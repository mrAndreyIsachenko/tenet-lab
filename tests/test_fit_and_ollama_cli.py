"""Zero-download fit planning, VRAM detection, and Ollama export CLI coverage."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")

from safetensors.torch import save_file  # noqa: E402

from sml import tenet_cli  # noqa: E402
from sml.surgery import llama_args  # noqa: E402

_MOE_CONFIG = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "num_hidden_layers": 40,
    "num_nextn_predict_layers": 1,
    "num_experts": 256,
    "hidden_size": 2048,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "vocab_size": 248320,
}


def _write_config(root: Path, config: dict, *, extra: dict[str, object] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    for name, payload in (extra or {}).items():
        (root / name).write_text(json.dumps(payload), encoding="utf-8")
    return root


def _packed_moe_checkpoint(root: Path) -> Path:
    torch.manual_seed(11)
    pre = "model.language_model.layers.0"
    shard = {
        f"{pre}.mlp.gate.weight": torch.rand(8, 16) + 0.5,
        f"{pre}.mlp.gate.e_score_correction_bias": torch.zeros(8),
        f"{pre}.mlp.experts.gate_up_proj": torch.rand(8, 24, 16) + 0.5,
        f"{pre}.mlp.experts.down_proj": torch.rand(8, 16, 12) + 0.5,
        f"{pre}.mlp.shared_expert.down_proj.weight": torch.rand(16, 12),
        f"{pre}.mlp.shared_expert_gate.weight": torch.rand(1, 16),
    }
    root.mkdir(parents=True, exist_ok=True)
    save_file(shard, str(root / "model-00001-of-00001.safetensors"))
    index = {
        "metadata": {"total_size": 0},
        "weight_map": {name: "model-00001-of-00001.safetensors" for name in shard},
    }
    (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    config = {
        "text_config": {
            "num_experts": 8,
            "num_experts_per_tok": 4,
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "vocab_size": 512,
        }
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8"
    )
    return root


def _no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_detect_vram_nvidia_smi_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_cuda(monkeypatch)
    monkeypatch.setattr(
        llama_args.subprocess,
        "check_output",
        lambda *a, **kw: "12288\n",
    )
    assert llama_args.detect_local_vram_gib("auto") == (12.0, "cuda")


def _drm_root(tmp_path: Path) -> Path:
    root = tmp_path / "drm"
    for card, value in (("card0", 16 * 1024 * 1024), ("card1", 16 * 1024**3)):
        node = root / card / "device"
        node.mkdir(parents=True)
        (node / "mem_info_vram_total").write_text(str(value), encoding="utf-8")
    return root


def test_detect_vram_drm_sysfs_skips_display_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_cuda(monkeypatch)
    monkeypatch.setattr(llama_args, "_DRM_SYSFS_ROOT", _drm_root(tmp_path))

    def _missing(*_a: object, **_kw: object) -> str:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(llama_args.subprocess, "check_output", _missing)
    assert llama_args.detect_local_vram_gib("auto") == (16.0, "vulkan")
    assert llama_args.detect_local_vram_gib("rocm") == (16.0, "rocm")


def test_detect_vram_cpu_meminfo_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_cuda(monkeypatch)
    (tmp_path / "drm").mkdir()
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       33554432 kB\n", encoding="utf-8")
    monkeypatch.setattr(llama_args, "_DRM_SYSFS_ROOT", tmp_path / "drm")
    monkeypatch.setattr(llama_args, "_PROC_MEMINFO_PATH", meminfo)

    def _missing(*_a: object, **_kw: object) -> str:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(llama_args.subprocess, "check_output", _missing)
    assert llama_args.detect_local_vram_gib("auto") == (24.0, "cpu")


def test_fit_cli_moe_41_block_plan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _write_config(tmp_path / "moe41", _MOE_CONFIG)
    code = tenet_cli.main(["fit", str(root), "--vram", "12", "--quant", "Q4_K_M", "--json"])
    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["fits_unpruned"] is False
    assert plan["fits_after_compact"] is True
    assert 8 <= plan["recommended_experts"] < 256
    assert plan["num_mtp_layers"] == 1


def test_fit_plan_estimates_vram_cliff_tok_s_speedup(tmp_path: Path) -> None:
    from io import StringIO

    from rich.console import Console

    from sml.surgery import fit_planner

    root = _write_config(tmp_path / "moe35", _MOE_CONFIG)
    plan = fit_planner.plan_hardware_fit(root, vram_gib=12, backend="metal", quant="Q4_K_M")
    assert plan["fits_unpruned"] is False
    assert plan["fits_after_compact"] is True
    row = next(item for item in plan["quant_table"] if item["quant"] == "Q4_K_M")
    assert row["fits_unpruned"] is False
    assert row["fits_compacted"] is True
    assert row["est_compacted_tok_s"] > row["est_unpruned_tok_s"] * 2.5
    assert row["speedup_vs_unpruned_x"] >= 2.5

    buffer = StringIO()
    fit_planner.render_fit_plan_table(plan, Console(file=buffer, width=120))
    output = buffer.getvalue()
    assert "Est. tok/s" in output
    assert "x)" in output


def test_fit_cli_concurrency_scales_kv_cache_and_compaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _write_config(tmp_path / "moe24", _MOE_CONFIG)
    base = ["fit", str(root), "--vram", "24", "--ctx-size", "16384", "--json"]
    assert tenet_cli.main([*base, "--concurrency", "1"]) == 0
    plan1 = json.loads(capsys.readouterr().out)
    assert tenet_cli.main([*base, "--concurrency", "4"]) == 0
    plan4 = json.loads(capsys.readouterr().out)
    assert plan4["concurrency"] == 4
    assert plan4["kv_cache_gib"] == pytest.approx(plan4["kv_cache_per_slot_gib"] * 4, abs=0.05)
    assert plan4["kv_cache_gib"] > plan1["kv_cache_gib"]
    assert tenet_cli.main([*base, "--concurrency", "0"]) == 78
    capsys.readouterr()


def test_fit_and_compact_remote_download_zero_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import huggingface_hub

    config_path = _write_config(tmp_path / "cfg", _MOE_CONFIG) / "config.json"
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: str(config_path))

    def _forbidden(**_kw: object) -> str:
        raise AssertionError("must not download weights")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _forbidden)

    fit_code = tenet_cli.main(["fit", "Qwen/Qwen3.6-35B-A3B", "--vram", "12", "--json"])
    assert fit_code == 0
    assert json.loads(capsys.readouterr().out)["is_moe"] is True

    compact_code = tenet_cli.main(
        ["compact", "Qwen/Qwen3.6-35B-A3B", "--fit-vram", "12", "--dry-run", "--json"]
    )
    assert compact_code == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "tenet.fit.v1"


def test_compact_fit_vram_writes_modelfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from sml.surgery import fit_planner

    monkeypatch.setattr(
        fit_planner,
        "plan_hardware_fit",
        lambda *_a, **_kw: {
            "schema": "tenet.fit.v1",
            "model_label": "tiny-moe",
            "is_moe": True,
            "num_experts": 8,
            "recommended_experts": 4,
        },
    )
    root = _packed_moe_checkpoint(tmp_path / "ckpt")
    out = tmp_path / "out"
    code = tenet_cli.main(
        [
            "compact",
            str(root),
            "--fit-vram",
            "12",
            "--output-dir",
            str(out),
            "--modelfile",
            "--terse",
            "--json",
        ]
    )
    assert code == 0
    capsys.readouterr()
    modelfile = out / "Modelfile"
    assert modelfile.is_file()
    body = modelfile.read_text(encoding="utf-8")
    assert 'PARAMETER stop "<|im_end|>"' in body
    assert "SYSTEM" in body


def test_compact_export_gguf_and_ollama_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _packed_moe_checkpoint(tmp_path / "ckpt")
    out = tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{out.name}-bf16.gguf").write_bytes(b"GGUF")
    convert = tmp_path / "convert_hf_to_gguf.py"
    convert.write_text("# fake converter\n", encoding="utf-8")

    calls: list[list[str]] = []

    def _record(cmd, *a, **kw):  # noqa: ANN001, ANN002, ANN003
        calls.append([str(part) for part in cmd])
        for part in cmd[1:]:
            text = str(part)
            if text.endswith(".gguf"):
                target = Path(text)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"GGUF")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _record)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")

    code = tenet_cli.main(
        [
            "compact",
            str(root),
            "--target-experts",
            "4",
            "--output-dir",
            str(out),
            "--export-gguf",
            "Q4_K_M",
            "--ollama",
            "tenet-test",
            "--convert-script",
            str(convert),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ollama_export"]["ollama_tag"] == "tenet-test"
    assert any(str(convert) in " ".join(cmd) for cmd in calls)
    assert any("llama-quantize" in cmd[0] for cmd in calls)
    quant_cmd = next(cmd for cmd in calls if "llama-quantize" in cmd[0])
    assert any("Q8_0" in arg for arg in quant_cmd)
    assert any(cmd[1] == "create" and "tenet-test" in cmd for cmd in calls)
    assert (out / "Modelfile").is_file()


def test_compact_requires_target_or_fit_vram(tmp_path: Path) -> None:
    root = _packed_moe_checkpoint(tmp_path / "ckpt")
    assert tenet_cli.main(["compact", str(root), "--dry-run"]) == 78


def test_quant_modelfile_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _write_config(
        tmp_path / "qckpt",
        {"model_type": "qwen3", "num_hidden_layers": 2, "hidden_size": 64},
        extra={"tokenizer_config": {"eos_token": "<|im_end|>"}},
    )
    code = tenet_cli.main(
        ["quant", str(root), "--backend", "gguf", "--modelfile", "--terse", "--json"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    modelfile = Path(payload["modelfile_path"])
    assert modelfile.is_file()
    assert "SYSTEM" in modelfile.read_text(encoding="utf-8")


def test_tenet_help_lists_subcommands_and_square(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        tenet_cli.main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    for command in ("fit", "compact", "quant", "llama-args", "audit", "lint"):
        assert command in out

    from rich.console import Console

    from sml.sator_square import render_square_frame

    console = Console(record=True, width=120)
    console.print(render_square_frame(active_index=2, phase=12, compact=False))
    rendered = console.export_text()
    assert "fit" in rendered
    assert "compact" in rendered


def test_update_check_version_comparison() -> None:
    from sml import update_check

    assert update_check.is_newer_version("0.3.8", "0.3.9") is True
    assert update_check.is_newer_version("0.3.8", "0.3.10") is True
    assert update_check.is_newer_version("0.3.8", "0.3.8") is False
    assert update_check.is_newer_version("0.3.9", "0.3.8") is False
    assert update_check.is_newer_version("0.3.8", "0.3.9rc1") is False
    assert update_check.parse_release_tuple(" v0.3.8 ") == (0, 3, 8)
    assert update_check.parse_release_tuple("0.3.8dev0") is None


@pytest.mark.parametrize(
    ("argv", "env", "tty", "expected"),
    [
        (["--json"], {}, True, False),
        (["--raw-args"], {}, True, False),
        (["--help"], {}, True, False),
        ([], {}, False, False),
        ([], {"TENET_NO_UPDATE_CHECK": "1"}, True, False),
        ([], {"CI": "true"}, True, False),
        ([], {"DO_NOT_TRACK": "1"}, True, False),
        (["print-gguf-args", "--recipe", "x"], {}, True, False),
        (["audit", "."], {}, True, False),
        (["audit", "--scan-only", "."], {}, True, False),
        (["inspect", "model.gguf"], {}, True, False),
        ([], {"CI": "0"}, True, True),
        ([], {}, True, True),
    ],
)
def test_should_check_for_updates_suppression(
    argv: list[str],
    env: dict[str, str],
    tty: bool,
    expected: bool,
) -> None:
    from sml import update_check

    assert update_check.should_check_for_updates(argv, env=env, stderr_isatty=tty) is expected


def test_maybe_notify_pypi_update_cache_and_fresh_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import time

    from sml import update_check

    cache = tmp_path / "cache" / "update_check.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(
        json.dumps({"checked_at": time.time() - 60.0, "latest_version": "0.3.9"}),
        encoding="utf-8",
    )

    def _must_not_fetch(*args: object, **kwargs: object) -> str:
        raise AssertionError("cache hit must not hit the network")

    monkeypatch.setattr(update_check, "fetch_pypi_latest_version", _must_not_fetch)
    hit_stderr = io.StringIO()
    assert (
        update_check.maybe_notify_pypi_update(
            [],
            current_version="0.3.8",
            cache_path=cache,
            env={},
            stderr_isatty=True,
            stderr=hit_stderr,
        )
        is True
    )
    hit_text = hit_stderr.getvalue()
    assert "0.3.8 -> 0.3.9" in hit_text
    assert "pip install -U tenet-lab" in hit_text

    fresh_cache = tmp_path / "fresh" / "update_check.json"
    monkeypatch.setattr(update_check, "fetch_pypi_latest_version", lambda *a, **kw: "0.3.10")
    fresh_stderr = io.StringIO()
    assert (
        update_check.maybe_notify_pypi_update(
            [],
            current_version="0.3.8",
            cache_path=fresh_cache,
            env={},
            stderr_isatty=True,
            stderr=fresh_stderr,
        )
        is True
    )
    assert "0.3.8 -> 0.3.10" in fresh_stderr.getvalue()
    payload = json.loads(fresh_cache.read_text(encoding="utf-8"))
    assert payload["latest_version"] == "0.3.10"

    def _raise_oserror(*args: object, **kwargs: object) -> str:
        raise OSError("network down")

    monkeypatch.setattr(update_check, "fetch_pypi_latest_version", _raise_oserror)
    silent_stderr = io.StringIO()
    assert (
        update_check.maybe_notify_pypi_update(
            [],
            current_version="0.3.8",
            cache_path=tmp_path / "miss" / "update_check.json",
            env={},
            stderr_isatty=True,
            stderr=silent_stderr,
        )
        is False
    )
    assert silent_stderr.getvalue() == ""
