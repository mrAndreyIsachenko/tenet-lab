"""Tests for scripts/remote/run_wave.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "remote"))

import run_wave  # noqa: E402

PY = sys.executable


def test_load_env_file_parses_and_pins_flags(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "\n"
        "HF_TOKEN=abc123\n"
        'QUOTED="double quoted"\n'
        "SINGLE='single quoted'\n"
        "SPACED = spaced value \n"
        "NO_EQUALS_LINE\n"
    )
    env: dict[str, str] = {}
    run_wave.load_env_file(env_file, env)

    assert env["HF_TOKEN"] == "abc123"
    assert env["QUOTED"] == "double quoted"
    assert env["SINGLE"] == "single quoted"
    assert env["SPACED"] == "spaced value"
    assert "NO_EQUALS_LINE" not in env
    assert env["UV_NO_SYNC"] == "1"
    assert env["SKIP_UV_SYNC"] == "1"


def test_load_env_file_pins_flags_even_without_file(tmp_path: Path) -> None:
    env: dict[str, str] = {}
    run_wave.load_env_file(tmp_path / "missing.env", env)
    assert env["UV_NO_SYNC"] == "1"
    assert env["SKIP_UV_SYNC"] == "1"


def test_build_wave_commands_wave1() -> None:
    cmds = run_wave.build_wave_commands(1)

    assert len(cmds) == 2  # 1 foundry model + 1 gguf ladder batch
    foundry = cmds[0]
    assert foundry[0] == PY
    assert foundry[1] == "scripts/run_tenet_v3_foundry.py"
    assert foundry[foundry.index("--model-id") + 1] == "Tenet-30B-A3B-GLM4.7-Unslop-v3"
    assert foundry[foundry.index("--release-id") + 1] == "Tenet-30B-A3B-GLM4.7-Unslop-v3"
    for flag in (
        "--download",
        "--run-fight-card-gate",
        "--run-strata-bench",
        "--run-open-evals",
        "--upload-hf",
        "--cleanup-cache",
        "--keep-going-on-gate-fail",
    ):
        assert flag in foundry
    assert foundry[foundry.index("--eval-suite") + 1] == "full"
    assert foundry[foundry.index("--mmlu-pro-limit") + 1] == "72"

    gguf = cmds[1]
    assert gguf[0] == PY
    assert gguf[1] == "scripts/hub/build_gguf_ladder.py"
    ids = [gguf[i + 1] for i, tok in enumerate(gguf) if tok == "--model-id"]
    assert ids == [
        "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
        "Tenet-30B-A3B-GLM4.7-Unslop-v3",
    ]
    assert gguf[gguf.index("--llama-cpp-dir") + 1] == "/mnt/nvme/llama.cpp"
    assert gguf[gguf.index("--work-dir") + 1] == "/mnt/nvme/gguf_work"
    assert gguf[gguf.index("--threads") + 1] == "16"
    assert "--upload" in gguf
    assert "--ensure-llama-cpp" in gguf
    assert "--skip-existing-remote" in gguf


def test_build_wave_commands_wave2_no_gguf() -> None:
    cmds = run_wave.build_wave_commands(2)

    assert len(cmds) == 4  # four foundry models, no gguf batch
    ids = [c[c.index("--model-id") + 1] for c in cmds]
    assert ids == [
        "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
        "Tenet-106B-A12B-GLM4.5-Unslop-v3",
        "Tenet-125B-A6B-Qwen3.8-Unslop-v3",
        "Tenet-32B-A3B-GLM4.5-Unslop-v3",
    ]
    assert all(c[1] == "scripts/run_tenet_v3_foundry.py" for c in cmds)
    assert not any("build_gguf_ladder.py" in c for c in cmds)


def test_build_wave_commands_overrides() -> None:
    cmds = run_wave.build_wave_commands(
        1,
        models=["Custom-Model-v1"],
        mmlu_pro_limit=10,
        eval_suite="smoke",
        skip_gguf=True,
    )
    assert len(cmds) == 1
    c = cmds[0]
    assert c[c.index("--model-id") + 1] == "Custom-Model-v1"
    assert c[c.index("--mmlu-pro-limit") + 1] == "10"
    assert c[c.index("--eval-suite") + 1] == "smoke"


def test_main_dry_run_wave1(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    env_file = tmp_path / "env"
    env_file.write_text("HF_TOKEN=x\n")

    rc = run_wave.main(["--wave", "1", "--dry-run", "--env-file", str(env_file)])

    assert rc == 0
    out = capsys.readouterr().out
    cmds = json.loads(out)
    assert len(cmds) == 2
    assert cmds[0][1] == "scripts/run_tenet_v3_foundry.py"
    assert cmds[1][1] == "scripts/hub/build_gguf_ladder.py"


def test_main_unknown_wave_rejected() -> None:
    with pytest.raises(SystemExit):
        run_wave.main(["--wave", "3", "--dry-run"])


def _fake_runner(exit_code: int | None):
    """Return a subprocess.run stand-in that fails the first child command.

    The s3-sync-up call inside the finally block is recorded instead of
    raised against. ``exit_code=None`` means the child succeeds.
    """
    calls: list[list[str]] = []

    def fake_run(cmd, check=True, **kwargs):
        if cmd[:2] == ["bash", "scripts/remote/nebius_ctl.sh"]:
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0)
        if exit_code is None:
            return subprocess.CompletedProcess(cmd, 0)
        raise subprocess.CalledProcessError(exit_code, cmd)

    return fake_run, calls


@pytest.mark.parametrize("child_code", [2, 78])
def test_main_deterministic_child_exit_maps_to_78(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, child_code: int
) -> None:
    fake_run, sync_calls = _fake_runner(child_code)
    monkeypatch.setattr(run_wave.subprocess, "run", fake_run)

    env_file = tmp_path / "env"
    env_file.write_text("HF_TOKEN=x\n")

    rc = run_wave.main(["--wave", "1", "--env-file", str(env_file)])

    assert rc == run_wave.EX_CONFIG == 78
    assert sync_calls, "s3-sync-up must still run in the finally block"


def test_main_transient_child_exit_code_returns_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_run, sync_calls = _fake_runner(1)
    monkeypatch.setattr(run_wave.subprocess, "run", fake_run)

    env_file = tmp_path / "env"
    env_file.write_text("HF_TOKEN=x\n")

    rc = run_wave.main(["--wave", "1", "--env-file", str(env_file)])

    assert rc == 1
    assert sync_calls, "s3-sync-up must still run in the finally block"


def test_env_runtime_overrides_stale_instance_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / "env"
    env_file.write_text("HF_TOKEN=x\nNEBIUS_INSTANCE_ID=stale-id\n")
    (tmp_path / ".env.runtime").write_text("NEBIUS_INSTANCE_ID=fresh-id\n")

    environ: dict[str, str] = {}
    run_wave.load_env_file(env_file, environ)
    run_wave.load_env_file(tmp_path / ".env.runtime", environ)

    assert environ["NEBIUS_INSTANCE_ID"] == "fresh-id"
    assert environ["HF_TOKEN"] == "x"


def test_env_runtime_absent_leaves_base_env_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / "env"
    env_file.write_text("HF_TOKEN=x\nNEBIUS_INSTANCE_ID=stale-id\n")

    environ: dict[str, str] = {}
    monkeypatch.setattr(run_wave.os, "environ", environ)

    rc = run_wave.main(["--wave", "1", "--dry-run", "--env-file", str(env_file)])

    assert rc == 0
    assert environ["HF_TOKEN"] == "x"
    assert environ["NEBIUS_INSTANCE_ID"] == "stale-id"
