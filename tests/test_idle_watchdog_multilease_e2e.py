"""Zero-mock E2E tests for the multi-lease idle watchdog."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WATCHDOG = REPO_ROOT / "scripts" / "remote" / "idle_watchdog.sh"


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _nebius_recorder(bin_dir: Path) -> Path:
    log = bin_dir / "nebius_calls.log"
    script = bin_dir / "nebius"
    _make_executable(
        script,
        f'#!/usr/bin/env bash\necho "$@" >> "{log}"\nexit 0\n',
    )
    return log


def _lease(
    *,
    status: str,
    pid: int,
    now: datetime,
    progress_ago_sec: int = 0,
) -> dict:
    progress = now - timedelta(seconds=progress_ago_sec)
    return {
        "status": status,
        "attempt": 1,
        "max_attempts": 3,
        "supervisor_pid": pid,
        "worker_pgid": None,
        "started_at": _iso(now - timedelta(minutes=5)),
        "updated_at": _iso(now),
        "last_progress_at": _iso(progress),
    }


def _stop_watchdog(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _wait_for_exit(proc: subprocess.Popen, timeout: float) -> int:
    return proc.wait(timeout=timeout)


def _base_env(workdir: Path, results: Path, bin_dir: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["TENET_WORKDIR"] = str(workdir)
    env["RESULTS_DIR"] = str(results)
    env["CHECK_INTERVAL_SEC"] = "1"
    env["NEBIUS_INSTANCE_ID"] = "test-instance-123"
    env["NEBIUS_PROJECT_ID"] = ""
    if bin_dir is not None:
        env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    return env


def test_multilease_race_protection(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    results = workdir / "results"
    leases = results / ".pod_leases"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    workdir.mkdir(parents=True)
    leases.mkdir(parents=True)

    # GPU shim always reports 0% utilization.
    _make_executable(
        bin_dir / "nvidia-smi",
        "#!/usr/bin/env bash\necho 0\n",
    )
    nebius_log = _nebius_recorder(bin_dir)

    child = subprocess.Popen(["sleep", "30"])
    try:
        now = datetime.now(UTC)
        _write_json(
            results / ".pod_status.json",
            _lease(status="DONE", pid=child.pid, now=now),
        )
        _write_json(
            leases / "session_a.json",
            _lease(status="DONE", pid=child.pid, now=now),
        )
        _write_json(
            leases / "session_b.json",
            _lease(status="RUNNING", pid=child.pid, now=now),
        )

        env = _base_env(workdir, results, bin_dir)
        proc = subprocess.Popen(
            ["bash", str(WATCHDOG), "2", "5"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            time.sleep(2.5)
            assert proc.poll() is None, "watchdog stopped while a live lease was active"
            assert not (results / ".pod_stop_reason.json").exists()

            # Complete the live lease while the watchdog is still running.
            _write_json(
                leases / "session_b.json",
                _lease(status="DONE", pid=child.pid, now=datetime.now(UTC)),
            )
            rc = _wait_for_exit(proc, timeout=6.0)
            assert rc == 0
        finally:
            _stop_watchdog(proc)

        assert (results / ".pod_stop_reason.json").exists()
        reason = json.loads((results / ".pod_stop_reason.json").read_text(encoding="utf-8"))
        assert reason["reason"] == "idle_gpu"
        calls = nebius_log.read_text(encoding="utf-8")
        assert "compute instance stop" in calls
    finally:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()


def test_cpu_only_node_without_nvidia_smi(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    results = workdir / "results"
    bin_dir = tmp_path / "cpu-bin"
    bin_dir.mkdir(parents=True)
    workdir.mkdir(parents=True)
    results.mkdir(parents=True)

    # Only basic POSIX utilities + a real nebius recorder; no nvidia-smi.
    posix_tools = (
        "bash",
        "sh",
        "awk",
        "date",
        "mv",
        "sleep",
        "python3",
        "tr",
        "cat",
        "env",
        "mkdir",
    )
    for name in posix_tools:
        src = shutil.which(name)
        if src:
            (bin_dir / name).symlink_to(src)
    timeout_src = shutil.which("timeout")
    if timeout_src:
        (bin_dir / "timeout").symlink_to(timeout_src)
    nebius_log = _nebius_recorder(bin_dir)

    env = _base_env(workdir, results, bin_dir)
    env["POD_PROFILE"] = "cpu-bounty"
    # Ensure nvidia-smi is genuinely absent from this PATH.
    env["PATH"] = f"{bin_dir}"
    proc = subprocess.Popen(
        ["bash", str(WATCHDOG), "2", "5"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        rc = _wait_for_exit(proc, timeout=12.0)
    except subprocess.TimeoutExpired:
        _stop_watchdog(proc)
        raise
    assert rc == 0, proc.stdout.read() if proc.stdout else ""

    assert (results / ".pod_stop_reason.json").exists()
    reason = json.loads((results / ".pod_stop_reason.json").read_text(encoding="utf-8"))
    assert reason["reason"] == "idle_cpu"
    calls = nebius_log.read_text(encoding="utf-8")
    assert "compute instance stop" in calls


def test_stalled_lease_in_leases_dir_sets_worker_stalled(tmp_path: Path) -> None:
    workdir = tmp_path / "work"
    results = workdir / "results"
    leases = results / ".pod_leases"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    workdir.mkdir(parents=True)
    leases.mkdir(parents=True)
    nebius_log = _nebius_recorder(bin_dir)

    child = subprocess.Popen(["sleep", "30"])
    try:
        now = datetime.now(UTC)
        _write_json(
            results / ".pod_status.json",
            _lease(status="DONE", pid=child.pid, now=now),
        )
        _write_json(
            leases / "session_stalled.json",
            _lease(status="RUNNING", pid=child.pid, now=now, progress_ago_sec=3600),
        )
        # Deterministic zero CPU load via the supported override.
        util_file = tmp_path / "cpu_util.txt"
        util_file.write_text("0", encoding="utf-8")

        env = _base_env(workdir, results, bin_dir)
        env["POD_PROFILE"] = "cpu-bounty"
        env["POD_CPU_UTIL_FILE"] = str(util_file)
        proc = subprocess.Popen(
            ["bash", str(WATCHDOG), "2", "5"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            rc = _wait_for_exit(proc, timeout=12.0)
        except subprocess.TimeoutExpired:
            _stop_watchdog(proc)
            raise
        assert rc == 0, proc.stdout.read() if proc.stdout else ""

        assert (results / ".pod_stop_reason.json").exists()
        reason = json.loads((results / ".pod_stop_reason.json").read_text(encoding="utf-8"))
        assert reason["reason"] == "worker_stalled"
        calls = nebius_log.read_text(encoding="utf-8")
        assert "compute instance stop" in calls
    finally:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
