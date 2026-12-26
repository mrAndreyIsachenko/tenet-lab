"""OS-level sandbox auto-wrapper (macOS Seatbelt and Linux bubblewrap)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

SECRET_SUBPATHS: tuple[str, ...] = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".docker",
    ".nebius",
    ".config/gcloud",
    ".npmrc",
    ".pypirc",
    ".netrc",
)
OsSandboxBackend = Literal["seatbelt", "bwrap", "in_process_only"]
IsolationBackend = Literal["seatbelt", "bwrap", "in_process_only", "none"]
OsSandboxMode = Literal["auto", "off", "require"]

_PROBED_BACKEND: OsSandboxBackend | None = None


def reset_os_sandbox_probe_cache() -> None:
    global _PROBED_BACKEND
    _PROBED_BACKEND = None


def _probe_ok(cmd: list[str]) -> bool:
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1.0, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def probe_os_sandbox_backend() -> OsSandboxBackend:
    """Probe once per process for a functional OS-level sandbox backend."""
    global _PROBED_BACKEND
    if _PROBED_BACKEND is not None:
        return _PROBED_BACKEND
    backend: OsSandboxBackend = "in_process_only"
    if sys.platform == "darwin":
        sb_bin = shutil.which("sandbox-exec")
        cmd = [sb_bin or "sandbox-exec", "-p", "(version 1)(allow default)", "/usr/bin/true"]
        if sb_bin and _probe_ok(cmd):
            backend = "seatbelt"
    elif sys.platform.startswith("linux"):
        bw_bin = shutil.which("bwrap")
        cmd = [
            bw_bin or "bwrap",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--unshare-net",
            "--",
            "/bin/true",
        ]
        if bw_bin and _probe_ok(cmd):
            backend = "bwrap"
    _PROBED_BACKEND = backend
    return backend


def resolve_os_sandbox_backend(
    os_sandbox: str = "auto", *, scan_only: bool = False
) -> IsolationBackend:
    if os_sandbox not in ("auto", "off", "require"):
        raise ValueError(f"Invalid os_sandbox mode: {os_sandbox!r}")
    if scan_only:
        return "none"
    if os_sandbox == "off":
        return "in_process_only"
    backend = probe_os_sandbox_backend()
    if os_sandbox == "require" and backend == "in_process_only":
        raise RuntimeError(
            "OS-level sandbox required (--require-os-sandbox), but neither macOS "
            "sandbox-exec nor functional Linux bwrap is available."
        )
    return backend


def _escape_profile_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def build_seatbelt_profile(
    allow_write_dirs: Sequence[Path], *, home_dir: Path | None = None
) -> str:
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        '(allow file-write* (literal "/dev/null") (literal "/dev/zero"))',
    ]
    for d in allow_write_dirs:
        for p in dict.fromkeys((os.path.abspath(str(d)), str(Path(d).resolve()))):
            lines.append(f'(allow file-write* (subpath "{_escape_profile_string(p)}"))')
    home = home_dir or Path.home()
    for rel in SECRET_SUBPATHS:
        for p in dict.fromkeys([os.path.abspath(str(home / rel)), str((home / rel).resolve())]):
            e = _escape_profile_string(p)
            lines.append(f'(deny file-read* (literal "{e}") (subpath "{e}"))')
    lines += ["(deny network-outbound)", "(deny network-inbound)", "(allow network* (local unix))"]
    return "\n".join(lines) + "\n"


def wrap_os_sandbox(
    argv: Sequence[str],
    *,
    tmp_dir: Path,
    allow_write_dirs: Sequence[Path] | None = None,
    os_sandbox: str = "auto",
) -> list[str]:
    backend = resolve_os_sandbox_backend(os_sandbox, scan_only=False)
    write_dirs = list(allow_write_dirs) if allow_write_dirs is not None else [tmp_dir]
    if backend == "seatbelt":
        policy_path = Path(tmp_dir) / "policy.sb"
        policy_path.write_text(build_seatbelt_profile(write_dirs), encoding="utf-8")
        sb_bin = shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec"
        return [sb_bin, "-f", str(policy_path), *argv]
    if backend == "bwrap":
        bw_bin = shutil.which("bwrap") or "/usr/bin/bwrap"
        wrapped = [bw_bin, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
        wrapped += ["--tmpfs", "/tmp", "--unshare-net", "--die-with-parent"]
        for d in write_dirs:
            if (res := str(Path(d).resolve())) and Path(d).is_dir():
                wrapped.extend(["--bind", res, res])
        home = Path.home()
        for rel in SECRET_SUBPATHS:
            secret = home / rel
            if secret.is_dir():
                wrapped.extend(["--tmpfs", str(secret.resolve())])
            elif secret.is_file():
                wrapped.extend(["--ro-bind", "/dev/null", str(secret.resolve())])
        return [*wrapped, "--", *argv]
    return list(argv)
