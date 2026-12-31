"""OS-level sandbox auto-wrapper (macOS Seatbelt and Linux bubblewrap)."""

from __future__ import annotations

import os
import resource
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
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
SENSITIVE_KERNEL_DIRS: tuple[str, ...] = (
    "/sys/firmware",
    "/sys/kernel/debug",
    "/sys/kernel/security",
    "/proc/acpi",
    "/proc/scsi",
)
SENSITIVE_KERNEL_FILES: tuple[str, ...] = (
    "/proc/kcore",
    "/proc/kallsyms",
    "/proc/keys",
    "/proc/timer_list",
    "/proc/sysrq-trigger",
)
GPU_DEVICE_NAMES: tuple[str, ...] = (
    "nvidiactl",
    "nvidia-uvm",
    "nvidia-uvm-tools",
    "nvidia-modeset",
    "dri",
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
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5.0, check=False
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
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--unshare-net",
            "--die-with-parent",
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
    for d in allow_write_dirs:
        for p in dict.fromkeys((os.path.abspath(str(d)), str(Path(d).resolve()))):
            escaped = _escape_profile_string(p)
            lines.append(f'(allow network-outbound (subpath "{escaped}"))')
            lines.append(f'(allow network-inbound (subpath "{escaped}"))')
    return "\n".join(lines) + "\n"


def build_linux_bwrap_argv(
    argv: Sequence[str],
    *,
    allow_write_dirs: Sequence[Path] | None = None,
    home_dir: Path | None = None,
    gpu_passthrough: bool = False,
    dev_root: Path = Path("/dev"),
    kernel_dirs: Sequence[str] = SENSITIVE_KERNEL_DIRS,
    kernel_files: Sequence[str] = SENSITIVE_KERNEL_FILES,
) -> list[str]:
    wrapped = [
        "bwrap",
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
        "--die-with-parent",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
    ]
    if gpu_passthrough and dev_root.is_dir():
        for node in sorted(dev_root.iterdir()):
            name = node.name
            is_nvidia_dev = name.startswith("nvidia") and name[len("nvidia") :].isdigit()
            if name in GPU_DEVICE_NAMES or is_nvidia_dev:
                wrapped.extend(["--dev-bind", str(node), f"/dev/{name}"])
    for d in allow_write_dirs or ():
        path = Path(d)
        if path.is_dir():
            resolved = str(path.resolve())
            wrapped.extend(["--bind", resolved, resolved])
    home = home_dir or Path.home()
    for rel in SECRET_SUBPATHS:
        secret = home / rel
        try:
            if secret.is_dir():
                wrapped.extend(["--tmpfs", str(secret.resolve())])
            elif secret.is_file():
                wrapped.extend(["--ro-bind", "/dev/null", str(secret.resolve())])
        except OSError:
            continue
    for p in kernel_dirs:
        try:
            if Path(p).is_dir():
                wrapped.extend(["--tmpfs", str(p)])
        except OSError:
            continue
    for p in kernel_files:
        try:
            if Path(p).is_file():
                wrapped.extend(["--ro-bind", "/dev/null", str(p)])
        except OSError:
            continue
    return [*wrapped, "--", *argv]


def apply_sandbox_rlimits(
    *, max_file_bytes: int | None = 512 * 1024 * 1024, disable_core_dumps: bool = True
) -> None:
    if disable_core_dumps:
        try:
            _soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0 if hard >= 0 else hard))
        except (OSError, ValueError):
            pass
    if max_file_bytes is not None:
        try:
            _soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
            if hard == resource.RLIM_INFINITY:
                resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, hard))
            elif hard > 0:
                resource.setrlimit(resource.RLIMIT_FSIZE, (min(max_file_bytes, hard), hard))
        except (OSError, ValueError):
            pass


def make_sandbox_preexec_fn(
    *, max_file_bytes: int | None = 512 * 1024 * 1024, disable_core_dumps: bool = True
) -> Callable[[], None]:
    def _preexec() -> None:
        apply_sandbox_rlimits(max_file_bytes=max_file_bytes, disable_core_dumps=disable_core_dumps)

    return _preexec


def wrap_os_sandbox(
    argv: Sequence[str],
    *,
    tmp_dir: Path,
    allow_write_dirs: Sequence[Path] | None = None,
    os_sandbox: str = "auto",
    home_dir: Path | None = None,
    gpu_passthrough: bool = False,
    dev_root: Path = Path("/dev"),
) -> list[str]:
    backend = resolve_os_sandbox_backend(os_sandbox, scan_only=False)
    write_dirs = list(allow_write_dirs) if allow_write_dirs is not None else [tmp_dir]
    if backend == "seatbelt":
        policy_path = Path(tmp_dir) / "policy.sb"
        profile = build_seatbelt_profile(write_dirs, home_dir=home_dir)
        policy_path.write_text(profile, encoding="utf-8")
        sb_bin = shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec"
        return [sb_bin, "-f", str(policy_path), *argv]
    if backend == "bwrap":
        bw_bin = shutil.which("bwrap") or "/usr/bin/bwrap"
        wrapped = build_linux_bwrap_argv(
            argv,
            allow_write_dirs=write_dirs,
            home_dir=home_dir,
            gpu_passthrough=gpu_passthrough,
            dev_root=dev_root,
        )
        wrapped[0] = bw_bin
        return wrapped
    return list(argv)
