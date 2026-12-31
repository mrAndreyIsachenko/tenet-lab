"""Zero-mock end-to-end tests for OS sandboxing, rlimits, and Linux bwrap argv."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path

from sml.appsec import os_sandbox

_SEATBELT_CHILD = r"""
import contextlib
import json
import os
import socket


def attempt(key, fn):
    try:
        fn()
        results[key] = "ok"
    except OSError as exc:
        results[key] = f"{type(exc).__name__}:{exc.errno}"


def connect_unix(env_key):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(1.0)
    try:
        sock.connect(os.environ[env_key])
    finally:
        sock.close()


results = {}
attempt("write_allow", lambda: open(os.environ["ALLOW_OUT"], "w").write("ok"))
attempt("write_evil", lambda: open(os.environ["EVIL_OUT"], "w").write("ok"))
attempt("read_ssh", lambda: open(os.environ["SSH_SECRET"]).read())
attempt("read_npmrc", lambda: open(os.environ["NPMRC"]).read())
attempt(
    "tcp",
    lambda: socket.create_connection(
        ("127.0.0.1", int(os.environ["TCP_PORT"])), timeout=1.0
    ),
)
attempt("unix_inside", lambda: connect_unix("UNIX_INSIDE_SOCK"))
attempt("unix_host", lambda: connect_unix("UNIX_HOST_SOCK"))
print(json.dumps(results))
"""

_RLIMIT_CHILD = r"""
import contextlib
import json
import os
import resource
import signal
import sys

signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
core_soft, _core_hard = resource.getrlimit(resource.RLIMIT_CORE)
fsize_soft, _fsize_hard = resource.getrlimit(resource.RLIMIT_FSIZE)
base = sys.argv[1]
results = {
    "core_soft": core_soft,
    "fsize_soft": fsize_soft,
}
small = os.path.join(base, "small.bin")
with open(small, "wb") as handle:
    handle.write(b"a" * 8192)
results["small"] = "ok"
big = os.path.join(base, "big.bin")
try:
    with open(big, "wb") as handle:
        handle.write(b"b" * (128 * 1024))
    results["big"] = "ok"
except OSError as exc:
    results["big"] = type(exc).__name__
print(json.dumps(results))
"""


class _LoopbackServers:
    def __init__(self) -> None:
        self._stop = threading.Event()
        self._tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._tcp.bind(("127.0.0.1", 0))
        self._tcp.listen(4)
        self._tcp.settimeout(0.2)
        self.tcp_port = self._tcp.getsockname()[1]
        self.ipc_dir = Path(tempfile.mkdtemp(prefix="tenet_ipc_", dir="/tmp"))
        self.unix_path = self.ipc_dir / "in.sock"
        self.host_unix_path = Path("/tmp") / f"tenet_host_{uuid.uuid4().hex[:10]}.sock"
        for candidate in (self.unix_path, self.host_unix_path):
            if candidate.exists():
                candidate.unlink()
        self._unix = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._unix.bind(str(self.unix_path))
        self._unix.listen(4)
        self._unix.settimeout(0.2)
        self._host_unix = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._host_unix.bind(str(self.host_unix_path))
        self._host_unix.listen(4)
        self._host_unix.settimeout(0.2)
        self._threads = [
            threading.Thread(target=self._accept_loop, args=(self._tcp,), daemon=True),
            threading.Thread(target=self._accept_loop, args=(self._unix,), daemon=True),
            threading.Thread(target=self._accept_loop, args=(self._host_unix,), daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def _accept_loop(self, server: socket.socket) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = server.accept()
            except OSError:
                continue
            with contextlib.suppress(OSError):
                conn.close()

    def close(self) -> None:
        self._stop.set()
        for sock in (self._tcp, self._unix, self._host_unix):
            with contextlib.suppress(OSError):
                sock.close()
        for thread in self._threads:
            thread.join(timeout=5.0)
        for path in (self.unix_path, self.host_unix_path):
            with contextlib.suppress(OSError):
                path.unlink()
        shutil.rmtree(self.ipc_dir, ignore_errors=True)


def test_live_seatbelt_e2e_writes_secrets_and_network(tmp_path: Path) -> None:
    if sys.platform != "darwin":
        return
    if os_sandbox.probe_os_sandbox_backend() != "seatbelt":
        return
    home_dir = tmp_path / "home"
    (home_dir / ".ssh").mkdir(parents=True)
    (home_dir / ".ssh" / "id_ed25519").write_text("private-key", encoding="utf-8")
    (home_dir / ".npmrc").write_text("//registry/:_authToken=secret", encoding="utf-8")
    allow_dir = tmp_path / "allow"
    allow_dir.mkdir()
    evil_dir = tmp_path / "allow_evil"
    evil_dir.mkdir()
    sandbox_tmp = tmp_path / "sandbox_tmp"
    sandbox_tmp.mkdir()
    servers = _LoopbackServers()
    try:
        wrapped = os_sandbox.wrap_os_sandbox(
            [sys.executable, "-c", _SEATBELT_CHILD],
            tmp_dir=sandbox_tmp,
            allow_write_dirs=[allow_dir, servers.ipc_dir],
            os_sandbox="require",
            home_dir=home_dir,
        )
        env = {
            **os.environ,
            "ALLOW_OUT": str(allow_dir / "inside.txt"),
            "EVIL_OUT": str(evil_dir / "outside.txt"),
            "SSH_SECRET": str(home_dir / ".ssh" / "id_ed25519"),
            "NPMRC": str(home_dir / ".npmrc"),
            "TCP_PORT": str(servers.tcp_port),
            "UNIX_INSIDE_SOCK": str(servers.unix_path),
            "UNIX_HOST_SOCK": str(servers.host_unix_path),
            "HOME": str(home_dir),
        }
        proc = subprocess.run(
            wrapped,
            capture_output=True,
            text=True,
            timeout=20,
            env=env,
            check=False,
        )
    finally:
        servers.close()
    assert proc.returncode == 0, proc.stderr
    results = json.loads(proc.stdout.strip().splitlines()[-1])
    assert results["write_allow"] == "ok"
    assert results["write_evil"].startswith("PermissionError:")
    assert results["read_ssh"].startswith("PermissionError:")
    assert results["read_npmrc"].startswith("PermissionError:")
    assert results["tcp"].startswith("PermissionError:")
    assert results["unix_inside"] == "ok"
    assert results["unix_host"].startswith("PermissionError:")


def test_live_preexec_rlimits_and_node_v8(tmp_path: Path) -> None:
    preexec_fn = os_sandbox.make_sandbox_preexec_fn(max_file_bytes=32768, disable_core_dumps=True)
    proc = subprocess.run(
        [sys.executable, "-c", _RLIMIT_CHILD, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=20,
        preexec_fn=preexec_fn,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    results = json.loads(proc.stdout.strip().splitlines()[-1])
    assert results["core_soft"] == 0
    assert results["fsize_soft"] == 32768
    assert results["small"] == "ok"
    assert results["big"] == "OSError"

    node_bin = shutil.which("node")
    if not node_bin:
        return
    if sys.platform != "darwin" or os_sandbox.probe_os_sandbox_backend() != "seatbelt":
        return
    sandbox_tmp = tmp_path / "node_sandbox_tmp"
    sandbox_tmp.mkdir()
    wrapped = os_sandbox.wrap_os_sandbox(
        [node_bin, "-e", "console.log(42)"],
        tmp_dir=sandbox_tmp,
        allow_write_dirs=[tmp_path],
        os_sandbox="require",
    )
    node_proc = subprocess.run(
        wrapped,
        capture_output=True,
        text=True,
        timeout=20,
        preexec_fn=preexec_fn,
        check=False,
    )
    assert node_proc.returncode == 0, node_proc.stderr
    assert node_proc.stdout.strip() == "42"


def test_build_linux_bwrap_argv_masks_secrets_kernel_gpu_and_real_probe(
    tmp_path: Path,
) -> None:
    home_dir = tmp_path / "home"
    (home_dir / ".ssh").mkdir(parents=True)
    (home_dir / ".ssh" / "id_ed25519").write_text("private-key", encoding="utf-8")
    (home_dir / ".netrc").write_text("machine example", encoding="utf-8")
    allow_dir = tmp_path / "allow"
    allow_dir.mkdir()

    dev_root = tmp_path / "dev"
    dev_root.mkdir()
    for name in ("nvidiactl", "nvidia0", "nvidia1", "dri", "sda"):
        (dev_root / name).write_text("", encoding="utf-8")

    kdir_a = tmp_path / "sys" / "firmware"
    kdir_b = tmp_path / "proc" / "acpi"
    kdir_a.mkdir(parents=True)
    kdir_b.mkdir(parents=True)
    kfile_a = tmp_path / "proc" / "kcore"
    kfile_b = tmp_path / "proc" / "kallsyms"
    kfile_a.write_text("", encoding="utf-8")
    kfile_b.write_text("", encoding="utf-8")
    kernel_dirs = [str(kdir_a), str(kdir_b), str(tmp_path / "missing_kdir")]
    kernel_files = [str(kfile_a), str(kfile_b), str(tmp_path / "missing_kfile")]

    base_argv = os_sandbox.build_linux_bwrap_argv(
        ["echo", "hello"],
        allow_write_dirs=[allow_dir],
        home_dir=home_dir,
        gpu_passthrough=False,
        dev_root=dev_root,
        kernel_dirs=kernel_dirs,
        kernel_files=kernel_files,
    )
    for flag in (
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-net",
        "--die-with-parent",
    ):
        assert flag in base_argv
    resolved_allow = str(allow_dir.resolve())
    assert ["--bind", resolved_allow, resolved_allow] == _flag_values(
        base_argv, "--bind", resolved_allow
    )
    ssh_dir = str((home_dir / ".ssh").resolve())
    assert _has_pair(base_argv, "--tmpfs", ssh_dir)
    netrc_file = str((home_dir / ".netrc").resolve())
    assert _has_triple(base_argv, "--ro-bind", "/dev/null", netrc_file)
    for kdir in kernel_dirs[:2]:
        assert _has_pair(base_argv, "--tmpfs", kdir)
    for kfile in kernel_files[:2]:
        assert _has_triple(base_argv, "--ro-bind", "/dev/null", kfile)
    assert str(tmp_path / "missing_kdir") not in base_argv
    assert str(tmp_path / "missing_kfile") not in base_argv
    for name in ("nvidiactl", "nvidia0", "nvidia1", "dri", "sda"):
        assert str(dev_root / name) not in base_argv
        assert f"/dev/{name}" not in base_argv
    separator = base_argv.index("--")
    assert base_argv[separator + 1 :] == ["echo", "hello"]

    gpu_argv = os_sandbox.build_linux_bwrap_argv(
        ["echo", "hello"],
        allow_write_dirs=[allow_dir],
        home_dir=home_dir,
        gpu_passthrough=True,
        dev_root=dev_root,
        kernel_dirs=kernel_dirs,
        kernel_files=kernel_files,
    )
    for name in ("nvidiactl", "nvidia0", "nvidia1", "dri"):
        assert _has_triple(gpu_argv, "--dev-bind", str(dev_root / name), f"/dev/{name}")
    assert str(dev_root / "sda") not in gpu_argv
    assert "/dev/sda" not in gpu_argv

    failing_bwrap = tmp_path / "bwrap_apparmor_eacces"
    failing_bwrap.write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do\n'
        '  if [ "$arg" = "--unshare-pid" ]; then\n'
        "    exit 1\n"
        "  fi\n"
        "done\n"
        "exec /bin/true\n",
        encoding="utf-8",
    )
    failing_bwrap.chmod(0o755)
    passing_bwrap = tmp_path / "bwrap_ok"
    passing_bwrap.write_text(
        "#!/bin/sh\n"
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--" ]; then\n'
        "    shift\n"
        '    exec "$@"\n'
        "  fi\n"
        "  shift\n"
        "done\n"
        "exit 1\n",
        encoding="utf-8",
    )
    passing_bwrap.chmod(0o755)
    true_bin = shutil.which("true") or "/usr/bin/true"
    assert os_sandbox._probe_ok([str(failing_bwrap), "--unshare-pid", "--", true_bin]) is False
    assert (
        os_sandbox._probe_ok(
            [
                str(passing_bwrap),
                "--ro-bind",
                "/",
                "/",
                "--unshare-pid",
                "--unshare-ipc",
                "--unshare-uts",
                "--unshare-net",
                "--die-with-parent",
                "--",
                true_bin,
            ]
        )
        is True
    )
    assert (
        os_sandbox._probe_ok(
            [
                str(passing_bwrap),
                "--unshare-net",
                "--",
                sys.executable,
                "-c",
                "raise SystemExit(1)",
            ]
        )
        is False
    )


def _has_pair(argv: list[str], first: str, second: str) -> bool:
    return any(argv[index] == first and argv[index + 1] == second for index in range(len(argv) - 1))


def _has_triple(argv: list[str], first: str, second: str, third: str) -> bool:
    return any(
        argv[index] == first and argv[index + 1] == second and argv[index + 2] == third
        for index in range(len(argv) - 2)
    )


def _flag_values(argv: list[str], flag: str, value: str) -> list[str]:
    for index in range(len(argv) - 2):
        if argv[index] == flag and argv[index + 1] == value and argv[index + 2] == value:
            return [flag, value, value]
    raise AssertionError(f"missing {flag} {value} {value}")
