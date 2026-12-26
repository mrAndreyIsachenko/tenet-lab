"""``tenet doctor`` / ``tenet upgrade`` / ``tenet completions`` (stdlib, zero torch).

All three commands are pure-stdlib (plus Rich for pretty output) so they stay usable on
broken installs where heavyweight optional dependencies fail to import.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import sml

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DOCTOR_SCHEMA_VERSION = "tenet.doctor.v1"
UPGRADE_SCHEMA_VERSION = "tenet.upgrade.v1"
PACKAGE_NAME = "tenet-lab"
MIN_FREE_DISK_GIB = 5.0
MAX_CACHE_FILES = 5000
OLLAMA_TIMEOUT_SECONDS = 0.35

SUBCOMMANDS = (
    "fit",
    "compact",
    "build",
    "inspect",
    "quant",
    "llama-args",
    "print-gguf-args",
    "audit",
    "advisory",
    "lint",
    "doctor",
    "upgrade",
    "completions",
    "about",
)
COMMON_FLAGS = (
    "--json",
    "--help",
    "--vram",
    "--quant",
    "--backend",
    "--dry-run",
    "--fail-on",
)


def _module_available(name: str) -> bool:
    """Report whether ``name`` is importable, tolerating a ``None`` sys.modules entry."""
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _collect_hardware() -> dict[str, Any]:
    """Detect compute backend, VRAM and torch availability without importing torch."""
    backend = "unknown"
    vram_gib = 0.0
    try:
        from sml.surgery.llama_args import detect_local_vram_gib

        detected = detect_local_vram_gib()
        if isinstance(detected, tuple) and len(detected) >= 2:
            vram_gib = float(detected[0] or 0.0)
            backend = str(detected[1])
    except Exception:
        backend = "unknown"
        vram_gib = 0.0
    return {
        "backend": backend,
        "vram_gib": round(vram_gib, 2),
        "torch_installed": _module_available("torch"),
    }


def _collect_ollama(ollama_url: str) -> dict[str, Any]:
    """Locate the Ollama binary and probe its HTTP daemon."""
    binary = shutil.which("ollama")
    reachable = False
    try:
        url = f"{ollama_url.rstrip('/')}/api/tags"
        with urllib.request.urlopen(url, timeout=OLLAMA_TIMEOUT_SECONDS) as resp:
            resp.read(1)
        reachable = True
    except (OSError, urllib.error.URLError, ValueError):
        reachable = False
    if binary is None:
        hint = "install Ollama from https://ollama.com/download"
    elif not reachable:
        hint = "start the daemon with `ollama serve`"
    else:
        hint = ""
    return {"binary": binary, "daemon_reachable": reachable, "hint": hint}


def _collect_llama_cpp() -> dict[str, Any]:
    """Locate llama.cpp helper binaries and the HF -> GGUF conversion script."""
    tools = {
        "llama-server": shutil.which("llama-server"),
        "llama-quantize": shutil.which("llama-quantize"),
        "llama-imatrix": shutil.which("llama-imatrix"),
    }
    convert = None
    root = os.environ.get("LLAMA_CPP_DIR", "").strip()
    if root:
        candidate = Path(root).expanduser() / "convert_hf_to_gguf.py"
        if candidate.is_file():
            convert = str(candidate)
    if convert is None:
        convert = shutil.which("convert_hf_to_gguf.py")
    return {
        "llama_server": tools["llama-server"],
        "llama_quantize": tools["llama-quantize"],
        "llama_imatrix": tools["llama-imatrix"],
        "convert_hf_to_gguf": convert,
        "binaries": tools,
    }


def _hf_cache_dir(env: dict[str, str]) -> Path:
    override = env.get("HF_HUB_CACHE")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "huggingface" / "hub"


def _dir_size_gib(root: Path, *, max_files: int = MAX_CACHE_FILES) -> float:
    """Fast, bounded recursive size scan (0.0 when the directory is absent)."""
    if not root.is_dir():
        return 0.0
    total = 0
    seen = 0
    stack = [str(root)]
    while stack and seen < max_files:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if seen >= max_files:
                        break
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                            seen += 1
                    except OSError:
                        continue
        except OSError:
            continue
    return round(total / (1024**3), 2)


def _collect_huggingface(env: dict[str, str]) -> dict[str, Any]:
    """Report HF auth state, hf_transfer availability and local cache footprint."""
    cache_dir = _hf_cache_dir(env)
    return {
        "token_configured": bool(env.get("HF_TOKEN"))
        or (Path.home() / ".cache" / "huggingface" / "token").is_file(),
        "hf_transfer_installed": _module_available("hf_transfer"),
        "cache_dir": str(cache_dir),
        "cache_gib": _dir_size_gib(cache_dir),
    }


def _disk_free_gib() -> float:
    try:
        return round(shutil.disk_usage(Path.cwd()).free / (1024**3), 2)
    except OSError:
        return 0.0


def _collect_checks(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Derive actionable ``ok`` / ``warn`` checks from the collected report."""
    hardware = report["hardware"]
    ollama = report["ollama"]
    llama_cpp = report["llama_cpp"]
    hf = report["huggingface"]
    checks: list[dict[str, Any]] = []

    python_ok = sys.version_info >= (3, 10)
    checks.append(
        {
            "name": "python_version",
            "status": "ok" if python_ok else "warn",
            "detail": report["python_version"],
            "fix": "" if python_ok else "install Python 3.10 or newer",
        }
    )

    torch_installed = bool(hardware["torch_installed"])
    checks.append(
        {
            "name": "torch",
            "status": "ok" if torch_installed else "warn",
            "detail": f"torch installed: {torch_installed}",
            "fix": "" if torch_installed else f"{sys.executable} -m pip install torch",
        }
    )

    if ollama["binary"] is None:
        ollama_status = "warn"
        ollama_detail = "ollama binary not found"
    elif not ollama["daemon_reachable"]:
        ollama_status = "warn"
        ollama_detail = "ollama daemon not reachable"
    else:
        ollama_status = "ok"
        ollama_detail = "ollama daemon reachable"
    checks.append(
        {
            "name": "ollama",
            "status": ollama_status,
            "detail": ollama_detail,
            "fix": ollama["hint"],
        }
    )

    llama_ok = bool(llama_cpp["llama_server"])
    checks.append(
        {
            "name": "llama_cpp",
            "status": "ok" if llama_ok else "warn",
            "detail": (
                f"llama-server: {llama_cpp['llama_server']}"
                if llama_ok
                else "llama-server not found on PATH"
            ),
            "fix": ("" if llama_ok else "install llama.cpp and add its build/bin to PATH"),
        }
    )

    token_ok = bool(hf["token_configured"])
    checks.append(
        {
            "name": "huggingface_token",
            "status": "ok" if token_ok else "warn",
            "detail": f"token configured: {token_ok}",
            "fix": "" if token_ok else "export HF_TOKEN=hf_...",
        }
    )

    disk = float(report["disk_free_gib"])
    disk_ok = disk >= MIN_FREE_DISK_GIB
    checks.append(
        {
            "name": "disk_space",
            "status": "ok" if disk_ok else "warn",
            "detail": f"{disk} GiB free",
            "fix": "" if disk_ok else f"free at least {MIN_FREE_DISK_GIB} GiB of disk",
        }
    )
    return checks


def build_doctor_parser() -> argparse.ArgumentParser:
    """Parser for ``tenet doctor``."""
    parser = argparse.ArgumentParser(
        prog="tenet doctor",
        description="Diagnose local hardware, runtimes and model tooling.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Ollama daemon base URL (default: {DEFAULT_OLLAMA_URL}).",
    )
    return parser


def collect_doctor_report(*, ollama_url: str = DEFAULT_OLLAMA_URL) -> dict[str, Any]:
    """Build the full ``tenet.doctor.v1`` report without importing torch."""
    env = dict(os.environ)
    report: dict[str, Any] = {
        "schema_version": DOCTOR_SCHEMA_VERSION,
        "version": sml.__version__,
        "python_version": platform.python_version(),
        "platform": sys.platform,
        "install_method": detect_install_method()[0],
        "hardware": _collect_hardware(),
        "ollama": _collect_ollama(ollama_url),
        "llama_cpp": _collect_llama_cpp(),
        "huggingface": _collect_huggingface(env),
        "disk_free_gib": _disk_free_gib(),
    }
    report["checks"] = _collect_checks(report)
    return report


def render_doctor_report(report: dict[str, Any], console: Any) -> None:
    """Pretty-print a doctor report with Rich."""
    from rich.table import Table

    hardware = report["hardware"]
    ollama = report["ollama"]
    huggingface = report["huggingface"]
    console.print(
        f"[bold cyan]tenet[/bold cyan] {report['version']}  ·  "
        f"Python {report['python_version']}  ·  {report['platform']}  ·  "
        f"{report['install_method']}"
    )
    console.print(
        f"backend [bold]{hardware['backend']}[/bold]  ·  "
        f"VRAM [bold]{hardware['vram_gib']}[/bold] GiB  ·  "
        f"disk free [bold]{report['disk_free_gib']}[/bold] GiB"
    )
    console.print(
        f"ollama binary: {ollama['binary'] or '-'}  ·  "
        f"daemon: {'up' if ollama['daemon_reachable'] else 'down'}  ·  "
        f"HF cache: {huggingface['cache_gib']} GiB"
    )
    table = Table(title="Checks", show_lines=False)
    table.add_column("check", no_wrap=True)
    table.add_column("status", no_wrap=True)
    table.add_column("detail")
    table.add_column("fix")
    for check in report["checks"]:
        color = "green" if check["status"] == "ok" else "yellow"
        table.add_row(
            str(check["name"]),
            f"[{color}]{check['status']}[/{color}]",
            str(check["detail"]),
            str(check["fix"]),
        )
    console.print(table)


def run_doctor_cli(argv: Sequence[str]) -> int:
    """Entry point for ``tenet doctor``."""
    from rich.console import Console

    args = build_doctor_parser().parse_args(list(argv))
    report = collect_doctor_report(ollama_url=args.ollama_url)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        render_doctor_report(report, Console())
    return 0


def build_upgrade_parser() -> argparse.ArgumentParser:
    """Parser for ``tenet upgrade``."""
    parser = argparse.ArgumentParser(
        prog="tenet upgrade",
        description="Upgrade the installed tenet-lab package.",
    )
    parser.add_argument("--check", action="store_true", help="Only report status.")
    parser.add_argument("--dry-run", action="store_true", help="Print the command only.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    return parser


def detect_install_method(
    *, prefix: str | None = None, executable: str | None = None
) -> tuple[str, list[str]]:
    """Return ``(install_method, upgrade_command)`` for the running interpreter."""
    raw_prefix = prefix or sys.prefix
    pfx = raw_prefix.replace("\\", "/").rstrip("/")
    exe = executable or sys.executable
    if "/uv/tools/" in pfx or pfx.endswith("/uv/tools/tenet-lab"):
        return "uv-tool", ["uv", "tool", "upgrade", PACKAGE_NAME]
    if "/pipx/venvs/" in pfx:
        return "pipx", ["pipx", "upgrade", PACKAGE_NAME]
    if (Path(raw_prefix) / "pyvenv.cfg").is_file() and shutil.which("uv"):
        return (
            "uv-venv",
            ["uv", "pip", "install", "--python", exe, "--upgrade", PACKAGE_NAME],
        )
    return "pip", [exe, "-m", "pip", "install", "--upgrade", PACKAGE_NAME]


def run_upgrade_cli(argv: Sequence[str]) -> int:
    """Entry point for ``tenet upgrade``."""
    from sml.update_check import fetch_pypi_latest_version, is_newer_version

    args = build_upgrade_parser().parse_args(list(argv))
    current = sml.__version__
    method, cmd = detect_install_method()
    try:
        latest = fetch_pypi_latest_version(current, timeout=2.0)
    except Exception:
        latest = None
    up_to_date = None
    if latest:
        up_to_date = not is_newer_version(current, latest)
    payload: dict[str, Any] = {
        "schema_version": UPGRADE_SCHEMA_VERSION,
        "current_version": current,
        "latest_version": latest,
        "up_to_date": up_to_date,
        "install_method": method,
        "command": cmd,
        "executed": False,
    }
    if not args.dry_run and not args.check and up_to_date is not True:
        proc = subprocess.run(cmd, check=False)
        payload["executed"] = True
        payload["returncode"] = proc.returncode

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        if latest is None:
            print(f"tenet-lab {current} (latest version unavailable)")
        elif up_to_date:
            print(f"tenet-lab {current} is up to date")
        else:
            print(f"tenet-lab {current} -> {latest}")
        print(f"install method: {method}")
        print(f"command: {' '.join(cmd)}")
        if payload["executed"]:
            print(f"exit code: {payload['returncode']}")
        elif args.dry_run or args.check:
            print("(dry run — nothing executed)")
    return 0


def build_completions_parser() -> argparse.ArgumentParser:
    """Parser for ``tenet completions``."""
    parser = argparse.ArgumentParser(
        prog="tenet completions",
        description="Print a shell completion script for tenet.",
    )
    parser.add_argument("shell", choices=("zsh", "bash", "fish"))
    return parser


_ZSH_TEMPLATE = """#compdef tenet
# tenet shell completion (zsh)
_tenet() {{
  local -a commands
  commands=(
{command_lines}
  )
  _arguments -C \\
{flag_lines}    '1: :->command' \\
    '*::arg:->args'
  case $state in
    command)
      _describe -t commands 'tenet command' commands
      ;;
  esac
}}

_tenet "$@"
"""

_BASH_TEMPLATE = """# tenet shell completion (bash)
_tenet_completions() {{
  local cur="${{COMP_WORDS[COMP_CWORD]}}"
  local words="{words}"
  COMPREPLY=($(compgen -W "$words" -- "$cur"))
}}

complete -F _tenet_completions tenet
"""

_FISH_TEMPLATE = """# tenet shell completion (fish)
complete -c tenet -f
{lines}
"""

_SUBCOMMAND_HELP = {
    "fit": "size VRAM and experts for a model",
    "compact": "compact a model",
    "build": "compile a declarative tenet.toml model recipe",
    "inspect": "X-ray and repair GGUF headers or local Ollama manifests",
    "quant": "quantize weights",
    "llama-args": "print llama.cpp arguments",
    "print-gguf-args": "print GGUF conversion arguments",
    "audit": "scan source trees for 6-language CWE sinks and verify patches",
    "advisory": "sync GHSA receipts and SSOT manifests under 90d PVR",
    "lint": "lint a JSONL SFT/DPO dataset",
    "doctor": "diagnose the local environment",
    "upgrade": "upgrade the tenet-lab package",
    "completions": "print shell completion scripts",
    "about": "display the Weights, Agents & Metal 5x5 Sator square",
}


def generate_shell_completion(shell: str) -> str:
    """Return a completion script for ``zsh``, ``bash`` or ``fish``."""
    name = (shell or "").strip().lower()
    if name == "bash":
        words = " ".join(SUBCOMMANDS + COMMON_FLAGS)
        return _BASH_TEMPLATE.format(words=words)
    if name == "fish":
        lines = [
            f"complete -c tenet -n '__fish_use_subcommand' -a '{cmd}' -d '{desc}'"
            for cmd, desc in _SUBCOMMAND_HELP.items()
        ]
        lines.extend(
            f"complete -c tenet -l {flag[2:]}" for flag in COMMON_FLAGS if flag.startswith("--")
        )
        return _FISH_TEMPLATE.format(lines="\n".join(lines))
    command_lines = "\n".join(f"    '{cmd}:{desc}'" for cmd, desc in _SUBCOMMAND_HELP.items())
    flag_lines = "".join(
        f"    '{flag}[{flag.lstrip('-').replace('-', ' ')}]' \\\n"
        for flag in COMMON_FLAGS
        if flag.startswith("--")
    )
    return _ZSH_TEMPLATE.format(command_lines=command_lines, flag_lines=flag_lines)


def run_completions_cli(argv: Sequence[str]) -> int:
    """Entry point for ``tenet completions``."""
    args = build_completions_parser().parse_args(list(argv))
    sys.stdout.write(generate_shell_completion(args.shell))
    return 0
