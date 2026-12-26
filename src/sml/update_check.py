"""Opt-in PyPI update notifier for the ``tenet`` CLI (stdlib + Rich, zero torch)."""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rich.console import Console

PYPI_JSON_URL = "https://pypi.org/pypi/tenet-lab/json"
CACHE_TTL_SECONDS = 86400
FETCH_TIMEOUT_SECONDS = 0.75

_SUPPRESS_ENV_KEYS = ("TENET_NO_UPDATE_CHECK", "DO_NOT_TRACK", "CI", "PYTEST_CURRENT_TEST")
_SUPPRESS_SUBCOMMANDS = ("print-gguf-args", "upgrade", "completions", "audit", "inspect")
_SUPPRESS_ARGS = ("--json", "--raw-args", "--non-interactive", "--version", "-V", "--help", "-h")
_FALSY = ("", "0", "false", "no")


def parse_release_tuple(version_str: str) -> tuple[int, ...] | None:
    """Parse a dotted numeric release (``0.3.10``) and reject pre-releases (``0.3.9rc1``)."""
    cleaned = version_str.strip()
    if cleaned[:1] in ("v", "V"):
        cleaned = cleaned[1:]
    if not re.fullmatch(r"\d+(?:\.\d+)+", cleaned):
        return None
    return tuple(int(part) for part in cleaned.split("."))


def is_newer_version(current: str, latest: str) -> bool:
    """Return True when ``latest`` is a strictly newer numeric release than ``current``."""
    cur_tuple = parse_release_tuple(current)
    lat_tuple = parse_release_tuple(latest)
    if cur_tuple is None or lat_tuple is None:
        return False
    width = max(len(cur_tuple), len(lat_tuple))
    cur_padded = cur_tuple + (0,) * (width - len(cur_tuple))
    lat_padded = lat_tuple + (0,) * (width - len(lat_tuple))
    return lat_padded > cur_padded


def should_check_for_updates(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    stderr_isatty: bool | None = None,
) -> bool:
    """Decide whether a network update probe is acceptable for this invocation."""
    eff_env = os.environ if env is None else env
    for key in _SUPPRESS_ENV_KEYS:
        value = eff_env.get(key)
        if value is not None and value.strip().lower() not in _FALSY:
            return False
    if bool(argv) and argv[0] in _SUPPRESS_SUBCOMMANDS:
        return False
    if any(arg in _SUPPRESS_ARGS for arg in argv):
        return False
    return sys.stderr.isatty() if stderr_isatty is None else bool(stderr_isatty)


def _default_cache_path(env: Mapping[str, str]) -> Path:
    base = Path(env.get("XDG_CACHE_HOME") or (Path.home() / ".cache")).expanduser()
    return base / "tenet-lab" / "update_check.json"


def fetch_pypi_latest_version(
    current_version: str, *, timeout: float = FETCH_TIMEOUT_SECONDS
) -> str | None:
    """Fetch the latest release version from the PyPI JSON API."""
    req = urllib.request.Request(
        PYPI_JSON_URL,
        headers={
            "Accept": "application/json",
            "User-Agent": f"tenet-lab/{current_version}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    version = data.get("info", {}).get("version")
    return version if isinstance(version, str) and version else None


def check_latest_pypi_version(
    *,
    current_version: str,
    cache_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    now: float | None = None,
) -> str | None:
    """Return the latest PyPI version, using a cached value for ``CACHE_TTL_SECONDS``."""
    eff_env = os.environ if env is None else env
    ts = time.time() if now is None else float(now)
    cpath = cache_path if cache_path is not None else _default_cache_path(eff_env)
    if cpath.is_file():
        try:
            payload = json.loads(cpath.read_text(encoding="utf-8"))
            checked_at = float(payload.get("checked_at", 0))
            cached = payload.get("latest_version")
            if ts - checked_at < CACHE_TTL_SECONDS and isinstance(cached, str):
                return cached
        except (OSError, ValueError, TypeError):
            pass
    try:
        latest = fetch_pypi_latest_version(current_version)
    except Exception:
        return None
    if not latest:
        return None
    try:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(
            json.dumps({"checked_at": ts, "latest_version": latest}),
            encoding="utf-8",
        )
    except OSError:
        pass
    return latest


def maybe_notify_pypi_update(
    argv: Sequence[str],
    *,
    current_version: str | None = None,
    cache_path: Path | None = None,
    env: Mapping[str, str] | None = None,
    stderr_isatty: bool | None = None,
    stderr: Any = None,
) -> bool:
    """Print a one-line upgrade hint when a newer PyPI release exists."""
    try:
        if not should_check_for_updates(argv, env=env, stderr_isatty=stderr_isatty):
            return False
        if current_version is None:
            from sml.sator_square import _resolve_version

            cur = _resolve_version("tenet-lab")
        else:
            cur = current_version
        latest = check_latest_pypi_version(
            current_version=cur,
            cache_path=cache_path,
            env=env,
        )
        if not latest or not is_newer_version(cur, latest):
            return False
        console = Console(file=stderr, stderr=(stderr is None))
        console.print(
            f"[bold yellow]Update available:[/bold yellow] tenet-lab {cur} -> "
            f"[bold green]{latest}[/bold green]  ·  "
            "run [bold cyan]pip install -U tenet-lab[/bold cyan]"
        )
        return True
    except Exception:
        return False
