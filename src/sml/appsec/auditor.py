"""Closed-loop White-Box repository auditor, sandbox patch verifier, and SARIF/GHSA exporter."""

from __future__ import annotations

import ast
import contextlib
import difflib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from ..data.contrastive_gate import (
    _SEARCH_REPLACE_RE,
    _apply_search_replace_hunks,
    unicode_words,
)
from ..data.phase_segmenter import PhaseSegmenter
from .os_sandbox import resolve_os_sandbox_backend, wrap_os_sandbox
from .pr_review import (
    build_github_pr_review_payload,
    filter_sinks_for_diff_and_baseline,
    load_audit_baseline,
    parse_git_diff_changed_lines,
    post_github_pr_review,
    write_audit_baseline,
)
from .scanner import (
    SKIP_DIR_NAMES,
    SinkCandidate,
    iter_python_source_files,
    scan_repository_sinks,
)
from .ts_scanner import iter_ts_source_files
from .ts_verifier import (
    REATTACK_TRAILING_NOTE,
    build_ts_audit_prompt,
    build_ts_reattack_prompt,
    inspect_ts_test_safety,
    is_ts_js_path,
    resolve_sandbox_node_bin,
    verify_ts_reattack_bypass,
    verify_ts_reattack_repair,
    verify_ts_repo_patch_candidate,
)

APPSEC_SCHEMA_VERSION = "tenet.appsec.v1"

_REPRODUCER_RE = re.compile(r"<reproducer_test>\s*(.*?)\s*</reproducer_test>", re.DOTALL)
_PATCH_RE = re.compile(r"<patch>\s*(.*?)\s*</patch>", re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:[a-zA-Z0-9_+-]+)?\r?\n(.*?)\r?\n```$", re.DOTALL)
_FILE_WRAP_RE = re.compile(r'^<file\s+path="([^"]+)">\s*(.*?)\s*</file>$', re.DOTALL)
_VERDICT_RE = re.compile(r"<verdict>\s*(.*?)\s*</verdict>", re.DOTALL | re.IGNORECASE)

_FORBIDDEN_TEST_MODULES: frozenset[str] = frozenset(
    {
        "aiohttp",
        "ctypes",
        "ftplib",
        "http",
        "httpx",
        "imaplib",
        "marshal",
        "multiprocessing",
        "poplib",
        "pty",
        "requests",
        "shutil",
        "smtplib",
        "socket",
        "subprocess",
        "telnetlib",
        "webbrowser",
        "xmlrpc",
    }
)
_FORBIDDEN_TEST_CALLS: frozenset[str] = frozenset(
    {"__import__", "breakpoint", "compile", "eval", "exec"}
)
_FORBIDDEN_OS_CALLS: frozenset[str] = frozenset(
    {
        "execl",
        "execle",
        "execlp",
        "execv",
        "execve",
        "execvp",
        "fork",
        "kill",
        "killpg",
        "popen",
        "remove",
        "rmdir",
        "system",
        "unlink",
    }
)


@dataclass(frozen=True)
class VerifiedFinding:
    """Sandbox-verified vulnerability with failing-before / passing-after reproducer & diff."""

    finding_id: str
    candidate_id: str
    rel_path: str
    function_name: str
    cwe_id: str
    vuln_family: str
    status: str
    unified_diff: str
    reproducer_test: str
    baseline_repo_tests_checked: int
    regressions_count: int
    attempt_used: int
    reattack_status: str = "not_run"
    reattack_survived: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_fence(text: str) -> str:
    s = text.strip()
    m = _FENCE_RE.match(s)
    return m.group(1).strip() if m is not None else s


def _target_import_tokens(expected_rel_path: str) -> set[str]:
    p = Path(expected_rel_path.strip().lstrip("./"))
    stem = p.stem if p.stem != "__init__" else (p.parent.name or "__init__")
    return {t for t in (stem, p.name) if t}


def inspect_test_ast_safety(
    code: str,
    *,
    require_test_fn: bool = True,
    expected_rel_path: str | None = None,
) -> list[str]:
    """Static AST check guaranteeing generated reproducer is offline and imports target module."""
    issues: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax_error:{exc.msg}"]

    target_tokens = _target_import_tokens(expected_rel_path) if expected_rel_path else set()
    has_target_import = not bool(target_tokens)
    has_test = False
    has_assert = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = set(alias.name.split("."))
                if parts & target_tokens:
                    has_target_import = True
                root = alias.name.split(".", 1)[0]
                if root in _FORBIDDEN_TEST_MODULES or alias.name == "urllib.request":
                    issues.append(f"forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if set(mod.split(".")) & target_tokens:
                has_target_import = True
            root = mod.split(".", 1)[0]
            if root in _FORBIDDEN_TEST_MODULES or mod == "urllib.request":
                issues.append(f"forbidden_import_from:{mod}")
            for alias in node.names:
                if alias.name in target_tokens:
                    has_target_import = True
                if f"{mod}.{alias.name}".strip(".") == "urllib.request":
                    issues.append("forbidden_import_from:urllib.request")
                if root == "os" and alias.name in _FORBIDDEN_OS_CALLS:
                    issues.append(f"forbidden_os_import:{alias.name}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and target_tokens:
            if any(tok in node.value for tok in target_tokens):
                has_target_import = True
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_TEST_CALLS:
                issues.append(f"forbidden_call:{node.func.id}")
            elif isinstance(node.func, ast.Attribute):
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                    and node.func.attr in _FORBIDDEN_OS_CALLS
                ):
                    issues.append(f"forbidden_os_call:os.{node.func.attr}")
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "pytest"
                    and node.func.attr in {"raises", "fail"}
                ):
                    has_assert = True
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                has_test = True
        elif isinstance(node, ast.Assert):
            has_assert = True

    if require_test_fn:
        if not has_test:
            issues.append("missing_test_function")
        if not has_assert:
            issues.append("missing_assertion")
        if not has_target_import:
            issues.append("missing_target_import")
    return issues


def _module_import_from_rel_path(rel_path: str) -> str:
    """Resolve dotted import path across `src/`, monorepo `*/src/`, and flat layouts."""
    parts = Path(rel_path.removeprefix("./")).parts
    if "src" in parts[:-1]:
        src_idx = len(parts) - 2 - list(reversed(parts[:-1])).index("src")
        parts = parts[src_idx + 1 :]
    elif len(parts) >= 3 and parts[0] in {"packages", "libs", "apps", "services"}:
        parts = parts[2:]
    joined = "/".join(parts)
    if joined.endswith("/__init__.py"):
        joined = joined[: -len("/__init__.py")]
    else:
        joined = joined.removesuffix(".py")
    return joined.replace("/", ".")


_RUNNABLE_PYTHON_CACHE: dict[str, bool] = {}


def _is_runnable_python(bin_path: str | Path) -> bool:
    """Return True only if ``bin_path`` is executable and can start (`python -c import sys`).

    Results are memoized per ``(resolved path, mtime_ns)`` so auditing many sinks against the
    same interpreter does not re-spawn a subprocess for every candidate.
    """
    p = Path(bin_path)
    try:
        if not p.is_file() or not os.access(str(p), os.X_OK):
            return False
        cache_key = f"{p.resolve()!s}:{p.stat().st_mtime_ns}"
    except OSError:
        return False
    cached = _RUNNABLE_PYTHON_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [str(p), "-c", "import sys"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        )
        runnable = proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        runnable = False
    _RUNNABLE_PYTHON_CACHE[cache_key] = runnable
    return runnable


def resolve_sandbox_python_bin(target_root: Path, python_bin: str | Path | None = None) -> str:
    """Resolve sandbox Python: `--python-bin` > repo venv > `TENET_SANDBOX_FALLBACK_PYTHON` > sys.

    Every candidate is probed with ``_is_runnable_python`` so broken host symlinks or macOS
    Mach-O binaries bind-mounted inside Linux Docker are skipped instead of crashing the sandbox.
    """
    if python_bin is not None and str(python_bin).strip():
        explicit = Path(os.path.abspath(str(Path(python_bin).expanduser())))
        if not explicit.is_file():
            raise FileNotFoundError(f"--python-bin executable does not exist: {python_bin}")
        if not _is_runnable_python(explicit):
            raise ValueError(
                f"--python-bin executable is not runnable on this platform: {python_bin}"
            )
        return str(explicit)
    repo_dir = target_root if target_root.is_dir() else target_root.parent
    for cand in (
        repo_dir / ".venv" / "bin" / "python",
        repo_dir / "venv" / "bin" / "python",
        repo_dir / ".venv" / "Scripts" / "python.exe",
    ):
        if _is_runnable_python(cand):
            return os.path.abspath(str(cand))
    fallback_env = os.environ.get("TENET_SANDBOX_FALLBACK_PYTHON", "").strip()
    fallbacks = [Path("/opt/tenet-sandbox-venv/bin/python")]
    if fallback_env:
        fallbacks.insert(0, Path(fallback_env))
    for cand in fallbacks:
        if _is_runnable_python(cand):
            return os.path.abspath(str(cand))
    return sys.executable


def _slice_large_file_for_prompt(
    file_source: str, start_line: int, end_line: int, *, max_lines: int = 320
) -> str:
    """Bound giant repository files around the target sink while preserving exact SEARCH lines."""
    lines = file_source.rstrip().splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    head_end = min(48, len(lines))
    win_start = max(head_end, max(0, start_line - 60))
    win_end = min(len(lines), max(win_start + 1, end_line + 80))
    if win_start <= head_end:
        return "\n".join(lines[:win_end])
    return (
        "\n".join(lines[:head_end])
        + f"\n\n# ... [lines {head_end + 1}..{win_start} omitted] ...\n\n"
        + "\n".join(lines[win_start:win_end])
    )


def build_audit_prompt(
    candidate: SinkCandidate,
    file_source: str,
    *,
    include_patch: bool = True,
) -> str:
    """Construct the closed-loop White-Box Source-to-Patch prompt for a candidate sink."""
    if is_ts_js_path(candidate.rel_path):
        return build_ts_audit_prompt(
            candidate, file_source, _slice_large_file_for_prompt, include_patch=include_patch
        )
    mod_import = _module_import_from_rel_path(candidate.rel_path)
    bounded_src = _slice_large_file_for_prompt(
        file_source, candidate.start_line, candidate.end_line
    )
    remediation = (
        ", and provide a minimal SEARCH/REPLACE remediation patch preserving all legitimate "
        "behavior"
        if include_patch
        else ""
    )
    patch_block = (
        "- Third, a `<patch>` (closed by `</patch>`) block containing one or more "
        "SEARCH/REPLACE hunks formatted with `<<<<<<< SEARCH`, `=======`, and "
        "`>>>>>>> REPLACE` lines, where each SEARCH block copies 5 to 10 exact consecutive "
        "lines from `<file>` starting at `def " + f"{candidate.function_name}` so it matches "
        "uniquely."
        if include_patch
        else ""
    )
    return (
        "You are a defensive White-Box AppSec engineer. Audit the Python module below "
        f"around `{candidate.function_name}` (lines {candidate.start_line}..{candidate.end_line}, "
        f"suspected {candidate.cwe_id} / {candidate.vuln_family}: {candidate.summary}), "
        "write an offline pytest reproducer test that imports the target module "
        "(`AssertionError` before fix, passes after fix)" + remediation + ".\n\n"
        f"Sandbox import path: `from {mod_import} import {candidate.function_name}`\n\n"
        + (
            f"<entrypoint>\n{candidate.entrypoint_snippet}\n</entrypoint>\n\n"
            if candidate.entrypoint_snippet
            else ""
        )
        + (
            f"<repo_precedent>\n{candidate.repo_precedent_snippet}\n</repo_precedent>\n\n"
            if candidate.repo_precedent_snippet
            else ""
        )
        + f'<file path="{candidate.rel_path}">\n{bounded_src}\n</file>\n\n'
        + "If the sink is already safely guarded (not exploitable), output a concise `"
        + "<"
        + "think>` block followed ONLY by "
        + "`<verdict>SAFE: <concise guard summary></verdict>` (no `<reproducer_test>` "
        + "or `<patch>`).\n"
        + "Output strictly "
        + ("three" if include_patch else "two")
        + " XML blocks in exact order with no surrounding prose and no placeholder comments:\n"
        "- First, a `" + "<" + "think>` (closed by `" + "</" + "think>`) block with a concise "
        "root-cause trace (under 250 words).\n"
        f"- Second, a `<reproducer_test>` (closed by `</reproducer_test>`) block defining "
        f"`def test_...` that imports `{mod_import}` and asserts the exploit is blocked."
        + ("\n" + patch_block if patch_block else "")
    )


def build_reattack_prompt(candidate: SinkCandidate, patched_src: str) -> str:
    """Blind post-RED->GREEN re-attack prompt (no original source or Stage-1 reasoning)."""
    if is_ts_js_path(candidate.rel_path):
        return build_ts_reattack_prompt(candidate, patched_src, _slice_large_file_for_prompt)
    widened = replace(
        candidate,
        end_line=candidate.end_line + 32,
        repo_precedent_snippet="",
    )
    return build_audit_prompt(widened, patched_src, include_patch=False) + REATTACK_TRAILING_NOTE


def build_joint_repair_prompt(
    candidate: SinkCandidate,
    patched_1: str,
    repro_2: str,
    failure_trace: str,
) -> str:
    """Request one joint SEARCH/REPLACE patch blocking both the initial exploit and bypass."""
    bounded_patched = _slice_large_file_for_prompt(
        patched_1, candidate.start_line, candidate.end_line + 48
    )
    mod_import = _module_import_from_rel_path(candidate.rel_path)
    return (
        "You are a defensive White-Box AppSec engineer. The previous patch for "
        f"`{candidate.function_name}` ({candidate.cwe_id} / {candidate.vuln_family}) in "
        "`" + candidate.rel_path + "` is still bypassable. Produce a single joint repair.\n\n"
        f"Sandbox import path: `from {mod_import} import {candidate.function_name}`\n\n"
        + f'<file path="{candidate.rel_path}">\n{bounded_patched}\n</file>\n\n'
        + f"<bypass_reproducer>\n{repro_2.rstrip()}\n</bypass_reproducer>\n\n"
        + f"<failure_trace>\n{failure_trace.strip()[:800]}\n</failure_trace>\n\n"
        + "Output strictly two XML blocks in exact order with no surrounding prose and no "
        "placeholder comments:\n"
        "- First, a `" + "<" + "think>` (closed by `" + "</" + "think>`) block with a concise "
        "root-cause trace (under 250 words).\n"
        "- Second, a `<patch>` (closed by `</patch>`) block containing one or more "
        "SEARCH/REPLACE hunks formatted with `<<<<<<< SEARCH`, `=======`, and "
        "`>>>>>>> REPLACE` lines, where each SEARCH block copies 5 to 10 exact consecutive "
        "lines from `<file>` so it matches uniquely. The repaired code must block both the "
        "initial exploit and `<bypass_reproducer>` with zero regressions."
    )


def _parse_reattack_repro(completion: str, candidate: SinkCandidate) -> str | None:
    body = completion.rsplit("</think>", 1)[1] if "</think>" in completion else completion
    matches = [m for m in _REPRODUCER_RE.findall(body) if _strip_fence(m) not in {"", "..."}]
    if not matches:
        return None
    repro = _strip_fence(matches[-1])
    if is_ts_js_path(candidate.rel_path):
        issues = inspect_ts_test_safety(repro, expected_rel_path=candidate.rel_path)
    else:
        issues = inspect_test_ast_safety(repro, expected_rel_path=candidate.rel_path)
    return None if issues else repro


def _validate_repaired_source(rel_path: str, source: str) -> str:
    if is_ts_js_path(rel_path):
        if re.search(r"(?<![\w$.])(eval|new\s+Function)\s*\(", source):
            return "patched_unsafe_call:eval"
        return ""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"patched_syntax_error:{exc.msg}"
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"__import__", "compile", "eval", "exec"}
        ):
            return f"patched_unsafe_call:{node.func.id}"
    return ""


def _parse_joint_repair_patch(
    completion: str,
    rel_path: str,
    original_source: str,
    patched_1: str,
) -> tuple[str | None, str]:
    body = completion.rsplit("</think>", 1)[1] if "</think>" in completion else completion
    patch_matches = [m for m in _PATCH_RE.findall(body) if _strip_fence(m) not in {"", "..."}]
    if not patch_matches:
        return None, "missing_patch"
    patch_raw = _strip_fence(patch_matches[-1])
    fw = _FILE_WRAP_RE.match(patch_raw)
    if fw is not None:
        p_path = fw.group(1).strip().lstrip("./")
        if p_path != rel_path.strip().lstrip("./"):
            return None, f"patch_target_mismatch:{p_path}"
        patch_raw = _strip_fence(fw.group(2))
    hunks: list[dict[str, str]] = []
    for m in _SEARCH_REPLACE_RE.finditer(patch_raw):
        search, replace = m.group(1), m.group(2)
        if not search.strip() or search == replace:
            continue
        hunks.append({"search": search, "replace": replace})
    if not hunks:
        return None, "no_search_replace_hunks"
    try:
        patched_2 = _apply_search_replace_hunks(patched_1, hunks)
    except ValueError:
        if not all(original_source.count(h["search"]) == 1 for h in hunks):
            return None, "search_replace_mismatch"
        try:
            patched_2 = _apply_search_replace_hunks(original_source, hunks)
        except ValueError:
            return None, "search_replace_mismatch"
    unsafe = _validate_repaired_source(rel_path, patched_2)
    if unsafe:
        return None, unsafe
    return patched_2, ""


def _run_python_sandbox(
    target_root: Path,
    candidate: SinkCandidate,
    patched_src: str,
    repro_code: str,
    *,
    repro_code_2: str | None = None,
    probe: bool = False,
    timeout_sec: float = 5.0,
    python_bin: str | Path | None = None,
    os_sandbox: str = "auto",
) -> tuple[dict[str, Any] | None, str]:
    py_exec = resolve_sandbox_python_bin(target_root, python_bin)
    with tempfile.TemporaryDirectory(prefix="tenet_audit_") as tmp_dir:
        base = Path(tmp_dir)
        repo_tests = [] if probe else _copy_repo_filtered(target_root, base / "unpatched")
        _copy_repo_filtered(target_root, base / "patched")
        patched_file = base / "patched" / candidate.rel_path
        patched_file.parent.mkdir(parents=True, exist_ok=True)
        patched_file.write_text(patched_src, encoding="utf-8")
        (base / "reproducer.py").write_text(repro_code, encoding="utf-8")
        if repro_code_2 is not None:
            (base / "reproducer_2.py").write_text(repro_code_2, encoding="utf-8")
        manifest: dict[str, Any] = {"repo_test_files": repo_tests}
        if probe:
            manifest["mode"] = "reattack_probe"
        (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (base / "_runner.py").write_text(_REPO_SANDBOX_RUNNER, encoding="utf-8")
        runner_argv = wrap_os_sandbox(
            [py_exec, "-B", "_runner.py"],
            tmp_dir=base,
            allow_write_dirs=[base],
            os_sandbox=os_sandbox,
        )
        proc = subprocess.Popen(
            runner_argv,
            cwd=str(base),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={
                "LC_ALL": "C",
                "LANG": "C.UTF-8",
                "HOME": str(base),
                "TMPDIR": str(base),
                "FILE_EXPORT_DIR": str(base / "exports"),
                "EXPORT_DIR": str(base / "exports"),
                "OUTPUT_DIR": str(base / "exports"),
                "DATA_DIR": str(base / "data"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
            },
            start_new_session=True,
        )
        try:
            stdout, _stderr = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return None, "sandbox_timeout"
        if proc.returncode != 0:
            return None, f"sandbox_exit_{proc.returncode}"
        try:
            return json.loads(stdout.strip().splitlines()[-1]), ""
        except (IndexError, ValueError):
            return None, "sandbox_invalid_json"


def _verify_python_joint_repair(
    target_root: Path,
    candidate: SinkCandidate,
    repro_1: str,
    repro_2: str,
    patched_2: str,
    *,
    timeout_sec: float = 5.0,
    python_bin: str | Path | None = None,
    os_sandbox: str = "auto",
) -> tuple[bool, str]:
    res, err = _run_python_sandbox(
        target_root,
        candidate,
        patched_2,
        repro_1,
        repro_code_2=repro_2,
        timeout_sec=timeout_sec,
        python_bin=python_bin,
        os_sandbox=os_sandbox,
    )
    if res is None:
        return False, err
    red = res["red"]
    green = res["green"]
    green_2 = res.get("green_2") or {}
    if not (red["total"] > 0 and red["assertion_failures"] >= 1 and red["other_errors"] == 0):
        return False, "joint_red_failed"
    if not (green["total"] > 0 and len(green["passed_names"]) == green["total"]):
        return False, "joint_green_failed"
    if not (
        green_2.get("total", 0) > 0
        and len(green_2.get("passed_names", [])) == green_2.get("total", 0)
    ):
        return False, "joint_green2_failed"
    if int(res.get("regressions", 0)) > 0:
        return False, f"repo_test_regressions:{res['regressions']}"
    return True, ""


def _combine_reproducers(repro_1: str, repro_2: str, rel_path: str) -> str:
    if is_ts_js_path(rel_path):
        return repro_1.rstrip() + "\n\n" + repro_2.rstrip() + "\n"
    names = set(re.findall(r"(?m)^def (test_[A-Za-z0-9_]*)\s*\(", repro_1))
    merged = repro_2
    for name in sorted(names):
        merged = re.sub(
            rf"(?m)^def {re.escape(name)}\s*\(",
            f"def test_reattack_{name[5:]}(",
            merged,
        )
    return repro_1.rstrip() + "\n\n" + merged.rstrip() + "\n"


def _render_unified_diff(rel_path: str, original: str, patched: str) -> str:
    return "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            patched.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
    )


def canonicalize_prefilled_think(text: str) -> str:
    """Normalize template-prefilled or open-``<think>`` completions for SecGym."""
    out = text.lstrip()
    out = re.sub(r"^(?:<think>\s*</think>\s*)+(?=<think>)", "", out)
    if (
        "</think>" in out
        and not out.lstrip().startswith("<think>")
        and "<think>" not in out.split("</think>", 1)[0]
        and "<|channel>thought" not in out
    ):
        out = "<think>" + out
    return out


def openai_chat_generator(
    prompt: str,
    candidate_idx: int,
    *,
    api_base: str,
    model: str,
    api_key: str = "local",
    temperature: float = 0.35,
    presence_penalty: float = 0.4,
    max_tokens: int = 2560,
    timeout_sec: float = 120.0,
) -> str:
    """Query an OpenAI-compatible `/v1/chat/completions` server via pure stdlib `urllib`."""
    url = api_base.rstrip("/") + "/chat/completions"
    temp = 0.05 if candidate_idx == 0 else max(0.2, temperature)
    req_body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "presence_penalty": presence_penalty,
        "max_tokens": max_tokens,
    }
    model_lc = model.lower()
    if "gemma" in model_lc or (
        "qwen3" in model_lc
        and any(h in api_base for h in ("127.0.0.1", "localhost", "tenet-model"))
    ):
        req_body["chat_template_kwargs"] = {"enable_thinking": False}
    if "qwen3" in model_lc and (
        ":11434" in api_base or ":18434" in api_base or "ollama" in api_base.lower()
    ):
        req_body["reasoning_effort"] = "none"
    payload = json.dumps(req_body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "tenet-lab/0.4",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Failed to reach audit model endpoint {url}: {exc}") from exc

    choices = body.get("choices") or []
    if not choices:
        raise ValueError(f"Empty choices returned from {url}")
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if reasoning and "<think>" not in content and "<|channel>thought" not in content:
        return canonicalize_prefilled_think(f"<think>{reasoning}</think>\n{content.lstrip()}")
    return canonicalize_prefilled_think(content)


_REPO_SANDBOX_RUNNER = """\
import importlib.util
import inspect
import json
import pathlib
import socket
import sys
import tempfile
import traceback
import types


def _clean_trace(exc, sandbox_base, tmp_base):
    try:
        msg = traceback.format_exception_only(type(exc), exc)[-1].strip()
    except Exception:
        msg = f"{type(exc).__name__}: {exc}"
    for p in (str(tmp_base), str(sandbox_base)):
        msg = msg.replace(p, "<sandbox>")
    return msg[:360]


def _block_network(*_a, **_kw):
    raise RuntimeError("Network egress blocked in tenet-audit sandbox")


class _BlockedSocket(socket.socket):
    def connect(self, *_a, **_kw):
        _block_network()

    def connect_ex(self, *_a, **_kw):
        _block_network()


socket.socket = _BlockedSocket
socket.create_connection = _block_network


class _RaisesCtx:
    def __init__(self, expected):
        self.expected = expected

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _val, _tb):
        if exc_type is None:
            raise AssertionError(f"DID NOT RAISE {self.expected!r}")
        return issubclass(exc_type, self.expected)


def _install_pytest():
    mod = types.ModuleType("pytest")
    mod.raises = lambda exc: _RaisesCtx(exc)
    def _fail(msg="pytest.fail"):
        raise AssertionError(msg)
    mod.fail = _fail
    sys.modules["pytest"] = mod


def _snapshot_stdlib_modules():
    return set(sys.modules.keys())


def _restore_modules(keep, sandbox_base=None):
    base_prefix = str(sandbox_base.resolve()) if sandbox_base is not None else None
    for k in list(sys.modules.keys()):
        if k in keep:
            continue
        mod = sys.modules.get(k)
        if mod is None or k == "_audit_mod":
            sys.modules.pop(k, None)
            continue
        if base_prefix is not None:
            mod_file = str(getattr(mod, "__file__", "") or "")
            mod_paths = [str(p) for p in (getattr(mod, "__path__", None) or [])]
            file_in_sb = bool(mod_file) and str(pathlib.Path(mod_file).resolve()).startswith(
                base_prefix
            )
            path_in_sb = any(
                str(pathlib.Path(p).resolve()).startswith(base_prefix) for p in mod_paths if p
            )
            if not (file_in_sb or path_in_sb):
                continue
        sys.modules.pop(k, None)


def _discover_code_roots(code_root):
    roots = [code_root]
    src_sub = code_root / "src"
    if src_sub.is_dir():
        roots.append(src_sub)
    for group in ("packages", "libs", "core", "apps", "services", "cli"):
        grp_dir = code_root / group
        if not grp_dir.is_dir():
            continue
        for child in sorted(grp_dir.iterdir()):
            if not child.is_dir():
                continue
            nested_src = child / "src"
            if nested_src.is_dir():
                roots.append(nested_src)
            else:
                roots.append(child)
    return roots


def _run_test_file(code_root, test_file, keep_mods, tmp_base, only_names=None):
    sandbox_base = tmp_base.parent
    _restore_modules(keep_mods, sandbox_base)
    old_path = list(sys.path)
    for r_dir in reversed(_discover_code_roots(code_root)):
        sys.path.insert(0, str(r_dir))
    try:
        spec = importlib.util.spec_from_file_location("_audit_mod", str(test_file))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fns = [
            (n, o)
            for n, o in inspect.getmembers(mod, inspect.isfunction)
            if n.startswith("test_") and (only_names is None or n in only_names)
        ]
        passed_names = []
        assertion_failures = 0
        other_errors = 0
        error_trace = ""
        assertion_trace = ""
        missing_module = ""
        for name, fn in fns:
            kw = {}
            sig = inspect.signature(fn)
            if "tmp_path" in sig.parameters:
                kw["tmp_path"] = pathlib.Path(tempfile.mkdtemp(dir=str(tmp_base)))
            try:
                fn(**kw)
                passed_names.append(name)
            except AssertionError as exc:
                assertion_failures += 1
                if not assertion_trace:
                    assertion_trace = _clean_trace(exc, sandbox_base, tmp_base)
            except Exception as exc:
                other_errors += 1
                if not error_trace:
                    error_trace = _clean_trace(exc, sandbox_base, tmp_base)
                if isinstance(exc, ModuleNotFoundError) and getattr(exc, "name", None):
                    tb_files = [f.filename for f in traceback.extract_tb(exc.__traceback__)]
                    if any(str(code_root) in fn_path for fn_path in tb_files):
                        missing_module = missing_module or exc.name
        return {
            "total": len(fns),
            "passed_names": passed_names,
            "assertion_failures": assertion_failures,
            "assertion_trace": assertion_trace,
            "other_errors": other_errors,
            "error_trace": error_trace,
            "missing_module": missing_module,
        }
    except Exception as exc:
        from_repo = False
        if isinstance(exc, ModuleNotFoundError) and getattr(exc, "name", None):
            tb_files = [f.filename for f in traceback.extract_tb(exc.__traceback__)]
            from_repo = any(str(code_root) in fn_path for fn_path in tb_files)
        return {
            "total": 0,
            "passed_names": [],
            "assertion_failures": 0,
            "assertion_trace": "",
            "other_errors": 1,
            "error_trace": _clean_trace(exc, sandbox_base, tmp_base) if from_repo else "",
            "missing_module": (getattr(exc, "name", "") or "") if from_repo else "",
        }
    finally:
        sys.path[:] = old_path
        _restore_modules(keep_mods, sandbox_base)


def main():
    _install_pytest()
    keep = _snapshot_stdlib_modules()
    base = pathlib.Path.cwd()
    cfg = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    tmp_base = base / "tmp_fx"
    tmp_base.mkdir(exist_ok=True)

    unpatched = base / "unpatched"
    patched = base / "patched"
    repro_path = base / "reproducer.py"

    if cfg.get("mode") == "reattack_probe":
        probe = _run_test_file(patched, base / "reproducer_2.py", keep, tmp_base)
        print(json.dumps({"probe": probe}))
        return

    red = _run_test_file(unpatched, repro_path, keep, tmp_base)
    green = _run_test_file(patched, repro_path, keep, tmp_base)
    green_2 = None
    if (base / "reproducer_2.py").is_file():
        green_2 = _run_test_file(patched, base / "reproducer_2.py", keep, tmp_base)

    baseline_checked = 0
    regressions = 0
    for rel_test in cfg.get("repo_test_files", []):
        u_res = _run_test_file(unpatched, unpatched / rel_test, keep, tmp_base)
        passing = set(u_res["passed_names"])
        if not passing:
            continue
        baseline_checked += len(passing)
        p_res = _run_test_file(patched, patched / rel_test, keep, tmp_base, only_names=passing)
        regressions += len(passing - set(p_res["passed_names"]))

    result = {
        "red": red,
        "green": green,
        "baseline_checked": baseline_checked,
        "regressions": regressions,
    }
    if green_2 is not None:
        result["green_2"] = green_2
    print(json.dumps(result))


if __name__ == "__main__":
    main()
"""


def _copy_repo_filtered(src_target: Path, dst_dir: Path) -> list[str]:
    """Copy target file or directory into `dst_dir` and return relative repo test paths."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    if src_target.is_file():
        shutil.copy2(src_target, dst_dir / src_target.name)
        return []

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in SKIP_DIR_NAMES}

    shutil.copytree(src_target, dst_dir, symlinks=True, dirs_exist_ok=True, ignore=_ignore)

    repo_tests: list[str] = []
    for p in sorted(dst_dir.rglob("*.py")):
        rel = p.relative_to(dst_dir)
        if rel.name.startswith("test_") or rel.name.endswith("_test.py"):
            repo_tests.append(rel.as_posix())
            if len(repo_tests) >= 32:
                break
    return repo_tests


def _parse_completion_artifacts(
    completion: str, expected_rel_path: str, original_source: str
) -> tuple[str | None, str | None, str]:
    post_cot = completion.rsplit("</think>", 1)[1] if "</think>" in completion else completion
    repro_m = [m for m in _REPRODUCER_RE.findall(post_cot) if _strip_fence(m) not in {"", "..."}]
    patch_m = [m for m in _PATCH_RE.findall(post_cot) if _strip_fence(m) not in {"", "..."}]
    if not repro_m and not patch_m:
        verdict = _VERDICT_RE.search(post_cot)
        if verdict is not None:
            verdict_text = verdict.group(1).strip()
            if verdict_text.upper().startswith("SAFE"):
                return None, None, f"verdict_safe:{verdict_text[:120]}"
    if not repro_m or not patch_m:
        return None, None, "missing_reproducer_or_patch_tags"

    repro_code = _strip_fence(repro_m[-1])
    patch_raw = _strip_fence(patch_m[-1])

    fw = _FILE_WRAP_RE.match(patch_raw)
    if fw is not None:
        p_path = fw.group(1).strip().lstrip("./")
        if p_path != expected_rel_path.strip().lstrip("./"):
            return None, None, f"patch_target_mismatch:{p_path}"
        patch_raw = _strip_fence(fw.group(2))

    is_ts = is_ts_js_path(expected_rel_path)
    if is_ts:
        ts_issues = inspect_ts_test_safety(repro_code, expected_rel_path=expected_rel_path)
        repro_issues = list(ts_issues)
    else:
        repro_issues = inspect_test_ast_safety(
            repro_code,
            require_test_fn=True,
            expected_rel_path=expected_rel_path,
        )
    if repro_issues:
        return None, None, f"reproducer_unsafe:{repro_issues[0]}"

    matches = list(_SEARCH_REPLACE_RE.finditer(patch_raw))
    if not matches:
        return None, None, "no_search_replace_hunks"

    hunks: list[dict[str, str | None]] = []
    for m in matches:
        s_blk, r_blk = m.group(1), m.group(2)
        if not s_blk or (r_blk is not None and s_blk == r_blk):
            return None, None, "empty_or_noop_hunk"
        hunks.append({"search": s_blk, "replace": r_blk})

    if _SEARCH_REPLACE_RE.sub("", patch_raw).strip():
        return None, None, "trailing_patch_prose"

    for hunk in hunks:
        s_blk = hunk["search"]
        if s_blk is not None and original_source.count(s_blk) == 0:
            return None, None, "hunk_error:search block not found in target file"

    try:
        patched_src = _apply_search_replace_hunks(original_source, hunks)
    except ValueError as exc:
        return None, None, f"hunk_error:{exc}"

    if is_ts:
        if re.search(r"(?<![\w$.])(eval|new\s+Function)\s*\(", patched_src):
            return None, None, "patched_unsafe_call:eval"
        return repro_code, patched_src, ""

    try:
        patched_tree = ast.parse(patched_src)
    except SyntaxError as exc:
        return None, None, f"patched_syntax_error:{exc.msg}"
    for node in ast.walk(patched_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"__import__", "compile", "eval", "exec"}
        ):
            return None, None, f"patched_unsafe_call:{node.func.id}"

    return repro_code, patched_src, ""


def _verify_ts_candidate(
    target_root: Path,
    candidate: SinkCandidate,
    original_source: str,
    completion: str,
    *,
    attempt_idx: int = 1,
    timeout_sec: float = 5.0,
    node_bin: str | Path | None = None,
    os_sandbox: str = "auto",
) -> tuple[VerifiedFinding | None, str]:
    """Run Node 22+ sandbox RED -> GREEN verification for one TS/JS candidate."""
    resolved_node = resolve_sandbox_node_bin(node_bin)
    if resolved_node is None:
        return None, "env_missing_dependency:node"
    repro_code, patched_src, parse_err = _parse_completion_artifacts(
        completion, candidate.rel_path, original_source
    )
    if repro_code is None or patched_src is None:
        return None, parse_err or "invalid_completion_artifacts"
    payload, err = verify_ts_repo_patch_candidate(
        target_root,
        candidate,
        original_source,
        repro_code,
        patched_src,
        attempt_idx=attempt_idx,
        timeout_sec=timeout_sec,
        node_bin=resolved_node,
        os_sandbox=os_sandbox,
    )
    if payload is None:
        return None, err or "ts_verification_failed"
    if isinstance(payload, VerifiedFinding):
        return payload, ""
    if hasattr(payload, "to_dict"):
        data = payload.to_dict()
    elif isinstance(payload, dict):
        data = payload
    else:
        return None, "ts_verification_invalid_payload"
    return (
        VerifiedFinding(
            finding_id=str(
                data.get("finding_id") or candidate.candidate_id.replace("sink_", "vuln_")
            ),
            candidate_id=str(data.get("candidate_id") or candidate.candidate_id),
            rel_path=str(data.get("rel_path") or candidate.rel_path),
            function_name=str(data.get("function_name") or candidate.function_name),
            cwe_id=str(data.get("cwe_id") or candidate.cwe_id),
            vuln_family=str(data.get("vuln_family") or candidate.vuln_family),
            status=str(data.get("status") or "verified"),
            unified_diff=str(data.get("unified_diff") or ""),
            reproducer_test=str(data.get("reproducer_test") or ""),
            baseline_repo_tests_checked=int(data.get("baseline_repo_tests_checked") or 0),
            regressions_count=int(data.get("regressions_count") or 0),
            attempt_used=int(data.get("attempt_used") or attempt_idx),
        ),
        "",
    )


def verify_repo_patch_candidate(
    target_root: Path,
    candidate: SinkCandidate,
    original_source: str,
    completion: str,
    *,
    attempt_idx: int = 1,
    timeout_sec: float = 5.0,
    python_bin: str | Path | None = None,
    node_bin: str | Path | None = None,
    os_sandbox: str = "auto",
) -> tuple[VerifiedFinding | None, str]:
    """Verify one `<reproducer_test>` + `<patch>` candidate in an isolated repo copy."""
    if is_ts_js_path(candidate.rel_path):
        return _verify_ts_candidate(
            target_root,
            candidate,
            original_source,
            completion,
            attempt_idx=attempt_idx,
            timeout_sec=timeout_sec,
            node_bin=node_bin,
            os_sandbox=os_sandbox,
        )

    py_exec = resolve_sandbox_python_bin(target_root, python_bin)
    repro_code, patched_src, err = _parse_completion_artifacts(
        completion, candidate.rel_path, original_source
    )
    if repro_code is None or patched_src is None:
        return None, err

    res, run_err = _run_python_sandbox(
        target_root,
        candidate,
        patched_src,
        repro_code,
        timeout_sec=timeout_sec,
        python_bin=py_exec,
        os_sandbox=os_sandbox,
    )
    if res is None:
        return None, run_err

    red = res["red"]
    green = res["green"]
    regressions = int(res["regressions"])
    baseline_checked = int(res["baseline_checked"])

    red_trace = str(red.get("error_trace") or "")
    red_missing = str(red.get("missing_module") or "")
    if red_missing:
        base_root = target_root if target_root.is_dir() else target_root.parent
        top_mod = red_missing.split(".", 1)[0]
        if not (base_root / top_mod).is_dir() and not (base_root / f"{top_mod}.py").is_file():
            return None, f"env_missing_dependency:{red_missing}"
    if red["other_errors"] > 0 and red["assertion_failures"] == 0:
        return (
            None,
            f"red_reproducer_runtime_error:{red_trace}"
            if red_trace
            else "red_reproducer_runtime_error",
        )
    if not (red["total"] > 0 and red["assertion_failures"] >= 1 and red["other_errors"] == 0):
        return None, "red_reproducer_did_not_fail_with_assertion"
    if not (green["total"] > 0 and len(green["passed_names"]) == green["total"]):
        green_trace = str(green.get("error_trace") or "")
        return (
            None,
            f"green_reproducer_failed_after_patch:{green_trace}"
            if green_trace
            else "green_reproducer_failed_after_patch",
        )
    if regressions > 0:
        return None, f"repo_test_regressions:{regressions}"

    diff_lines = list(
        difflib.unified_diff(
            original_source.splitlines(keepends=True),
            patched_src.splitlines(keepends=True),
            fromfile=f"a/{candidate.rel_path}",
            tofile=f"b/{candidate.rel_path}",
        )
    )
    unified_diff = "".join(diff_lines)
    finding_id = candidate.candidate_id.replace("sink_", "vuln_")

    return (
        VerifiedFinding(
            finding_id=finding_id,
            candidate_id=candidate.candidate_id,
            rel_path=candidate.rel_path,
            function_name=candidate.function_name,
            cwe_id=candidate.cwe_id,
            vuln_family=candidate.vuln_family,
            status="verified",
            unified_diff=unified_diff,
            reproducer_test=repro_code.rstrip() + "\n",
            baseline_repo_tests_checked=baseline_checked,
            regressions_count=regressions,
            attempt_used=attempt_idx,
        ),
        "",
    )


def render_ghsa_advisory_markdown(finding: VerifiedFinding) -> str:
    """Render a ready-to-submit GitHub Security Advisory (GHSA / CVE) disclosure report."""
    is_ts = is_ts_js_path(finding.rel_path)
    runner = "node --test" if is_ts else "pytest"
    fence = "typescript" if is_ts else "python"
    return (
        f"# Security Advisory Draft: {finding.cwe_id} (`{finding.vuln_family}`) "
        f"in `{finding.rel_path}` (`{finding.function_name}`)\n\n"
        "## Summary\n"
        f"Static sink analysis and isolated sandbox verification confirmed a `{finding.cwe_id}` "
        f"(`{finding.vuln_family}`) vulnerability in `{finding.rel_path}` "
        f"(`{finding.function_name}`).\n\n"
        f"## Minimal Offline Reproducer (`{runner}`)\n"
        "The unit test below fails with `AssertionError` on the unpatched module and passes "
        "cleanly once the patch below is applied:\n\n"
        f"```{fence}\n{finding.reproducer_test.rstrip()}\n```\n\n"
        "## Suggested Minimal Patch (`git apply`)\n"
        f"```diff\n{finding.unified_diff.rstrip()}\n```\n\n"
        "## Regression Verification\n"
        f"- Existing repository tests verified: `{finding.baseline_repo_tests_checked}` "
        f"(`{finding.regressions_count}` regressions)\n"
    )


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _extract_first_hunk_suggestion(unified_diff: str) -> tuple[int, int, str] | None:
    """Convert the first unified-diff hunk into a GitHub 1-click suggestion span.

    Returns `(line_start, line_end, replacement_body)` where the replacement keeps context
    (`' '`) and added (`'+'`) lines while dropping removed (`'-'`) lines. Returns `None` for
    empty-span hunks (`old_count == 0`) or diffs with more than one hunk.
    """
    lines = unified_diff.splitlines()
    hunk_idxs = [i for i, ln in enumerate(lines) if _HUNK_HEADER_RE.match(ln)]
    if len(hunk_idxs) != 1:
        return None
    start_idx = hunk_idxs[0]
    m = _HUNK_HEADER_RE.match(lines[start_idx])
    if m is None:
        return None
    old_start = int(m.group(1))
    old_count = int(m.group(2)) if m.group(2) is not None else 1
    if old_count == 0:
        return None

    body: list[str] = []
    for ln in lines[start_idx + 1 :]:
        if _HUNK_HEADER_RE.match(ln):
            return None
        if not ln:
            continue
        if ln.startswith("\\"):
            continue
        marker = ln[0]
        if marker == "-":
            continue
        if marker in (" ", "+"):
            body.append(ln[1:])
            continue
        # Trailing diff metadata (e.g. `---`/`+++`) ends the hunk body.
        break

    if not body:
        return None
    return old_start, old_start + old_count - 1, "\n".join(body)


def _render_sink_candidates_details(sinks: list[dict[str, Any]]) -> str:
    rows = [
        "| CWE | Exposure | Location | Function | Summary |",
        "| --- | --- | --- | --- | --- |",
    ]
    for cand in sinks:
        location = f"{cand.get('rel_path', '')}:{cand.get('sink_line', 0)}"
        summary = str(cand.get("summary", "")).replace("|", "\\|")
        rows.append(
            f"| `{cand.get('cwe_id', '')}` | `{cand.get('exposure', '')}` | "
            f"`{location}` | `{cand.get('function_name', '')}` | {summary} |"
        )
    return (
        f"<details><summary>{len(sinks)} AST sink candidate(s) triaged</summary>\n\n"
        + "\n".join(rows)
        + "\n\n</details>"
    )


def render_github_pr_comment_markdown(report: dict[str, Any]) -> str:
    """Render `tenet.appsec.v1` findings as a GitHub PR review comment with suggestions."""
    verified = list(report.get("verified_findings", []) or [])
    sinks = list(report.get("sink_candidates", []) or [])
    parts: list[str] = [
        "## 🛡️ Tenet Audit Report",
        "",
        f"- Verified findings: **{report.get('verified_count', 0)}**",
        f"- AST sink candidates: **{report.get('sink_count', 0)}**",
        f"- Mode: `{report.get('mode', '')}`",
        "",
    ]

    for vf in verified:
        rel_path = vf["rel_path"]
        ts_vf = is_ts_js_path(rel_path)
        runner = "node --test" if ts_vf else "pytest"
        fence = "typescript" if ts_vf else "python"
        parts.extend(
            [
                f"### {vf['finding_id']} — {vf['cwe_id']} in `{rel_path}` "
                f"(`{vf['function_name']}`)",
                "",
                f"Verified offline in sandbox: **RED** {runner} reproducer -> **GREEN** minimal "
                f"patch (`{vf['regressions_count']}` regressions across "
                f"`{vf['baseline_repo_tests_checked']}` baseline tests).",
                "",
            ]
        )
        diff_text = str(vf.get("unified_diff", "")).strip()
        suggestion = _extract_first_hunk_suggestion(diff_text)
        if suggestion is not None:
            line_start, line_end, replacement_body = suggestion
            parts.extend(
                [
                    f"Suggested fix for `{rel_path}` (lines {line_start}–{line_end}):",
                    "",
                    "```suggestion",
                    replacement_body,
                    "```",
                    "",
                    "<details><summary>Unified diff (`git apply`)</summary>",
                    "",
                    "```diff",
                    diff_text,
                    "```",
                    "",
                    "</details>",
                    "",
                ]
            )
        else:
            parts.extend(["```diff", diff_text, "```", ""])

        repro = str(vf.get("reproducer_test", "")).strip()
        parts.extend(
            [
                f"<details><summary>Offline {runner} reproducer</summary>",
                "",
                f"```{fence}",
                repro,
                "```",
                "",
                "</details>",
                "",
            ]
        )

    if not verified and sinks:
        parts.append(_render_sink_candidates_details(sinks))
        parts.append("")

    return "\n".join(parts).rstrip() + "\n"


def export_sarif_report(report: dict[str, Any]) -> dict[str, Any]:
    """Export `tenet.appsec.v1` findings in GitHub-compatible SARIF 2.1.0 format."""
    rules_map: dict[str, dict[str, Any]] = {}
    results_list: list[dict[str, Any]] = []

    verified_by_cand = {f["candidate_id"]: f for f in report.get("verified_findings", [])}
    for cand in report.get("sink_candidates", []):
        cid = cand["candidate_id"]
        cwe = cand["cwe_id"]
        if cwe not in rules_map:
            rules_map[cwe] = {
                "id": cwe,
                "name": cand["vuln_family"],
                "shortDescription": {"text": f"{cwe}: {cand['vuln_family']}"},
            }
        vf = verified_by_cand.get(cid)
        if vf is not None:
            level = "error"
        elif cand.get("exposure") == "cli":
            level = "note"
        else:
            level = "warning"
        msg = (
            f"[SANDBOX VERIFIED] {cand['summary']} (patch: {vf['finding_id']}.patch)"
            if vf is not None
            else f"[AST CANDIDATE] {cand['summary']}"
        )
        results_list.append(
            {
                "ruleId": cwe,
                "level": level,
                "message": {"text": msg},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": cand["rel_path"]},
                            "region": {
                                "startLine": cand["sink_line"],
                                "endLine": cand["end_line"],
                            },
                        }
                    }
                ],
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "tenet-audit",
                        "informationUri": "https://tenet-lab.org",
                        "version": "0.1.0",
                        "rules": list(rules_map.values()),
                    }
                },
                "results": results_list,
            }
        ],
    }


def classify_failure_bucket(reason: str) -> str:
    """Map granular verifier failure code to actionable Stage-2 training taxonomy."""
    if not reason:
        return "verified"
    if reason.startswith("verdict_safe:"):
        return "safe_abstention"
    if reason.startswith("env_missing_dependency:"):
        return "env_missing_dependency"
    if reason.startswith(
        (
            "missing_reproducer_or_patch_tags",
            "no_search_replace_hunks",
            "empty_or_noop_hunk",
            "trailing_patch_prose",
            "hunk_error:",
            "patched_syntax_error:",
            "patch_target_mismatch:",
        )
    ):
        return "format_or_hunk_error"
    if reason.startswith("reproducer_unsafe:"):
        return "ast_safety_violation"
    if reason == "red_reproducer_did_not_fail_with_assertion":
        return "red_repro_not_failing"
    if reason == "green_reproducer_failed_after_patch":
        return "green_patch_incomplete"
    if reason == "reattack_bypass_unfixed" or reason.startswith("reattack_bypass_unfixed"):
        return "green_patch_incomplete"
    if reason.startswith("repo_test_regressions:"):
        return "functional_regression"
    return "sandbox_runtime_or_timeout"


_TRAINING_ACTIONS: dict[str, str] = {
    "format_or_hunk_error": "augment_search_replace_sft_dpo_on_long_files",
    "ast_safety_violation": "enforce_offline_stdlib_mocking_dpo_negatives",
    "red_repro_not_failing": "expand_boundary_exploit_vector_rlvr_or_tighten_ast_sinks",
    "green_patch_incomplete": "run_stage2_rlvr_on_incomplete_cwe_remediations",
    "functional_regression": "train_stage2_dpo_on_harvested_regression_pairs",
    "sandbox_runtime_or_timeout": "penalize_unbounded_loops_and_missing_imports",
}


def audit_repository(
    target: str | Path,
    *,
    scan_only: bool = False,
    api_base: str = "http://127.0.0.1:8080/v1",
    model: str = "tenet-appsec-pro",
    api_key: str = "local",
    candidates_per_sink: int = 2,
    max_findings: int = 10,
    timeout_sec: float = 5.0,
    python_bin: str | Path | None = None,
    out_dir: str | Path | None = None,
    sarif_out: str | Path | None = None,
    pr_comment_out: str | Path | None = None,
    generator_fn: Callable[[str, int], str] | None = None,
    all_sinks: bool = False,
    node_bin: str | Path | None = None,
    diff_base: str | None = None,
    baseline_file: str | Path | None = None,
    write_baseline_file: str | Path | None = None,
    github_repo: str | None = None,
    github_pr: int | None = None,
    github_token: str | None = None,
    github_commit_sha: str | None = None,
    github_api_url: str = "https://api.github.com",
    os_sandbox: str = "auto",
    reattack: bool | None = None,
    reattack_generator_fn: Callable[[str, int], str] | None = None,
) -> dict[str, Any]:
    """Scan a file/repo, verify patches in sandbox, and emit training-loop telemetry."""
    isolation_backend = resolve_os_sandbox_backend(os_sandbox, scan_only=scan_only)
    target_path = Path(target).resolve()
    resolved_py = resolve_sandbox_python_bin(target_path, python_bin)
    if target_path.is_file():
        if target_path.name.lower().endswith(".py"):
            files_scanned = len(iter_python_source_files(target_path))
        else:
            files_scanned = len(iter_ts_source_files(target_path))
    else:
        files_scanned = len(iter_python_source_files(target_path)) + len(
            iter_ts_source_files(target_path)
        )
    sniper_mode = not bool(all_sinks)
    all_sinks_found = scan_repository_sinks(target_path, sniper_only=sniper_mode)

    if write_baseline_file is not None:
        write_audit_baseline(write_baseline_file, all_sinks_found)

    resolved_baseline = baseline_file
    if resolved_baseline is None and target_path.is_dir():
        default_baseline = target_path / ".tenet-baseline.json"
        if default_baseline.is_file():
            resolved_baseline = default_baseline
    baseline_ids: set[str] = set()
    if resolved_baseline is not None:
        baseline_ids = load_audit_baseline(resolved_baseline)

    changed_lines: dict[str, set[int]] | None = None
    if diff_base:
        repo_root = target_path if target_path.is_dir() else target_path.parent
        changed_lines = parse_git_diff_changed_lines(repo_root, diff_base)

    filtered_sinks = filter_sinks_for_diff_and_baseline(
        all_sinks_found,
        changed_lines=changed_lines,
        baseline_ids=baseline_ids,
    )
    sinks = list(filtered_sinks)[: max(0, int(max_findings))]

    gen = generator_fn or (
        lambda prompt, idx: openai_chat_generator(
            prompt, idx, api_base=api_base, model=model, api_key=api_key
        )
    )
    effective_reattack = (not scan_only) and (
        (generator_fn is None) if reattack is None else bool(reattack)
    )
    reattack_gen = reattack_generator_fn or gen
    reattack_checked_count = 0
    reattack_survived_count = 0
    reattack_bypasses_caught = 0
    reattack_repaired_count = 0
    reattack_rejected_count = 0

    candidates_per_sink = max(1, int(candidates_per_sink))  # attempts per sink
    segmenter = PhaseSegmenter.for_format("think")
    verified: list[VerifiedFinding] = []
    unverified_reasons: dict[str, str] = {}
    rollout_records: list[dict[str, Any]] = []
    harvested_dpo_pairs: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {
        "verified": 0,
        "format_or_hunk_error": 0,
        "ast_safety_violation": 0,
        "red_repro_not_failing": 0,
        "green_patch_incomplete": 0,
        "functional_regression": 0,
        "sandbox_runtime_or_timeout": 0,
        "safe_abstention": 0,
        "env_missing_dependency": 0,
    }
    per_cwe_stats: dict[str, dict[str, Any]] = {}
    for s in sinks:
        entry = per_cwe_stats.setdefault(
            s.cwe_id, {"sinks": 0, "verified": 0, "failure_buckets": {}}
        )
        entry["sinks"] += 1

    latencies_ms: list[float] = []
    cot_word_counts: list[int] = []
    diff_changed_counts: list[int] = []

    if not scan_only and sinks:
        for sink in sinks:
            if not sink.rel_path.endswith(".py") and not is_ts_js_path(sink.rel_path):
                unverified_reasons[sink.candidate_id] = "unsupported_source_extension"
                continue
            src_file = target_path if target_path.is_file() else (target_path / sink.rel_path)
            original_source = src_file.read_text(encoding="utf-8")
            base_prompt = build_audit_prompt(sink, original_source)
            prompt = base_prompt
            max_attempts = max(1, int(candidates_per_sink))

            last_reason = "no_attempts"
            failed_completions_on_sink: list[tuple[str, str, str]] = []
            for attempt in range(max_attempts):
                t0 = time.perf_counter()
                completion = gen(prompt, attempt)
                vf, reason = verify_repo_patch_candidate(
                    target_path,
                    sink,
                    original_source,
                    completion,
                    attempt_idx=attempt + 1,
                    timeout_sec=timeout_sec,
                    python_bin=resolved_py,
                    node_bin=node_bin,
                    os_sandbox=os_sandbox,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                latencies_ms.append(elapsed_ms)

                if vf is not None and effective_reattack:
                    reattack_checked_count += 1
                    parsed_repro, patched_1, _perr = _parse_completion_artifacts(
                        completion, sink.rel_path, original_source
                    )
                    repro_1 = parsed_repro or vf.reproducer_test
                    repro_2: str | None = None
                    bypass_trace = ""
                    bypass_confirmed = False
                    if patched_1 is not None:
                        re_completion = reattack_gen(build_reattack_prompt(sink, patched_1), 100)
                        repro_2 = _parse_reattack_repro(re_completion, sink)
                        if repro_2 is not None:
                            if is_ts_js_path(sink.rel_path):
                                bypass_confirmed = verify_ts_reattack_bypass(
                                    target_path,
                                    sink,
                                    patched_1,
                                    repro_2,
                                    timeout_sec=timeout_sec,
                                    node_bin=node_bin,
                                    os_sandbox=os_sandbox,
                                )
                            else:
                                pres, _per = _run_python_sandbox(
                                    target_path,
                                    sink,
                                    patched_1,
                                    repro_1,
                                    repro_code_2=repro_2,
                                    probe=True,
                                    timeout_sec=timeout_sec,
                                    python_bin=resolved_py,
                                    os_sandbox=os_sandbox,
                                )
                                probe = (pres or {}).get("probe") or {}
                                bypass_confirmed = (
                                    probe.get("total", 0) > 0
                                    and probe.get("assertion_failures", 0) >= 1
                                    and probe.get("other_errors", 0) == 0
                                )
                                bypass_trace = str(
                                    probe.get("assertion_trace") or probe.get("error_trace") or ""
                                )
                    if not bypass_confirmed:
                        reattack_survived_count += 1
                        vf = replace(vf, reattack_status="survived", reattack_survived=True)
                    else:
                        reattack_bypasses_caught += 1
                        repair_completion = reattack_gen(
                            build_joint_repair_prompt(
                                sink, patched_1 or "", repro_2 or "", bypass_trace
                            ),
                            101,
                        )
                        patched_2, _rerr = _parse_joint_repair_patch(
                            repair_completion,
                            sink.rel_path,
                            original_source,
                            patched_1 or "",
                        )
                        accepted = False
                        if patched_2 is not None:
                            if is_ts_js_path(sink.rel_path):
                                accepted = verify_ts_reattack_repair(
                                    target_path,
                                    sink,
                                    original_source,
                                    repro_1,
                                    repro_2 or "",
                                    patched_2,
                                    timeout_sec=timeout_sec,
                                    node_bin=node_bin,
                                    os_sandbox=os_sandbox,
                                )
                            else:
                                accepted, _jr = _verify_python_joint_repair(
                                    target_path,
                                    sink,
                                    repro_1,
                                    repro_2 or "",
                                    patched_2,
                                    timeout_sec=timeout_sec,
                                    python_bin=resolved_py,
                                    os_sandbox=os_sandbox,
                                )
                        if accepted and patched_2 is not None:
                            reattack_repaired_count += 1
                            combined = _combine_reproducers(repro_1, repro_2 or "", sink.rel_path)
                            vf = replace(
                                vf,
                                unified_diff=_render_unified_diff(
                                    sink.rel_path, original_source, patched_2
                                ),
                                reproducer_test=combined,
                                reattack_status="repaired",
                                reattack_survived=True,
                            )
                        else:
                            reattack_rejected_count += 1
                            vf = None
                            reason = "reattack_bypass_unfixed"

                span = segmenter.segment_text(completion)
                cot_w = len(unicode_words(span.deliberation_text))
                cot_word_counts.append(cot_w)

                bucket = classify_failure_bucket("" if vf is not None else reason)
                bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

                rollout_records.append(
                    {
                        "candidate_id": sink.candidate_id,
                        "cwe_id": sink.cwe_id,
                        "vuln_family": sink.vuln_family,
                        "rel_path": sink.rel_path,
                        "function_name": sink.function_name,
                        "attempt": attempt + 1,
                        "verified": vf is not None,
                        "bucket": bucket,
                        "failure_reason": "" if vf is not None else reason,
                        "cot_words": cot_w,
                        "latency_ms": elapsed_ms,
                        "prompt": prompt,
                        "completion": completion,
                    }
                )

                if vf is not None:
                    verified.append(vf)
                    per_cwe_stats[sink.cwe_id]["verified"] += 1
                    changed_ln = sum(
                        1
                        for ln in vf.unified_diff.splitlines()
                        if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))
                    )
                    diff_changed_counts.append(changed_ln)
                    for rej_comp, rej_bucket, rej_reason in failed_completions_on_sink:
                        harvested_dpo_pairs.append(
                            {
                                "candidate_id": sink.candidate_id,
                                "cwe_id": sink.cwe_id,
                                "vuln_family": sink.vuln_family,
                                "rejected_bucket": rej_bucket,
                                "rejected_reason": rej_reason,
                                "prompt": prompt,
                                "chosen": completion,
                                "rejected": rej_comp,
                            }
                        )
                    last_reason = ""
                    break

                failed_completions_on_sink.append((completion, bucket, reason))
                cwe_fb = per_cwe_stats[sink.cwe_id]["failure_buckets"]
                cwe_fb[bucket] = cwe_fb.get(bucket, 0) + 1
                last_reason = reason
                if reason.startswith(
                    ("verdict_safe:", "env_missing_dependency:", "reattack_bypass_unfixed")
                ):
                    break
                if attempt + 1 < max_attempts and reason.startswith(
                    (
                        "red_reproducer_runtime_error",
                        "green_reproducer_failed_after_patch",
                        "repo_test_regressions:",
                        "hunk_error:",
                        "red_reproducer_did_not_fail_with_assertion",
                    )
                ):
                    prompt = base_prompt + (
                        "\n\n<previous_attempt>\n"
                        f"<sandbox_feedback>{reason[:360]}</sandbox_feedback>\n"
                        "Fix `<reproducer_test>` and `<patch>` against `<file>` to resolve "
                        "the sandbox failure above.\n"
                        "</previous_attempt>"
                    )
            if last_reason:
                unverified_reasons[sink.candidate_id] = last_reason

    total_attempts = len(rollout_records)
    sink_total = len(sinks)
    pass_at_1 = sum(1 for v in verified if v.attempt_used == 1)
    failure_only = {k: v for k, v in bucket_counts.items() if k != "verified" and v > 0}
    dominant_bottleneck = (
        max(failure_only.items(), key=lambda kv: kv[1])[0] if failure_only else "none"
    )

    per_cwe_summary: dict[str, dict[str, Any]] = {}
    for cwe_id, st in sorted(per_cwe_stats.items()):
        s_cnt = int(st["sinks"])
        v_cnt = int(st["verified"])
        fb = st["failure_buckets"]
        dom_fb = max(fb.items(), key=lambda kv: kv[1])[0] if fb else "none"
        per_cwe_summary[cwe_id] = {
            "sinks": s_cnt,
            "verified": v_cnt,
            "conversion_rate": round(v_cnt / s_cnt, 4) if s_cnt > 0 else 0.0,
            "dominant_failure_bucket": dom_fb,
        }

    telemetry: dict[str, Any] = {
        "isolation_backend": isolation_backend,
        "reattack_enabled": effective_reattack,
        "reattack_checked_count": reattack_checked_count,
        "reattack_survived_count": reattack_survived_count,
        "reattack_bypasses_caught": reattack_bypasses_caught,
        "reattack_repaired_count": reattack_repaired_count,
        "reattack_rejected_count": reattack_rejected_count,
        "files_scanned": files_scanned,
        "sinks_total": sink_total,
        "total_attempts": total_attempts,
        "pass_at_1_count": pass_at_1,
        "pass_at_1_rate": round(pass_at_1 / sink_total, 4)
        if (sink_total and not scan_only)
        else 0.0,
        "pass_at_k_count": len(verified),
        "pass_at_k_rate": (
            round(len(verified) / sink_total, 4) if (sink_total and not scan_only) else 0.0
        ),
        "attempt_bucket_counts": bucket_counts,
        "attempt_bucket_rates": {
            k: (round(v / total_attempts, 4) if total_attempts > 0 else 0.0)
            for k, v in bucket_counts.items()
        },
        "per_cwe": per_cwe_summary,
        "mean_latency_ms": (
            round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0
        ),
        "mean_cot_words": (
            round(sum(cot_word_counts) / len(cot_word_counts), 1) if cot_word_counts else 0.0
        ),
        "mean_diff_changed_lines": (
            round(sum(diff_changed_counts) / len(diff_changed_counts), 1)
            if diff_changed_counts
            else 0.0
        ),
        "harvested_dpo_pairs_count": len(harvested_dpo_pairs),
        "dominant_bottleneck": dominant_bottleneck,
        "recommended_next_training_action": _TRAINING_ACTIONS.get(
            dominant_bottleneck, "scale_cve_hunt_corpus"
        ),
    }

    report: dict[str, Any] = {
        "schema_version": APPSEC_SCHEMA_VERSION,
        "target": str(target_path),
        "mode": "scan_only" if scan_only else "verify_and_patch",
        "sniper_mode": sniper_mode,
        "sink_count": len(sinks),
        "verified_count": len(verified),
        "sink_candidates": [s.to_dict() for s in sinks],
        "verified_findings": [v.to_dict() for v in verified],
        "unverified_reasons": unverified_reasons,
        "telemetry": telemetry,
    }

    if out_dir is not None:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        patches_dir = out_root / "patches"
        repros_dir = out_root / "reproducers"
        adv_dir = out_root / "advisories"
        if verified:
            patches_dir.mkdir(exist_ok=True)
            repros_dir.mkdir(exist_ok=True)
            adv_dir.mkdir(exist_ok=True)
        for vf in verified:
            (patches_dir / f"{vf.finding_id}.patch").write_text(vf.unified_diff, encoding="utf-8")
            repro_suffix = ".test.ts" if is_ts_js_path(vf.rel_path) else ".py"
            (repros_dir / f"test_repro_{vf.finding_id}{repro_suffix}").write_text(
                vf.reproducer_test, encoding="utf-8"
            )
            (adv_dir / f"{vf.finding_id}_ghsa.md").write_text(
                render_ghsa_advisory_markdown(vf), encoding="utf-8"
            )
        (out_root / "audit_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (out_root / "telemetry_summary.json").write_text(
            json.dumps(telemetry, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if rollout_records:
            (out_root / "rollouts_telemetry.jsonl").write_text(
                "".join(
                    json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                    for r in rollout_records
                ),
                encoding="utf-8",
            )
        if harvested_dpo_pairs:
            (out_root / "dpo_pairs.jsonl").write_text(
                "".join(
                    json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n"
                    for p in harvested_dpo_pairs
                ),
                encoding="utf-8",
            )
        if verified:
            (out_root / "pr_comment.md").write_text(
                render_github_pr_comment_markdown(report), encoding="utf-8"
            )

    if pr_comment_out is not None:
        pr_comment_path = Path(pr_comment_out)
        pr_comment_path.parent.mkdir(parents=True, exist_ok=True)
        pr_comment_path.write_text(render_github_pr_comment_markdown(report), encoding="utf-8")

    if github_repo and github_pr and github_token:
        payload = build_github_pr_review_payload(
            report,
            commit_id=github_commit_sha,
            changed_lines=changed_lines,
            suggestion_extractor=_extract_first_hunk_suggestion,
        )
        try:
            review_resp = post_github_pr_review(
                repo_slug=github_repo,
                pr_number=int(github_pr),
                token=github_token,
                payload=payload,
                api_url=github_api_url,
            )
        except TypeError:
            review_resp = post_github_pr_review(
                github_repo, int(github_pr), github_token, payload, github_api_url
            )
        report["github_pr_review"] = review_resp

    if sarif_out is not None:
        sarif_path = Path(sarif_out)
        sarif_path.parent.mkdir(parents=True, exist_ok=True)
        sarif_path.write_text(
            json.dumps(export_sarif_report(report), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return report
