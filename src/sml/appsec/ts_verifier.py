"""Node 22+ sandbox RED -> GREEN verification for TypeScript/JavaScript findings."""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from .os_sandbox import wrap_os_sandbox
from .scanner import SKIP_DIR_NAMES, SinkCandidate

TS_JS_EXTENSIONS: frozenset[str] = frozenset({".ts", ".tsx", ".mts", ".cts", ".js", ".mjs", ".cjs"})

_FORBIDDEN_TOKENS: tuple[str, ...] = (
    '"child_process"',
    "'child_process'",
    '"node:child_process"',
    '"http"',
    "'http'",
    '"node:http"',
    '"https"',
    "'https'",
    '"node:https"',
    '"net"',
    "'net'",
    '"node:net"',
    '"tls"',
    "'tls'",
    '"dgram"',
    "'dgram'",
    '"dns"',
    "'dns'",
    '"undici"',
    "'undici'",
    '"axios"',
    "'axios'",
    '"node-fetch"',
    "'node-fetch'",
    "eval(",
    "new Function(",
    "fetch(",
    "WebSocket(",
)

_NET_GUARD_MJS = """
import fs from "node:fs";
import http from "node:http";
import https from "node:https";
import net from "node:net";
import Module from "node:module";

const deny = (name) => () => {
  throw new Error(`tenet sandbox: network access blocked (${name})`);
};

globalThis.fetch = deny("fetch");
globalThis.WebSocket = deny("WebSocket");
net.Socket.prototype.connect = deny("net.Socket.connect");
http.request = deny("http.request");
https.request = deny("https.request");
http.get = deny("http.get");
https.get = deny("https.get");

if (typeof Module.registerHooks === "function") {
  const suffixes = [".ts", ".tsx", ".mts", ".cts", ".js", ".mjs", ".cjs"];
  Module.registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier.startsWith(".") || specifier.startsWith("/")) {
        const base = context.parentURL || `file://${process.cwd()}/`;
        const url = new URL(specifier, base);
        const path = decodeURIComponent(url.pathname);
        const candidates = [path];
        if (path.endsWith(".js") || path.endsWith(".mjs") || path.endsWith(".cjs")) {
          const stem = path.replace(/\\.[cm]?js$/, "");
          for (const ext of [".ts", ".tsx", ".mts", ".cts"]) {
            candidates.push(`${stem}${ext}`);
          }
        }
        for (const suffix of suffixes) {
          candidates.push(`${path}${suffix}`);
        }
        for (const suffix of suffixes) {
          candidates.push(`${path}/index${suffix}`);
        }
        for (const candidate of candidates) {
          try {
            if (fs.statSync(candidate).isFile()) {
              return { url: `file://${candidate}`, shortCircuit: true };
            }
          } catch {
            /* keep probing */
          }
        }
      }
      return nextResolve(specifier, context);
    },
  });
}
""".strip()

_REPRO_NAME = "__tenet_repro__.test.ts"
_BASELINE_LIMIT = 16
REATTACK_TRAILING_NOTE = (
    "\n\nPost-patch re-attack check: inspect `<file>` for residual fix-bypass vectors "
    "(unparameterized secondary variables, sibling-directory prefix `startswith(base)` "
    "without trailing separator, symlink/dotdot normalization, encoding, or secondary "
    "branches). If `<file>` is completely guarded against all bypasses, you may emit "
    "`<verdict>NO_BYPASS: <concise guard summary></verdict>` (or `<verdict>SAFE: ..."
    "</verdict>`). If any bypass remains, emit `<reproducer_test>...</reproducer_test>` "
    "asserting the bypass payload is blocked (failing with AssertionError on `<file>`)."
)


def is_ts_js_path(rel_path: str) -> bool:
    """Return ``True`` when ``rel_path`` carries a TS/JS source extension."""
    return Path(rel_path).suffix.lower() in TS_JS_EXTENSIONS


def resolve_sandbox_node_bin(node_bin: str | Path | None = None) -> str | None:
    """Resolve a runnable Node binary, preferring explicit/env/``PATH`` candidates."""
    candidates: list[str] = []
    if node_bin is not None and str(node_bin).strip():
        candidates.append(str(Path(str(node_bin)).expanduser()))
    env_bin = os.environ.get("TENET_AUDIT_NODE_BIN", "").strip()
    if env_bin:
        candidates.append(env_bin)
    which_bin = shutil.which("node")
    if which_bin:
        candidates.append(which_bin)
    for cand in candidates:
        try:
            proc = subprocess.run(
                [cand, "--version"], capture_output=True, timeout=2.0, check=False
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0:
            ver_raw = proc.stdout.decode("utf-8", errors="ignore").strip().lstrip("v")
            parts = ver_raw.split(".")
            try:
                major = int(parts[0])
                minor = int(parts[1]) if len(parts) > 1 else 0
            except ValueError:
                continue
            if (major, minor) >= (22, 6):
                return str(Path(cand).resolve())
    return None


def inspect_ts_test_safety(code: str, *, expected_rel_path: str | None = None) -> list[str]:
    """Static safety audit of an LLM-generated ``node:test`` reproducer."""
    issues: list[str] = []
    if not code.strip():
        return ["empty_test_code"]
    for token in _FORBIDDEN_TOKENS:
        if token in code:
            issues.append(f"forbidden_token:{token}")
    if "test(" not in code and "it(" not in code:
        issues.append("missing_test_function")
    if "assert" not in code:
        issues.append("missing_assertion")
    if expected_rel_path:
        path = Path(expected_rel_path)
        tokens = {path.stem, path.name}
        if not any(token and token in code for token in tokens):
            issues.append("missing_target_import")
    return issues


def _module_import_from_rel_path(rel_path: str) -> str:
    cleaned = rel_path.strip().lstrip("./")
    for suffix in (".tsx", ".ts", ".mts", ".cts", ".js", ".mjs", ".cjs"):
        if cleaned.endswith(suffix):
            return cleaned[: -len(suffix)]
    return cleaned


def build_ts_audit_prompt(
    candidate: SinkCandidate,
    file_source: str,
    slice_fn: Callable[[str, int, int], str],
    *,
    include_patch: bool = True,
) -> str:
    """Prompt an engineer to write an offline ``node:test`` reproducer and TS patch."""
    bounded_src = slice_fn(file_source, candidate.start_line, candidate.end_line)
    import_path = "./" + candidate.rel_path.strip().lstrip("./")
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
        f"lines from `<file>` starting at `{candidate.function_name}` so it matches uniquely."
        if include_patch
        else ""
    )
    return (
        "You are a defensive White-Box AppSec engineer. Audit the TypeScript/JavaScript "
        f"module below around `{candidate.function_name}` (lines {candidate.start_line}.."
        f"{candidate.end_line}, suspected {candidate.cwe_id} / {candidate.vuln_family}: "
        f"{candidate.summary}), write an offline `node:test` reproducer that fails with an "
        "`AssertionError` (`ERR_ASSERTION`) before the fix and passes after it"
        + remediation
        + ".\n\n"
        f"Sandbox import path: `{import_path}`\n\n"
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
        "Output strictly "
        + ("three" if include_patch else "two")
        + " XML blocks in exact order with no surrounding prose and no placeholder comments:\n"
        "- First, a `" + "<" + "think>` (closed by `" + "</" + "think>`) block with a concise "
        "root-cause trace (under 250 words).\n"
        "- Second, a `<reproducer_test>` (closed by `</reproducer_test>`) block that imports "
        '`test` from `"node:test"` and `assert` from `"node:assert/strict"` '
        f'(with `import test from "node:test"; import assert from "node:assert/strict";`) '
        f'and imports the target module via `import ... from "{import_path}";`, then uses '
        "synchronous `assert.throws(() => ...)` for synchronous functions (or "
        "`await assert.rejects(async () => ...)` ONLY for async/Promise functions) to prove "
        "the exploit is blocked." + ("\n" + patch_block if patch_block else "")
    )


def _copy_repo(source: Path, dest: Path) -> None:
    ignored = shutil.ignore_patterns(*sorted(SKIP_DIR_NAMES))
    shutil.copytree(source, dest, ignore=ignored, symlinks=False)


def _build_sandbox_node_env(cwd: Path) -> dict[str, str]:
    """Build a minimal secret-free environment for ``node --test`` verification."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "LC_ALL": "C",
        "LANG": "C.UTF-8",
        "HOME": str(cwd),
        "TMPDIR": str(cwd),
    }
    for key in ("NODE_PATH", "SYSTEMROOT", "COMSPEC"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def _run_node_test(
    cwd: Path,
    node_bin: str,
    test_file: str,
    timeout_sec: float,
    os_sandbox: str = "auto",
) -> tuple[int, str]:
    argv = [
        node_bin,
        "--experimental-strip-types",
        "--import",
        "./_net_guard.mjs",
        "--test",
        "--test-reporter=tap",
        test_file,
    ]
    argv = wrap_os_sandbox(argv, tmp_dir=cwd, allow_write_dirs=[cwd], os_sandbox=os_sandbox)
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_build_sandbox_node_env(cwd),
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                proc.kill()
            stdout, stderr = proc.communicate()
            return 124, f"{stdout}\n{stderr}\ntimeout after {timeout_sec}s"
    except OSError as exc:
        return 127, f"node_launch_failed:{exc}"
    return proc.returncode, f"{stdout}\n{stderr}"


def _missing_package(output: str) -> str | None:
    marker = "ERR_MODULE_NOT_FOUND"
    if marker not in output:
        return None
    for line in output.splitlines():
        if marker not in line:
            continue
        start = line.find("Cannot find package '")
        if start >= 0:
            rest = line[start + len("Cannot find package '") :]
            return rest.split("'", 1)[0]
        start = line.find("Cannot find module '")
        if start >= 0:
            rest = line[start + len("Cannot find module '") :]
            spec = rest.split("'", 1)[0]
            if not spec.startswith(".") and not spec.startswith("/"):
                return spec.split("/")[0]
    return None


def _extract_tap_error_summary(output: str, fallback: str = "unknown_error") -> str:
    """Extract the most informative failure line from Node TAP output."""
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    for idx, ln in enumerate(lines):
        if ln in {"error: |-", "error: |", "error: >-", "error: >"} and idx + 1 < len(lines):
            msg = lines[idx + 1]
            code = next((c for c in lines[idx + 2 : idx + 6] if c.startswith("code:")), "")
            return f"{msg} ({code})"[:200] if code else msg[:200]
        if (
            any(tok in ln for tok in ("Error", "error:", "ERR_", "Cannot find", "failed"))
            and ln not in {"error: |-", "error: |"}
            and not ln.startswith("not ok ")
        ):
            return ln[:200]
    for ln in lines:
        if not ln.startswith(("TAP version", "1..", "---", "...", "# Subtest")):
            return ln[:200]
    return lines[0][:200] if lines else fallback


def _tap_pass_count(output: str) -> int:
    count = 0
    for line in output.splitlines():
        if line.startswith("# pass "):
            try:
                count = int(line.split()[2])
            except (IndexError, ValueError):
                continue
    return count


def _discover_baseline_tests(root: Path) -> list[str]:
    found: list[str] = []
    for pattern in ("*.test.ts", "*.test.js", "*.spec.ts"):
        for path in sorted(root.rglob(pattern)):
            rel = path.relative_to(root).as_posix()
            if path.name == _REPRO_NAME or "__tenet" in rel:
                continue
            if any(part in SKIP_DIR_NAMES for part in path.relative_to(root).parts):
                continue
            found.append(rel)
            if len(found) >= _BASELINE_LIMIT:
                return found
    return found


def _unified_diff(rel_path: str, original: str, patched: str) -> str:
    import difflib

    diff = difflib.unified_diff(
        original.splitlines(),
        patched.splitlines(),
        fromfile=f"a/{rel_path}",
        tofile=f"b/{rel_path}",
        lineterm="",
    )
    return "\n".join(diff)


def verify_ts_repo_patch_candidate(
    target_root: Path,
    candidate: SinkCandidate,
    original_source: str,
    repro_code: str,
    patched_src: str,
    *,
    attempt_idx: int = 1,
    timeout_sec: float = 5.0,
    node_bin: str | Path | None = None,
    os_sandbox: str = "auto",
) -> tuple[dict[str, Any] | None, str]:
    """Run the generated reproducer RED on the repo copy and GREEN on the patched copy."""
    node = resolve_sandbox_node_bin(node_bin)
    if node is None:
        return None, "node_binary_unavailable"
    repo_root = target_root if target_root.is_dir() else target_root.parent
    rel_path = candidate.rel_path

    with tempfile.TemporaryDirectory(prefix="tenet-ts-") as tmp:
        tmp_root = Path(tmp)
        unpatched = tmp_root / "unpatched"
        patched = tmp_root / "patched"
        try:
            _copy_repo(repo_root, unpatched)
            _copy_repo(repo_root, patched)
        except OSError as exc:
            return None, f"repo_copy_failed:{exc}"

        patched_file = patched / rel_path
        patched_file.parent.mkdir(parents=True, exist_ok=True)
        patched_file.write_text(patched_src, encoding="utf-8")
        for root_dir in (unpatched, patched):
            (root_dir / "_net_guard.mjs").write_text(_NET_GUARD_MJS, encoding="utf-8")
            (root_dir / _REPRO_NAME).write_text(repro_code, encoding="utf-8")

        red_rc, red_out = _run_node_test(
            unpatched, node, _REPRO_NAME, timeout_sec, os_sandbox=os_sandbox
        )
        missing = _missing_package(red_out)
        if missing:
            return None, f"env_missing_dependency:{missing}"
        if red_rc == 0:
            return None, "red_reproducer_did_not_fail_with_assertion"
        if "ERR_ASSERTION" not in red_out and "AssertionError" not in red_out:
            first = _extract_tap_error_summary(red_out, "unknown_error")
            return None, f"red_reproducer_runtime_error:{first}"
        bad_markers = (
            "SyntaxError",
            "ERR_UNKNOWN_FILE_EXTENSION",
            "ReferenceError",
            "TypeError",
        )
        offending = [marker for marker in bad_markers if marker in red_out]
        if offending:
            return None, f"red_reproducer_runtime_error:{offending[0]}"

        green_rc, green_out = _run_node_test(
            patched, node, _REPRO_NAME, timeout_sec, os_sandbox=os_sandbox
        )
        missing = _missing_package(green_out)
        if missing:
            return None, f"env_missing_dependency:{missing}"
        if green_rc != 0 or _tap_pass_count(green_out) < 1:
            first = _extract_tap_error_summary(green_out, "no_output")
            return None, f"green_reproducer_failed_after_patch:{first}"

        baseline_checked = 0
        regressions = 0
        for rel_test in _discover_baseline_tests(unpatched):
            test_path = rel_test
            base_rc, base_out = _run_node_test(
                unpatched, node, test_path, timeout_sec, os_sandbox=os_sandbox
            )
            if base_rc != 0:
                continue
            baseline_checked += 1
            patched_rc, _ = _run_node_test(
                patched, node, test_path, timeout_sec, os_sandbox=os_sandbox
            )
            if patched_rc != 0:
                regressions += 1
        if regressions:
            return None, f"repo_test_regressions:{regressions}"

    finding_id = hashlib.sha256(
        f"{candidate.candidate_id}:{attempt_idx}:{patched_src}".encode()
    ).hexdigest()[:16]
    diff_text = _unified_diff(rel_path, original_source, patched_src)
    finding: dict[str, Any] = {
        "finding_id": finding_id,
        "candidate_id": candidate.candidate_id,
        "rel_path": rel_path,
        "function_name": candidate.function_name,
        "cwe_id": candidate.cwe_id,
        "vuln_family": candidate.vuln_family,
        "status": "verified",
        "unified_diff": diff_text,
        "reproducer_test": repro_code,
        "baseline_repo_tests_checked": baseline_checked,
        "regressions_count": regressions,
        "attempt_used": attempt_idx,
    }
    return finding, ""


def build_ts_reattack_prompt(
    candidate: SinkCandidate,
    patched_src: str,
    slice_fn: Callable[[str, int, int], str],
) -> str:
    """Blind post-patch bypass probe prompt (no original source or Stage-1 reasoning)."""
    widened = replace(candidate, end_line=candidate.end_line + 32, repo_precedent_snippet="")
    return (
        build_ts_audit_prompt(widened, patched_src, slice_fn, include_patch=False)
        + REATTACK_TRAILING_NOTE
    )


def verify_ts_reattack_bypass(
    target_root: Path,
    candidate: SinkCandidate,
    patched_src: str,
    repro_code: str,
    *,
    timeout_sec: float = 5.0,
    node_bin: str | Path | None = None,
    os_sandbox: str = "auto",
) -> bool:
    """Run a blind bypass reproducer against the patched tree; assertion failure = bypass."""
    node = resolve_sandbox_node_bin(node_bin)
    if node is None:
        return False
    repo_root = target_root if target_root.is_dir() else target_root.parent
    with tempfile.TemporaryDirectory(prefix="tenet-ts-re-") as tmp:
        patched = Path(tmp) / "patched"
        try:
            _copy_repo(repo_root, patched)
        except OSError:
            return False
        patched_file = patched / candidate.rel_path
        patched_file.parent.mkdir(parents=True, exist_ok=True)
        patched_file.write_text(patched_src, encoding="utf-8")
        (patched / "_net_guard.mjs").write_text(_NET_GUARD_MJS, encoding="utf-8")
        (patched / _REPRO_NAME).write_text(repro_code, encoding="utf-8")
        rc, out = _run_node_test(patched, node, _REPRO_NAME, timeout_sec, os_sandbox=os_sandbox)
    if rc == 0 or _missing_package(out) is not None:
        return False
    if "ERR_ASSERTION" not in out and "AssertionError" not in out:
        return False
    bad_markers = ("SyntaxError", "ERR_UNKNOWN_FILE_EXTENSION", "ReferenceError", "TypeError")
    return not any(marker in out for marker in bad_markers)


def verify_ts_reattack_repair(
    target_root: Path,
    candidate: SinkCandidate,
    original_source: str,
    repro_1: str,
    repro_2: str,
    patched_src: str,
    *,
    timeout_sec: float = 5.0,
    node_bin: str | Path | None = None,
    os_sandbox: str = "auto",
) -> bool:
    """Accept joint repair only if RED(T1,S0), GREEN(T1,P2), GREEN(T2,P2), 0 regressions."""
    node = resolve_sandbox_node_bin(node_bin)
    if node is None:
        return False
    repo_root = target_root if target_root.is_dir() else target_root.parent
    with tempfile.TemporaryDirectory(prefix="tenet-ts-jr-") as tmp:
        tmp_root = Path(tmp)
        unpatched = tmp_root / "unpatched"
        patched = tmp_root / "patched"
        try:
            _copy_repo(repo_root, unpatched)
            _copy_repo(repo_root, patched)
        except OSError:
            return False
        patched_file = patched / candidate.rel_path
        patched_file.parent.mkdir(parents=True, exist_ok=True)
        patched_file.write_text(patched_src, encoding="utf-8")
        for root_dir in (unpatched, patched):
            (root_dir / "_net_guard.mjs").write_text(_NET_GUARD_MJS, encoding="utf-8")
            (root_dir / _REPRO_NAME).write_text(repro_1, encoding="utf-8")
        red_rc, red_out = _run_node_test(
            unpatched, node, _REPRO_NAME, timeout_sec, os_sandbox=os_sandbox
        )
        bad_markers = ("SyntaxError", "ERR_UNKNOWN_FILE_EXTENSION", "ReferenceError", "TypeError")
        if red_rc == 0 or _missing_package(red_out) is not None:
            return False
        if "ERR_ASSERTION" not in red_out and "AssertionError" not in red_out:
            return False
        if any(marker in red_out for marker in bad_markers):
            return False
        green_rc, green_out = _run_node_test(
            patched, node, _REPRO_NAME, timeout_sec, os_sandbox=os_sandbox
        )
        if green_rc != 0 or _missing_package(green_out) is not None:
            return False
        if _tap_pass_count(green_out) < 1:
            return False
        (patched / _REPRO_NAME).write_text(repro_2, encoding="utf-8")
        bypass_rc, bypass_out = _run_node_test(
            patched, node, _REPRO_NAME, timeout_sec, os_sandbox=os_sandbox
        )
        if bypass_rc != 0 or _missing_package(bypass_out) is not None:
            return False
        if _tap_pass_count(bypass_out) < 1:
            return False
        for rel_test in _discover_baseline_tests(unpatched):
            base_rc, _ = _run_node_test(
                unpatched, node, rel_test, timeout_sec, os_sandbox=os_sandbox
            )
            if base_rc != 0:
                continue
            patched_rc, _ = _run_node_test(
                patched, node, rel_test, timeout_sec, os_sandbox=os_sandbox
            )
            if patched_rc != 0:
                return False
    return True
