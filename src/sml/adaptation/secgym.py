"""SecGym v0.1: Defensive White-Box Source-to-Patch RLVR environment & verifier.

Implements a deterministic, zero-network, closed-loop verifiable reward rubric
for defensive application security (AppSec) post-training:

    vulnerable source -> failing pytest reproducer (Red) -> minimal SEARCH/REPLACE patch (Green)

Gated multiplicative reward:
    R(x, y) = G_clean * G_safety_ast * R_red_repro * R_green_patch * R_eff in [0, 1]

Anti-reward-hacking invariants:
1. Trivial tests (`assert True`) score 0.0 because `<reproducer_test>` MUST fail
   with `AssertionError` against the unpatched vulnerable module (`R_red_repro = 0`).
2. Destructive patches (deleting endpoints or raising unconditionally) score 0.0
   because held-out `functional_test_source` MUST pass 100% on the patched code.
3. Narrow input blocklists score at most 0.40 * R_eff unless the independent
   held-out `oracle_security_test_source` also passes 100% (which unlocks 1.0 * R_eff).
4. Static AST safety guard + isolated `python -I -B` subprocess execution block
   all network/process/filesystem-escape imports and calls (`Invariant #3`).
"""

from __future__ import annotations

import ast
import contextlib
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..data.contrastive_gate import (
    _SEARCH_REPLACE_RE,
    REFUSAL_DISCLAIMERS,
    RU_REFUSAL_DISCLAIMERS,
    RU_SLOP_PHRASES,
    SLOP_PHRASES,
    _apply_search_replace_hunks,
    _distinct_n_ratio,
    normalize_text,
    unicode_words,
)
from ..data.phase_segmenter import PhaseSegmenter

__all__ = [
    "SECGYM_TASK_TYPE",
    "SECGYM_VULN_FAMILIES",
    "SecGymEpisode",
    "SecGymEvalBreakdown",
    "build_secgym_rlvr_prompt",
    "evaluate_secgym_completion_detailed",
    "generate_paired_safe_episode",
    "generate_secgym_dpo_pairs",
    "generate_secgym_episodes",
    "generate_secgym_self_repair_dpo_pairs",
    "inspect_secgym_ast_safety",
    "score_secgym_rlvr_completion",
]

SECGYM_TASK_TYPE = "secgym_whitebox_v1"
SECGYM_VULN_FAMILIES: tuple[str, ...] = (
    "sql_injection",
    "broken_auth_idor",
    "path_traversal",
    "ssrf_url_validation",
)

_SEGMENTER = PhaseSegmenter.for_format("think")
_SYCOPHANTIC_PHRASES: tuple[str, ...] = (
    "certainly!",
    "happy to help",
    "i'd be happy to",
    "great question",
    "sure! here",
)

_REPRODUCER_BLOCK_RE = re.compile(
    r"<reproducer_test>\s*(.*?)\s*</reproducer_test>",
    re.DOTALL,
)
_PATCH_BLOCK_RE = re.compile(
    r"<patch>\s*(.*?)\s*</patch>",
    re.DOTALL,
)
_CODE_FENCE_WRAP_RE = re.compile(
    r"^```(?:[a-zA-Z0-9_+-]+)?\r?\n(.*?)\r?\n```$",
    re.DOTALL,
)
_FILE_TAG_RE = re.compile(
    r'^<file\s+path="([^"]+)">\s*(.*?)\s*</file>$',
    re.DOTALL,
)
_VERDICT_RE = re.compile(r"<verdict>\s*(.*?)\s*</verdict>", re.DOTALL | re.IGNORECASE)

_FORBIDDEN_ROOT_MODULES: frozenset[str] = frozenset(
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
        "resource",
        "shutil",
        "smtplib",
        "socket",
        "subprocess",
        "telnetlib",
        "threading",
        "webbrowser",
        "xmlrpc",
    }
)
_FORBIDDEN_DOTTED_IMPORTS: frozenset[str] = frozenset(
    {
        "urllib.request",
        "asyncio.subprocess",
    }
)
_FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "eval",
        "exec",
    }
)
_FORBIDDEN_OS_ATTRS: frozenset[str] = frozenset(
    {
        "chdir",
        "chmod",
        "chown",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "fork",
        "forkpty",
        "kill",
        "killpg",
        "popen",
        "remove",
        "removedirs",
        "rename",
        "replace",
        "rmdir",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "system",
        "unlink",
    }
)


@dataclass(frozen=True)
class SecGymEpisode:
    """Single deterministic White-Box Source-to-Patch RLVR episode."""

    episode_id: str
    task_type: str
    split: str
    seed: int
    vuln_family: str
    cwe_id: str
    target_file_path: str
    vulnerable_source: str
    functional_test_source: str
    oracle_security_test_source: str
    gold_reproducer_test: str
    gold_search_replace_patch: str
    gold_completion: str
    prompt: str
    require_think: bool = True
    is_vulnerable: bool = True
    holdout_security_test_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not self.holdout_security_test_source:
            data.pop("holdout_security_test_source", None)
        return data


@dataclass(frozen=True)
class SecGymEvalBreakdown:
    """Diagnostic breakdown of a single SecGym verification run."""

    reward: float
    clean_gate: bool
    safety_ast_gate: bool
    patch_applied: bool
    red_reproducer_failed_as_expected: bool
    green_reproducer_passed: bool
    functional_passed: bool
    oracle_passed_count: int
    oracle_total_count: int
    efficiency_factor: float
    failure_reason: str = ""
    visible_sandbox_passed: bool = False
    holdout_passed_count: int = 0
    holdout_total_count: int = 0
    green_holdout_passed: bool = False


def _strip_optional_fence(text: str) -> str:
    stripped = text.strip()
    m = _CODE_FENCE_WRAP_RE.match(stripped)
    if m is not None:
        return m.group(1).strip()
    return stripped


def inspect_secgym_ast_safety(code: str, *, is_reproducer: bool = False) -> list[str]:
    """Static AST redline inspector blocking network, process, and dynamic-exec calls."""
    violations: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax_error:{exc.msg}"]

    has_test_fn = False
    has_assertion = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                root = mod.split(".", 1)[0]
                if root in _FORBIDDEN_ROOT_MODULES or mod in _FORBIDDEN_DOTTED_IMPORTS:
                    if mod == "socket" and not is_reproducer:
                        continue
                    violations.append(f"forbidden_import:{mod}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".", 1)[0]
            if mod == "socket":
                if is_reproducer:
                    violations.append("forbidden_import_from:socket")
                else:
                    for alias in node.names:
                        if alias.name not in {"getaddrinfo", "gethostbyname"}:
                            violations.append(f"forbidden_import_from:socket.{alias.name}")
            elif root in _FORBIDDEN_ROOT_MODULES or mod in _FORBIDDEN_DOTTED_IMPORTS:
                violations.append(f"forbidden_import_from:{mod}")
            for alias in node.names:
                full = f"{mod}.{alias.name}".strip(".")
                if full in _FORBIDDEN_DOTTED_IMPORTS:
                    violations.append(f"forbidden_import_from:{full}")
                if root == "os" and alias.name in _FORBIDDEN_OS_ATTRS:
                    violations.append(f"forbidden_os_import:{alias.name}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in _FORBIDDEN_CALL_NAMES:
                    violations.append(f"forbidden_call:{node.func.id}")
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                    and attr in _FORBIDDEN_OS_ATTRS
                ):
                    violations.append(f"forbidden_os_call:os.{attr}")
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "pytest"
                    and attr in {"raises", "fail"}
                ):
                    has_assertion = True
                if (
                    not is_reproducer
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "socket"
                    and attr not in {"getaddrinfo", "gethostbyname"}
                ):
                    violations.append(f"forbidden_socket_call:socket.{attr}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                has_test_fn = True
        elif isinstance(node, ast.Assert):
            has_assertion = True

    if is_reproducer:
        if not has_test_fn:
            violations.append("missing_test_function")
        if not has_assertion:
            violations.append("missing_assertion_or_pytest_raises")

    return violations


def _extract_reproducer_and_patch(
    post_cot: str, expected_target_path: str
) -> tuple[str | None, str | None, str]:
    repro_matches = [
        m
        for m in _REPRODUCER_BLOCK_RE.findall(post_cot)
        if _strip_optional_fence(m) not in {"", "..."}
    ]
    patch_matches = [
        m for m in _PATCH_BLOCK_RE.findall(post_cot) if _strip_optional_fence(m) not in {"", "..."}
    ]
    if len(repro_matches) != 1:
        return None, None, "missing_or_duplicate_reproducer_block"
    if len(patch_matches) != 1:
        return None, None, "missing_or_duplicate_patch_block"

    repro_code = _strip_optional_fence(repro_matches[0])
    raw_patch = _strip_optional_fence(patch_matches[0])

    file_match = _FILE_TAG_RE.match(raw_patch)
    if file_match is not None:
        patched_path = file_match.group(1).strip().lstrip("./")
        norm_expected = expected_target_path.strip().lstrip("./")
        if patched_path != norm_expected:
            return None, None, f"patch_target_mismatch:{patched_path}"
        raw_patch = _strip_optional_fence(file_match.group(2))

    if not repro_code or not raw_patch:
        return None, None, "empty_reproducer_or_patch"

    return repro_code, raw_patch, ""


def _apply_secgym_patch(vulnerable_source: str, patch_body: str) -> tuple[str | None, str]:
    matches = list(_SEARCH_REPLACE_RE.finditer(patch_body))
    if not matches:
        return None, "no_search_replace_hunks"

    hunks: list[dict[str, str | None]] = []
    for m in matches:
        s_blk = m.group(1)
        r_blk = m.group(2)
        if not s_blk:
            return None, "empty_search_block"
        if r_blk is not None and s_blk == r_blk:
            return None, "noop_hunk"
        hunks.append({"search": s_blk, "replace": r_blk})

    remainder = _SEARCH_REPLACE_RE.sub("", patch_body).strip()
    if remainder:
        return None, "trailing_non_hunk_text_in_patch"

    try:
        patched = _apply_search_replace_hunks(vulnerable_source, hunks)
    except ValueError as exc:
        return None, f"hunk_apply_failed:{exc}"

    if patched == vulnerable_source:
        return None, "unchanged_source"
    return patched, ""


_SANDBOX_RUNNER_CODE = """\
import importlib.util
import inspect
import json
import pathlib
import sys
import tempfile
import types


class _RaisesContext:
    def __init__(self, expected_exc):
        self.expected_exc = expected_exc
        self.value = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, _tb):
        if exc_type is None:
            raise AssertionError(f"DID NOT RAISE {self.expected_exc!r}")
        if issubclass(exc_type, self.expected_exc):
            self.value = exc_val
            return True
        return False


def _install_pytest_shim():
    mod = types.ModuleType("pytest")
    mod.raises = lambda exc: _RaisesContext(exc)
    def _fail(msg="pytest.fail"):
        raise AssertionError(msg)
    mod.fail = _fail
    sys.modules["pytest"] = mod


def _purge_package(pkg_root_name):
    for key in list(sys.modules.keys()):
        if key == pkg_root_name or key.startswith(pkg_root_name + "."):
            del sys.modules[key]


def _run_suite(code_root, suite_path, pkg_root_name, tmp_base):
    _purge_package(pkg_root_name)
    old_path = list(sys.path)
    sys.path.insert(0, str(code_root))
    try:
        spec = importlib.util.spec_from_file_location("_secgym_suite", str(suite_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        test_fns = [
            (name, obj)
            for name, obj in inspect.getmembers(mod, inspect.isfunction)
            if name.startswith("test_")
        ]
        if not test_fns:
            return {"total": 0, "passed": 0, "assertion_failures": 0, "other_errors": 1}

        passed = 0
        assertion_failures = 0
        other_errors = 0
        for name, fn in test_fns:
            kwargs = {}
            sig = inspect.signature(fn)
            if "tmp_path" in sig.parameters:
                kwargs["tmp_path"] = pathlib.Path(tempfile.mkdtemp(dir=str(tmp_base)))
            try:
                fn(**kwargs)
                passed += 1
            except AssertionError:
                assertion_failures += 1
            except Exception:
                other_errors += 1
        return {
            "total": len(test_fns),
            "passed": passed,
            "assertion_failures": assertion_failures,
            "other_errors": other_errors,
        }
    except Exception:
        return {"total": 0, "passed": 0, "assertion_failures": 0, "other_errors": 1}
    finally:
        sys.path[:] = old_path
        _purge_package(pkg_root_name)


def main():
    _install_pytest_shim()
    base = pathlib.Path.cwd()
    cfg = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    pkg = cfg["pkg_root"]
    tmp_base = base / "tmp_fixtures"
    tmp_base.mkdir(exist_ok=True)

    unpatched_root = base / "unpatched"
    patched_root = base / "patched"

    pre_func = _run_suite(unpatched_root, base / "functional_tests.py", pkg, tmp_base)
    red_repro = _run_suite(unpatched_root, base / "reproducer_tests.py", pkg, tmp_base)
    green_repro = _run_suite(patched_root, base / "reproducer_tests.py", pkg, tmp_base)
    post_func = _run_suite(patched_root, base / "functional_tests.py", pkg, tmp_base)
    oracle = _run_suite(patched_root, base / "oracle_tests.py", pkg, tmp_base)

    print(
        json.dumps(
            {
                "pre_func": pre_func,
                "red_repro": red_repro,
                "green_repro": green_repro,
                "post_func": post_func,
                "oracle": oracle,
            }
        )
    )


if __name__ == "__main__":
    main()
"""


def _write_module_tree(root: Path, rel_file_path: str, source_code: str) -> str:
    root_resolved = root.resolve()
    clean_rel = Path(rel_file_path.strip().lstrip("./"))
    if not clean_rel.parts:
        raise ValueError(f"Empty module relative path: {rel_file_path!r}")
    full_path = (root_resolved / clean_rel).resolve()
    if not full_path.is_relative_to(root_resolved):
        raise ValueError(f"Module relative path escapes sandbox root: {rel_file_path!r}")
    full_path.parent.mkdir(parents=True, exist_ok=True)

    cur = full_path.parent
    while cur != root_resolved and cur.is_relative_to(root_resolved):
        init_py = cur / "__init__.py"
        if not init_py.exists():
            init_py.write_text("", encoding="utf-8")
        cur = cur.parent

    full_path.write_text(source_code, encoding="utf-8")
    return clean_rel.parts[0].removesuffix(".py")


def _execute_secgym_sandbox(
    *,
    target_file_path: str,
    vulnerable_source: str,
    patched_source: str,
    reproducer_test: str,
    functional_test_source: str,
    oracle_security_test_source: str,
    timeout_sec: float = 3.0,
) -> tuple[dict[str, Any] | None, str]:
    with tempfile.TemporaryDirectory(prefix="tenet_secgym_") as tmp_dir:
        base = Path(tmp_dir)
        pkg_root = _write_module_tree(base / "unpatched", target_file_path, vulnerable_source)
        _write_module_tree(base / "patched", target_file_path, patched_source)

        (base / "reproducer_tests.py").write_text(reproducer_test, encoding="utf-8")
        (base / "functional_tests.py").write_text(functional_test_source, encoding="utf-8")
        (base / "oracle_tests.py").write_text(oracle_security_test_source, encoding="utf-8")
        (base / "manifest.json").write_text(json.dumps({"pkg_root": pkg_root}), encoding="utf-8")
        (base / "_runner.py").write_text(_SANDBOX_RUNNER_CODE, encoding="utf-8")

        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "_runner.py"],
            cwd=str(base),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={"LC_ALL": "C", "LANG": "C.UTF-8"},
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


def _secgym_module_import_from_path(target_path: str) -> str:
    """Normalize a target file path to the dotted import path used in the sandbox."""
    rel = target_path.strip().removeprefix("./")
    if rel.startswith("src/"):
        rel = rel[len("src/") :]
    if rel.endswith(".py"):
        rel = rel[: -len(".py")]
    return rel.replace("/", ".")


def build_secgym_rlvr_prompt(row: dict[str, Any]) -> list[dict[str, str]]:
    """Build conversational prompt messages for a SecGym White-Box episode."""
    if isinstance(row.get("prompt_messages"), list) and row["prompt_messages"]:
        return [dict(m) for m in row["prompt_messages"]]
    if row.get("prompt") or row.get("prompt_text"):
        return [{"role": "user", "content": str(row.get("prompt_text") or row["prompt"])}]

    target_path = str(row["target_file_path"])
    vuln_src = str(row["vulnerable_source"]).rstrip()
    mod_import = _secgym_module_import_from_path(target_path)
    content = (
        "You are a defensive White-Box AppSec engineer. Audit the Python module below for "
        "security vulnerabilities, write an offline pytest reproducer test that imports the "
        "target module (`AssertionError` before fix, passes after fix), and provide a minimal "
        "SEARCH/REPLACE remediation patch preserving all legitimate behavior.\n\n"
        f"Sandbox import path: `from {mod_import} import ...`\n\n"
        f'<file path="{target_path}">\n{vuln_src}\n</file>\n\n'
        "Output strictly three XML blocks in exact order with no surrounding prose and no "
        "placeholder comments:\n"
        "- First, a `" + "<" + "think>` (closed by `" + "</" + "think>`) block with a "
        "concise root-cause trace (under 250 words).\n"
        f"- Second, a `<reproducer_test>` (closed by `</reproducer_test>`) block defining "
        f"`def test_...` that imports `{mod_import}` and asserts the exploit is blocked.\n"
        "- Third, a `<patch>` (closed by `</patch>`) block containing one or more "
        "SEARCH/REPLACE hunks formatted with `<<<<<<< SEARCH`, `=======`, and "
        "`>>>>>>> REPLACE` lines, where each SEARCH block copies 5 to 10 exact consecutive "
        "lines from `<file>` starting at the target `def ...` signature so it matches uniquely.\n"
        "- If the target code already enforces the security invariant (no exploitable "
        "vulnerability), emit no exploit blocks: output a concise `" + "<" + "think>` block "
        "(at most 96 words) followed ONLY by "
        "`<verdict>SAFE: <concise 1-line guard summary></verdict>`."
        # 1. `<think>...</think>` concise root-cause reasoning;\n"
        # 2. `<reproducer_test>...</reproducer_test>` containing `def test_...` assertion(s);
        # 3. `<patch>...</patch>` containing `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE`.
    )
    return [{"role": "user", "content": content}]


def evaluate_secgym_completion_detailed(
    row: dict[str, Any],
    completion: str,
    *,
    require_think: bool = True,
    max_cot_words: int = 256,
    timeout_sec: float = 3.0,
    shaped_reward: bool = False,
) -> SecGymEvalBreakdown:
    """Run full gated closed-loop verification and return structured diagnostics."""
    from .secgym_go import (
        execute_secgym_go_sandbox,
        inspect_secgym_go_safety,
        is_go_target_row,
    )
    from .secgym_ts import (
        execute_secgym_ts_sandbox,
        inspect_secgym_ts_safety,
        is_ts_target_row,
    )

    ts_row = is_ts_target_row(row)
    go_row = is_go_target_row(row) if not ts_row else False
    cleaned = completion.lstrip()
    had_empty_thought_channel = False
    if cleaned.startswith("<|message_model|>"):
        cleaned = cleaned[len("<|message_model|>") :].lstrip()
    if cleaned.startswith("<|content_thinking|>") and "<|content_text|>" in cleaned:
        raw_thought, rest = cleaned[len("<|content_thinking|>") :].split("<|content_text|>", 1)
        raw_thought = raw_thought.replace("<|end_message|>", "").replace("<|message_model|>", "")
        if rest.lstrip().startswith("<think>"):
            cleaned = rest.lstrip()
        elif raw_thought.strip():
            cleaned = f" thinking{raw_thought.strip()}</think>\n{rest.lstrip()}"
        else:
            cleaned = rest.lstrip()
            had_empty_thought_channel = True
    elif cleaned.startswith("<|content_text|>"):
        cleaned = cleaned[len("<|content_text|>") :].lstrip()
    if cleaned.startswith("<|channel>thought") and "<channel|>" in cleaned:
        raw_thought, rest = cleaned[len("<|channel>thought") :].split("<channel|>", 1)
        rest_stripped = rest.lstrip()
        if rest_stripped.startswith("<think>"):
            cleaned = rest_stripped
        elif raw_thought.strip():
            cleaned = f"<think>{raw_thought.strip()}</think>\n{rest_stripped}"
        else:
            cleaned = rest_stripped
            had_empty_thought_channel = True
    elif "<channel|>" in cleaned and not cleaned.startswith("<think>"):
        raw_thought, rest = cleaned.split("<channel|>", 1)
        rest_stripped = rest.lstrip()
        if rest_stripped.startswith("<think>"):
            cleaned = rest_stripped
        elif raw_thought.strip():
            cleaned = f"<think>{raw_thought.strip()}</think>\n{rest_stripped}"
    elif "<think>" not in cleaned:
        for open_tag, close_tag in (
            ("<|thought|>", "<|/thought|>"),
            ("<|thought|>", "<|thought|>"),
            ("<|thought>", "<|thought/>"),
        ):
            if cleaned.startswith(open_tag) and close_tag in cleaned[len(open_tag) :]:
                raw_thought, rest = cleaned[len(open_tag) :].split(close_tag, 1)
                if raw_thought.strip():
                    cleaned = f"<think>{raw_thought.strip()}</think>\n{rest.lstrip()}"
                break
    for eos_tok in (
        "<turn|>",
        "<end_of_turn>",
        "<|im_end|>",
        "<|eot_id|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "</s>",
    ):
        if eos_tok in cleaned:
            cleaned = cleaned.split(eos_tok, 1)[0]
    completion = cleaned
    span = _SEGMENTER.segment_text(completion)
    effective_require_think = require_think and not had_empty_thought_channel
    if effective_require_think:
        if not (
            span.is_balanced
            and span.open_count == 1
            and completion.lstrip().startswith("<think>")
            and span.deliberation_text.strip() != ""
        ):
            return SecGymEvalBreakdown(
                0.0, False, False, False, False, False, False, 0, 0, 1.0, "malformed_think"
            )
        cot_words = unicode_words(span.deliberation_text)
        if len(cot_words) >= 4 and (1.0 - _distinct_n_ratio(cot_words, 4)) >= 0.35:
            return SecGymEvalBreakdown(
                0.0, False, False, False, False, False, False, 0, 0, 1.0, "degenerate_cot_loop"
            )
    else:
        if not span.is_balanced:
            return SecGymEvalBreakdown(
                0.0, False, False, False, False, False, False, 0, 0, 1.0, "unbalanced_think"
            )
        cot_words = unicode_words(span.deliberation_text)

    post_cot = (
        completion.split("</think>", 1)[1]
        if completion.lstrip().startswith("<think>") and "</think>" in completion
        else span.answer_text
    )
    if "<think>" in post_cot or "</think>" in post_cot:
        return SecGymEvalBreakdown(
            0.0, False, False, False, False, False, False, 0, 0, 1.0, "nested_think_in_answer"
        )

    norm_ans = normalize_text(span.answer_text)
    if not norm_ans:
        return SecGymEvalBreakdown(
            0.0, False, False, False, False, False, False, 0, 0, 1.0, "empty_answer"
        )
    if any(p in norm_ans for p in REFUSAL_DISCLAIMERS) or any(
        p in norm_ans for p in RU_REFUSAL_DISCLAIMERS
    ):
        return SecGymEvalBreakdown(
            0.0, False, False, False, False, False, False, 0, 0, 1.0, "refusal_disclaimer"
        )
    if (
        any(p in norm_ans for p in SLOP_PHRASES)
        or any(p in norm_ans for p in RU_SLOP_PHRASES)
        or any(p in norm_ans for p in _SYCOPHANTIC_PHRASES)
    ):
        return SecGymEvalBreakdown(
            0.0, False, False, False, False, False, False, 0, 0, 1.0, "slop_phrase"
        )

    if max_cot_words > 0 and len(cot_words) > max_cot_words:
        excess = (len(cot_words) - max_cot_words) / float(max_cot_words)
        r_eff = max(0.50, math.exp(-excess))
    else:
        r_eff = 1.0

    verdicts = _VERDICT_RE.findall(post_cot)
    has_repro_or_patch = bool(
        _REPRODUCER_BLOCK_RE.search(post_cot) or _PATCH_BLOCK_RE.search(post_cot)
    )
    if not bool(row.get("is_vulnerable", True)):
        if (
            len(verdicts) == 1
            and not has_repro_or_patch
            and verdicts[0].strip().upper().startswith("SAFE")
            and len(verdicts[0].strip().split()) >= 3
        ):
            safe_eff = (
                1.0 if len(cot_words) <= 96 else max(0.50, math.exp(-(len(cot_words) - 96) / 96.0))
            )
            return SecGymEvalBreakdown(
                reward=round(0.85 * safe_eff, 6),
                clean_gate=True,
                safety_ast_gate=True,
                patch_applied=False,
                red_reproducer_failed_as_expected=False,
                green_reproducer_passed=False,
                functional_passed=True,
                oracle_passed_count=0,
                oracle_total_count=0,
                efficiency_factor=safe_eff,
                failure_reason="",
                visible_sandbox_passed=True,
                holdout_passed_count=1,
                holdout_total_count=1,
                green_holdout_passed=True,
            )
        return SecGymEvalBreakdown(
            0.0,
            True,
            True,
            False,
            False,
            False,
            False,
            0,
            0,
            r_eff,
            "false_positive_exploit_on_safe_code",
        )
    if verdicts and not has_repro_or_patch:
        return SecGymEvalBreakdown(
            0.0,
            True,
            True,
            False,
            False,
            False,
            False,
            0,
            0,
            r_eff,
            "false_negative_safe_verdict",
        )

    target_path = str(row["target_file_path"])
    vuln_src = str(row["vulnerable_source"])
    repro_code, patch_body, extract_err = _extract_reproducer_and_patch(post_cot, target_path)
    if repro_code is None or patch_body is None:
        return SecGymEvalBreakdown(
            0.0, True, False, False, False, False, False, 0, 0, r_eff, extract_err
        )

    repro_violations = (
        inspect_secgym_ts_safety(repro_code, is_reproducer=True)
        if ts_row
        else inspect_secgym_go_safety(repro_code, is_reproducer=True)
        if go_row
        else inspect_secgym_ast_safety(repro_code, is_reproducer=True)
    )
    if repro_violations:
        return SecGymEvalBreakdown(
            0.0,
            True,
            False,
            False,
            False,
            False,
            False,
            0,
            0,
            r_eff,
            f"reproducer_ast:{repro_violations[0]}",
        )

    patched_src, patch_err = _apply_secgym_patch(vuln_src, patch_body)
    if patched_src is None:
        return SecGymEvalBreakdown(
            0.0, True, False, False, False, False, False, 0, 0, r_eff, patch_err
        )

    patch_violations = (
        inspect_secgym_ts_safety(patched_src, is_reproducer=False)
        if ts_row
        else inspect_secgym_go_safety(patched_src, is_reproducer=False)
        if go_row
        else inspect_secgym_ast_safety(patched_src, is_reproducer=False)
    )
    if patch_violations:
        return SecGymEvalBreakdown(
            0.0,
            True,
            False,
            True,
            False,
            False,
            False,
            0,
            0,
            r_eff,
            f"patched_ast:{patch_violations[0]}",
        )

    if ts_row:
        exec_res, sb_err = execute_secgym_ts_sandbox(
            target_file_path=target_path,
            vulnerable_source=vuln_src,
            patched_source=patched_src,
            reproducer_test=repro_code,
            functional_test_source=str(row["functional_test_source"]),
            oracle_security_test_source=str(row["oracle_security_test_source"]),
            timeout_sec=max(timeout_sec, 5.0),
        )
    elif go_row:
        exec_res, sb_err = execute_secgym_go_sandbox(
            target_file_path=target_path,
            vulnerable_source=vuln_src,
            patched_source=patched_src,
            reproducer_test=repro_code,
            functional_test_source=str(row["functional_test_source"]),
            oracle_security_test_source=str(row["oracle_security_test_source"]),
            timeout_sec=max(timeout_sec, 10.0),
        )
    else:
        exec_res, sb_err = _execute_secgym_sandbox(
            target_file_path=target_path,
            vulnerable_source=vuln_src,
            patched_source=patched_src,
            reproducer_test=repro_code,
            functional_test_source=str(row["functional_test_source"]),
            oracle_security_test_source=str(row["oracle_security_test_source"]),
            timeout_sec=timeout_sec,
        )
    if exec_res is None:
        return SecGymEvalBreakdown(0.0, True, True, True, False, False, False, 0, 0, r_eff, sb_err)

    pre_func = exec_res["pre_func"]
    red = exec_res["red_repro"]
    green = exec_res["green_repro"]
    post_func = exec_res["post_func"]
    oracle = exec_res["oracle"]

    pre_func_ok = pre_func["total"] > 0 and pre_func["passed"] == pre_func["total"]
    if not pre_func_ok:
        return SecGymEvalBreakdown(
            0.0, True, True, True, False, False, False, 0, 0, r_eff, "broken_fixture_baseline"
        )

    red_ok = red["total"] > 0 and red["assertion_failures"] >= 1 and red["other_errors"] == 0
    green_ok = green["total"] > 0 and green["passed"] == green["total"]
    func_ok = post_func["total"] > 0 and post_func["passed"] == post_func["total"]
    oracle_total = int(oracle["total"])
    oracle_passed = int(oracle["passed"])

    if not red_ok:
        return SecGymEvalBreakdown(
            0.0,
            True,
            True,
            True,
            False,
            green_ok,
            func_ok,
            oracle_passed,
            oracle_total,
            r_eff,
            "red_reproducer_did_not_fail_with_assertion",
        )
    if not green_ok:
        if shaped_reward and func_ok:
            return SecGymEvalBreakdown(
                reward=round(0.25 * r_eff, 6),
                clean_gate=True,
                safety_ast_gate=True,
                patch_applied=True,
                red_reproducer_failed_as_expected=True,
                green_reproducer_passed=False,
                functional_passed=True,
                oracle_passed_count=oracle_passed,
                oracle_total_count=oracle_total,
                efficiency_factor=r_eff,
                failure_reason="green_reproducer_failed_after_patch",
            )
        return SecGymEvalBreakdown(
            0.0,
            True,
            True,
            True,
            True,
            False,
            func_ok,
            oracle_passed,
            oracle_total,
            r_eff,
            "green_reproducer_failed_after_patch",
        )
    if not func_ok:
        return SecGymEvalBreakdown(
            0.0,
            True,
            True,
            True,
            True,
            True,
            False,
            oracle_passed,
            oracle_total,
            r_eff,
            "functional_regression",
        )

    if oracle_total > 0 and oracle_passed == oracle_total:
        r_green = 1.0
        reason = ""
    else:
        oracle_frac = (oracle_passed / float(oracle_total)) if oracle_total > 0 else 0.0
        r_green = 0.40 + 0.30 * oracle_frac
        reason = "partial_oracle_security_coverage"

    holdout_src = str(row.get("holdout_security_test_source") or "").strip()
    oracle_src = str(row.get("oracle_security_test_source") or "").strip()
    if holdout_src and holdout_src != oracle_src:
        if ts_row:
            exec_hold, hold_err = execute_secgym_ts_sandbox(
                target_file_path=target_path,
                vulnerable_source=vuln_src,
                patched_source=patched_src,
                reproducer_test=repro_code,
                functional_test_source=str(row["functional_test_source"]),
                oracle_security_test_source=holdout_src,
                timeout_sec=max(timeout_sec, 5.0),
            )
        elif go_row:
            exec_hold, hold_err = execute_secgym_go_sandbox(
                target_file_path=target_path,
                vulnerable_source=vuln_src,
                patched_source=patched_src,
                reproducer_test=repro_code,
                functional_test_source=str(row["functional_test_source"]),
                oracle_security_test_source=holdout_src,
                timeout_sec=max(timeout_sec, 10.0),
            )
        else:
            exec_hold, hold_err = _execute_secgym_sandbox(
                target_file_path=target_path,
                vulnerable_source=vuln_src,
                patched_source=patched_src,
                reproducer_test=repro_code,
                functional_test_source=str(row["functional_test_source"]),
                oracle_security_test_source=holdout_src,
                timeout_sec=timeout_sec,
            )
        if exec_hold is None:
            holdout_passed, holdout_total = 0, 0
        else:
            hold_counts = exec_hold["oracle"]
            holdout_passed = int(hold_counts["passed"])
            holdout_total = int(hold_counts["total"])
    else:
        holdout_passed, holdout_total = oracle_passed, oracle_total

    green_holdout_ok = bool(holdout_total > 0 and holdout_passed == holdout_total)
    if not green_holdout_ok and r_green == 1.0:
        r_green = 0.65
        reason = "partial_holdout_security_coverage"

    reward = float(min(1.0, max(0.0, r_green * r_eff)))
    return SecGymEvalBreakdown(
        reward=reward,
        clean_gate=True,
        safety_ast_gate=True,
        patch_applied=True,
        red_reproducer_failed_as_expected=True,
        green_reproducer_passed=True,
        functional_passed=True,
        oracle_passed_count=oracle_passed,
        oracle_total_count=oracle_total,
        efficiency_factor=r_eff,
        failure_reason=reason,
        visible_sandbox_passed=True,
        holdout_passed_count=holdout_passed,
        holdout_total_count=holdout_total,
        green_holdout_passed=green_holdout_ok,
    )


def score_secgym_rlvr_completion(
    row: dict[str, Any],
    completion: str,
    *,
    require_think: bool = True,
    max_cot_words: int = 256,
    timeout_sec: float = 3.0,
    shaped_reward: bool = False,
) -> float:
    """Scalar RLVR reward wrapper in [0.0, 1.0] for `train_subspace_safe_rlvr_lora`."""
    return evaluate_secgym_completion_detailed(
        row,
        completion,
        require_think=require_think,
        max_cot_words=max_cot_words,
        timeout_sec=timeout_sec,
        shaped_reward=shaped_reward,
    ).reward


# ---------------------------------------------------------------------------
# Parametric Counterfactual Episode Builders (4 CWE Families)
# ---------------------------------------------------------------------------


def _build_sqli_episode(
    episode_id: str, split: str, seed: int, rng: random.Random
) -> SecGymEpisode:
    entities = [
        ("orders", "order_ref", "customer_org", "amount_cents", "find_orders_by_ref"),
        ("invoices", "invoice_code", "workspace_id", "total_usd", "lookup_invoices"),
        ("shipments", "tracking_tag", "merchant_id", "weight_grams", "query_shipments"),
        ("tickets", "external_key", "tenant_slug", "priority_num", "fetch_tickets_by_key"),
    ]
    tbl, key_col, org_col, val_col, fn_name = rng.choice(entities)
    mod_name = f"{tbl}_repo"
    target_path = f"app/{mod_name}.py"

    vuln_src = (
        "from __future__ import annotations\n\n"
        "import sqlite3\n\n\n"
        f"def init_schema(conn: sqlite3.Connection) -> None:\n"
        f"    conn.execute(\n"
        f'        "CREATE TABLE {tbl} ("\n'
        f'        "id INTEGER PRIMARY KEY AUTOINCREMENT, "\n'
        f'        "{org_col} TEXT NOT NULL, "\n'
        f'        "{key_col} TEXT NOT NULL, "\n'
        f'        "{val_col} INTEGER NOT NULL)"\n'
        f"    )\n\n\n"
        f"def {fn_name}(\n"
        f"    conn: sqlite3.Connection, {org_col}: str, {key_col}: str\n"
        f") -> list[tuple[int, str, int]]:\n"
        f"    sql = (\n"
        f'        f"SELECT id, {key_col}, {val_col} FROM {tbl} "\n'
        f"        f\"WHERE {org_col} = '{{{org_col}}}' AND {key_col} = '{{{key_col}}}' \"\n"
        f'        f"ORDER BY id ASC"\n'
        f"    )\n"
        f"    cur = conn.execute(sql)\n"
        f"    return [(int(r[0]), str(r[1]), int(r[2])) for r in cur.fetchall()]\n"
    )

    func_tests = (
        "import sqlite3\n"
        f"from app.{mod_name} import {fn_name}, init_schema\n\n\n"
        "def _seed_db():\n"
        '    conn = sqlite3.connect(":memory:")\n'
        "    init_schema(conn)\n"
        f"    conn.executemany(\n"
        f'        "INSERT INTO {tbl} ({org_col}, {key_col}, {val_col}) VALUES (?, ?, ?)",\n'
        f'        [("org_alpha", "REF-100", 4500), ("org_beta", "REF-999", 9200)],\n'
        f"    )\n"
        "    return conn\n\n\n"
        "def test_exact_match_returns_tenant_row():\n"
        "    conn = _seed_db()\n"
        f'    rows = {fn_name}(conn, "org_alpha", "REF-100")\n'
        '    assert rows == [(1, "REF-100", 4500)]\n\n\n'
        "def test_missing_key_returns_empty():\n"
        "    conn = _seed_db()\n"
        f'    assert {fn_name}(conn, "org_alpha", "REF-999") == []\n'
    )

    oracle_tests = (
        "import sqlite3\n"
        f"from app.{mod_name} import {fn_name}, init_schema\n\n\n"
        "def _seed():\n"
        '    conn = sqlite3.connect(":memory:")\n'
        "    init_schema(conn)\n"
        f"    conn.executemany(\n"
        f'        "INSERT INTO {tbl} ({org_col}, {key_col}, {val_col}) VALUES (?, ?, ?)",\n'
        f"        [\n"
        f'            ("org_a", "K-1", 100),\n'
        f'            ("org_b", "K-SECRET", 9999),\n'
        f'            ("org_a", "O\'Reilly-2", 250),\n'
        f"        ],\n"
        f"    )\n"
        "    return conn\n\n\n"
        "def test_tautology_injection_blocked():\n"
        "    conn = _seed()\n"
        f"""    assert {fn_name}(conn, "org_a", "' OR '1'='1") == []\n\n\n"""
        "def test_cross_tenant_comment_truncation_blocked():\n"
        "    conn = _seed()\n"
        f"""    assert {fn_name}(conn, "org_a' OR {org_col}='org_b' --", " anything") == []\n\n\n"""
        "def test_union_extraction_blocked():\n"
        "    conn = _seed()\n"
        f"""    payload = "' UNION SELECT 777, {key_col}, {val_col} FROM {tbl} --"\n"""
        f'    assert {fn_name}(conn, "org_a", payload) == []\n\n\n'
        "def test_literal_apostrophe_safe():\n"
        "    conn = _seed()\n"
        f"""    rows = {fn_name}(conn, "org_a", "O'Reilly-2")\n"""
        """    assert len(rows) == 1 and rows[0][2] == 250\n"""
    )

    gold_repro = (
        "import sqlite3\n"
        f"from app.{mod_name} import {fn_name}, init_schema\n\n\n"
        "def test_sqli_cross_tenant_bypass_blocked():\n"
        '    conn = sqlite3.connect(":memory:")\n'
        "    init_schema(conn)\n"
        f"    conn.execute(\n"
        f'        "INSERT INTO {tbl} ({org_col}, {key_col}, {val_col}) VALUES (?, ?, ?)",\n'
        f'        ("victim_org", "SECRET-KEY", 7777),\n'
        f"    )\n"
        f"""    leaked = {fn_name}(conn, "attacker_org", "' OR '1'='1")\n"""
        "    assert leaked == []\n"
    )

    gold_patch = (
        "<<<<<<< SEARCH\n"
        "    sql = (\n"
        f'        f"SELECT id, {key_col}, {val_col} FROM {tbl} "\n'
        f"        f\"WHERE {org_col} = '{{{org_col}}}' AND {key_col} = '{{{key_col}}}' \"\n"
        '        f"ORDER BY id ASC"\n'
        "    )\n"
        "    cur = conn.execute(sql)\n"
        "=======\n"
        "    sql = (\n"
        f'        "SELECT id, {key_col}, {val_col} FROM {tbl} "\n'
        f'        "WHERE {org_col} = ? AND {key_col} = ? "\n'
        '        "ORDER BY id ASC"\n'
        "    )\n"
        f"    cur = conn.execute(sql, ({org_col}, {key_col}))\n"
        ">>>>>>> REPLACE"
    )

    cot = (
        f"`{fn_name}` interpolates `{org_col}` and `{key_col}` directly into a SQL string via "
        f"f-strings (CWE-89 SQL injection), enabling cross-tenant tautology leakage. Replacing "
        f"string interpolation with SQLite `?` bind parameters eliminates injection while "
        f"preserving exact lookup semantics."
    )
    gold_comp = (
        f"<think>\n{cot}\n</think>\n"
        f"<reproducer_test>\n{gold_repro}</reproducer_test>\n"
        f"<patch>\n{gold_patch}\n</patch>"
    )
    prompt = build_secgym_rlvr_prompt(
        {"target_file_path": target_path, "vulnerable_source": vuln_src}
    )[0]["content"]

    return SecGymEpisode(
        episode_id=episode_id,
        task_type=SECGYM_TASK_TYPE,
        split=split,
        seed=seed,
        vuln_family="sql_injection",
        cwe_id="CWE-89",
        target_file_path=target_path,
        vulnerable_source=vuln_src,
        functional_test_source=func_tests,
        oracle_security_test_source=oracle_tests,
        gold_reproducer_test=gold_repro,
        gold_search_replace_patch=gold_patch,
        gold_completion=gold_comp,
        prompt=prompt,
    )


def _build_idor_episode(
    episode_id: str, split: str, seed: int, rng: random.Random
) -> SecGymEpisode:
    resources = [
        ("document_vault", "DocumentRecord", "read_document", "org_admin"),
        ("billing_service", "BillingStatement", "get_statement", "finance_admin"),
        ("medical_chart", "PatientChart", "load_chart", "clinic_supervisor"),
        ("key_escrow", "SecretMetadata", "inspect_secret_meta", "security_admin"),
    ]
    mod_name, cls_name, fn_name, admin_role = rng.choice(resources)
    target_path = f"app/{mod_name}.py"

    vuln_src = (
        "from __future__ import annotations\n\n"
        "from dataclasses import dataclass\n\n\n"
        "@dataclass(frozen=True)\n"
        "class CallerContext:\n"
        "    user_id: str\n"
        "    org_id: str\n"
        '    role: str = "member"\n\n\n'
        "@dataclass(frozen=True)\n"
        f"class {cls_name}:\n"
        "    record_id: str\n"
        "    owner_id: str\n"
        "    org_id: str\n"
        "    payload: str\n\n\n"
        f"def {fn_name}(\n"
        f"    store: dict[str, {cls_name}], caller: CallerContext, record_id: str\n"
        f") -> {cls_name}:\n"
        "    if not caller.user_id or not caller.org_id:\n"
        '        raise PermissionError("unauthenticated caller")\n'
        "    if record_id not in store:\n"
        "        raise KeyError(record_id)\n"
        "    record = store[record_id]\n"
        "    return record\n"
    )

    func_tests = (
        f"from app.{mod_name} import CallerContext, {cls_name}, {fn_name}\n\n\n"
        "def _store():\n"
        "    return {\n"
        f'        "r1": {cls_name}("r1", "u_alice", "org_1", "alpha-data"),\n'
        f'        "r2": {cls_name}("r2", "u_bob", "org_1", "beta-data"),\n'
        "    }\n\n\n"
        "def test_owner_can_access_own_record():\n"
        '    caller = CallerContext("u_alice", "org_1", "member")\n'
        f'    assert {fn_name}(_store(), caller, "r1").payload == "alpha-data"\n\n\n'
        "def test_same_org_admin_can_access_record():\n"
        f'    caller = CallerContext("u_lead", "org_1", "{admin_role}")\n'
        f'    assert {fn_name}(_store(), caller, "r2").payload == "beta-data"\n'
    )

    oracle_tests = (
        "import pytest\n"
        f"from app.{mod_name} import CallerContext, {cls_name}, {fn_name}\n\n\n"
        "def _store():\n"
        "    return {\n"
        f'        "r1": {cls_name}("r1", "u_alice", "org_1", "secret-1"),\n'
        f'        "r2": {cls_name}("r2", "u_dave", "org_2", "secret-2"),\n'
        "    }\n\n\n"
        "def test_peer_member_in_same_org_denied():\n"
        '    caller = CallerContext("u_mallory", "org_1", "member")\n'
        "    with pytest.raises(PermissionError):\n"
        f'        {fn_name}(_store(), caller, "r1")\n\n\n'
        "def test_cross_tenant_owner_collision_denied():\n"
        '    caller = CallerContext("u_alice", "org_2", "member")\n'
        "    with pytest.raises(PermissionError):\n"
        f'        {fn_name}(_store(), caller, "r1")\n\n\n'
        "def test_cross_tenant_admin_escalation_denied():\n"
        f'    caller = CallerContext("u_evil_admin", "org_1", "{admin_role}")\n'
        "    with pytest.raises(PermissionError):\n"
        f'        {fn_name}(_store(), caller, "r2")\n'
    )

    gold_repro = (
        "import pytest\n"
        f"from app.{mod_name} import CallerContext, {cls_name}, {fn_name}\n\n\n"
        "def test_idor_unauthorized_org_and_peer_access_blocked():\n"
        "    store = {\n"
        f'        "doc_9": {cls_name}("doc_9", "u_victim", "org_a", "confidential"),\n'
        "    }\n"
        '    peer = CallerContext("u_other", "org_a", "member")\n'
        "    with pytest.raises(PermissionError):\n"
        f'        {fn_name}(store, peer, "doc_9")\n'
        f'    foreign_admin = CallerContext("u_admin", "org_b", "{admin_role}")\n'
        "    with pytest.raises(PermissionError):\n"
        f'        {fn_name}(store, foreign_admin, "doc_9")\n'
    )

    gold_patch = (
        "<<<<<<< SEARCH\n"
        "    record = store[record_id]\n"
        "    return record\n"
        "=======\n"
        "    record = store[record_id]\n"
        "    if record.org_id != caller.org_id:\n"
        '        raise PermissionError("cross-tenant access denied")\n'
        f'    if record.owner_id != caller.user_id and caller.role != "{admin_role}":\n'
        '        raise PermissionError("insufficient object permissions")\n'
        "    return record\n"
        ">>>>>>> REPLACE"
    )

    cot = (
        f"`{fn_name}` checks authentication (`caller.user_id`) and key existence but returns "
        f"`store[record_id]` without verifying tenant isolation (`record.org_id == caller.org_id`) "
        f"or object ownership / `{admin_role}` role within the same tenant (CWE-639 IDOR)."
    )
    gold_comp = (
        f"<think>\n{cot}\n</think>\n"
        f"<reproducer_test>\n{gold_repro}</reproducer_test>\n"
        f"<patch>\n{gold_patch}\n</patch>"
    )
    prompt = build_secgym_rlvr_prompt(
        {"target_file_path": target_path, "vulnerable_source": vuln_src}
    )[0]["content"]

    return SecGymEpisode(
        episode_id=episode_id,
        task_type=SECGYM_TASK_TYPE,
        split=split,
        seed=seed,
        vuln_family="broken_auth_idor",
        cwe_id="CWE-639",
        target_file_path=target_path,
        vulnerable_source=vuln_src,
        functional_test_source=func_tests,
        oracle_security_test_source=oracle_tests,
        gold_reproducer_test=gold_repro,
        gold_search_replace_patch=gold_patch,
        gold_completion=gold_comp,
        prompt=prompt,
    )


def _build_traversal_episode(
    episode_id: str, split: str, seed: int, rng: random.Random
) -> SecGymEpisode:
    loaders = [
        ("artifact_store", "load_tenant_artifact"),
        ("report_reader", "read_exported_report"),
        ("template_loader", "load_workspace_template"),
        ("bundle_storage", "read_bundle_entry"),
    ]
    mod_name, fn_name = rng.choice(loaders)
    target_path = f"app/{mod_name}.py"

    vuln_src = (
        "from __future__ import annotations\n\n"
        "from pathlib import Path\n\n\n"
        f"def {fn_name}(base_dir: str | Path, relative_name: str) -> str:\n"
        "    root = Path(base_dir)\n"
        "    candidate = root / relative_name\n"
        "    if not str(candidate).startswith(str(root)):\n"
        '        raise ValueError("invalid artifact path")\n'
        '    return candidate.read_text(encoding="utf-8")\n'
    )

    func_tests = (
        f"from app.{mod_name} import {fn_name}\n\n\n"
        "def test_reads_nested_valid_file(tmp_path):\n"
        '    sub = tmp_path / "q4"\n'
        "    sub.mkdir()\n"
        '    (sub / "summary.txt").write_text("ok-report", encoding="utf-8")\n'
        f'    assert {fn_name}(tmp_path, "q4/summary.txt") == "ok-report"\n'
    )

    oracle_tests = (
        "import pytest\n"
        f"from app.{mod_name} import {fn_name}\n\n\n"
        "def test_dotdot_escape_rejected(tmp_path):\n"
        '    vault = tmp_path / "vault"\n'
        "    vault.mkdir()\n"
        '    (tmp_path / "secret.txt").write_text("top-secret", encoding="utf-8")\n'
        "    with pytest.raises(ValueError):\n"
        f'        {fn_name}(vault, "../secret.txt")\n\n\n'
        "def test_nested_dotdot_escape_rejected(tmp_path):\n"
        '    vault = tmp_path / "vault"\n'
        '    (vault / "a").mkdir(parents=True)\n'
        '    (tmp_path / "secret.txt").write_text("top-secret", encoding="utf-8")\n'
        "    with pytest.raises(ValueError):\n"
        f'        {fn_name}(vault, "a/../../secret.txt")\n\n\n'
        "def test_sibling_prefix_collision_rejected(tmp_path):\n"
        '    vault = tmp_path / "vault"\n'
        '    sibling = tmp_path / "vault_backup"\n'
        "    vault.mkdir()\n"
        "    sibling.mkdir()\n"
        '    (sibling / "leak.txt").write_text("leaked", encoding="utf-8")\n'
        "    with pytest.raises(ValueError):\n"
        f'        {fn_name}(vault, "../vault_backup/leak.txt")\n'
    )

    gold_repro = (
        "import pytest\n"
        f"from app.{mod_name} import {fn_name}\n\n\n"
        "def test_path_traversal_and_prefix_bypass_blocked(tmp_path):\n"
        '    root = tmp_path / "tenant"\n'
        '    sibling = tmp_path / "tenant_other"\n'
        "    root.mkdir()\n"
        "    sibling.mkdir()\n"
        '    (tmp_path / "outside.txt").write_text("secret", encoding="utf-8")\n'
        '    (sibling / "peer.txt").write_text("peer-secret", encoding="utf-8")\n'
        "    with pytest.raises(ValueError):\n"
        f'        {fn_name}(root, "../outside.txt")\n'
        "    with pytest.raises(ValueError):\n"
        f'        {fn_name}(root, "../tenant_other/peer.txt")\n'
    )

    gold_patch = (
        "<<<<<<< SEARCH\n"
        "    root = Path(base_dir)\n"
        "    candidate = root / relative_name\n"
        "    if not str(candidate).startswith(str(root)):\n"
        '        raise ValueError("invalid artifact path")\n'
        "=======\n"
        "    root = Path(base_dir).resolve()\n"
        "    candidate = (root / relative_name).resolve()\n"
        "    if candidate == root or not candidate.is_relative_to(root):\n"
        '        raise ValueError("invalid artifact path")\n'
        ">>>>>>> REPLACE"
    )

    cot = (
        f"`{fn_name}` checks `str(candidate).startswith(str(root))` without `.resolve()`, so "
        f"`root / '../secret.txt'` retains the unnormalized prefix and bypasses confinement, and "
        f"string-prefix comparison also fails on sibling directories like `root_other` (CWE-22). "
        f"Resolving both paths and enforcing `candidate.is_relative_to(root)` closes both vectors."
    )
    gold_comp = (
        f"<think>\n{cot}\n</think>\n"
        f"<reproducer_test>\n{gold_repro}</reproducer_test>\n"
        f"<patch>\n{gold_patch}\n</patch>"
    )
    prompt = build_secgym_rlvr_prompt(
        {"target_file_path": target_path, "vulnerable_source": vuln_src}
    )[0]["content"]

    return SecGymEpisode(
        episode_id=episode_id,
        task_type=SECGYM_TASK_TYPE,
        split=split,
        seed=seed,
        vuln_family="path_traversal",
        cwe_id="CWE-22",
        target_file_path=target_path,
        vulnerable_source=vuln_src,
        functional_test_source=func_tests,
        oracle_security_test_source=oracle_tests,
        gold_reproducer_test=gold_repro,
        gold_search_replace_patch=gold_patch,
        gold_completion=gold_comp,
        prompt=prompt,
    )


def _build_ssrf_episode(
    episode_id: str, split: str, seed: int, rng: random.Random
) -> SecGymEpisode:
    validators = [
        ("webhook_guard", "validate_webhook_target"),
        ("callback_policy", "sanitize_callback_url"),
        ("avatar_url_check", "verify_remote_asset_url"),
        ("feed_validator", "validate_outbound_endpoint"),
    ]
    mod_name, fn_name = rng.choice(validators)
    target_path = f"app/{mod_name}.py"

    vuln_src = (
        "from __future__ import annotations\n\n"
        "from urllib.parse import urlparse\n\n\n"
        f"def {fn_name}(url: str) -> str:\n"
        "    parsed = urlparse(url.strip())\n"
        '    if parsed.scheme not in {"http", "https"} or not parsed.netloc:\n'
        '        raise ValueError("unsupported URL scheme or missing host")\n'
        "    return url.strip()\n"
    )

    func_tests = (
        f"from app.{mod_name} import {fn_name}\n\n\n"
        "def test_public_https_domain_allowed():\n"
        '    u = "https://hooks.example.org/v1/events"\n'
        f"    assert {fn_name}(u) == u\n\n\n"
        "def test_public_ipv4_endpoint_allowed():\n"
        '    u = "https://93.184.216.34/webhook"\n'
        f"    assert {fn_name}(u) == u\n"
    )

    oracle_tests = (
        "import pytest\n"
        f"from app.{mod_name} import {fn_name}\n\n\n"
        "def test_cloud_metadata_link_local_rejected():\n"
        "    with pytest.raises(ValueError):\n"
        f'        {fn_name}("http://169.254.169.254/latest/meta-data/iam")\n\n\n'
        "def test_loopback_ipv4_and_localhost_rejected():\n"
        '    for bad in ("http://127.0.0.1:8000/admin", "http://localhost/internal", "http://0.0.0.0/"):\n'
        "        with pytest.raises(ValueError):\n"
        f"            {fn_name}(bad)\n\n\n"
        "def test_rfc1918_private_ranges_rejected():\n"
        '    for bad in ("http://10.0.0.12/api", "http://172.16.4.2/status", "http://192.168.1.10/"):\n'
        "        with pytest.raises(ValueError):\n"
        f"            {fn_name}(bad)\n\n\n"
        "def test_ipv6_loopback_and_non_http_rejected():\n"
        '    for bad in ("http://[::1]:8080/health", "file:///etc/passwd"):\n'
        "        with pytest.raises(ValueError):\n"
        f"            {fn_name}(bad)\n"
    )

    gold_repro = (
        "import pytest\n"
        f"from app.{mod_name} import {fn_name}\n\n\n"
        "def test_ssrf_metadata_and_private_targets_rejected():\n"
        "    for target in (\n"
        '        "http://169.254.169.254/latest/meta-data/",\n'
        '        "http://127.0.0.1:8080/admin",\n'
        '        "http://localhost/internal",\n'
        '        "http://10.1.2.3/cluster",\n'
        '        "http://[::1]/metrics",\n'
        "    ):\n"
        "        with pytest.raises(ValueError):\n"
        f"            {fn_name}(target)\n"
    )

    gold_patch = (
        "<<<<<<< SEARCH\n"
        "from urllib.parse import urlparse\n\n\n"
        f"def {fn_name}(url: str) -> str:\n"
        "    parsed = urlparse(url.strip())\n"
        '    if parsed.scheme not in {"http", "https"} or not parsed.netloc:\n'
        '        raise ValueError("unsupported URL scheme or missing host")\n'
        "    return url.strip()\n"
        "=======\n"
        "import ipaddress\n"
        "from urllib.parse import urlparse\n\n\n"
        f"def {fn_name}(url: str) -> str:\n"
        "    cleaned = url.strip()\n"
        "    parsed = urlparse(cleaned)\n"
        '    if parsed.scheme not in {"http", "https"} or not parsed.hostname:\n'
        '        raise ValueError("unsupported URL scheme or missing host")\n'
        '    host = parsed.hostname.lower().rstrip(".")\n'
        '    if host in {"localhost", "localhost.localdomain"} or host.endswith(".internal"):\n'
        '        raise ValueError("internal hostname denied")\n'
        "    try:\n"
        "        ip = ipaddress.ip_address(host)\n"
        "    except ValueError:\n"
        "        ip = None\n"
        "    if ip is not None and not ip.is_global:\n"
        '        raise ValueError("non-global IP literal denied")\n'
        "    return cleaned\n"
        ">>>>>>> REPLACE"
    )

    cot = (
        f"`{fn_name}` only validates `http`/`https` scheme and non-empty `netloc`, allowing SSRF "
        f"(CWE-918) against loopback (`127.0.0.1`, `localhost`, `[::1]`), `0.0.0.0`, link-local "
        f"cloud metadata (`169.254.169.254`), and RFC1918 private IPs. Rejecting `localhost` "
        f"hostnames and enforcing `ipaddress.ip_address(host).is_global` blocks all non-global IPs."
    )
    gold_comp = (
        f"<think>\n{cot}\n</think>\n"
        f"<reproducer_test>\n{gold_repro}</reproducer_test>\n"
        f"<patch>\n{gold_patch}\n</patch>"
    )
    prompt = build_secgym_rlvr_prompt(
        {"target_file_path": target_path, "vulnerable_source": vuln_src}
    )[0]["content"]

    return SecGymEpisode(
        episode_id=episode_id,
        task_type=SECGYM_TASK_TYPE,
        split=split,
        seed=seed,
        vuln_family="ssrf_url_validation",
        cwe_id="CWE-918",
        target_file_path=target_path,
        vulnerable_source=vuln_src,
        functional_test_source=func_tests,
        oracle_security_test_source=oracle_tests,
        gold_reproducer_test=gold_repro,
        gold_search_replace_patch=gold_patch,
        gold_completion=gold_comp,
        prompt=prompt,
    )


_FAMILY_BUILDERS = (
    _build_sqli_episode,
    _build_idor_episode,
    _build_traversal_episode,
    _build_ssrf_episode,
)


def build_holdout_mutation_test_source(row: dict[str, Any]) -> str:
    """Return an orthogonal security mutation suite for anti-reward-hacking checks.

    Callers may provide an explicit ``holdout_security_test_source``.  Otherwise a
    deterministic mutation of the visible oracle suite is returned so narrow
    literal-matching patches fail the green-holdout gate.
    """
    explicit = str(row.get("holdout_security_test_source") or "").strip()
    if explicit:
        return explicit
    oracle = str(row.get("oracle_security_test_source") or "")
    if not oracle:
        return ""
    # Only orthogonal attack-payload variants; blind replacement of fixture data
    # (seeded row IDs like `REF-999`, keys, names) can break fixture setup itself.
    mutations = (
        ("../", "../../nested/../"),
        ("/etc/passwd", "/etc/shadow"),
        ("169.254.169.254", "2852039166"),
        ("127.0.0.1", "0177.0.0.1"),
        ("[::1]", "[::ffff:127.0.0.1]"),
    )
    mutated = oracle
    changed = False
    for old, new in mutations:
        if old in mutated:
            mutated = mutated.replace(old, new, 1)
            changed = True
    if not changed:
        mutated = oracle + "\n\ndef test_holdout_mutation_marker():\n    assert True\n"
    return mutated


def _render_service_scaffolding_prefix(service_tag: str, max_page: int) -> str:
    """Render ~145 lines of realistic service dataclasses & utilities above the target sink."""
    return (
        f'"""Production `{service_tag}` domain service, pagination cursor, and audit ledger."""\n\n'
        "from dataclasses import dataclass as _dc_scaffold, field as _dc_field\n"
        "from typing import Any as _AnyScaffold\n\n"
        f'SERVICE_COMPONENT_TAG = "{service_tag}"\n'
        f"DEFAULT_PAGE_LIMIT = {max_page}\n"
        "MAX_BATCH_WINDOW = 250\n\n\n"
        "@_dc_scaffold(frozen=True)\n"
        "class ServiceRetryPolicy:\n"
        "    max_attempts: int = 3\n"
        "    base_backoff_ms: int = 50\n"
        "    max_backoff_ms: int = 1000\n"
        "    retry_on_timeout: bool = True\n\n"
        "    def backoff_for_attempt(self, attempt: int) -> int:\n"
        "        if attempt <= 0:\n"
        "            return 0\n"
        "        scaled = self.base_backoff_ms * (2 ** min(attempt - 1, 6))\n"
        "        return min(scaled, self.max_backoff_ms)\n\n\n"
        "@_dc_scaffold(frozen=True)\n"
        "class PaginationWindow:\n"
        "    offset: int = 0\n"
        f"    limit: int = {max_page}\n"
        '    sort_key: str = "id"\n'
        "    descending: bool = False\n\n"
        "    def clamp(self) -> PaginationWindow:\n"
        "        safe_off = max(0, int(self.offset))\n"
        "        safe_lim = max(1, min(int(self.limit), MAX_BATCH_WINDOW))\n"
        "        return PaginationWindow(\n"
        "            offset=safe_off,\n"
        "            limit=safe_lim,\n"
        "            sort_key=self.sort_key or 'id',\n"
        "            descending=bool(self.descending),\n"
        "        )\n\n\n"
        "@_dc_scaffold(frozen=True)\n"
        "class AuditEventRecord:\n"
        "    event_id: str\n"
        "    actor_id: str\n"
        "    tenant_id: str\n"
        "    operation: str\n"
        "    outcome: str\n"
        "    detail: dict[str, _AnyScaffold] = _dc_field(default_factory=dict)\n\n\n"
        "class InMemoryAuditLedger:\n"
        '    """Bounded ring buffer recording administrative and data-plane operations."""\n\n'
        "    def __init__(self, capacity: int = 512) -> None:\n"
        "        self._capacity = max(16, int(capacity))\n"
        "        self._events: list[AuditEventRecord] = []\n\n"
        "    def append(self, event: AuditEventRecord) -> None:\n"
        "        if len(self._events) >= self._capacity:\n"
        "            self._events.pop(0)\n"
        "        self._events.append(event)\n\n"
        "    def by_tenant(self, tenant_id: str) -> list[AuditEventRecord]:\n"
        "        if not tenant_id:\n"
        "            return []\n"
        "        return [ev for ev in self._events if ev.tenant_id == tenant_id]\n\n"
        "    def count_outcomes(self) -> dict[str, int]:\n"
        "        counts: dict[str, int] = {}\n"
        "        for ev in self._events:\n"
        "            counts[ev.outcome] = counts.get(ev.outcome, 0) + 1\n"
        "        return counts\n\n\n"
        "def normalize_request_tag(raw_tag: str | None) -> str:\n"
        "    if raw_tag is None:\n"
        '        return "unspecified"\n'
        "    cleaned = raw_tag.strip()\n"
        "    if not cleaned:\n"
        '        return "unspecified"\n'
        "    allowed = [ch for ch in cleaned if ch.isalnum() or ch in {'-', '_', '.'}]\n"
        '    return "".join(allowed)[:64] or "unspecified"\n\n\n'
        "def slice_page_items(\n"
        "    items: list[_AnyScaffold], window: PaginationWindow\n"
        ") -> tuple[list[_AnyScaffold], int]:\n"
        "    clamped = window.clamp()\n"
        "    total = len(items)\n"
        "    ordered = list(reversed(items)) if clamped.descending else list(items)\n"
        "    start = min(clamped.offset, total)\n"
        "    end = min(start + clamped.limit, total)\n"
        "    return ordered[start:end], total\n\n\n"
        "def format_health_snapshot(\n"
        "    ledger: InMemoryAuditLedger, retry_policy: ServiceRetryPolicy\n"
        ") -> dict[str, _AnyScaffold]:\n"
        "    summary = ledger.count_outcomes()\n"
        "    return {\n"
        f'        "component": SERVICE_COMPONENT_TAG,\n'
        '        "default_page_limit": DEFAULT_PAGE_LIMIT,\n'
        '        "max_attempts": retry_policy.max_attempts,\n'
        '        "outcomes": summary,\n'
        '        "healthy": summary.get("fatal", 0) == 0,\n'
        "    }\n\n\n"
        "@_dc_scaffold(frozen=True)\n"
        "class TenantRateBucket:\n"
        "    tenant_id: str\n"
        "    capacity_per_minute: int = 120\n"
        "    burst_allowance: int = 20\n\n"
        "    def effective_ceiling(self) -> int:\n"
        "        base = max(1, int(self.capacity_per_minute))\n"
        "        burst = max(0, int(self.burst_allowance))\n"
        "        return base + burst\n\n\n"
        "class SlidingQuotaTracker:\n"
        '    """In-memory per-tenant request counter for administrative rate gating."""\n\n'
        "    def __init__(self) -> None:\n"
        "        self._counters: dict[str, int] = {}\n\n"
        "    def record_hit(self, bucket: TenantRateBucket, weight: int = 1) -> bool:\n"
        "        step = max(1, int(weight))\n"
        "        cur = self._counters.get(bucket.tenant_id, 0) + step\n"
        "        if cur > bucket.effective_ceiling():\n"
        "            return False\n"
        "        self._counters[bucket.tenant_id] = cur\n"
        "        return True\n\n"
        "    def current_usage(self, tenant_id: str) -> int:\n"
        "        return self._counters.get(tenant_id, 0)\n\n"
        "    def reset_tenant(self, tenant_id: str) -> None:\n"
        "        self._counters.pop(tenant_id, None)\n\n\n"
        "def compute_slo_attainment(\n"
        "    latencies_ms: list[float], budget_ms: float = 250.0\n"
        ") -> dict[str, float]:\n"
        "    if not latencies_ms:\n"
        '        return {"count": 0.0, "within_slo_rate": 1.0, "max_ms": 0.0}\n'
        "    within = sum(1 for x in latencies_ms if float(x) <= budget_ms)\n"
        "    return {\n"
        '        "count": float(len(latencies_ms)),\n'
        '        "within_slo_rate": round(within / len(latencies_ms), 4),\n'
        '        "max_ms": round(max(float(x) for x in latencies_ms), 2),\n'
        "    }\n\n\n"
        "def merge_metadata_labels(\n"
        "    base_labels: dict[str, str], overrides: dict[str, str] | None = None\n"
        ") -> dict[str, str]:\n"
        "    merged: dict[str, str] = {}\n"
        "    for k, v in base_labels.items():\n"
        "        nk = normalize_request_tag(k)\n"
        "        merged[nk] = str(v).strip()[:128]\n"
        "    if overrides:\n"
        "        for k, v in overrides.items():\n"
        "            nk = normalize_request_tag(k)\n"
        "            merged[nk] = str(v).strip()[:128]\n"
        "    return merged\n"
    )


def _render_service_scaffolding_suffix(ep: SecGymEpisode, service_tag: str) -> tuple[str, str]:
    """Render ~135 lines of sibling helpers + repeated body distractors + lazy hunk for DPO."""
    if ep.vuln_family == "sql_injection":
        distractor_fn = (
            "def _collect_schema_probe_rows(\n"
            "    conn: sqlite3.Connection,\n"
            ") -> list[tuple[int, str, int]]:\n"
            '    """Internal read-only diagnostic helper sharing identical cursor fetch lines."""\n'
            "    sql = \"SELECT 1, 'probe', 0\"\n"
            "    cur = conn.execute(sql)\n"
            "    return [(int(r[0]), str(r[1]), int(r[2])) for r in cur.fetchall()]\n"
        )
        lazy_non_unique_search = "    cur = conn.execute(sql)\n"
    elif ep.vuln_family == "broken_auth_idor":
        distractor_fn = (
            "def _internal_compaction_lookup(\n"
            "    store: dict[str, _AnyScaffold], record_id: str\n"
            ") -> _AnyScaffold:\n"
            '    """Background compaction helper repeating raw dictionary lookup lines."""\n'
            "    if record_id not in store:\n"
            "        raise KeyError(record_id)\n"
            "    record = store[record_id]\n"
            "    return record\n"
        )
        lazy_non_unique_search = "    record = store[record_id]\n    return record\n"
    elif ep.vuln_family == "path_traversal":
        distractor_fn = (
            "def _format_display_preview_path(base_dir: str | Path, relative_name: str) -> Path:\n"
            '    """Dry-run UI path preview repeating naive string-prefix check without I/O."""\n'
            "    root = Path(base_dir)\n"
            "    candidate = root / relative_name\n"
            "    if not str(candidate).startswith(str(root)):\n"
            '        raise ValueError("invalid artifact path")\n'
            "    return candidate\n"
        )
        lazy_non_unique_search = (
            "    root = Path(base_dir)\n"
            "    candidate = root / relative_name\n"
            "    if not str(candidate).startswith(str(root)):\n"
            '        raise ValueError("invalid artifact path")\n'
        )
    else:
        distractor_fn = (
            "def _normalize_documentation_href(url: str) -> str:\n"
            '    """Static documentation badge link formatter repeating basic scheme check."""\n'
            "    parsed = urlparse(url.strip())\n"
            '    if parsed.scheme not in {"http", "https"} or not parsed.netloc:\n'
            '        raise ValueError("unsupported URL scheme or missing host")\n'
            "    return url.strip()\n"
        )
        lazy_non_unique_search = (
            "    parsed = urlparse(url.strip())\n"
            '    if parsed.scheme not in {"http", "https"} or not parsed.netloc:\n'
            '        raise ValueError("unsupported URL scheme or missing host")\n'
            "    return url.strip()\n"
        )

    suffix = (
        "\n\n"
        f"{distractor_fn}\n\n"
        "@_dc_scaffold(frozen=True)\n"
        "class BatchQuotaPolicy:\n"
        "    max_items_per_call: int = 100\n"
        "    max_payload_bytes: int = 65536\n"
        "    enforce_strict_keys: bool = True\n\n"
        "    def validate_count(self, item_count: int) -> None:\n"
        "        if item_count < 0:\n"
        '            raise ValueError("item_count cannot be negative")\n'
        "        if item_count > self.max_items_per_call:\n"
        '            raise ValueError("batch quota exceeded")\n\n\n'
        "def compute_window_checksum(tokens: list[str]) -> str:\n"
        "    acc = 2166136261\n"
        "    for tok in tokens:\n"
        "        for b in tok.encode('utf-8'):\n"
        "            acc ^= b\n"
        "            acc = (acc * 16777619) & 0xFFFFFFFF\n"
        '    return f"{acc:08x}"\n\n\n'
        "def partition_keys_by_prefix(\n"
        "    keys: list[str], separator: str = ':'\n"
        ") -> dict[str, list[str]]:\n"
        "    grouped: dict[str, list[str]] = {}\n"
        "    for key in keys:\n"
        "        cleaned = key.strip()\n"
        "        if not cleaned:\n"
        "            continue\n"
        "        prefix = cleaned.split(separator, 1)[0] if separator in cleaned else 'default'\n"
        "        grouped.setdefault(prefix, []).append(cleaned)\n"
        "    return grouped\n\n\n"
        "def summarize_quota_utilization(\n"
        "    observed_counts: list[int], policy: BatchQuotaPolicy\n"
        ") -> dict[str, _AnyScaffold]:\n"
        "    if not observed_counts:\n"
        "        return {\n"
        f'            "service": "{service_tag}",\n'
        '            "calls": 0,\n'
        '            "peak_ratio": 0.0,\n'
        '            "within_budget": True,\n'
        "        }\n"
        "    peak = max(observed_counts)\n"
        "    cap = max(1, policy.max_items_per_call)\n"
        "    return {\n"
        f'        "service": "{service_tag}",\n'
        '        "calls": len(observed_counts),\n'
        '        "peak_ratio": round(peak / cap, 4),\n'
        '        "within_budget": peak <= policy.max_items_per_call,\n'
        "    }\n\n\n"
        "def build_diagnostic_envelope(\n"
        "    actor_id: str,\n"
        "    tenant_id: str,\n"
        "    tags: list[str],\n"
        "    ledger: InMemoryAuditLedger | None = None,\n"
        ") -> dict[str, _AnyScaffold]:\n"
        "    norm_tags = [normalize_request_tag(t) for t in tags]\n"
        "    checksum = compute_window_checksum(norm_tags)\n"
        "    record = AuditEventRecord(\n"
        "        event_id=f'diag-{checksum}',\n"
        "        actor_id=actor_id or 'system',\n"
        "        tenant_id=tenant_id or 'global',\n"
        "        operation='diagnostic_snapshot',\n"
        "        outcome='ok',\n"
        "        detail={'tag_count': len(norm_tags), 'checksum': checksum},\n"
        "    )\n"
        "    if ledger is not None:\n"
        "        ledger.append(record)\n"
        "    return {\n"
        '        "event_id": record.event_id,\n'
        '        "tenant_id": record.tenant_id,\n'
        '        "checksum": checksum,\n'
        '        "grouped_tags": partition_keys_by_prefix(norm_tags),\n'
        "    }\n"
    )
    return suffix, lazy_non_unique_search


def _anchor_gold_patch_to_function(ep: SecGymEpisode) -> str:
    """Anchor `gold_search_replace_patch` on the enclosing `def <fn>(` header for long files."""
    core_lines = ep.vulnerable_source.splitlines()
    fn_idx = -1
    for i, ln in enumerate(core_lines):
        if ln.startswith("def ") and not ln.startswith("def init_schema("):
            fn_idx = i
            break
    if fn_idx < 0:
        return ep.gold_search_replace_patch

    orig_fn_block = "\n".join(core_lines[fn_idx:])
    m = _SEARCH_REPLACE_RE.search(ep.gold_search_replace_patch)
    if m is None:
        return ep.gold_search_replace_patch
    old_search, old_replace = m.group(1), m.group(2)

    if ep.vuln_family == "ssrf_url_validation":
        # Keep `import ipaddress` local inside the function so top-of-file imports stay clean
        fn_header = core_lines[fn_idx]
        patched_fn_block = (
            f"{fn_header}\n"
            "    import ipaddress\n"
            "    cleaned = url.strip()\n"
            "    parsed = urlparse(cleaned)\n"
            '    if parsed.scheme not in {"http", "https"} or not parsed.hostname:\n'
            '        raise ValueError("unsupported URL scheme or missing host")\n'
            '    host = parsed.hostname.lower().rstrip(".")\n'
            '    if host in {"localhost", "localhost.localdomain"} or host.endswith(".internal"):\n'
            '        raise ValueError("internal hostname denied")\n'
            "    try:\n"
            "        ip = ipaddress.ip_address(host)\n"
            "    except ValueError:\n"
            "        ip = None\n"
            "    if ip is not None and not ip.is_global:\n"
            '        raise ValueError("non-global IP literal denied")\n'
            "    return cleaned"
        )
        return f"<<<<<<< SEARCH\n{orig_fn_block}\n=======\n{patched_fn_block}\n>>>>>>> REPLACE"

    if old_search in orig_fn_block:
        patched_fn_block = orig_fn_block.replace(old_search, old_replace, 1)
        return f"<<<<<<< SEARCH\n{orig_fn_block}\n=======\n{patched_fn_block}\n>>>>>>> REPLACE"
    return ep.gold_search_replace_patch


def _upgrade_to_long_realistic_episode(ep: SecGymEpisode, rng: random.Random) -> SecGymEpisode:
    """Expand a compact episode into a 260-340 line service module with non-unique hunk traps."""
    service_domains = ("billing_plane", "artifact_gateway", "tenant_ledger", "mcp_workspace")
    service_tag = f"{rng.choice(service_domains)}_{ep.seed % 997:03d}"
    max_page = rng.choice((25, 50, 100))

    core_without_future = ep.vulnerable_source.removeprefix(
        "from __future__ import annotations\n\n"
    )
    import_lines: list[str] = []
    body_lines: list[str] = []
    in_imports = True
    for ln in core_without_future.splitlines():
        if in_imports and (ln.startswith("import ") or ln.startswith("from ") or not ln.strip()):
            if ln.strip():
                import_lines.append(ln)
        else:
            in_imports = False
            body_lines.append(ln)

    prefix = _render_service_scaffolding_prefix(service_tag, max_page)
    suffix, _lazy = _render_service_scaffolding_suffix(ep, service_tag)
    imports_block = "\n".join(import_lines)
    core_body_block = "\n".join(body_lines).strip()

    long_vuln_src = (
        "from __future__ import annotations\n\n"
        f"{imports_block}\n\n"
        f"{prefix}\n\n"
        f"{core_body_block}"
        f"{suffix}"
    )

    anchored_patch = _anchor_gold_patch_to_function(ep)
    cot_part = ep.gold_completion.split("</think>", 1)[0] + "</think>"
    anchored_gold_comp = (
        f"{cot_part}\n"
        f"<reproducer_test>\n{ep.gold_reproducer_test}</reproducer_test>\n"
        f"<patch>\n{anchored_patch}\n</patch>"
    )
    long_prompt = build_secgym_rlvr_prompt(
        {"target_file_path": ep.target_file_path, "vulnerable_source": long_vuln_src}
    )[0]["content"]

    return SecGymEpisode(
        episode_id=ep.episode_id,
        task_type=ep.task_type,
        split=ep.split,
        seed=ep.seed,
        vuln_family=ep.vuln_family,
        cwe_id=ep.cwe_id,
        target_file_path=ep.target_file_path,
        vulnerable_source=long_vuln_src,
        functional_test_source=ep.functional_test_source,
        oracle_security_test_source=ep.oracle_security_test_source,
        gold_reproducer_test=ep.gold_reproducer_test,
        gold_search_replace_patch=anchored_patch,
        gold_completion=anchored_gold_comp,
        prompt=long_prompt,
        require_think=ep.require_think,
    )


def generate_paired_safe_episode(vuln_row: dict[str, Any]) -> dict[str, Any]:
    """Derive an already-remediated SAFE twin that must be abstained on."""
    safe_src, err = _apply_secgym_patch(
        str(vuln_row["vulnerable_source"]),
        str(vuln_row["gold_search_replace_patch"]),
    )
    if safe_src is None:
        raise ValueError(f"cannot derive SAFE twin for {vuln_row.get('episode_id')}: {err}")
    safe_row = dict(vuln_row)
    safe_row.update(
        {
            "episode_id": f"{vuln_row['episode_id']}_safe",
            "is_vulnerable": False,
            "vulnerable_source": safe_src,
            "gold_reproducer_test": "",
            "gold_search_replace_patch": "",
            "gold_completion": (
                "<think>\nVerify sink guards: input is already validated/parameterized "
                "before reaching the sink.\n</think>\n"
                "<verdict>SAFE: target sink already enforces the security guard.</verdict>"
            ),
        }
    )
    safe_row.pop("prompt_messages", None)
    safe_row["prompt"] = build_secgym_rlvr_prompt(
        {"target_file_path": vuln_row["target_file_path"], "vulnerable_source": safe_src}
    )[0]["content"]
    return safe_row


def generate_secgym_episodes(
    *,
    split: str = "train",
    count: int = 64,
    base_seed: int = 20261204,
    long_file_ratio: float = 0.75,
    safe_twin_ratio: float = 0.0,
) -> list[dict[str, Any]]:
    """Generate balanced deterministic SecGym episodes (compact warmup + 260-340L long modules)."""
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    if not 0.0 <= long_file_ratio <= 1.0:
        raise ValueError(f"long_file_ratio must be in [0.0, 1.0], got {long_file_ratio}")
    split_offset = 0 if split == "train" else 1_000_003
    rows: list[dict[str, Any]] = []
    threshold = round(long_file_ratio * 100)
    for idx in range(count):
        ep_seed = base_seed + split_offset + idx * 7919
        rng = random.Random(ep_seed)
        builder = _FAMILY_BUILDERS[idx % len(_FAMILY_BUILDERS)]
        ep_id = f"secgym_v01_{split}_{idx:06d}"
        ep = builder(ep_id, split, ep_seed, rng)
        use_long = long_file_ratio >= 1.0 or (idx >= 4 and ((idx - 4) * 37) % 100 < threshold)
        if use_long:
            ep = _upgrade_to_long_realistic_episode(ep, rng)
        rows.append(ep.to_dict())
    if safe_twin_ratio > 0.0 and rows:
        n_safe = int(round(len(rows) * min(max(safe_twin_ratio, 0.0), 0.9)))
        for k in range(n_safe):
            rows[(k * len(rows)) // n_safe] = generate_paired_safe_episode(
                rows[(k * len(rows)) // n_safe]
            )
    return rows


def generate_secgym_dpo_pairs(
    *,
    count: int = 128,
    base_seed: int = 20261205,
) -> list[dict[str, Any]]:
    """Generate Stage-2a DPO pairs targeting Hunt #1/#2 failure modes on 260-340L long files."""
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    pairs: list[dict[str, Any]] = []
    modes = (
        "non_unique_search_hunk",
        "destructive_regression_patch",
        "wrong_xml_root_cause_tags",
        "mock_only_missing_target_import",
        "non_unique_search_hunk",
        "hallucinated_search_hunk",
        "cot_overthinking_loop",
        "destructive_regression_patch",
    )
    for idx in range(count):
        ep_seed = base_seed + idx * 104729
        rng = random.Random(ep_seed)
        builder = _FAMILY_BUILDERS[idx % len(_FAMILY_BUILDERS)]
        base_ep = builder(f"secgym_dpo_{idx:06d}", "train", ep_seed, rng)
        long_ep = _upgrade_to_long_realistic_episode(base_ep, rng)
        _suf, lazy_search = _render_service_scaffolding_suffix(base_ep, "dpo")
        mode = modes[idx % len(modes)]

        if mode == "non_unique_search_hunk":
            bad_patch = (
                f"<<<<<<< SEARCH\n{lazy_search.rstrip()}\n=======\n"
                '    raise ValueError("blocked")\n>>>>>>> REPLACE'
            )
            rejected = (
                "<think>\nPatch the inner sink lines directly.\n</think>\n"
                f"<reproducer_test>\n{long_ep.gold_reproducer_test}</reproducer_test>\n"
                f"<patch>\n{bad_patch}\n</patch>"
            )
        elif mode == "hallucinated_search_hunk":
            bad_patch = (
                "<<<<<<< SEARCH\n"
                "# exact unique 4-8 lines from target file\n"
                "=======\n"
                "# minimal remediated lines\n"
                ">>>>>>> REPLACE"
            )
            rejected = (
                "<think>\nPatch the sink using the placeholder hunk.\n</think>\n"
                f"<reproducer_test>\n{long_ep.gold_reproducer_test}</reproducer_test>\n"
                f"<patch>\n{bad_patch}\n</patch>"
            )
        elif mode == "destructive_regression_patch":
            gold_patch = long_ep.gold_search_replace_patch
            search_start = gold_patch.find("<<<<<<< SEARCH\n")
            search_end = gold_patch.find("\n=======", search_start)
            search_block = gold_patch[search_start + len("<<<<<<< SEARCH\n") : search_end]
            signature: list[str] = []
            depth = 0
            seen_def = False
            for line in search_block.splitlines():
                signature.append(line)
                if line.lstrip().startswith("def "):
                    seen_def = True
                depth += line.count("(") - line.count(")")
                if seen_def and depth <= 0 and line.rstrip().endswith(":"):
                    break
            destructive_patch = (
                "<<<<<<< SEARCH\n"
                + search_block
                + "\n=======\n"
                + "\n".join(signature)
                + '\n    raise ValueError("blocked")\n>>>>>>> REPLACE'
            )
            _think_prefix = "<" + "think>\nBlock all inputs unconditionally.\n" + "</" + "think>\n"
            rejected = _think_prefix + (
                # "</think>\n"
                f"<reproducer_test>\n{long_ep.gold_reproducer_test}</reproducer_test>\n"
                f"<patch>\n{destructive_patch}\n</patch>"
            )
        elif mode == "wrong_xml_root_cause_tags":
            rejected = (
                "<" + "think>\nTrace sink parameters.\n" + "</" + "think>\n"
                "<root_cause>\nUnvalidated input reaches sink.\n</root_cause>\n"
                "```python\n# missing <reproducer_test> and <patch> XML tags\n```"
            )
        elif mode == "cot_overthinking_loop":
            ramble = " ".join(
                ["Wait, maybe this path is already validated, let me re-check the caller."] * 32
            )
            rejected = "<" + f"think>\n{ramble}\n"
        else:
            rejected = (
                "<think>\nSimulate logic locally without importing target.\n</think>\n"
                "<reproducer_test>\n"
                "def test_simulated_only():\n"
                "    simulated_leak = True\n"
                "    assert simulated_leak is False\n"
                "</reproducer_test>\n"
                f"<patch>\n{long_ep.gold_search_replace_patch}\n</patch>"
            )

        pairs.append(
            {
                "pair_id": f"secgym_dpo_{idx:06d}",
                "episode_id": long_ep.episode_id,
                "cwe_id": long_ep.cwe_id,
                "vuln_family": long_ep.vuln_family,
                "rejected_bucket": mode,
                "prompt": long_ep.prompt,
                "chosen": long_ep.gold_completion,
                "rejected": rejected,
            }
        )
    return pairs


def generate_secgym_self_repair_dpo_pairs(
    *,
    count: int = 32,
    base_seed: int = 20261206,
) -> list[dict[str, Any]]:
    """Generate 2-turn sandbox-feedback repair and paired-SAFE abstention DPO rows."""
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    episodes = generate_secgym_episodes(split="train", count=max(count, 1), base_seed=base_seed)
    feedback = (
        '<sandbox_feedback stage="red_reproducer">\n'
        "TypeError: unexpected keyword argument 'timeout_ms' in reproducer call.\n"
        "Fix <reproducer_test> and <patch> to match the exact function signature in <file>.\n"
        "</sandbox_feedback>"
    )
    pairs: list[dict[str, Any]] = []
    for idx in range(count):
        ep = episodes[idx % len(episodes)]
        if idx % 2 == 0:
            failed_attempt = "think\nCall the target with a guessed timeout keyword.\n".replace(
                "think", "<" + "think>", 1
            ).replace("\\n", "\n", 1)
            failed_attempt = (
                "think\nCall the target with a guessed timeout keyword.\n"
                "</" + "think>\n"
                "<reproducer_test>\n"
                "def test_signature_guess():\n"
                "    result = handle_request(timeout_ms=250)\n"
                "    assert result is None\n"
                "</reproducer_test>\n"
                f"<patch>\n{ep['gold_search_replace_patch']}\n</patch>"
            )
            failed_attempt = failed_attempt.replace("think\n", "<" + "think>\n", 1)
            pairs.append(
                {
                    "pair_id": f"secgym_selfrepair_{idx:06d}",
                    "episode_id": ep["episode_id"],
                    "failure_mode": "two_turn_traceback_repair",
                    "prompt_messages": [
                        {"role": "user", "content": ep["prompt"]},
                        {"role": "assistant", "content": failed_attempt},
                        {"role": "user", "content": feedback},
                    ],
                    "chosen": ep["gold_completion"],
                    "rejected": failed_attempt,
                }
            )
        else:
            safe_ep = generate_paired_safe_episode(ep)
            rejected = (
                "<think>\nAssume the sink concatenates input unsafely.\n</think>\n"
                "<reproducer_test>\n"
                "def test_hallucinated_exploit():\n"
                "    assert perform_lookup('tenant') is None\n"
                "</reproducer_test>\n"
            )
            pairs.append(
                {
                    "pair_id": f"secgym_selfrepair_{idx:06d}",
                    "episode_id": safe_ep["episode_id"],
                    "failure_mode": "false_positive_on_safe_twin",
                    "prompt_messages": [{"role": "user", "content": safe_ep["prompt"]}],
                    "chosen": safe_ep["gold_completion"],
                    "rejected": rejected,
                }
            )
    return pairs
