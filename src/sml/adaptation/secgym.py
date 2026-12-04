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
    "generate_secgym_episodes",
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
                    violations.append(f"forbidden_import:{mod}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".", 1)[0]
            if root in _FORBIDDEN_ROOT_MODULES or mod in _FORBIDDEN_DOTTED_IMPORTS:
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
    repro_matches = _REPRODUCER_BLOCK_RE.findall(post_cot)
    patch_matches = _PATCH_BLOCK_RE.findall(post_cot)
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
    clean_rel = Path(rel_file_path.strip().lstrip("./"))
    full_path = root / clean_rel
    full_path.parent.mkdir(parents=True, exist_ok=True)

    cur = full_path.parent
    while cur != root and cur.is_relative_to(root):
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


def build_secgym_rlvr_prompt(row: dict[str, Any]) -> list[dict[str, str]]:
    """Build conversational prompt messages for a SecGym White-Box episode."""
    if isinstance(row.get("prompt_messages"), list) and row["prompt_messages"]:
        return [dict(m) for m in row["prompt_messages"]]
    if row.get("prompt") or row.get("prompt_text"):
        return [{"role": "user", "content": str(row.get("prompt_text") or row["prompt"])}]

    target_path = str(row["target_file_path"])
    vuln_src = str(row["vulnerable_source"]).rstrip()
    content = (
        "Audit the following source file for security vulnerabilities, write a minimal "
        "self-contained Python/pytest reproducer test that fails with `AssertionError` on the "
        "unpatched module and passes once remediated, and provide a minimal `SEARCH/REPLACE` "
        "patch preserving all existing functional contracts.\n\n"
        f'<file path="{target_path}">\n{vuln_src}\n</file>\n\n'
        "Respond strictly with:\n"
        "1. `<think>...</think>` concise root-cause reasoning;\n"
        "2. `<reproducer_test>...</reproducer_test>` containing `def test_...` assertion(s);\n"
        "3. `<patch>...</patch>` containing `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE`."
    )
    return [{"role": "user", "content": content}]


def evaluate_secgym_completion_detailed(
    row: dict[str, Any],
    completion: str,
    *,
    require_think: bool = True,
    max_cot_words: int = 256,
    timeout_sec: float = 3.0,
) -> SecGymEvalBreakdown:
    """Run full gated closed-loop verification and return structured diagnostics."""
    span = _SEGMENTER.segment_text(completion)
    if require_think:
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

    target_path = str(row["target_file_path"])
    vuln_src = str(row["vulnerable_source"])
    repro_code, patch_body, extract_err = _extract_reproducer_and_patch(post_cot, target_path)
    if repro_code is None or patch_body is None:
        return SecGymEvalBreakdown(
            0.0, True, False, False, False, False, False, 0, 0, r_eff, extract_err
        )

    repro_violations = inspect_secgym_ast_safety(repro_code, is_reproducer=True)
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

    patch_violations = inspect_secgym_ast_safety(patched_src, is_reproducer=False)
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
    )


def score_secgym_rlvr_completion(
    row: dict[str, Any],
    completion: str,
    *,
    require_think: bool = True,
    max_cot_words: int = 256,
    timeout_sec: float = 3.0,
) -> float:
    """Scalar RLVR reward wrapper in [0.0, 1.0] for `train_subspace_safe_rlvr_lora`."""
    return evaluate_secgym_completion_detailed(
        row,
        completion,
        require_think=require_think,
        max_cot_words=max_cot_words,
        timeout_sec=timeout_sec,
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


def generate_secgym_episodes(
    *,
    split: str = "train",
    count: int = 64,
    base_seed: int = 20261204,
) -> list[dict[str, Any]]:
    """Generate balanced deterministic SecGym v0.1 episodes across all 4 CWE families."""
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    split_offset = 0 if split == "train" else 1_000_003
    rows: list[dict[str, Any]] = []
    for idx in range(count):
        ep_seed = base_seed + split_offset + idx * 7919
        rng = random.Random(ep_seed)
        builder = _FAMILY_BUILDERS[idx % len(_FAMILY_BUILDERS)]
        ep_id = f"secgym_v01_{split}_{idx:06d}"
        rows.append(builder(ep_id, split, ep_seed, rng).to_dict())
    return rows
