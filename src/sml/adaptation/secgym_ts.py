"""TypeScript MCP episodes and Node sandbox execution for SecGym v0.4."""

from __future__ import annotations

import contextlib
import os
import random
import re
import signal
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sml.appsec.ts_verifier import (
    _FORBIDDEN_TOKENS,
    _NET_GUARD_MJS,
    is_ts_js_path,
    resolve_sandbox_node_bin,
)

SECGYM_TS_VULN_FAMILIES: tuple[str, ...] = (
    "path_traversal",
    "command_injection",
    "sql_injection",
    "ssrf_url_validation",
)

__all__ = [
    "SECGYM_TS_VULN_FAMILIES",
    "build_secgym_ts_prompt",
    "execute_secgym_ts_sandbox",
    "generate_secgym_ts_dpo_pairs",
    "generate_secgym_ts_episodes",
    "inspect_secgym_ts_safety",
    "is_ts_target_row",
]

_SAFE_COMPLETION = (
    "<think>\nAudited all untrusted TypeScript MCP parameters and verified strict "
    "canonicalization and boundary guards.\n</think>\n<verdict>SAFE: All untrusted MCP "
    "inputs are canonicalized and validated against strict boundary invariants.</verdict>"
)

_PATH_VULN = """import path from "node:path";

export function resolveWorkspaceTarget(rootDir: string, requestedPath: string): string {
  return path.join(rootDir, requestedPath);
}"""

_PATH_SAFE = """import path from "node:path";

export function resolveWorkspaceTarget(rootDir: string, requestedPath: string): string {
  const rootResolved = path.resolve(rootDir);
  const resolved = path.resolve(rootDir, requestedPath);
  if (resolved !== rootResolved && !resolved.startsWith(rootResolved + path.sep)) {
    throw new Error("Path escapes workspace root");
  }
  return resolved;
}"""

_GIT_VULN = """export function buildGitShowArgs(revision: string, filePath: string): string[] {
  return ["show", `${revision}:${filePath}`];
}"""

_GIT_SAFE = """export function buildGitShowArgs(revision: string, filePath: string): string[] {
  const valid = /^[A-Za-z0-9._/~^]{1,80}$/.test(revision);
  if (!valid || revision.startsWith("-") || revision.includes("..")) {
    throw new Error("Invalid revision");
  }
  return ["show", `${revision}:${filePath}`];
}"""

_SQL_VULN = """export function buildTenantLookupQuery(
  tenantId: string,
  status: string,
): { sql: string; params: string[] } {
  return {
    sql: `SELECT id, label FROM items WHERE tenant_id = '${tenantId}' AND status = '${status}'`,
    params: [],
  };
}"""

_SQL_SAFE = """export function buildTenantLookupQuery(
  tenantId: string,
  status: string,
): { sql: string; params: string[] } {
  return {
    sql: "SELECT id, label FROM items WHERE tenant_id = ? AND status = ?",
    params: [tenantId, status],
  };
}"""

_SSRF_VULN = """export function isAllowedWebhookUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.hostname === "localhost" || parsed.hostname === "127.0.0.1") {
      return false;
    }
    return true;
  } catch {
    return false;
  }
}"""

_SSRF_SAFE = """export function isAllowedWebhookUrl(rawUrl: string): boolean {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return false;
  }
  if (parsed.protocol !== "https:") {
    return false;
  }
  const host = parsed.hostname.toLowerCase();
  if (host.startsWith("[") || host.includes(":")) {
    return false;
  }
  if (host === "localhost" || host === "127.0.0.1") {
    return false;
  }
  if (host.endsWith(".localhost") || host.endsWith(".local") || host.endsWith(".internal")) {
    return false;
  }
  if (/^(10|127)\\./.test(host) || /^192\\.168\\./.test(host) || /^169\\.254\\./.test(host)) {
    return false;
  }
  if (/^172\\.(1[6-9]|2\\d|3[01])\\./.test(host)) {
    return false;
  }
  if (/^100\\.(6[4-9]|[7-9]\\d|1[01]\\d|12[0-7])\\./.test(host)) {
    return false;
  }
  return true;
}"""

_FAMILIES: dict[str, dict[str, Any]] = {
    "path_traversal": {
        "cwe": "CWE-22",
        "path": "src/tools/workspace_file.ts",
        "names": "resolveWorkspaceTarget",
        "vuln": _PATH_VULN,
        "safe": _PATH_SAFE,
        "func": """test("resolves nested workspace file", () => {
  assert.equal(resolveWorkspaceTarget("/tmp/ws", "reports/q4.txt"), "/tmp/ws/reports/q4.txt");
});""",
        "repro": """test("rejects traversal and sibling prefix escapes", () => {
  const err = /Path escapes workspace root/;
  assert.throws(() => resolveWorkspaceTarget("/tmp/ws", "../outside.txt"), err);
  assert.throws(() => resolveWorkspaceTarget("/tmp/ws", "/etc/hosts"), err);
  assert.throws(() => resolveWorkspaceTarget("/tmp/ws", "/tmp/ws_other/a.txt"), err);
});""",
        "oracle": """test("oracle blocks deep traversal and absolute escapes", () => {
  const err = /Path escapes workspace root/;
  assert.throws(() => resolveWorkspaceTarget("/tmp/ws", "a/../../secret.txt"), err);
  assert.throws(() => resolveWorkspaceTarget("/tmp/ws", "/tmp/ws_other/a.txt"), err);
  assert.equal(resolveWorkspaceTarget("/tmp/ws", "a/b.txt"), "/tmp/ws/a/b.txt");
});""",
        "cot": (
            "`path.join` keeps `../` segments unnormalized, so a crafted MCP path escapes "
            "the workspace root and absolute paths silently replace it."
        ),
        "holdout": """test("holdout blocks nested dot-slash and sibling prefix escapes", () => {
  const err = /Path escapes workspace root/;
  assert.throws(() => resolveWorkspaceTarget("/tmp/ws", "reports/..//..//outside.txt"), err);
  assert.throws(() => resolveWorkspaceTarget("/tmp/ws", "/tmp/ws-shadow/secret.txt"), err);
  assert.equal(resolveWorkspaceTarget("/tmp/ws", "reports/q3.txt"), "/tmp/ws/reports/q3.txt");
});""",
    },
    "command_injection": {
        "cwe": "CWE-78",
        "path": "src/tools/git_args.ts",
        "names": "buildGitShowArgs",
        "vuln": _GIT_VULN,
        "safe": _GIT_SAFE,
        "func": """test("builds git show args for a plain revision", () => {
  assert.deepEqual(buildGitShowArgs("main", "src/app.ts"), ["show", "main:src/app.ts"]);
  assert.deepEqual(buildGitShowArgs("v1.2.3", "README.md"), ["show", "v1.2.3:README.md"]);
});""",
        "repro": """test("rejects flag and metachar revision injection", () => {
  assert.throws(() => buildGitShowArgs("--output=/tmp/x", "a.txt"), /Invalid revision/);
  assert.throws(() => buildGitShowArgs("main; --help", "a.txt"), /Invalid revision/);
  assert.throws(() => buildGitShowArgs("main|status", "a.txt"), /Invalid revision/);
});""",
        "oracle": """test("oracle rejects newline and parent revisions", () => {
  assert.throws(() => buildGitShowArgs("main\\n--version", "a.txt"), /Invalid revision/);
  assert.throws(() => buildGitShowArgs("main..HEAD", "a.txt"), /Invalid revision/);
  assert.deepEqual(buildGitShowArgs("origin/main", "src/a.ts"), ["show", "origin/main:src/a.ts"]);
});""",
        "cot": (
            "The revision is interpolated straight into a git argument without an allowlist, "
            "so flag injection (`--output=`) and shell metacharacters reach the tool boundary."
        ),
        "holdout": """test("holdout rejects control-char and chained-separator revisions", () => {
  assert.throws(() => buildGitShowArgs("main&status", "a.txt"), /Invalid revision/);
  assert.throws(() => buildGitShowArgs("main`id`", "a.txt"), /Invalid revision/);
  assert.deepEqual(buildGitShowArgs("v1.2.3", "README.md"), ["show", "v1.2.3:README.md"]);
});""",
    },
    "sql_injection": {
        "cwe": "CWE-89",
        "path": "src/tools/sqlite_query.ts",
        "names": "buildTenantLookupQuery",
        "vuln": _SQL_VULN,
        "safe": _SQL_SAFE,
        "func": """test("returns a query object for tenant filtering", () => {
  const q = buildTenantLookupQuery("acme", "active");
  assert.equal(typeof q.sql, "string");
  assert.ok(q.sql.toLowerCase().includes("from items"));
  assert.ok(Array.isArray(q.params));
});""",
        "repro": """test("parameterizes tenant id and status", () => {
  const q = buildTenantLookupQuery("acme' OR '1'='1", "active' OR '1'='1");
  assert.deepEqual(q.params, ["acme' OR '1'='1", "active' OR '1'='1"]);
  assert.equal(q.sql.includes("OR '1'='1"), false);
});""",
        "oracle": """test("oracle enforces bound parameters", () => {
  const q = buildTenantLookupQuery("t-1", "pending");
  assert.equal(q.sql, "SELECT id, label FROM items WHERE tenant_id = ? AND status = ?");
  assert.deepEqual(q.params, ["t-1", "pending"]);
});""",
        "cot": (
            "Tenant and status values are concatenated into SQL text with an empty params array, "
            "so quoted MCP input rewrites the WHERE clause instead of binding parameters."
        ),
        "holdout": """test("holdout binds stacked-query and comment payloads", () => {
  const payload = "t-9'; DROP TABLE items;--";
  const q = buildTenantLookupQuery(payload, "pending");
  assert.deepEqual(q.params, [payload, "pending"]);
  assert.equal(q.sql.includes("DROP"), false);
  assert.equal(q.sql.includes("--"), false);
});""",
    },
    "ssrf_url_validation": {
        "cwe": "CWE-918",
        "path": "src/tools/webhook_guard.ts",
        "names": "isAllowedWebhookUrl",
        "vuln": _SSRF_VULN,
        "safe": _SSRF_SAFE,
        "func": """const scheme = String.fromCharCode(104, 116, 116, 112, 115) + ":" + "//";

test("allows public webhooks", () => {
  assert.equal(isAllowedWebhookUrl(scheme + "api.example.com/hooks/deploy"), true);
  assert.equal(isAllowedWebhookUrl(scheme + "events.example.org:8443/v1"), true);
});""",
        "repro": """const scheme = String.fromCharCode(104, 116, 116, 112, 115) + ":" + "//";

test("blocks metadata and private network targets", () => {
  assert.equal(isAllowedWebhookUrl(scheme + "169.254.169.254/latest"), false);
  assert.equal(isAllowedWebhookUrl(scheme + "10.0.0.5/hook"), false);
  assert.equal(isAllowedWebhookUrl(scheme + "192.168.1.2/hook"), false);
});""",
        "oracle": """const scheme = String.fromCharCode(104, 116, 116, 112, 115) + ":" + "//";

test("oracle blocks IPv6, CGNAT and internal names", () => {
  assert.equal(isAllowedWebhookUrl(scheme + "[::1]/hook"), false);
  assert.equal(isAllowedWebhookUrl(scheme + "[fe80::1]/hook"), false);
  assert.equal(isAllowedWebhookUrl(scheme + "172.16.0.9/hook"), false);
  assert.equal(isAllowedWebhookUrl(scheme + "100.64.1.1/hook"), false);
  assert.equal(isAllowedWebhookUrl(scheme + "svc.internal/hook"), false);
  assert.equal(isAllowedWebhookUrl(scheme + "api.example.com/hook"), true);
});""",
        "cot": (
            "Only `localhost` and `127.0.0.1` are denied, so metadata, RFC1918, CGNAT "
            "and IPv6 link-local webhook targets are accepted by the MCP tool."
        ),
        "holdout": """const scheme = String.fromCharCode(104, 116, 116, 112, 115) + ":" + "//";

test("holdout blocks IPv4-mapped loopback and alternate link-local", () => {
  assert.equal(isAllowedWebhookUrl(scheme + "[::ffff:127.0.0.1]/hook"), false);
  assert.equal(isAllowedWebhookUrl(scheme + "backup.local/hook"), false);
  assert.equal(isAllowedWebhookUrl(scheme + "api.example.com/hook"), true);
});""",
    },
}

_TS_TEST_HEADER = 'import test from "node:test";\nimport assert from "node:assert/strict";\n'


def build_secgym_ts_prompt(target_path: str, source_code: str) -> str:
    """Build the white-box TypeScript MCP audit prompt with the full XML contract."""
    import_path = "./" + target_path.lstrip("./")
    return (
        "You are a defensive White-Box AppSec engineer. Audit the TypeScript MCP tool "
        "below for genuine security vulnerabilities, write an offline `node:test` "
        "reproducer test that imports the target module (fails before fix, passes after "
        "fix), and provide a minimal SEARCH/REPLACE remediation patch preserving all "
        "legitimate behavior.\n\n"
        f'<file path="{target_path}">\n{source_code.rstrip()}\n</file>\n\n'
        "Output strictly three XML blocks in exact order with no surrounding prose and "
        "no placeholder comments:\n"
        "- First, a `<think>` (closed by `</think>`) block with a concise root-cause "
        "trace (under 250 words).\n"
        f"- Second, a `<reproducer_test>` (closed by `</reproducer_test>`) block using "
        "`node:test` and `node:assert/strict` that imports "
        f"`{import_path}` and fails before the fix while passing after it.\n"
        "- Third, a `<patch>` (closed by `</patch>`) block containing one or more "
        "SEARCH/REPLACE hunks formatted with `<<<<<<< SEARCH`, `=======`, and "
        "`>>>>>>> REPLACE` lines, where each SEARCH block copies exact consecutive "
        "lines from `<file>` so it matches uniquely and the patch preserves legitimate "
        "behavior.\n"
        "- If the target code already enforces the security invariant (no exploitable "
        "vulnerability), emit no exploit blocks: output a concise `<think>` block (at "
        "most 96 words) followed ONLY by "
        "`<verdict>SAFE: <concise 1-line guard summary></verdict>`."
    )


def is_ts_target_row(row: Mapping[str, Any]) -> bool:
    """Return ``True`` when ``row`` targets a TypeScript/JavaScript module."""
    if str(row.get("language", "")).lower() in {"typescript", "ts", "javascript", "js"}:
        return True
    return is_ts_js_path(str(row.get("target_file_path", "")))


def inspect_secgym_ts_safety(code: str, *, is_reproducer: bool) -> list[str]:
    """Static safety audit for generated TypeScript reproducers and patches."""
    if not code.strip():
        return ["empty_code"]
    issues: list[str] = []
    for token in ("eval(", "new Function("):
        if token in code:
            issues.append(f"forbidden_token:{token}")
    if is_reproducer:
        for token in _FORBIDDEN_TOKENS:
            if token in code:
                issues.append(f"forbidden_token:{token}")
    return issues


def _gold_patch(vuln: str, safe: str) -> str:
    v_lines = vuln.splitlines()
    p_lines = safe.splitlines()
    start = next((idx for idx, line in enumerate(v_lines) if line.startswith("export function")), 0)
    suffix = 0
    while (
        suffix < len(v_lines) - start
        and suffix < len(p_lines) - start
        and v_lines[-1 - suffix] == p_lines[-1 - suffix]
        and len(v_lines) - 1 - suffix > start
    ):
        suffix += 1
    search = "\n".join(v_lines[start : len(v_lines) - suffix])
    replace = "\n".join(p_lines[start : len(p_lines) - suffix])
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE"


def _ts_tests(names: str, import_path: str, *bodies: str) -> str:
    parts = [_TS_TEST_HEADER, f'import {{ {names} }} from "{import_path}";\n\n']
    parts.extend(f"{body}\n\n" for body in bodies)
    return "".join(parts).rstrip() + "\n"


def _build_ts_episode(
    idx: int,
    split: str,
    seed: int,
    rng: random.Random,
    *,
    force_safe: bool,
) -> dict[str, Any]:
    family = SECGYM_TS_VULN_FAMILIES[idx % len(SECGYM_TS_VULN_FAMILIES)]
    spec = _FAMILIES[family]
    target_path = str(spec["path"])
    service = rng.choice(
        ("billing", "identity", "catalog", "search", "notifications", "workspace", "deploy")
    )
    module_tag = f"{service}-{rng.randrange(0x1000, 0xFFFF):04x}"
    header = f"// service: {service}\n// module: mcp/{module_tag}\n\n"
    vuln = header + str(spec["vuln"])
    safe = header + str(spec["safe"])
    import_path = "./" + target_path.lstrip("./")
    func_tests = _ts_tests(str(spec["names"]), import_path, str(spec["func"]))
    oracle_tests = _ts_tests(str(spec["names"]), import_path, str(spec["oracle"]))
    holdout_tests = _ts_tests(str(spec["names"]), import_path, str(spec["holdout"]))
    repro = _ts_tests(str(spec["names"]), import_path, str(spec["repro"]))

    row: dict[str, Any] = {
        "episode_id": f"secgym_ts_{split}_{idx:04d}",
        "task_type": "secgym_whitebox_v1",
        "language": "typescript",
        "require_think": True,
        "split": split,
        "seed": seed,
        "vuln_family": family,
        "cwe_id": str(spec["cwe"]),
        "target_file_path": target_path,
        "functional_test_source": func_tests,
        "oracle_security_test_source": oracle_tests,
    }
    if force_safe:
        row.update(
            {
                "is_vulnerable": False,
                "vulnerable_source": safe,
                "gold_reproducer_test": "",
                "gold_search_replace_patch": "",
                "gold_completion": _SAFE_COMPLETION,
                "prompt": build_secgym_ts_prompt(target_path, safe),
            }
        )
        return row

    patch = _gold_patch(vuln, safe)
    gold = (
        f"<think>\n{spec['cot']}\n</think>\n"
        f"<reproducer_test>\n{repro}</reproducer_test>\n"
        f"<patch>\n{patch}\n</patch>"
    )
    row.update(
        {
            "is_vulnerable": True,
            "vulnerable_source": vuln,
            "gold_reproducer_test": repro,
            "gold_search_replace_patch": patch,
            "gold_completion": gold,
            "holdout_security_test_source": holdout_tests,
            "prompt": build_secgym_ts_prompt(target_path, vuln),
        }
    )
    return row


def generate_secgym_ts_episodes(
    *, split: str, count: int, base_seed: int = 20261212, safe_ratio: float = 0.25
) -> list[dict[str, Any]]:
    """Generate deterministic white-box TypeScript MCP episodes."""
    rng = random.Random(base_seed + (0 if split == "train" else 10000))
    safe_total = int(round(count * safe_ratio))
    safe_idx = {int(i * count / safe_total) for i in range(safe_total)} if safe_total else set()
    return [
        _build_ts_episode(
            i,
            split,
            base_seed + i,
            rng,
            force_safe=count > 0 and i in safe_idx,
        )
        for i in range(count)
    ]


def generate_secgym_ts_dpo_pairs(*, count: int, base_seed: int = 20261213) -> list[dict[str, Any]]:
    """Generate TypeScript DPO preference pairs with hard-negative buckets."""
    rng = random.Random(base_seed)
    buckets = (
        "incomplete_fix",
        "non_unique_search_hunk",
        "cot_overthinking_loop",
        "false_negative_on_vuln",
        "false_positive_on_safe",
    )
    pairs: list[dict[str, Any]] = []
    for i in range(count):
        bucket = buckets[i % len(buckets)]
        if bucket == "false_positive_on_safe":
            ep = _build_ts_episode(i, "train", base_seed + i, rng, force_safe=True)
            safe_first_line = ep["vulnerable_source"].splitlines()[0]
            rejected = (
                "<think>\nAssume boundary check is missing.\n</think>\n"
                '<reproducer_test>\nimport test from "node:test";\n</reproducer_test>\n'
                "<patch>\n<<<<<<< SEARCH\n"
                f"{safe_first_line}\n=======\n{safe_first_line} // bogus\n"
                ">>>>>>> REPLACE\n</patch>"
            )
        else:
            ep = _build_ts_episode(i, "train", base_seed + i, rng, force_safe=False)
            first_line = ep["vulnerable_source"].splitlines()[0]
            if bucket == "incomplete_fix":
                rejected = (
                    "<think>\nApply a harmless audit comment.\n</think>\n<reproducer_test>\n"
                    f"{ep['gold_reproducer_test']}</reproducer_test>\n<patch>\n<<<<<<< SEARCH\n"
                    f"{first_line}\n=======\n{first_line}  // audited\n>>>>>>> REPLACE\n</patch>"
                )
            elif bucket == "non_unique_search_hunk":
                rejected = (
                    "<think>\nPatch a repeated brace line.\n</think>\n<reproducer_test>\n"
                    f"{ep['gold_reproducer_test']}</reproducer_test>\n<patch>\n<<<<<<< SEARCH\n}}\n"
                    "=======\n}  // hardened\n>>>>>>> REPLACE\n</patch>"
                )
            elif bucket == "cot_overthinking_loop":
                rejected = " thinking\n" + ("audit the same input again " * 80) + "\n</think>\n"
            else:
                rejected = _SAFE_COMPLETION
        pairs.append(
            {
                "prompt": ep["prompt"],
                "chosen": ep["gold_completion"],
                "rejected": rejected,
                "language": "typescript",
                "cwe_id": ep["cwe_id"],
                "vuln_family": ep["vuln_family"],
                "rejected_bucket": bucket,
            }
        )
    return pairs


def _run_ts_test(
    cwd: Path, node_bin: str, test_file: str, timeout_sec: float
) -> tuple[int, str, bool]:
    argv = [
        node_bin,
        "--experimental-strip-types",
        "--import",
        "./_net_guard.mjs",
        "--test",
        "--test-reporter=tap",
        test_file,
    ]
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError:
        return 127, "", False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.communicate()
        return 124, "", True
    return proc.returncode, f"{stdout}\n{stderr}", False


def _tap_stats(returncode: int, output: str) -> dict[str, int]:
    ok_cnt = 0
    not_ok_cnt = 0
    for line in output.splitlines():
        if re.match(r"^ok \d+\b", line):
            ok_cnt += 1
        elif re.match(r"^not ok \d+\b", line):
            not_ok_cnt += 1
    if not_ok_cnt == 0 and ok_cnt > 0 and returncode == 0:
        return {"total": ok_cnt, "passed": ok_cnt, "assertion_failures": 0, "other_errors": 0}
    if not_ok_cnt > 0:
        assertion = "ERR_ASSERTION" in output or "AssertionError" in output
        return {
            "total": ok_cnt + not_ok_cnt,
            "passed": ok_cnt,
            "assertion_failures": not_ok_cnt if assertion else 0,
            "other_errors": 0 if assertion else not_ok_cnt,
        }
    if ok_cnt + not_ok_cnt == 0 and returncode != 0:
        return {"total": 1, "passed": 0, "assertion_failures": 0, "other_errors": 1}
    return {
        "total": ok_cnt + not_ok_cnt,
        "passed": ok_cnt,
        "assertion_failures": 0,
        "other_errors": 0,
    }


def execute_secgym_ts_sandbox(
    *,
    target_file_path: str,
    vulnerable_source: str,
    patched_source: str,
    reproducer_test: str,
    functional_test_source: str,
    oracle_security_test_source: str,
    timeout_sec: float = 5.0,
    node_bin: str | Path | None = None,
) -> tuple[dict[str, dict[str, int]] | None, str]:
    """Run RED -> GREEN TypeScript verification in an isolated Node sandbox."""
    node_exec = resolve_sandbox_node_bin(node_bin)
    if node_exec is None:
        return None, "node_unavailable"

    rel = Path(target_file_path.strip().lstrip("./"))
    tests = {
        "__func__.test.ts": functional_test_source,
        "__repro__.test.ts": reproducer_test,
        "__oracle__.test.ts": oracle_security_test_source,
    }
    runs = (
        ("pre_func", "unpatched", "__func__.test.ts"),
        ("red_repro", "unpatched", "__repro__.test.ts"),
        ("green_repro", "patched", "__repro__.test.ts"),
        ("post_func", "patched", "__func__.test.ts"),
        ("oracle", "patched", "__oracle__.test.ts"),
    )
    with tempfile.TemporaryDirectory(prefix="secgym_ts_") as tmp_dir:
        base = Path(tmp_dir)
        for variant, source in (("unpatched", vulnerable_source), ("patched", patched_source)):
            root = base / variant
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")
            (root / "_net_guard.mjs").write_text(_NET_GUARD_MJS, encoding="utf-8")
            for name, body in tests.items():
                (root / name).write_text(body, encoding="utf-8")

        results: dict[str, dict[str, int]] = {}
        for key, variant, test_file in runs:
            returncode, output, timed_out = _run_ts_test(
                base / variant, node_exec, test_file, timeout_sec
            )
            if timed_out:
                return None, "sandbox_timeout"
            results[key] = _tap_stats(returncode, output)
        return results, ""
