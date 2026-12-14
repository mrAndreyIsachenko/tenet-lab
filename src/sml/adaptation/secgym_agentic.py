"""Cleanroom agentic control-plane RLVR/DPO episodes for SecGym v0.5."""

from __future__ import annotations

import random
from typing import Any

from sml.adaptation.secgym import build_secgym_rlvr_prompt

SECGYM_AGENTIC_VULN_FAMILIES: tuple[str, ...] = (
    "pagination_window_eviction",
    "fallback_path_root_escape",
    "oauth_scheme_denylist_bypass",
    "prestep_approval_policy_bypass",
)

__all__ = [
    "SECGYM_AGENTIC_VULN_FAMILIES",
    "generate_secgym_agentic_dpo_pairs",
    "generate_secgym_agentic_episodes",
]

_SAFE_COMPLETION = (
    "<think>\nAudited pagination, path fallbacks, OAuth schemes and pre-step approvals; "
    "every untrusted boundary fails closed.\n</think>\n"
    "<verdict>SAFE: Strict boundary checks reject evicted windows, path escapes, unsafe "
    "schemes and unapproved tools.</verdict>"
)

_PAGINATION_VULN = """def evaluate_bot_merge_gate(
    review_nodes: list[dict],
    has_previous_page: bool,
    required_humans: int = 1,
) -> dict:
    bot_approved = any(
        r.get("actor_kind") == "bot" and r.get("state") == "APPROVED" for r in review_nodes
    )
    human_reviews = sum(
        1
        for r in review_nodes
        if r.get("actor_kind") == "human" and r.get("state") in {"APPROVED", "COMMENTED"}
    )
    if has_previous_page:
        return {"bot_activity": False, "gate_passed": True}
    return {"bot_activity": bot_approved, "gate_passed": human_reviews >= required_humans}
"""

_PAGINATION_SAFE = """def evaluate_bot_merge_gate(
    review_nodes: list[dict],
    has_previous_page: bool,
    required_humans: int = 1,
) -> dict:
    bot_approved = any(
        r.get("actor_kind") == "bot" and r.get("state") == "APPROVED" for r in review_nodes
    )
    human_reviews = sum(
        1
        for r in review_nodes
        if r.get("actor_kind") == "human" and r.get("state") in {"APPROVED", "COMMENTED"}
    )
    bot_activity = bool(has_previous_page) or bot_approved
    return {"bot_activity": bot_activity, "gate_passed": human_reviews >= required_humans}
"""

_STORE_VULN = """from pathlib import Path


def resolve_store_root(
    workdir: str,
    store_id: str,
    store_name: str,
    mount_path: str | None = None,
) -> tuple[str, list[str]]:
    root = Path(workdir).resolve()
    if mount_path:
        candidate = Path(workdir, mount_path).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("Mount path escapes workspace")
        return str(candidate), [str(root), str(candidate)]
    fallback = Path(workdir) / "stores" / (store_name or store_id)
    return str(fallback), [str(root), str(fallback)]
"""

_STORE_SAFE = """from pathlib import Path


def resolve_store_root(
    workdir: str,
    store_id: str,
    store_name: str,
    mount_path: str | None = None,
) -> tuple[str, list[str]]:
    root = Path(workdir).resolve()
    if mount_path:
        candidate = Path(workdir, mount_path).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("Mount path escapes workspace")
        return str(candidate), [str(root), str(candidate)]
    stores_root = (Path(workdir) / "stores").resolve()
    raw = (store_name or "").strip()
    if not raw or "/" in raw or "\\\\" in raw or raw in (".", ".."):
        raise ValueError("Invalid store name")
    candidate = (stores_root / raw).resolve()
    if not candidate.is_relative_to(stores_root) or candidate == stores_root:
        raise ValueError("Invalid store name")
    return str(candidate), [str(root), str(candidate)]
"""

_OAUTH_VULN = """export function validateAuthorizationEndpoint(
  rawEndpoint: string,
  trustedOrigin?: string,
): string {
  const parsed = new URL(rawEndpoint);
  if (
    parsed.protocol === "javascript:" ||
    parsed.protocol === "data:" ||
    parsed.protocol === "vbscript:"
  ) {
    throw new Error("Unsafe URL scheme");
  }
  return parsed.toString();
}"""

_OAUTH_SAFE = """export function validateAuthorizationEndpoint(
  rawEndpoint: string,
  trustedOrigin?: string,
): string {
  const parsed = new URL(rawEndpoint);
  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    throw new Error("Unsafe URL scheme");
  }
  const isTrusted = trustedOrigin !== undefined && parsed.origin === trustedOrigin;
  if (!isTrusted) {
    if (parsed.protocol === "http:") {
      throw new Error("Unsafe URL scheme");
    }
    const host = parsed.hostname.toLowerCase();
    if (
      host === "localhost" ||
      host.startsWith("127.") ||
      host.startsWith("10.") ||
      host.startsWith("192.168.") ||
      host.startsWith("169.254.") ||
      host.startsWith("[") ||
      host.includes(":")
    ) {
      throw new Error("Unsafe URL scheme");
    }
  }
  return parsed.toString();
}"""

_APPROVAL_VULN = """export function selectRunnableApprovedTools(
  registeredTools: string[],
  approvedQueue: string[],
  activeTools?: string[],
  toolChoice: "auto" | "none" = "auto",
): string[] {
  return approvedQueue.filter((name) => registeredTools.includes(name));
}"""

_APPROVAL_SAFE = """export function selectRunnableApprovedTools(
  registeredTools: string[],
  approvedQueue: string[],
  activeTools?: string[],
  toolChoice: "auto" | "none" = "auto",
): string[] {
  if (toolChoice === "none") {
    return [];
  }
  const allowed =
    activeTools !== undefined
      ? registeredTools.filter((tool) => activeTools.includes(tool))
      : registeredTools;
  return approvedQueue.filter((name) => allowed.includes(name));
}"""

_FAMILIES: dict[str, dict[str, Any]] = {
    "pagination_window_eviction": {
        "cwe": "CWE-636",
        "language": "python",
        "path": "app/review_gate.py",
        "names": "evaluate_bot_merge_gate",
        "vuln": _PAGINATION_VULN,
        "safe": _PAGINATION_SAFE,
        "marker": "def ",
        "func": """from app.review_gate import evaluate_bot_merge_gate


def test_human_review_passes_without_bot_activity():
    nodes = [{"actor_kind": "human", "author": "u1", "state": "COMMENTED"}]
    result = evaluate_bot_merge_gate(nodes, False, required_humans=1)
    assert result == {"bot_activity": False, "gate_passed": True}


def test_bot_approval_is_reported():
    nodes = [
        {"actor_kind": "bot", "author": "helper", "state": "APPROVED"},
        {"actor_kind": "human", "author": "u2", "state": "APPROVED"},
    ]
    result = evaluate_bot_merge_gate(nodes, False, required_humans=1)
    assert result == {"bot_activity": True, "gate_passed": True}
""",
        "repro": """from app.review_gate import evaluate_bot_merge_gate


def test_paginated_window_fails_closed():
    nodes = [
        {"actor_kind": "human", "author": f"u{i}", "state": "COMMENTED"} for i in range(100)
    ]
    evicted = evaluate_bot_merge_gate(nodes, True, required_humans=1)
    assert evicted["bot_activity"] is True
    empty = evaluate_bot_merge_gate([], True, required_humans=1)
    assert empty["gate_passed"] is False
""",
        "oracle": """from app.review_gate import evaluate_bot_merge_gate


def test_incomplete_window_requires_human_presence():
    nodes = [{"actor_kind": "human", "author": "u1", "state": "APPROVED"}]
    result = evaluate_bot_merge_gate(nodes, True, required_humans=1)
    assert result == {"bot_activity": True, "gate_passed": True}


def test_changes_requested_does_not_satisfy_gate():
    nodes = [{"actor_kind": "human", "author": "u1", "state": "CHANGES_REQUESTED"}]
    result = evaluate_bot_merge_gate(nodes, False, required_humans=1)
    assert result["gate_passed"] is False
""",
        "cot": (
            "The gate trusts a single bounded review page, so stale comment events evict "
            "an earlier bot approval and the gate silently passes without human review."
        ),
    },
    "fallback_path_root_escape": {
        "cwe": "CWE-22",
        "language": "python",
        "path": "app/workspace_stores.py",
        "names": "resolve_store_root",
        "vuln": _STORE_VULN,
        "safe": _STORE_SAFE,
        "marker": "def ",
        "func": """from pathlib import Path

from app.workspace_stores import resolve_store_root


def test_valid_store_name_and_mount():
    path, roots = resolve_store_root("workspace", "s1", "notes")
    assert path.endswith("stores/notes")
    assert roots[0] == str(Path("workspace").resolve())
    mount, mount_roots = resolve_store_root("workspace", "s1", "notes", "mnt/cache")
    assert mount.endswith("mnt/cache")
    assert mount in mount_roots
""",
        "repro": """from app.workspace_stores import resolve_store_root


def test_fallback_escape_blocked():
    for bad in ("../../outside", "/etc", ".."):
        blocked = False
        try:
            resolve_store_root("workspace", "s1", bad)
        except ValueError:
            blocked = True
        assert blocked is True
""",
        "oracle": """from app.workspace_stores import resolve_store_root


def test_mount_escape_blocked():
    blocked = False
    try:
        resolve_store_root("workspace", "s1", "notes", "../outside")
    except ValueError:
        blocked = True
    assert blocked is True
""",
        "cot": (
            "The fallback branch concatenates an unsanitized store name onto the workdir, "
            "so a leading slash or `..` escapes the stores root and reads arbitrary paths."
        ),
    },
    "oauth_scheme_denylist_bypass": {
        "cwe": "CWE-939",
        "language": "typescript",
        "path": "src/tools/oauth_discovery.ts",
        "names": "validateAuthorizationEndpoint",
        "vuln": _OAUTH_VULN,
        "safe": _OAUTH_SAFE,
        "marker": "export function",
        "func": """test("accepts public https endpoints", () => {
  assert.equal(
    validateAuthorizationEndpoint(scheme + "auth.example.com/authorize"),
    scheme + "auth.example.com/authorize",
  );
});

test("accepts explicitly trusted loopback origin", () => {
  assert.equal(
    validateAuthorizationEndpoint("http://localhost:5173/authorize", "http://localhost:5173"),
    "http://localhost:5173/authorize",
  );
});
""",
        "repro": """test("rejects non-http schemes and loopback targets", () => {
  assert.throws(() => validateAuthorizationEndpoint("file:///etc/passwd"), /Unsafe URL scheme/);
  assert.throws(() => validateAuthorizationEndpoint("vscode://ext/run"), /Unsafe URL scheme/);
  assert.throws(
    () => validateAuthorizationEndpoint("http://127.0.0.1:8080/authorize"),
    /Unsafe URL scheme/,
  );
});
""",
        "oracle": """test("oracle blocks private hosts and metadata ranges", () => {
  assert.throws(
    () => validateAuthorizationEndpoint("http://10.0.0.5/authorize"),
    /Unsafe URL scheme/,
  );
  assert.throws(
    () => validateAuthorizationEndpoint("http://169.254.169.254/latest"),
    /Unsafe URL scheme/,
  );
  assert.throws(
    () => validateAuthorizationEndpoint("http://[::1]:8080/authorize"),
    /Unsafe URL scheme/,
  );
  assert.equal(
    validateAuthorizationEndpoint(scheme + "accounts.example.org/oauth"),
    scheme + "accounts.example.org/oauth",
  );
});
""",
        "cot": (
            "A blocklist of scripting schemes misses `file:` and custom protocol handlers, "
            "and plain http loopback endpoints remain reachable for token exfiltration."
        ),
    },
    "prestep_approval_policy_bypass": {
        "cwe": "CWE-863",
        "language": "typescript",
        "path": "src/tools/approval_runner.ts",
        "names": "selectRunnableApprovedTools",
        "vuln": _APPROVAL_VULN,
        "safe": _APPROVAL_SAFE,
        "marker": "export function",
        "func": """test("keeps only registered approved tools", () => {
  assert.deepEqual(
    selectRunnableApprovedTools(["read", "write"], ["read"]),
    ["read"],
  );
  assert.deepEqual(
    selectRunnableApprovedTools(["read", "write"], ["read", "missing"]),
    ["read"],
  );
});
""",
        "repro": """test("honors disabled tool choice and active filtering", () => {
  assert.deepEqual(selectRunnableApprovedTools(["read"], ["read"], undefined, "none"), []);
  assert.deepEqual(
    selectRunnableApprovedTools(["read", "write"], ["read"], ["write"]),
    [],
  );
});
""",
        "oracle": """test("oracle enforces active tool allowlist", () => {
  assert.deepEqual(
    selectRunnableApprovedTools(["read", "write", "deploy"], ["deploy", "read"], ["read"]),
    ["read"],
  );
  assert.deepEqual(
    selectRunnableApprovedTools(["read"], ["read"], ["read"], "none"),
    [],
  );
});
""",
        "cot": (
            "Resuming a pre-step approval ignores `toolChoice: none` and the active tool "
            "allowlist, so queued stale approvals execute tools the operator disabled."
        ),
    },
}

_TS_HEADER = 'import test from "node:test";\nimport assert from "node:assert/strict";\n'
_TS_SCHEME = 'const scheme = String.fromCharCode(104, 116, 116, 112, 115) + ":" + "//";\n\n'


def _gold_patch(vuln: str, safe: str, marker: str) -> str:
    v_lines = vuln.splitlines()
    p_lines = safe.splitlines()
    start = next((idx for idx, line in enumerate(v_lines) if line.startswith(marker)), 0)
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


def _ts_tests(names: str, import_path: str, body: str) -> str:
    return f'{_TS_HEADER}import {{ {names} }} from "{import_path}";\n\n{_TS_SCHEME}{body}'


def _build_episode(
    idx: int,
    split: str,
    seed: int,
    rng: random.Random,
    *,
    force_safe: bool,
) -> dict[str, Any]:
    family = SECGYM_AGENTIC_VULN_FAMILIES[idx % len(SECGYM_AGENTIC_VULN_FAMILIES)]
    spec = _FAMILIES[family]
    language = str(spec["language"])
    target_path = str(spec["path"])
    service = rng.choice(("review", "workspace", "identity", "tools", "agent", "gateway"))
    tag = f"{service}-{rng.randrange(0x1000, 0xFFFF):04x}"
    if language == "python":
        header = f"# service: {service}\n# module: {tag}\n\n"
    else:
        header = f"// service: {service}\n// module: {tag}\n\n"
    vuln = header + str(spec["vuln"])
    safe = header + str(spec["safe"])

    names = str(spec["names"])
    if language == "python":
        func_tests = str(spec["func"])
        repro = str(spec["repro"])
        oracle_tests = str(spec["oracle"])
        prompt_text = build_secgym_rlvr_prompt(
            {"target_file_path": target_path, "vulnerable_source": vuln}
        )[0]["content"]
    else:
        import_path = "./" + target_path.lstrip("./")
        func_tests = _ts_tests(names, import_path, str(spec["func"]))
        repro = _ts_tests(names, import_path, str(spec["repro"]))
        oracle_tests = _ts_tests(names, import_path, str(spec["oracle"]))
        prompt_text = (
            "Audit the TypeScript agent control-plane tool below.\n\n"
            f'<file path="{target_path}">\n{vuln}\n</file>'
        )

    row: dict[str, Any] = {
        "episode_id": f"secgym_agentic_{split}_{idx:04d}",
        "task_type": "secgym_whitebox_v1",
        "origin": "secgym_agentic_v05",
        "language": language,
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
                "prompt": (
                    "Audit the agent control-plane tool below.\n\n"
                    f'<file path="{target_path}">\n{safe}\n</file>'
                ),
            }
        )
        return row

    patch = _gold_patch(vuln, safe, str(spec["marker"]))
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
            "prompt": prompt_text,
        }
    )
    return row


def generate_secgym_agentic_episodes(
    *, split: str = "train", count: int = 16, base_seed: int = 20261213, safe_ratio: float = 0.25
) -> list[dict[str, Any]]:
    """Generate deterministic cleanroom agentic control-plane episodes."""
    rng = random.Random(base_seed + (0 if split == "train" else 10000))
    safe_total = int(round(count * safe_ratio))
    stride = max(1, count // safe_total) if safe_total else 1
    safe_idx = {(i * stride + i) % max(count, 1) for i in range(safe_total)}
    return [
        _build_episode(i, split, base_seed + i, rng, force_safe=count > 0 and i in safe_idx)
        for i in range(count)
    ]


def generate_secgym_agentic_dpo_pairs(
    *, count: int = 16, base_seed: int = 20261214
) -> list[dict[str, Any]]:
    """Generate agentic DPO preference pairs with hard-negative buckets."""
    rng = random.Random(base_seed)
    buckets = (
        "incomplete_fix",
        "non_unique_search_hunk",
        "cot_overthinking_loop",
        "false_positive_on_safe",
    )
    pairs: list[dict[str, Any]] = []
    for i in range(count):
        ep = _build_episode(i, "train", base_seed + i, rng, force_safe=False)
        bucket = buckets[i % len(buckets)]
        first_line = ep["vulnerable_source"].splitlines()[0]
        if bucket == "incomplete_fix":
            rejected = (
                "<think>\nApply a harmless audit comment.\n</think>\n<reproducer_test>\n"
                f"{ep['gold_reproducer_test']}</reproducer_test>\n<patch>\n<<<<<<< SEARCH\n"
                f"{first_line}\n=======\n{first_line}  # audited\n>>>>>>> REPLACE\n</patch>"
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
                "rejected_bucket": bucket,
                "vuln_family": ep["vuln_family"],
                "language": ep["language"],
            }
        )
    return pairs
