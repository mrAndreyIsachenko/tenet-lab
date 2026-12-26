"""End-to-end tests for Docker sandbox fallback, TS node verifier, and PR review gates."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from sml.appsec import (
    audit_repository,
    build_github_pr_review_payload,
    filter_sinks_for_diff_and_baseline,
    inspect_ts_test_safety,
    is_ts_js_path,
    load_audit_baseline,
    parse_git_diff_changed_lines,
    post_github_pr_review,
    resolve_sandbox_node_bin,
    write_audit_baseline,
)
from sml.appsec.auditor import resolve_sandbox_python_bin

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = REPO_ROOT / "docker" / "appsec_pro" / "Dockerfile"
NODE_BIN = resolve_sandbox_node_bin()
NODE_SKIP = pytest.mark.skipif(
    NODE_BIN is None, reason="node 22+ is required for TS sandbox verification"
)

_PY_VULN = """import os


def read_note(root, rel):
    with open(os.path.join(root, rel), "r", encoding="utf-8") as fh:
        return fh.read()
"""

_PY_SEARCH = """def read_note(root, rel):
    with open(os.path.join(root, rel), "r", encoding="utf-8") as fh:
        return fh.read()
"""

_PY_REPLACE = """def read_note(root, rel):
    base = os.path.realpath(root)
    full = os.path.realpath(os.path.join(root, rel))
    if not full.startswith(base + os.sep):
        raise ValueError("path traversal blocked")
    with open(full, "r", encoding="utf-8") as fh:
        return fh.read()
"""

_PY_REPRO = """import pytest

import vuln


def test_traversal_blocked(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    with pytest.raises(ValueError):
        vuln.read_note(str(root), "../secret.txt")
"""


def _completion(repro: str, search: str, replace: str) -> str:
    return (
        "think\nLet me reason about the sink.\nendthink\n"
        f"<reproducer_test>\n{repro}\n</reproducer_test>\n"
        "<patch>\n"
        f"<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"
        "</patch>\n"
    )


def test_appsec_exports_pr_and_ts_helpers():
    for helper in (
        build_github_pr_review_payload,
        filter_sinks_for_diff_and_baseline,
        inspect_ts_test_safety,
        is_ts_js_path,
        load_audit_baseline,
        parse_git_diff_changed_lines,
        post_github_pr_review,
        write_audit_baseline,
    ):
        assert callable(helper)


def test_dockerfile_declares_sandbox_runtimes():
    text = DOCKERFILE.read_text(encoding="utf-8")
    for needle in (
        "/opt/tenet-sandbox-venv",
        "TENET_SANDBOX_FALLBACK_PYTHON",
        "fastapi",
        "mcp",
        "pytest",
        "node:22-bookworm-slim",
    ):
        assert needle in text


def _write_broken_venv_python(repo: Path) -> Path:
    bin_dir = repo / ".venv" / "bin"
    bin_dir.mkdir(parents=True)
    target = bin_dir / "python"
    target.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    target.chmod(0o755)
    return target


def test_resolve_sandbox_python_skips_broken_venv(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "vuln.py").write_text(_PY_VULN, encoding="utf-8")
    broken = _write_broken_venv_python(repo)
    monkeypatch.setenv("TENET_SANDBOX_FALLBACK_PYTHON", sys.executable)

    resolved = resolve_sandbox_python_bin(repo)
    assert Path(resolved).resolve() == Path(sys.executable).resolve()
    assert resolved != str(broken)

    report = audit_repository(
        repo,
        generator_fn=lambda _prompt, _attempt: _completion(_PY_REPRO, _PY_SEARCH, _PY_REPLACE),
        timeout_sec=60,
        all_sinks=True,
    )
    assert report["verified_count"] == 1


_TS_SOURCE = """import fs from "node:fs";
import path from "node:path";

export function safeReadNote(root: string, rel: string): string {
  const base = path.resolve(root);
  const full = path.resolve(base, rel);
  if (!full.startsWith(base + path.sep)) {
    throw new Error("blocked");
  }
  return fs.readFileSync(full, "utf8");
}

export function readNote(root: string, rel: string): string {
  return fs.readFileSync(path.join(root, rel), "utf8");
}
"""

_TS_BASELINE_TEST = """import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { readNote } from "../src/notes.js";

const here = path.dirname(fileURLToPath(import.meta.url));

test("reads existing note", () => {
  assert.equal(readNote(path.join(here, "..", "fixtures"), "hello.txt"), "hello");
});
"""

_TS_REPRO = """import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { readNote } from "./src/notes.js";

test("blocks traversal", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "notes-"));
  fs.mkdirSync(path.join(dir, "notes"));
  fs.writeFileSync(path.join(dir, "secret.txt"), "topsecret");
  assert.throws(() => readNote(path.join(dir, "notes"), "../secret.txt"));
});
"""

_TS_SEARCH = """export function readNote(root: string, rel: string): string {
  return fs.readFileSync(path.join(root, rel), "utf8");
}
"""

_TS_REPLACE = """export function readNote(root: string, rel: string): string {
  const base = path.resolve(root);
  const full = path.resolve(base, rel);
  if (!full.startsWith(base + path.sep)) {
    throw new Error("blocked");
  }
  return fs.readFileSync(full, "utf8");
}
"""

_TS_BREAK_REPLACE = """export function readNote(root: string, rel: string): string {
  throw new Error("blocked");
}
"""


def _build_ts_repo(root: Path) -> Path:
    repo = root / "tsrepo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "fixtures").mkdir()
    (repo / "src" / "notes.ts").write_text(_TS_SOURCE, encoding="utf-8")
    (repo / "fixtures" / "hello.txt").write_text("hello", encoding="utf-8")
    (repo / "tests" / "notes.test.ts").write_text(_TS_BASELINE_TEST, encoding="utf-8")
    return repo


def _report_findings(report: dict) -> list[dict]:
    return list(report.get("verified_findings") or [])


@NODE_SKIP
def test_ts_red_green_reproducer_and_pr_comment(tmp_path):
    repo = _build_ts_repo(tmp_path)
    out = tmp_path / "out"
    report = audit_repository(
        repo,
        generator_fn=lambda _prompt, _attempt: _completion(_TS_REPRO, _TS_SEARCH, _TS_REPLACE),
        out_dir=out,
        timeout_sec=90,
        node_bin=NODE_BIN,
        max_findings=3,
        all_sinks=True,
    )
    assert report["verified_count"] == 1
    findings = _report_findings(report)
    assert findings
    assert int(findings[0]["baseline_repo_tests_checked"]) >= 1
    assert int(findings[0]["regressions_count"]) == 0
    assert any(path.name.endswith(".test.ts") for path in out.rglob("*.ts"))
    comment = (out / "pr_comment.md").read_text(encoding="utf-8")
    assert "```typescript" in comment


def test_ts_reproducer_fetch_is_rejected():
    issues = inspect_ts_test_safety(
        "fetch('https://example.com');\n", expected_rel_path="src/notes.ts"
    )
    assert issues


def test_ts_verifier_scrubs_host_secret_env(tmp_path, monkeypatch):
    from sml.appsec.ts_verifier import _NET_GUARD_MJS, _build_sandbox_node_env, _run_node_test

    keys = ("GITHUB_TOKEN", "OPENROUTER_API_KEY", "TENET_AUDIT_API_KEY", "HF_TOKEN")
    for k in keys:
        monkeypatch.setenv(k, f"secret-{k}")
    env = _build_sandbox_node_env(tmp_path)
    assert all(k not in env for k in keys) and env["HOME"] == str(tmp_path)
    if NODE_BIN is not None:
        (tmp_path / "_net_guard.mjs").write_text(_NET_GUARD_MJS, encoding="utf-8")
        (tmp_path / "env.test.ts").write_text(
            'import test from "node:test"; import assert from "node:assert/strict";\n'
            f'test("env", () => {{ for (const k of {json.dumps(list(keys))}) '
            "assert.equal(process.env[k], undefined); });\n",
            encoding="utf-8",
        )
        rc, out = _run_node_test(tmp_path, NODE_BIN, "env.test.ts", 15.0)
        assert rc == 0, out


@NODE_SKIP
def test_ts_patch_breaking_baseline_reports_regressions(tmp_path):
    repo = _build_ts_repo(tmp_path)
    report = audit_repository(
        repo,
        generator_fn=lambda _prompt, _attempt: _completion(
            _TS_REPRO, _TS_SEARCH, _TS_BREAK_REPLACE
        ),
        timeout_sec=90,
        node_bin=NODE_BIN,
        max_findings=3,
        all_sinks=True,
    )
    assert report["verified_count"] == 0
    assert "regression" in json.dumps(report).lower()


_LEGACY = """import os


def read_legacy(root, rel):
    with open(os.path.join(root, rel), "r", encoding="utf-8") as fh:
        return fh.read()
"""

_API_CLEAN = """def get_item(name):
    return {"item": name}
"""

_API_VULN = """import os


def get_item(name):
    root = os.environ["TENET_ITEMS_ROOT"]
    with open(os.path.join(root, name), "r", encoding="utf-8") as fh:
        return fh.read()
"""

_API_SEARCH = """def get_item(name):
    root = os.environ["TENET_ITEMS_ROOT"]
    with open(os.path.join(root, name), "r", encoding="utf-8") as fh:
        return fh.read()
"""

_API_REPLACE = """def get_item(name):
    base = os.path.realpath(os.environ["TENET_ITEMS_ROOT"])
    full = os.path.realpath(os.path.join(base, name))
    if not full.startswith(base + os.sep):
        raise ValueError("path traversal blocked")
    with open(full, "r", encoding="utf-8") as fh:
        return fh.read()
"""

_API_REPRO = """import os

import pytest

import api


def test_traversal_blocked(tmp_path):
    root = tmp_path / "items"
    root.mkdir()
    (root / "note.txt").write_text("value", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    os.environ["TENET_ITEMS_ROOT"] = str(root)
    with pytest.raises(ValueError):
        api.get_item("../secret.txt")
"""


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _init_repo(root: Path) -> Path:
    repo = root / "gitrepo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "tenet@example.com")
    _git(repo, "config", "user.name", "Tenet Test")
    (repo / "legacy.py").write_text(_LEGACY, encoding="utf-8")
    (repo / "api.py").write_text(_API_CLEAN, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial")
    return repo


class _ReviewHandler(BaseHTTPRequestHandler):
    captured: list[tuple[str, dict]] = []

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).captured.append((self.path, body))
        payload = json.dumps({"id": 1}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: object) -> None:
        return


def _load_report(out_dir: Path) -> dict:
    for path in sorted(out_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "verified_count" in data:
            return data
    raise AssertionError(f"audit report not found in {out_dir}")


def test_diff_baseline_and_live_inline_pr_review(tmp_path):
    repo = _init_repo(tmp_path)
    baseline = repo / ".tenet-baseline.json"
    audit_repository(
        repo,
        write_baseline_file=str(baseline),
        scan_only=True,
        all_sinks=True,
    )
    assert baseline.is_file()
    baseline_ids = load_audit_baseline(baseline)
    assert baseline_ids

    _git(repo, "checkout", "-b", "feature")
    (repo / "api.py").write_text(_API_VULN, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "add traversal")

    changed = parse_git_diff_changed_lines(repo, "HEAD~1")
    assert "api.py" in changed
    assert "legacy.py" not in changed

    _ReviewHandler.captured = []
    server = HTTPServer(("127.0.0.1", 0), _ReviewHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        out = tmp_path / "out"
        report = audit_repository(
            repo,
            diff_base="HEAD~1",
            baseline_file=str(baseline),
            github_repo="acme/demo",
            github_pr=42,
            github_commit_sha="deadbeef",
            github_token="test-tok",
            github_api_url=f"http://127.0.0.1:{port}",
            out_dir=str(out),
            generator_fn=lambda _prompt, _attempt: _completion(
                _API_REPRO, _API_SEARCH, _API_REPLACE
            ),
            all_sinks=True,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert report["verified_count"] == 1
    assert _load_report(out)["verified_count"] == 1
    text = json.dumps(report)
    assert "api.py" in text
    assert "legacy.py" not in text

    assert len(_ReviewHandler.captured) == 1
    path, payload = _ReviewHandler.captured[0]
    assert path == "/repos/acme/demo/pulls/42/reviews"
    assert payload["commit_id"] == "deadbeef"
    assert payload["comments"][0]["path"] == "api.py"
    assert "```suggestion" in payload["comments"][0]["body"]
