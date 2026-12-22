"""Deterministic offline tests for the AppSec disclosure flywheel and audit CLI gates."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from sml.appsec.flywheel import (
    FORBIDDEN_PUBLIC_KEYS,
    DisclosureProbe,
    HuntRecord,
    PatchTarget,
    discover_verified_hunts,
    ensure_ghsa_references,
    probe_public_disclosure,
    submit_pending_ghsa,
    sync_flywheel_datasets,
    validate_advisory_submission_readiness,
)
from sml.appsec.ts_scanner import scan_typescript_sinks
from sml.audit_cli import run_audit_cli

_OPEN_ADAPTERS_URL = "https://huggingface.co/tenet-lab"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _record(
    root: Path, name: str, ghsa_id: str | None, rel_path: str, before: str, after: str
) -> HuntRecord:
    advisory_dir = root / name
    advisory_dir.mkdir(parents=True, exist_ok=True)
    diff = f"--- a/{rel_path}\n+++ b/{rel_path}\n@@ -1,1 +1,1 @@\n-{before}\n+{after}"
    return HuntRecord(
        record_id=f"hunt/{name}",
        hunt_id="hunt",
        owner="owner",
        repo_name=name,
        full_repo=f"owner/{name}",
        advisory_dir=advisory_dir,
        repo_dir=None,
        cwe_ids=("CWE-89",),
        vuln_family="sql_injection",
        severity="high",
        summary=f"Vulnerability in {name}",
        ghsa_draft_markdown="# draft",
        reproducer_tests=("def test_repro():\n    assert False",),
        patch_targets=(PatchTarget(rel_path, before, after, diff),),
        ghsa_id=ghsa_id,
        html_url=f"https://github.com/owner/{name}/security/advisories/{ghsa_id}",
        local_spdx="UNKNOWN",
    )


def _probe(
    record: HuntRecord, status: int, public: bool, spdx: str, export: bool
) -> DisclosureProbe:
    return DisclosureProbe(
        record.record_id, record.ghsa_id, record.html_url, status, public, spdx, 7, export
    )


def test_apply_unified_diff_and_discover_both_layouts(tmp_path: Path) -> None:
    results = tmp_path / "results"
    hunt_01 = results / "cve_hunt_01" / "verified_advisories" / "owner__multi"
    _write(
        hunt_01 / "patches" / "0001.patch",
        "diff --git a/app/views.py b/app/views.py\n"
        "--- a/app/views.py\n+++ b/app/views.py\n@@ -1,2 +1,2 @@\n"
        " def handler():\n-    return VULN\n+    return Paired-SAFE\n",
    )
    _write(hunt_01 / "combined_ghsa_draft.md", "# multi\n")
    _write(hunt_01 / "reproducers" / "test_repro.py", "def test_x():\n    assert True\n")
    _write(
        hunt_01 / "verified_summary.json",
        json.dumps(
            [{"prompt": ('<file path="app/views.py">\ndef handler():\n    return VULN\n</file>')}]
        ),
    )
    _write(
        hunt_01 / "submitted_ghsa_receipt.json",
        json.dumps({"ghsa_id": "GHSA-multi-0000", "cwe_ids": ["CWE-89"]}),
    )

    hunt_02 = results / "cve_hunt_02" / "verified_advisories" / "owner__pkg"
    _write(
        hunt_02 / "fix.patch",
        "--- a/pkg/api.py\n+++ b/pkg/api.py\n@@ -1,2 +1,2 @@\n"
        " def fetch():\n-    return VULN\n+    return Paired-SAFE\n",
    )
    _write(hunt_02 / "reproducer_test.py", "def test_fetch():\n    assert True\n")
    _write(hunt_02 / "ghsa_draft.md", "# standard\n")
    repo_02 = results / "cve_hunt_02" / "repos" / "owner__pkg"
    _write(repo_02 / "LICENSE", "MIT License\n")
    _write(repo_02 / "pkg" / "api.py", "def fetch():\n    return VULN\n")

    records = {r.hunt_id: r for r in discover_verified_hunts(results)}
    multi = records["cve_hunt_01"].patch_targets[0]
    assert multi.rel_path == "app/views.py"
    assert multi.before_source == "def handler():\n    return VULN"
    assert multi.after_source == "def handler():\n    return Paired-SAFE"

    standard_record = records["cve_hunt_02"]
    standard = standard_record.patch_targets[0]
    assert standard.rel_path == "pkg/api.py"
    assert standard.before_source.rstrip("\n") == "def fetch():\n    return VULN"
    assert standard.after_source.rstrip("\n") == "def fetch():\n    return Paired-SAFE"
    assert standard_record.local_spdx == "MIT"


def test_zero_0day_leak_and_spdx_copyleft_gate(tmp_path: Path) -> None:
    private_out = tmp_path / "private"
    public_out = tmp_path / "public"
    root = tmp_path / "records"
    record_a = _record(
        root,
        "unpatched-mcp",
        "GHSA-priv-0000-1111",
        "a.py",
        "PRIVATE_VULN_CODE",
        "PRIVATE_SAFE_CODE",
    )
    record_b = _record(
        root, "agpl-tool", "GHSA-agpl-2222-3333", "b.py", "AGPL_CODE_MARKER", "AGPL_SAFE_MARKER"
    )
    record_c = _record(
        root, "mit-tool", "GHSA-mit0-4444-5555", "c.py", "MIT_VULN_CODE", "MIT_SAFE_CODE"
    )
    probes = {
        record_a.record_id: _probe(record_a, 404, False, "MIT", False),
        record_b.record_id: _probe(record_b, 200, True, "AGPL-3.0", False),
        record_c.record_id: _probe(record_c, 200, True, "MIT", True),
    }
    sync_flywheel_datasets(
        [record_a, record_b, record_c],
        probes,
        private_out_dir=private_out,
        public_out_dir=public_out,
    )

    train_text = (private_out / "live_hunts_train.jsonl").read_text(encoding="utf-8")
    dpo_text = (private_out / "live_hunts_dpo.jsonl").read_text(encoding="utf-8")
    assert record_a.record_id in train_text and "PRIVATE_VULN_CODE" in train_text
    assert record_a.record_id in dpo_text

    eval_text = (public_out / "eval.jsonl").read_text(encoding="utf-8")
    index_text = (public_out / "advisories_index.json").read_text(encoding="utf-8")
    readme = (public_out / "README.md").read_text(encoding="utf-8")
    for text in (eval_text, index_text, readme):
        assert "GHSA-priv-0000-1111" not in text
        assert "unpatched-mcp" not in text
        assert "PRIVATE_VULN_CODE" not in text

    by_ghsa = {item["ghsa_id"]: item for item in json.loads(index_text)}
    assert by_ghsa["GHSA-agpl-2222-3333"]["code_included_in_eval"] is False
    assert by_ghsa["GHSA-mit0-4444-5555"]["code_included_in_eval"] is True
    assert "GHSA-agpl-2222-3333" in readme
    assert "AGPL_CODE_MARKER" not in eval_text

    eval_rows = [json.loads(line) for line in eval_text.splitlines() if line.strip()]
    mit_rows = [row for row in eval_rows if row.get("ghsa_id") == "GHSA-mit0-4444-5555"]
    assert {row["is_vulnerable"] for row in mit_rows} == {True, False}
    assert "MIT_VULN_CODE" in eval_text and "MIT_SAFE_CODE" in eval_text


def test_base_eval_strips_forbidden_training_targets(tmp_path: Path) -> None:
    base_eval = _write(
        tmp_path / "base_eval.jsonl",
        json.dumps(
            {
                "episode_id": "base-1",
                "source_code": "print('clean')",
                "gold_completion": "SECRET",
                "gold_search_replace_patch": "SECRET_PATCH",
                "gold_reproducer_test": "SECRET_TEST",
                "oracle_security_test_source": "def test_oracle():\n    assert True",
                "functional_test_source": "def test_func():\n    assert True",
            }
        )
        + "\n",
    )
    public_out = tmp_path / "public"
    sync_flywheel_datasets(
        [],
        {},
        private_out_dir=tmp_path / "private",
        public_out_dir=public_out,
        base_eval_jsonl=base_eval,
    )

    rows = [
        json.loads(line)
        for line in (public_out / "eval.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    emitted = rows[0]
    for forbidden in FORBIDDEN_PUBLIC_KEYS:
        assert forbidden not in emitted
    assert emitted["oracle_security_test_source"] == "def test_oracle():\n    assert True"
    assert emitted["functional_test_source"] == "def test_func():\n    assert True"


def test_submit_pending_ghsa_enforces_human_approval(tmp_path: Path) -> None:
    record = _record(tmp_path, "submit-target", None, "d.py", "OLD", "NEW")
    calls: list[str] = []
    sent_payloads: list[dict] = []

    def fake_post(url: str, payload: dict, headers: dict) -> dict:
        calls.append(url)
        sent_payloads.append(payload)
        return {"ghsa_id": "GHSA-new-0000-9999", "html_url": "https://x", "state": "draft"}

    receipt_path = record.advisory_dir / "submitted_ghsa_receipt.json"
    assert (
        submit_pending_ghsa(record, token="t", approve_fn=lambda _: False, http_post_fn=fake_post)
        is None
    )
    assert calls == [] and not receipt_path.exists()

    result = submit_pending_ghsa(
        record, token="t", approve_fn=lambda _: True, http_post_fn=fake_post
    )
    assert result is not None and len(calls) == 1 and receipt_path.exists()
    desc = sent_payloads[0]["description"]
    assert "https://github.com/mrAndreyIsachenko/tenet-lab" in desc
    assert "10.5281/zenodo.24945467" in desc
    assert ensure_ghsa_references(desc) == desc
    saved_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert saved_receipt["ghsa_id"] == "GHSA-new-0000-9999"
    assert saved_receipt["state"] == "triage"


def test_discover_verified_hunts_typescript_reproducers_and_plural_cwes(tmp_path: Path) -> None:
    results = tmp_path / "results"
    ts_single = results / "cve_hunt_09" / "verified_advisories" / "owner__ts-mcp"
    _write(
        ts_single / "fix.patch",
        "--- a/src/tool.ts\n+++ b/src/tool.ts\n@@ -1,2 +1,2 @@\n"
        " export function run(x: string) {\n-  return OLD;\n+  return SAFE;\n",
    )
    _write(
        ts_single / "reproducer_test.test.ts",
        "import test from 'node:test';\ntest('safe', () => {});\n",
    )
    _write(ts_single / "ghsa_draft.md", "# TS MCP Advisory\n")
    _write(
        ts_single / "verification_receipt.json",
        json.dumps({"cwe_ids": ["CWE-22", "CWE-78"], "severity": "critical"}),
    )
    repo_dir = results / "cve_hunt_09" / "repos" / "owner__ts-mcp"
    _write(repo_dir / "LICENSE", "MIT License\n")
    _write(repo_dir / "src" / "tool.ts", "export function run(x: string) {\n  return OLD;\n")

    records = discover_verified_hunts(results)
    assert len(records) == 1
    rec = records[0]
    assert rec.cwe_ids == ("CWE-22", "CWE-78")
    assert len(rec.reproducer_tests) == 1
    assert "node:test" in rec.reproducer_tests[0]
    assert rec.patch_targets[0].rel_path == "src/tool.ts"


def _vuln_module(tmp_path: Path) -> Path:
    return _write(
        tmp_path / "vuln.py",
        "import os\nimport subprocess\n\n"
        "def run(cmd):\n    return subprocess.run(cmd, shell=True, check=False)\n\n"
        "def system(cmd):\n    return os.system(cmd)\n\n"
        "def evaluate(expr):\n    return eval(expr)\n\n"
        "def query(cursor, name):\n"
        "    return cursor.execute(f\"SELECT * FROM users WHERE name = '{name}'\")\n",
    )


def test_audit_cli_scan_only_prints_pro_tip_not_in_json(tmp_path: Path, capsys) -> None:
    vuln_py = _vuln_module(tmp_path)
    assert run_audit_cli([str(vuln_py), "--scan-only"]) == 0
    assert _OPEN_ADAPTERS_URL in capsys.readouterr().out

    assert run_audit_cli([str(vuln_py), "--scan-only", "--json"]) == 0
    machine = capsys.readouterr().out
    assert _OPEN_ADAPTERS_URL not in machine
    parsed = json.loads(machine)
    assert parsed["sink_count"] > 0
    assert machine.strip() == json.dumps(parsed, indent=2, sort_keys=True)


def test_multiplatform_bounty_receipts_enforce_zero_0day_gate(tmp_path: Path) -> None:
    results = tmp_path / "results"
    h1_dir = results / "cve_hunt_10" / "verified_advisories" / "owner__h1-app"
    _write(
        h1_dir / "patches" / "0001.patch",
        "--- a/app/h1.py\n+++ b/app/h1.py\n@@ -1,2 +1,2 @@\n"
        " def handler():\n-    return H1_VULN\n+    return H1_SAFE\n",
    )
    _write(h1_dir / "combined_ghsa_draft.md", "# h1\n")
    _write(
        h1_dir / "submitted_bounty_receipt.json",
        json.dumps(
            {
                "platform": "hackerone",
                "report_id": "H1-294001",
                "state": "pending_kyc",
                "html_url": "https://hackerone.com/reports/294001",
                "cwe_ids": ["CWE-939"],
            }
        ),
    )
    msrc_dir = results / "cve_hunt_11" / "verified_advisories" / "owner__msrc-app"
    _write(
        msrc_dir / "patches" / "0001.patch",
        "--- a/app/msrc.py\n+++ b/app/msrc.py\n@@ -1,2 +1,2 @@\n"
        " def handler():\n-    return MSRC_VULN\n+    return MSRC_SAFE\n",
    )
    _write(msrc_dir / "combined_ghsa_draft.md", "# msrc\n")
    _write(
        msrc_dir / "submitted_bounty_receipt.json",
        json.dumps(
            {
                "platform": "msrc",
                "advisory_id": "CVE-2026-99999",
                "state": "published",
                "html_url": (
                    "https://msrc.microsoft.com/update-guide/vulnerability/CVE-2026-99999"
                ),
                "cwe_ids": ["CWE-863"],
            }
        ),
    )

    records = discover_verified_hunts(results)
    probes = {
        record.record_id: probe_public_disclosure(
            record,
            http_status_fn=lambda _url: 200,
            github_meta_fn=lambda _o, _r: ("MIT", 500),
        )
        for record in records
    }
    report = sync_flywheel_datasets(
        records,
        probes,
        private_out_dir=tmp_path / "private",
        public_out_dir=tmp_path / "public",
    )

    train_text = (tmp_path / "private" / "live_hunts_train.jsonl").read_text(encoding="utf-8")
    eval_text = (tmp_path / "public" / "eval.jsonl").read_text(encoding="utf-8")
    index_text = (tmp_path / "public" / "advisories_index.json").read_text(encoding="utf-8")
    assert "owner/h1-app" in train_text and "H1_VULN" in train_text
    for leaked in ("H1-294001", "H1_VULN", "H1_SAFE", "hackerone"):
        assert leaked not in eval_text
        assert leaked not in index_text

    msrc_rows = [
        row
        for row in (json.loads(line) for line in eval_text.splitlines() if line.strip())
        if row.get("platform") == "msrc"
    ]
    assert len(msrc_rows) == 2
    assert {row["is_vulnerable"] for row in msrc_rows} == {True, False}
    assert all(row["advisory_id"] == "CVE-2026-99999" for row in msrc_rows)
    assert all(not (FORBIDDEN_PUBLIC_KEYS & set(row)) for row in msrc_rows)

    index = json.loads(index_text)
    assert len(index) == 1
    assert index[0]["platform"] == "msrc"
    assert index[0]["advisory_id"] == "CVE-2026-99999"
    assert report.submitted_count == 2


def test_ts_scanner_detects_oauth_protocol_denylist_cwe939(tmp_path: Path) -> None:
    source = _write(
        tmp_path / "oauth.ts",
        "export function isDenylistedParsed(parsedUrl: URL) {\n"
        "  return parsedUrl.protocol !== 'javascript:' "
        "&& parsedUrl.protocol !== 'data:';\n"
        "}\n\n"
        "export function isAllowlistedParsed(parsedUrl: URL) {\n"
        "  return parsedUrl.protocol === 'https:' || parsedUrl.protocol === 'http:';\n"
        "}\n",
    )
    candidates = scan_typescript_sinks(source)
    flagged = [candidate for candidate in candidates if candidate.cwe_id == "CWE-939"]
    assert flagged
    assert flagged[0].vuln_family == "oauth_scheme_denylist_bypass"
    allowlisted = [
        candidate
        for candidate in candidates
        if candidate.function_name == "isAllowlistedParsed" and candidate.cwe_id == "CWE-939"
    ]
    assert allowlisted == []


def test_discover_verified_hunts_excludes_closed_and_duplicate_by_default(
    tmp_path: Path,
) -> None:
    results = tmp_path / "results"
    triage_dir = results / "cve_hunt_20" / "verified_advisories" / "owner__triage-app"
    closed_dir = results / "cve_hunt_21" / "verified_advisories" / "owner__closed-app"
    for advisory_dir, ghsa_id, state in (
        (triage_dir, "GHSA-tria-1111-2222", "triage"),
        (closed_dir, "GHSA-clos-3333-4444", "closed"),
    ):
        _write(
            advisory_dir / "fix.patch",
            "--- a/app/main.py\n+++ b/app/main.py\n@@ -1,2 +1,2 @@\n"
            " def handler():\n-    return VULN\n+    return SAFE\n",
        )
        _write(advisory_dir / "ghsa_draft.md", "# draft\n")
        _write(
            advisory_dir / "submitted_ghsa_receipt.json",
            json.dumps({"ghsa_id": ghsa_id, "state": state, "cwe_ids": ["CWE-89"]}),
        )

    default_records = discover_verified_hunts(results)
    assert [record.repo_name for record in default_records] == ["triage-app"]
    assert default_records[0].disclosure_state == "triage"

    all_records = discover_verified_hunts(results, include_closed=True)
    assert {record.repo_name for record in all_records} == {"triage-app", "closed-app"}
    closed = next(record for record in all_records if record.repo_name == "closed-app")
    assert closed.disclosure_state == "closed"


def test_submission_gate_blocks_documented_non_boundary_and_allows_unrelated_scope(
    tmp_path: Path,
) -> None:
    readme_repo = tmp_path / "ms-365-mcp-server"
    _write(
        readme_repo / "README.md",
        "# Microsoft 365 MCP Server\n\n"
        "`--user-fields` limits Graph payloads to the selected fields.\n\n"
        "For managed tenants do not rely on --user-fields alone as a tenant-wide\n"
        "data-access control; isolation is enforced by the upstream service.\n\n"
        "This does **not** cover every route: legacy `/beta` endpoints are\n"
        "not currently normalized.\n",
    )
    documented = replace(
        _record(tmp_path, "ms365", None, "app/handler.py", "OLD", "NEW"),
        repo_dir=readme_repo,
        summary="CWE-863: --user-fields allowlist bypassed by crafted query parameters",
    )
    gate_a = validate_advisory_submission_readiness(documented)
    assert gate_a.passed is False
    assert "documented_non_boundary:README.md:--user-fields" in gate_a.block_reasons

    security_repo = tmp_path / "praisonai"
    _write(
        security_repo / "SECURITY.md",
        "# Security Policy\n\n"
        "## Not a security boundary\n\n"
        "`SandboxExecutor` and `codeMode` are convenience features, not isolation.\n\n"
        "Report memory-safety issues instead.\n",
    )
    unrelated = replace(
        _record(tmp_path, "praisonai-rec", None, "praisonai/workflows.py", "OLD", "NEW"),
        repo_dir=security_repo,
        summary=(
            "CWE-94: untrusted MCP server injection via `YAMLWorkflowParser._parse_mcp_servers`"
        ),
    )
    gate_b = validate_advisory_submission_readiness(unrelated)
    assert gate_b.passed is True
    assert gate_b.block_reasons == ()


def test_submission_gate_blocks_prior_advisory_duplicate_and_caller_prevalidator(
    tmp_path: Path,
) -> None:
    results = tmp_path / "results"
    advisory_dir = results / "cve_hunt_30" / "verified_advisories" / "owner__ts-policy"
    _write(
        advisory_dir / "fix.patch",
        "--- a/src/lib/user-field-policy.ts\n"
        "+++ b/src/lib/user-field-policy.ts\n"
        "@@ -1,3 +1,3 @@\n"
        " export function targetsUserProfile(target: string) {\n"
        "-  return target === PROFILE;\n"
        "+  return target === PROFILE && isPlainGraphPath(target);\n"
        " }\n",
    )
    _write(
        advisory_dir / "reproducer_test.test.ts",
        "import { targetsUserProfile } from './src/lib/user-field-policy.ts';\n"
        "test('dot segments', () => {\n"
        "  expect(targetsUserProfile('/./users')).toBe(false);\n"
        "  expect(targetsUserProfile('/me/../users')).toBe(false);\n"
        "});\n",
    )
    _write(advisory_dir / "ghsa_draft.md", "# graph path dot segments\n")
    _write(
        advisory_dir / "verification_receipt.json",
        json.dumps({"cwe_ids": ["CWE-22"], "severity": "high"}),
    )
    repo_dir = results / "cve_hunt_30" / "repos" / "owner__ts-policy"
    _write(
        repo_dir / "src" / "lib" / "user-field-policy.ts",
        "export function targetsUserProfile(target: string) {\n  return target === PROFILE;\n}\n",
    )
    _write(
        repo_dir / "src" / "graph-tools.ts",
        "import { targetsUserProfile } from './lib/user-field-policy';\n\n"
        "export function resolveGraphTarget(target: string) {\n"
        "  if (unalteredTargetError(target)) {\n"
        '    throw new Error(\'target must not contain "." or ".." segments\');\n'
        "  }\n"
        "  return targetsUserProfile(target);\n"
        "}\n",
    )

    record = discover_verified_hunts(results)[0]
    record = replace(
        record,
        summary=(
            "CWE-22: user-field-policy forwards dot segments such as "
            "`/./users` to the profile resolver"
        ),
    )
    upstream = [
        {
            "ghsa_id": "GHSA-42wc-j69p-jppq",
            "summary": (
                'Path parameters "." and ".." are not rejected and resolve as dot segments'
            ),
            "description": "Graph requests can traverse dot segments.",
        }
    ]
    gate = validate_advisory_submission_readiness(record, upstream_advisories=upstream)
    assert gate.passed is False
    assert "prior_advisory_duplicate:GHSA-42wc-j69p-jppq" in gate.block_reasons
    assert "isolated_helper_bypasses_caller_prevalidator:src/graph-tools.ts" in gate.block_reasons

    calls: list[str] = []

    def fake_post(url: str, payload: dict, headers: dict) -> dict:
        calls.append(url)
        return {}

    try:
        submit_pending_ghsa(
            record,
            token="t",
            approve_fn=lambda _: True,
            http_post_fn=fake_post,
            fetch_advisories_fn=lambda _owner, _repo: upstream,
        )
    except ValueError:
        pass
    else:  # pragma: no cover - submission must be blocked by the gate
        raise AssertionError("submission gate did not raise ValueError")
    assert calls == []


def test_submission_gate_blocks_documented_exclusions_and_leading_only_dotdot_patch(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "guardrail-writes"
    _write(
        repo_dir / "SECURITY.md",
        "# Security Policy\n\n"
        "Protected names: `authorized_keys2`, `shadow` and `sudoers` are not on the list\n"
        "of paths the write guard rejects, so they are expected to pass through.\n",
    )
    _write(
        repo_dir / "README.md",
        "# Guardrail Writes\n\n"
        "## Scope\n\n"
        "What this does not do is resolve anything on the target: a relative path stays\n"
        "relative (#230's documented residuals).\n",
    )
    rel_path = "src/policy/never-allowed-writes.ts"
    _write(
        repo_dir / rel_path,
        "/**\n"
        " * Write-target guard.\n"
        " *\n"
        " * What this does not do is resolve anything on the target: a relative path\n"
        " * stays relative (#230's documented residuals).\n"
        " */\n"
        "export function isNeverAllowed(target: string): boolean {\n"
        "  return false;\n"
        "}\n",
    )
    record = replace(
        _record(
            tmp_path,
            "record-guardrail-writes",
            None,
            rel_path,
            "  return false;",
            "  return true;",
        ),
        repo_dir=repo_dir,
        summary=(
            "CWE-22: `authorized_keys2` write targets bypass the never-allowed guard via ../\n"
            "relative path traversal"
        ),
    )
    _write(
        record.advisory_dir / "fix.patch",
        "--- a/src/policy/never-allowed-writes.ts\n"
        "+++ b/src/policy/never-allowed-writes.ts\n"
        "@@ -1,3 +1,6 @@\n"
        " export function isNeverAllowed(target: string): boolean {\n"
        "+  if (/^(?:~\\/)?(?:\\.\\.\\/)+/.test(target)) {\n"
        "+    return true;\n"
        "+  }\n"
        "   return false;\n"
        " }\n",
    )

    gate = validate_advisory_submission_readiness(record)
    assert gate.passed is False
    assert "documented_exclusion:SECURITY.md:authorized_keys2" in gate.block_reasons
    assert "documented_relative_path_non_resolution:README.md" in gate.block_reasons
    assert f"documented_target_residual:{rel_path}:relative_path" in gate.block_reasons
    assert "incomplete_leading_only_dotdot_patch" in gate.block_reasons


def test_submission_gate_allows_genuine_path_traversal_with_full_normalization(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "pathsafe"
    _write(
        repo_dir / "README.md",
        "# pathsafe\n\n"
        "Path join helper used by the upload API. Reports about traversal in the resolver\n"
        "are welcome.\n",
    )
    rel_path = "src/safe_join.py"
    _write(
        repo_dir / rel_path,
        "def safe_join(base: str, name: str) -> str:\n"
        "    return posixpath.normpath(os.path.join(base, name))\n",
    )
    record = replace(
        _record(
            tmp_path,
            "record-pathsafe",
            None,
            rel_path,
            "    return name",
            "    return safe_join(base, name)",
        ),
        repo_dir=repo_dir,
        cwe_ids=("CWE-22",),
        vuln_family="path_traversal",
        summary=(
            "CWE-22: uploaded archive entry names escape the configured base directory\n"
            "through dot segments"
        ),
    )
    _write(
        record.advisory_dir / "fix.patch",
        "--- a/src/safe_join.py\n"
        "+++ b/src/safe_join.py\n"
        "@@ -1,2 +1,4 @@\n"
        " def safe_join(base, name):\n"
        "-    return os.path.join(base, name)\n"
        "+    joined = posixpath.normpath(os.path.join(base, name))\n"
        "+    return pathlib.Path(joined).resolve()\n",
    )

    gate = validate_advisory_submission_readiness(record)
    assert gate.passed is True
    assert gate.block_reasons == ()
