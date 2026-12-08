"""Deterministic offline tests for the AppSec disclosure flywheel and audit CLI gates."""

from __future__ import annotations

import json
from pathlib import Path

from sml.appsec.flywheel import (
    FORBIDDEN_PUBLIC_KEYS,
    DisclosureProbe,
    HuntRecord,
    PatchTarget,
    discover_verified_hunts,
    submit_pending_ghsa,
    sync_flywheel_datasets,
)
from sml.audit_cli import run_audit_cli

_PRICING_URL = "https://tenet-lab.org/#pricing"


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

    def fake_post(url: str, payload: dict, headers: dict) -> dict:
        calls.append(url)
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
    assert json.loads(receipt_path.read_text(encoding="utf-8"))["ghsa_id"] == ("GHSA-new-0000-9999")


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
    assert _PRICING_URL in capsys.readouterr().out

    assert run_audit_cli([str(vuln_py), "--scan-only", "--json"]) == 0
    machine = capsys.readouterr().out
    assert _PRICING_URL not in machine
    parsed = json.loads(machine)
    assert parsed["sink_count"] > 0
    assert machine.strip() == json.dumps(parsed, indent=2, sort_keys=True)
