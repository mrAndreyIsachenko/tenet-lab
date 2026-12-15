"""Tests for producer-trust filters and multi-slug bounty receipt handling."""

from __future__ import annotations

import json
from pathlib import Path

from sml.appsec.flywheel import (
    DisclosureProbe,
    HuntRecord,
    discover_verified_hunts,
    sync_flywheel_datasets,
    validate_advisory_submission_readiness,
)
from sml.appsec.scanner import scan_python_sinks
from sml.appsec.ts_scanner import scan_typescript_sinks


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_python_scanner_producer_trust_filters_sdk_optional_fallback_in_sniper_mode(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "api_server.py",
        "from pathlib import Path\n\n"
        "def load_file(filename: str):\n"
        "    return (Path('/srv/data') / filename).read_text()\n\n"
        "@app.post('/download')\n"
        "def download_endpoint(request, filename: str):\n"
        "    return load_file(filename)\n",
    )
    sdk_file = _write(
        tmp_path / "sdk_memory.py",
        "from pathlib import Path\n\n"
        "def resolve_store(mount_path: str | None = None, workdir: str | None = None):\n"
        "    return (Path(workdir or '.') / (mount_path or 'default')).read_text()\n",
    )

    directory = scan_python_sinks(tmp_path, sniper_only=True)
    by_name = {candidate.function_name: candidate for candidate in directory}
    assert "load_file" in by_name
    assert by_name["load_file"].producer_trust == "untrusted_external"
    assert "resolve_store" not in by_name

    single = scan_python_sinks(sdk_file)
    sdk_by_name = {candidate.function_name: candidate for candidate in single}
    assert "resolve_store" in sdk_by_name
    assert sdk_by_name["resolve_store"].producer_trust == "trusted_local_or_sdk"


def test_ts_scanner_producer_trust_filters_sdk_fallback_in_sniper_mode(tmp_path: Path) -> None:
    _write(
        tmp_path / "mcp_tool.ts",
        "server.tool('read_doc', async ({ docPath }) => {\n"
        "  return fs.readFileSync(path.join('/data', docPath), 'utf8');\n"
        "});\n",
    )
    sdk_file = _write(
        tmp_path / "client_store.ts",
        "type StoreOpts = { mountPath?: string };\n"
        "function openLocalCache(opts: StoreOpts, cacheKey: string) {\n"
        "  const p = opts.mountPath ?? process.env.CACHE_DIR ?? '/tmp';\n"
        "  return fs.readFileSync(path.join(p, cacheKey), 'utf8');\n"
        "}\n",
    )

    directory = scan_typescript_sinks(tmp_path, sniper_only=True)
    by_name = {candidate.function_name: candidate for candidate in directory}
    assert "read_doc" in by_name
    assert by_name["read_doc"].producer_trust == "untrusted_external"
    assert "openLocalCache" not in by_name

    single = scan_typescript_sinks(sdk_file)
    sdk_by_name = {candidate.function_name: candidate for candidate in single}
    assert "openLocalCache" in sdk_by_name
    assert sdk_by_name["openLocalCache"].producer_trust == "trusted_local_or_sdk"


def _bounty_record(tmp_path: Path, summary: str, draft: str) -> HuntRecord:
    advisory_dir = tmp_path / "advisory"
    advisory_dir.mkdir(parents=True, exist_ok=True)
    return HuntRecord(
        record_id="hunt/gate",
        hunt_id="hunt",
        owner="microsoft",
        repo_name="semantic-kernel",
        full_repo="microsoft/semantic-kernel",
        advisory_dir=advisory_dir,
        repo_dir=None,
        cwe_ids=("CWE-22",),
        vuln_family="path_traversal",
        severity="high",
        summary=summary,
        ghsa_draft_markdown=draft,
        reproducer_tests=(),
        patch_targets=(),
        ghsa_id=None,
        html_url=None,
        local_spdx="MIT",
    )


def test_flywheel_multi_slug_bounty_receipts_and_producer_gate(tmp_path: Path) -> None:
    results = tmp_path / "results"
    hunt = results / "cve_hunt_10"
    advisories = hunt / "verified_advisories"
    specs = (
        ("microsoft__semantic-kernel__mcp", "MSRC-211112"),
        ("microsoft__semantic-kernel__odata", "MSRC-VULN-298492"),
    )
    patch = (
        "diff --git a/app/views.py b/app/views.py\n"
        "--- a/app/views.py\n"
        "+++ b/app/views.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-    return os.path.join(base, name)\n"
        "+    joined = posixpath.normpath(os.path.join(base, name))\n"
        "+    return pathlib.Path(joined).resolve()\n"
    )
    for slug, report_id in specs:
        advisory_dir = advisories / slug
        _write(advisory_dir / "fix.patch", patch)
        _write(
            advisory_dir / "submitted_bounty_receipt.json",
            json.dumps(
                {
                    "platform": "msrc",
                    "report_id": report_id,
                    "disclosure_state": "triage",
                }
            ),
        )
        _write(
            advisory_dir / "verification_receipt.json",
            json.dumps(
                {
                    "status": "verified",
                    "red_returncode": 1,
                    "green_returncode": 0,
                    "cwe_ids": ["CWE-22"],
                }
            ),
        )

    records = discover_verified_hunts(results)
    assert len(records) == 2
    assert {record.full_repo for record in records} == {"microsoft/semantic-kernel"}
    assert {record.platform for record in records} == {"msrc"}
    assert {record.advisory_id for record in records} == {
        "MSRC-211112",
        "MSRC-VULN-298492",
    }

    probes = {
        record.record_id: DisclosureProbe(
            record_id=record.record_id,
            ghsa_id=record.ghsa_id,
            html_url=record.html_url,
            http_status=404,
            is_public=False,
            spdx_id=record.local_spdx,
            stars=0,
            can_export_code=False,
            platform=record.platform,
            advisory_id=record.advisory_id,
        )
        for record in records
    }
    private_out = tmp_path / "private"
    public_out = tmp_path / "public"
    report = sync_flywheel_datasets(
        records,
        probes,
        private_out_dir=private_out,
        public_out_dir=public_out,
    )
    assert report.private_train_rows == 4
    assert report.private_dpo_rows == 4
    assert (private_out / "live_hunts_train.jsonl").read_text(encoding="utf-8").strip()
    assert (private_out / "live_hunts_dpo.jsonl").read_text(encoding="utf-8").strip()
    eval_lines = [
        line
        for line in (public_out / "eval.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert eval_lines == []

    blocked = _bounty_record(
        tmp_path / "blocked",
        "SessionMemoryStores falls back to a local default when mount_path=None.",
        "SessionMemoryStores with mount_path=None reads a trusted SDK fallback path.",
    )
    gate = validate_advisory_submission_readiness(blocked)
    assert gate.passed is False
    assert "missing_untrusted_external_producer:trusted_sdk_fallback" in gate.block_reasons

    allowed = _bounty_record(
        tmp_path / "allowed",
        "SessionMemoryStores mount_path=None can be reached from an untrusted OAuth "
        "callback served by a remote MCP server.",
        "SessionMemoryStores mount_path=None is reachable from an untrusted external "
        "OAuth callback.",
    )
    allowed_gate = validate_advisory_submission_readiness(allowed)
    assert allowed_gate.passed is True
    assert allowed_gate.block_reasons == ()
