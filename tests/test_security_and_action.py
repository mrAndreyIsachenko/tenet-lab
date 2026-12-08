"""Schema and injection-safety regression tests for SECURITY.md and action.yml."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_security_policy_documents_coordinated_disclosure_and_gates() -> None:
    text = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "andrey.isachenko@tenet-lab.org" in text
    assert "90-Day" in text or "90-day" in text
    assert "Private Vulnerability Reporting" in text
    assert "src/sml/appsec/flywheel.py" in text
    assert "tenet-lab/SecGym-Eval" in text


def test_github_action_manifest_is_valid_and_injection_safe() -> None:
    raw = (REPO_ROOT / "action.yml").read_text(encoding="utf-8")
    manifest = yaml.safe_load(raw)
    # GitHub Marketplace hard limits: unique ASCII-safe name & description <= 125 chars
    assert 1 <= len(manifest["name"]) <= 80
    assert "github" not in manifest["name"].lower()
    assert 1 <= len(manifest["description"]) <= 125
    assert manifest["runs"]["using"] == "composite"
    inputs = manifest["inputs"]
    for required_key in ("path", "scan-only", "sarif-file", "fail-on", "api-base"):
        assert required_key in inputs
    assert "sarif-file" in manifest["outputs"]

    run_steps = [s for s in manifest["runs"]["steps"] if "run" in s]
    assert len(run_steps) == 1
    script = run_steps[0]["run"]
    # Guard against GitHub Actions untrusted input expression injection in shell body:
    assert "${{ inputs." not in script
    assert "--sarif-out" in script
    assert 'tenet audit "${ARGS[@]}"' in script
    assert "--no-deps" in script
    assert '"tenet-lab==${INPUT_VERSION}"' in script
    assert '"$ACTION_PATH"' in script


def test_ci_workflow_dogfoods_tenet_audit_composite_action() -> None:
    ci = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    job = ci["jobs"]["dogfood-tenet-audit-action"]
    uses_list = [step.get("uses") for step in job["steps"] if "uses" in step]
    assert "./" in uses_list
