"""Zero-torch Defensive White-Box AppSec scanner & sandbox patch verifier (`tenet audit`)."""

from .auditor import (
    APPSEC_SCHEMA_VERSION,
    VerifiedFinding,
    audit_repository,
    build_audit_prompt,
    classify_failure_bucket,
    export_sarif_report,
    inspect_test_ast_safety,
    render_ghsa_advisory_markdown,
    verify_repo_patch_candidate,
)
from .scanner import SinkCandidate, iter_python_source_files, scan_python_sinks

__all__ = [
    "APPSEC_SCHEMA_VERSION",
    "SinkCandidate",
    "VerifiedFinding",
    "audit_repository",
    "build_audit_prompt",
    "classify_failure_bucket",
    "export_sarif_report",
    "inspect_test_ast_safety",
    "iter_python_source_files",
    "render_ghsa_advisory_markdown",
    "scan_python_sinks",
    "verify_repo_patch_candidate",
]
