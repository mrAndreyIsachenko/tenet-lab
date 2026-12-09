"""CLI parser and runner for `tenet audit <repo_or_file>`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from .appsec.auditor import audit_repository

EX_CONFIG = 78


def build_audit_parser() -> argparse.ArgumentParser:
    """Build argument parser for `tenet audit`."""
    parser = argparse.ArgumentParser(
        prog="tenet audit",
        description=(
            "Defensive White-Box AppSec scanner & sandbox patch verifier: "
            "scans Python files/repos for vulnerability sinks, synthesizes offline "
            "pytest reproducers + minimal SEARCH/REPLACE patches, and verifies zero "
            "functional regressions inside an isolated sandbox."
        ),
    )
    parser.add_argument(
        "path",
        help="Path to target Python repository directory or .py file",
    )
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="Run fast deterministic zero-LLM AST sink triage without calling an endpoint",
    )
    parser.add_argument(
        "--api-base",
        default=os.environ.get("TENET_AUDIT_API_BASE", "http://127.0.0.1:8080/v1"),
        help="OpenAI-compatible /v1 endpoint (llama-server, vLLM, Ollama)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("TENET_AUDIT_MODEL", "tenet-appsec-pro"),
        help="Model identifier passed to /v1/chat/completions",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("TENET_AUDIT_API_KEY", "local"),
        help="Optional Bearer API key for the inference endpoint",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=2,
        help="Max candidate patches evaluated per sink (default: 2)",
    )
    parser.add_argument(
        "--max-findings",
        type=int,
        default=10,
        help="Maximum AST sink candidates audited (default: 10)",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=5.0,
        help="Per-candidate isolated sandbox execution timeout in seconds",
    )
    parser.add_argument(
        "--python-bin",
        default=os.environ.get("TENET_AUDIT_PYTHON_BIN"),
        help=(
            "Optional Python interpreter path for sandbox verification "
            "(defaults to target repo .venv/bin/python if present, else current Python)"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory to export verified .patch diffs, reproducers, and GHSA advisories",
    )
    parser.add_argument(
        "--sarif-out",
        default=None,
        help="Optional path to export GitHub Code Scanning SARIF 2.1.0 JSON",
    )
    parser.add_argument(
        "--pr-comment-out",
        default=None,
        help="Optional path to export GitHub PR review Markdown with 1-click patch suggestions",
    )
    parser.add_argument(
        "--fail-on",
        choices=("none", "verified", "candidate"),
        default="none",
        help="Exit with code 1 when findings match level (for CI gates)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable tenet.appsec.v1 JSON report to stdout",
    )
    parser.add_argument(
        "--all-sinks",
        action="store_true",
        help=(
            "Include local CLI/argparse scripts, benchmark dirs, and internal checkpoint helpers "
            "(disables default sniper entrypoint filter)"
        ),
    )
    return parser


def run_audit_cli(
    argv: Sequence[str],
    *,
    generator_fn: Callable[[str, int], str] | None = None,
) -> int:
    """Execute `tenet audit` and return standard exit code (0, 1, or 78)."""
    args = build_audit_parser().parse_args(list(argv))
    try:
        report = audit_repository(
            Path(args.path),
            scan_only=args.scan_only,
            api_base=args.api_base,
            model=args.model,
            api_key=args.api_key,
            candidates_per_sink=args.candidates,
            max_findings=args.max_findings,
            timeout_sec=args.timeout_sec,
            python_bin=args.python_bin,
            out_dir=args.out_dir,
            sarif_out=args.sarif_out,
            pr_comment_out=args.pr_comment_out,
            generator_fn=generator_fn,
            all_sinks=args.all_sinks,
        )
    except (FileNotFoundError, ValueError, OSError, ConnectionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EX_CONFIG

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        tel = report.get("telemetry") or {}
        print(
            f"target={report['target']}  mode={report['mode']}  "
            f"files={tel.get('files_scanned', 0)}  sinks={report['sink_count']}  "
            f"verified={report['verified_count']}  "
            f"pass@1={tel.get('pass_at_1_rate', 0.0):.2f}  "
            f"pass@k={tel.get('pass_at_k_rate', 0.0):.2f}  "
            f"bottleneck={tel.get('dominant_bottleneck', 'none')}"
        )
        for cand in report["sink_candidates"]:
            exposure_tag = "[entrypoint] " if cand.get("exposure") == "entrypoint" else ""
            print(
                f"  [sink] {exposure_tag}{cand['cwe_id']} ({cand['confidence']}) "
                f"{cand['rel_path']}:{cand['sink_line']} `{cand['function_name']}` "
                f"— {cand['summary']}"
            )
        for vf in report["verified_findings"]:
            print(
                f"  [VERIFIED] {vf['finding_id']} {vf['cwe_id']} in {vf['rel_path']} "
                f"(repo_tests_checked={vf['baseline_repo_tests_checked']}, regressions=0)"
            )
            print(vf["unified_diff"].rstrip())
        if args.scan_only and int(report.get("sink_count", 0)) > 0:
            print(
                "  [tip] Eliminate false positives (100% Paired-SAFE) & generate "
                "sandbox-verified pytest patches offline:"
            )
            print(
                f"        tenet audit {args.path} --api-base http://127.0.0.1:8080/v1  "
                "(Tenet AppSec Pro weights: https://tenet-lab.org/#pricing)"
            )

    if args.fail_on == "verified" and int(report["verified_count"]) > 0:
        return 1
    if args.fail_on == "candidate" and int(report["sink_count"]) > 0:
        return 1
    return 0
