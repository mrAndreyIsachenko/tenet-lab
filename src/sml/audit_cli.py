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
    parser.add_argument(
        "--node-bin",
        default=os.environ.get("TENET_AUDIT_NODE_BIN") or None,
        help="Optional Node.js binary for TypeScript sandbox verification",
    )
    parser.add_argument(
        "--diff",
        "--base-ref",
        dest="diff_base",
        default=os.environ.get("TENET_AUDIT_DIFF_BASE") or None,
        help="Git base ref (branch, tag, or SHA) limiting the audit to diff-touched lines",
    )
    parser.add_argument(
        "--pr",
        default=None,
        help="PR number (#123) or git commit/range for Gen-2 6-language context graph",
    )
    parser.add_argument(
        "--playbook",
        default=None,
        help="Path to TOML or JSON invariant playbook",
    )
    parser.add_argument(
        "--emit-graph",
        action="store_true",
        help=(
            "Attach Gen-2 6-language Diff+Callers+Siblings+Wire-DTO graph "
            "(tenet.audit_graph.v2) to report"
        ),
    )
    parser.add_argument(
        "--baseline",
        default=os.environ.get("TENET_AUDIT_BASELINE") or None,
        help="Path to a known-sinks baseline JSON file excluded from the audit",
    )
    parser.add_argument(
        "--write-baseline",
        nargs="?",
        const=".tenet-baseline.json",
        default=None,
        metavar="PATH",
        help=(
            "Write the scanned sink IDs to a baseline JSON file (defaults to "
            "<target>/.tenet-baseline.json when no explicit path is given)"
        ),
    )
    parser.add_argument(
        "--post-github-review",
        action="store_true",
        help="Post a GitHub PR review with inline 1-click patch suggestions",
    )
    parser.add_argument(
        "--github-repo",
        default=os.environ.get("GITHUB_REPOSITORY") or None,
        help="GitHub repo slug (owner/name) targeted by the PR review",
    )
    parser.add_argument(
        "--github-pr",
        type=int,
        default=None,
        help="GitHub PR number for the review (parsed from the environment when omitted)",
    )
    parser.add_argument(
        "--github-token",
        default=os.environ.get("GITHUB_TOKEN") or os.environ.get("TENET_GITHUB_TOKEN") or None,
        help="GitHub token used to post the PR review",
    )
    parser.add_argument(
        "--github-commit-sha",
        default=os.environ.get("TENET_GITHUB_COMMIT_SHA")
        or os.environ.get("GITHUB_HEAD_SHA")
        or None,
        help="Commit SHA anchoring the PR review comments",
    )
    parser.add_argument(
        "--github-api-url",
        default=os.environ.get("GITHUB_API_URL", "https://api.github.com"),
        help="GitHub API base URL (GitHub Enterprise compatible)",
    )
    parser.add_argument(
        "--os-sandbox",
        choices=("auto", "off", "require"),
        default=os.environ.get("TENET_AUDIT_OS_SANDBOX", "auto"),
        help="OS-level sandbox backend for verification (auto/off/require)",
    )
    parser.add_argument(
        "--require-os-sandbox",
        dest="os_sandbox",
        action="store_const",
        const="require",
        help="Require an OS-level sandbox backend (fail with EX_CONFIG otherwise)",
    )
    parser.add_argument(
        "--reattack",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable/disable blind post-RED->GREEN re-attack refutation gate with "
            "1-shot joint repair (default: on for live LLM audits)"
        ),
    )
    return parser


def _github_event_payload() -> dict:
    """Load the GitHub Actions event JSON payload when available."""
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        return {}
    try:
        with open(event_path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _github_pr_from_env() -> int | None:
    """Resolve the current PR number from GITHUB_REF or the event payload."""
    ref = os.environ.get("GITHUB_REF", "")
    parts = ref.split("/")
    if len(parts) >= 3 and parts[0] == "refs" and parts[1] == "pull" and parts[2].isdigit():
        return int(parts[2])
    pull = _github_event_payload().get("pull_request")
    if isinstance(pull, dict) and isinstance(pull.get("number"), int):
        return int(pull["number"])
    return None


def _github_commit_sha_from_env() -> str | None:
    """Resolve the head commit SHA from the GitHub Actions event payload."""
    pull = _github_event_payload().get("pull_request")
    if isinstance(pull, dict):
        head = pull.get("head")
        if isinstance(head, dict):
            sha = head.get("sha")
            if isinstance(sha, str) and sha:
                return sha
    return None


def run_audit_cli(
    argv: Sequence[str],
    *,
    generator_fn: Callable[[str, int], str] | None = None,
) -> int:
    """Execute `tenet audit` and return standard exit code (0, 1, or 78)."""
    args = build_audit_parser().parse_args(list(argv))

    write_baseline = args.write_baseline
    if write_baseline == ".tenet-baseline.json":
        target = Path(args.path)
        write_baseline = str((target if target.is_dir() else target.parent) / write_baseline)

    github_repo = args.github_repo
    github_pr = args.github_pr
    github_token = args.github_token
    if args.post_github_review:
        if github_pr is None:
            github_pr = _github_pr_from_env()
        if not (github_repo and github_pr and github_token):
            print(
                "Error: --post-github-review requires --github-repo, "
                "a PR number, and a GitHub token",
                file=sys.stderr,
            )
            return EX_CONFIG
    else:
        github_repo = github_pr = github_token = None
    github_commit_sha = args.github_commit_sha or _github_commit_sha_from_env()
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
            node_bin=args.node_bin,
            diff_base=args.diff_base,
            baseline_file=args.baseline,
            write_baseline_file=write_baseline,
            github_repo=github_repo,
            github_pr=github_pr,
            github_token=github_token,
            github_commit_sha=github_commit_sha,
            github_api_url=args.github_api_url,
            os_sandbox=args.os_sandbox,
            reattack=args.reattack,
        )
    except (
        FileNotFoundError,
        ValueError,
        OSError,
        ConnectionError,
        RuntimeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EX_CONFIG

    if args.emit_graph or args.pr or args.playbook or args.diff_base:
        from sml.appsec.context_graph import build_audit_context_graph

        try:
            graph = build_audit_context_graph(
                Path(args.path),
                diff_base=args.diff_base,
                pr_spec=args.pr,
                playbook_path=args.playbook,
                github_repo=args.github_repo,
                github_token=args.github_token,
                github_api_url=args.github_api_url,
            )
        except (ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return EX_CONFIG
        report["context_graph"] = graph
        if args.playbook:
            playbook = graph.get("playbook") if isinstance(graph, dict) else None
            out_of_scope = playbook.get("out_of_scope") if isinstance(playbook, dict) else None
            if out_of_scope:
                substrings = [str(item) for item in out_of_scope]
                report["sink_candidates"] = [
                    cand
                    for cand in report.get("sink_candidates", [])
                    if not any(sub in str(cand.get("rel_path", "")) for sub in substrings)
                ]
                report["sink_count"] = len(report["sink_candidates"])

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
                "(Open SecGym v4 adapters: https://huggingface.co/tenet-lab)"
            )

    if args.fail_on == "verified" and int(report["verified_count"]) > 0:
        return 1
    if args.fail_on == "candidate" and int(report["sink_count"]) > 0:
        return 1
    return 0
