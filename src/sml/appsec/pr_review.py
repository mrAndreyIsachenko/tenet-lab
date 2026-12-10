"""GitHub pull-request diff scoping and inline review publishing for `tenet audit`."""

from __future__ import annotations

import json
import re
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .scanner import SinkCandidate

BASELINE_SCHEMA_VERSION = "tenet.baseline.v1"

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_FILE_RE = re.compile(r"^\+\+\+ b/(.+)$")


def parse_git_diff_changed_lines(repo_root: Path, diff_base: str) -> dict[str, set[int]]:
    """Return ``{rel_path: added/modified line numbers}`` for a git diff base."""
    root = Path(repo_root)
    argv = ["git", "diff", "--unified=0", diff_base, "--"]
    proc = subprocess.run(argv, cwd=str(root), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        fallback = ["git", "diff", "--unified=0", f"{diff_base}...HEAD", "--"]
        proc = subprocess.run(fallback, cwd=str(root), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        message = (proc.stderr or proc.stdout or "git diff failed").strip()
        raise ValueError(f"git diff failed: {message[:300]}")

    changed: dict[str, set[int]] = {}
    current: str | None = None
    for line in proc.stdout.splitlines():
        file_match = _FILE_RE.match(line)
        if file_match:
            current = file_match.group(1)
            changed.setdefault(current, set())
            continue
        if line.startswith("+++ ") and current is None:
            continue
        hunk = _HUNK_RE.match(line)
        if hunk and current is not None:
            start = int(hunk.group(1))
            count = int(hunk.group(2)) if hunk.group(2) is not None else 1
            if count == 0:
                changed[current].add(max(1, start))
            else:
                changed[current].update(range(start, start + count))
    return {path: lines for path, lines in changed.items() if lines or path}


def load_audit_baseline(baseline_path: str | Path | None) -> set[str]:
    """Load ignored candidate ids from a deterministic baseline JSON file."""
    if baseline_path is None:
        return set()
    path = Path(baseline_path)
    if not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    ids = data.get("ignored_candidate_ids") if isinstance(data, dict) else None
    if not isinstance(ids, list):
        return set()
    return {str(item) for item in ids if str(item).strip()}


def write_audit_baseline(baseline_path: str | Path, sinks: list[SinkCandidate]) -> Path:
    """Write sorted candidate ids so future audits ignore them."""
    path = Path(baseline_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "ignored_candidate_ids": sorted({sink.candidate_id for sink in sinks}),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def filter_sinks_for_diff_and_baseline(
    sinks: list[SinkCandidate],
    *,
    changed_lines: dict[str, set[int]] | None = None,
    baseline_ids: set[str] | None = None,
) -> list[SinkCandidate]:
    """Drop baseline ids and keep only sinks touching changed PR hunks."""
    baseline = baseline_ids or set()
    kept: list[SinkCandidate] = []
    for sink in sinks:
        if sink.candidate_id in baseline:
            continue
        if changed_lines is None:
            kept.append(sink)
            continue
        touched = changed_lines.get(sink.rel_path)
        if not touched:
            continue
        span = range(sink.start_line, sink.end_line + 1)
        if sink.sink_line in touched or any(line in touched for line in span):
            kept.append(sink)

    if changed_lines is None:
        return kept

    def direct_hit(sink: SinkCandidate) -> int:
        return 0 if sink.sink_line in changed_lines.get(sink.rel_path, set()) else 1

    return sorted(kept, key=lambda sink: (direct_hit(sink), sink.rel_path, sink.start_line))


def _finding_bullet(finding: dict[str, Any]) -> str:
    cwe = finding.get("cwe_id", "CWE")
    path = finding.get("rel_path", "")
    fn = finding.get("function_name", "")
    return f"- **{cwe}** in `{path}` (`{fn}`)"


def _inline_body(finding: dict[str, Any], replacement: str) -> str:
    repro = str(finding.get("reproducer_test", "")).strip()
    cwe = finding.get("cwe_id", "CWE")
    fn = finding.get("function_name", "")
    parts = [
        f"Tenet audit: verified **{cwe}** in `{fn}` (sandbox RED before, GREEN after).",
        "",
        "```suggestion",
        replacement,
        "```",
    ]
    fence = "python" if str(finding.get("rel_path", "")).endswith(".py") else "typescript"
    if repro:
        parts.extend(
            [
                "",
                "<details><summary>Reproducer test</summary>",
                "",
                f"```{fence}",
                repro,
                "```",
                "",
                "</details>",
            ]
        )
    return "\n".join(parts)


def build_github_pr_review_payload(
    report: dict[str, Any],
    *,
    commit_id: str | None = None,
    changed_lines: dict[str, set[int]] | None = None,
    suggestion_extractor: Callable[[str], tuple[int, int, str] | None],
) -> dict[str, Any]:
    """Build a GitHub Pull Request Review payload with inline suggestions."""
    findings = list(report.get("verified_findings") or report.get("findings") or [])
    summary_lines = [
        "## Tenet audit findings",
        "",
        f"Verified findings: **{len(findings)}**",
        "",
    ]
    if findings:
        summary_lines.extend(_finding_bullet(finding) for finding in findings)
        summary_lines.append("")
    summary_md = "\n".join(summary_lines).rstrip() + "\n"

    comments: list[dict[str, Any]] = []
    for finding in findings:
        rel_path = str(finding.get("rel_path", ""))
        if not rel_path:
            continue
        if changed_lines is not None and rel_path not in changed_lines:
            continue
        suggestion = suggestion_extractor(str(finding.get("unified_diff", "")))
        if suggestion is None:
            continue
        line_start, line_end, replacement = suggestion
        touched = changed_lines.get(rel_path) if changed_lines is not None else None
        if touched is not None:
            span = range(line_start, line_end + 1)
            if not any(line in touched for line in span):
                continue
        comment: dict[str, Any] = {
            "path": rel_path,
            "side": "RIGHT",
            "line": line_end,
            "body": _inline_body(finding, replacement),
        }
        if line_start < line_end:
            comment["start_line"] = line_start
            comment["start_side"] = "RIGHT"
        comments.append(comment)

    payload: dict[str, Any] = {"event": "COMMENT", "body": summary_md, "comments": comments}
    if commit_id:
        payload["commit_id"] = commit_id
    return payload


def post_github_pr_review(
    *,
    repo_slug: str,
    pr_number: int,
    token: str,
    payload: dict[str, Any],
    api_url: str = "https://api.github.com",
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    """POST a PR review, retrying body-only when GitHub rejects inline ranges (422)."""
    url = f"{api_url.rstrip('/')}/repos/{repo_slug}/pulls/{int(pr_number)}/reviews"

    def _send(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_sec) as response:
                raw = response.read().decode("utf-8", "replace")
                status = response.status
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            status = exc.code
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            parsed = {"message": raw}
        return status, parsed if isinstance(parsed, dict) else {"data": parsed}

    status, parsed = _send(payload)
    if status == 422 and payload.get("comments"):
        retry = dict(payload)
        retry["comments"] = []
        retry["body"] = str(payload.get("body", "")) + "\n"
        status, parsed = _send(retry)
    if status >= 400:
        message = parsed.get("message", "github review request failed")
        raise RuntimeError(f"github_review_http_{status}:{message}")
    return parsed
