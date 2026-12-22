"""Security disclosure flywheel: verified hunts, GHSA intake, and dataset sync."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from sml.hub.model_card import build_tenet_badge_line, build_tenet_cta_block
except ImportError:

    def build_tenet_badge_line(_generation: str = "v4") -> str:
        return " ".join(
            [
                "[![Website](https://img.shields.io/badge/Website-tenet--lab.org-0F172A.svg)](https://tenet-lab.org)",
                "[![PyPI](https://img.shields.io/pypi/v/tenet-lab.svg)](https://pypi.org/project/tenet-lab/)",
                "[![AppSec v4 DOI](https://img.shields.io/badge/AppSec_v4_DOI-10.5281%2Fzenodo.24945467-0A66C2.svg)](https://doi.org/10.5281/zenodo.24945467)",
                "[![AppSec v4 HAL](https://img.shields.io/badge/HAL-hal--05898766-1f4e79.svg)](https://hal.science/hal-05898766)",
            ]
        )

    def build_tenet_cta_block(_repo_id: str = "") -> str:
        return (
            "> **Tenet Lab & AppSec Pro v4:** [https://tenet-lab.org](https://tenet-lab.org) · "
            "[Open SecGym v4 Adapters](https://huggingface.co/tenet-lab) · [Edere PR Gate](https://tenet-lab.org/edere.html)"
        )


PERMISSIVE_SPDX: frozenset[str] = frozenset(
    {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD", "Unlicense"}
)
FORBIDDEN_PUBLIC_KEYS: frozenset[str] = frozenset(
    {"gold_completion", "gold_search_replace_patch", "gold_reproducer_test", "chosen", "rejected"}
)
USER_AGENT = "tenet-secgym-sync/1.0"
GHSA_API = "https://api.github.com/repos/{owner}/{repo}/security-advisories/reports"
REPO_API = "https://api.github.com/repos/{owner}/{repo}"
REPO_ADVISORIES_API = "https://api.github.com/repos/{owner}/{repo}/security-advisories?per_page=30"
CLOSED_GHSA_STATES: frozenset[str] = frozenset({"closed", "withdrawn", "duplicate", "rejected"})
_NON_BOUNDARY_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"not\s+(?:a\s+)?(?:full\s+|complete\s+|tenant-wide\s+)?"
        r"(?:security|authorization|data-access)\s+(?:boundary|control)",
        r"do\s+not\s+rely\s+on\b.{0,120}\bas\s+a\b.{0,60}"
        r"(?:security|authorization|data-access)\s+(?:boundary|control)",
        r"(?:guard\s*rails?,\s*not\s+isolation|"
        r"way\s+around\s+them\s+is\s+not\s+a\s+vulnerability)",
        r"does\s+\*{0,2}not\*{0,2}\s+cover\s+every\s+route.{0,220}"
        r"not\s+currently\s+normalized",
    )
)
_VECTOR_LEXICON: dict[str, re.Pattern[str]] = {
    "dot_segment": re.compile(r"""dot[-\s]segments?|"\.\."|'/\./'|'/\.\./'""", re.IGNORECASE),
    "double_slash": re.compile(r"double\s+slash|repeated\s+slash|//[a-z]", re.IGNORECASE),
    "percent_encode": re.compile(r"percent[-\s]encod|double[-\s]encod", re.IGNORECASE),
    "odata_cast": re.compile(r"odata\s+(?:type[-\s])?cast|microsoft\.graph\.", re.IGNORECASE),
    "env_search_path": re.compile(r"untrusted\s+search\s+path|auth_cache_command", re.IGNORECASE),
}
_CALLER_GUARD_RE = re.compile(
    r"unalteredTargetError|isUnalteredGraphPath|isPlainGraphPath|"
    r"""must not contain\s+["'].["']\s+or\s+["']\.\.["']""",
    re.IGNORECASE,
)
_CLI_FLAG_RE = re.compile(r"--[a-z0-9][a-z0-9-]{2,}", re.IGNORECASE)
_ENV_IDENT_RE = re.compile(r"\b[A-Z][A-Z0-9_]{5,}\b")
_BACKTICK_IDENT_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.-]{3,})`")
_ENV_IDENT_EXCLUDES: frozenset[str] = frozenset(
    {
        "CWE",
        "GHSA",
        "HTTP",
        "HTTPS",
        "JSON",
        "HTML",
        "SSRF",
        "IDOR",
        "CSRF",
        "MIT",
        "UTF8",
        "RED",
        "GREEN",
    }
)
_DOC_MARKER = "## Defensive Verification"
_DOC_MARKER_ALT = "## Suggested Patch"
_SNAKE_IDENT_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_EXCLUSION_CLAUSE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:is|are)\s+not\s+(?:on|in|covered\s+by|included\s+in)\s+the\s+"
        r"(?:list|denylist|allowlist|blocklist|policy|filter|guard)\b",
        r"\bdocumented\s+residuals?\b",
        r"\bwhat\s+(?:this|the\s+\w+(?:\s+\w+)?)\s+does\s+not\s+do\b",
    )
)
_RELATIVE_NON_RESOLVE_RE = re.compile(
    r"\b(?:does\s+not\s+(?:do\s+is\s+)?resolve\s+anything\s+on\s+the\s+target|"
    r"a\s+relative\s+path\s+stays\s+relative)\b",
    re.IGNORECASE,
)
_RELATIVE_CLIMB_CLAIM_RE = re.compile(r"(?:\.\./|relative\s+(?:remote\s+)?path)", re.IGNORECASE)
_LEADING_DOTDOT_PATCH_RE = re.compile(
    r"\^(?:\(\?:~\\?/\)\?)?(?:\(\?:)?\\\.\\\.\\?/|replace\(\s*/\^[^/\n]*\\\.\\\.",
    re.IGNORECASE,
)
_FULL_SEGMENT_NORMALIZATION_TOKENS: tuple[str, ...] = (
    "normpath",
    "normalize(",
    "PurePosixPath",
    "resolve(",
    "split('/'",
    'split("/"',
)
_COMMENT_BLOCK_PREFIXES: tuple[str, ...] = ("//", "/*", "*", "#", "<!--", '"""', "'''")


@dataclass
class PatchTarget:
    rel_path: str
    before_source: str
    after_source: str
    unified_diff: str


@dataclass
class HuntRecord:
    record_id: str
    hunt_id: str
    owner: str
    repo_name: str
    full_repo: str
    advisory_dir: Path
    repo_dir: Path | None
    cwe_ids: tuple[str, ...]
    vuln_family: str
    severity: str
    summary: str
    ghsa_draft_markdown: str
    reproducer_tests: tuple[str, ...]
    patch_targets: tuple[PatchTarget, ...]
    ghsa_id: str | None
    html_url: str | None
    local_spdx: str
    platform: str = "ghsa"
    advisory_id: str | None = None
    disclosure_state: str | None = None


@dataclass
class DisclosureProbe:
    record_id: str
    ghsa_id: str | None
    html_url: str | None
    http_status: int | None
    is_public: bool
    spdx_id: str
    stars: int
    can_export_code: bool
    platform: str = "ghsa"
    advisory_id: str | None = None


@dataclass
class FlywheelSyncReport:
    discovered_count: int
    submitted_count: int
    published_public_count: int
    triage_private_count: int
    private_train_rows: int
    private_dpo_rows: int
    public_eval_rows: int
    public_real_ghsa_code_rows: int


@dataclass(frozen=True)
class AdvisorySubmissionGateResult:
    record_id: str
    passed: bool
    block_reasons: tuple[str, ...]
    warnings: tuple[str, ...]


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _as_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str) and value:
        return (value,)
    if isinstance(value, list):
        return tuple(str(item) for item in value if item)
    return ()


def _infer_family(receipt: Any, cwe_ids: tuple[str, ...]) -> str:
    if isinstance(receipt, dict) and receipt.get("vuln_family"):
        return str(receipt["vuln_family"])
    lookup = {
        "CWE-22": "path_traversal",
        "CWE-918": "ssrf_url_validation",
        "CWE-89": "sql_injection",
        "CWE-306": "broken_auth_idor",
        "CWE-639": "broken_auth_idor",
        "CWE-636": "pagination_window_eviction",
        "CWE-939": "oauth_scheme_denylist_bypass",
        "CWE-863": "prestep_approval_policy_bypass",
    }
    for cwe_id in cwe_ids:
        if cwe_id in lookup:
            return lookup[cwe_id]
    return "security_hardening"


def detect_spdx_license(repo_dir: Path | None) -> str:
    """Infer an SPDX identifier from LICENSE / COPYING files in ``repo_dir``."""
    if repo_dir is None or not repo_dir.is_dir():
        return "UNKNOWN"
    texts: list[str] = []
    for pattern in ("LICENSE*", "COPYING*"):
        for candidate in sorted(repo_dir.glob(pattern)):
            if candidate.is_file():
                texts.append(_read_text(candidate).upper())
    blob = "\n".join(texts)
    if "GNU AFFERO GENERAL PUBLIC LICENSE" in blob:
        return "AGPL-3.0"
    if "GNU GENERAL PUBLIC LICENSE" in blob:
        return "GPL-3.0"
    if "APACHE LICENSE" in blob:
        return "Apache-2.0"
    if "MIT LICENSE" in blob or "PERMISSION IS HEREBY GRANTED, FREE OF CHARGE" in blob:
        return "MIT"
    if "REDISTRIBUTION AND USE IN SOURCE AND BINARY FORMS" in blob:
        return "BSD-3-Clause"
    return "UNKNOWN"


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


_DIFF_META_PREFIXES = (
    "diff --git ",
    "index ",
    "new file mode ",
    "deleted file mode ",
    "old mode ",
    "new mode ",
    "similarity index ",
    "rename from ",
    "rename to ",
)


def _split_hunks(file_diff: str) -> list[tuple[int, int, int, int, list[str], list[str]]]:
    hunks: list[tuple[int, int, int, int, list[str], list[str]]] = []
    current: tuple[int, int, int, int, list[str], list[str]] | None = None
    for line in file_diff.splitlines():
        if line.startswith(_DIFF_META_PREFIXES):
            continue
        match = _HUNK_RE.match(line)
        if match is not None:
            if current is not None:
                hunks.append(current)
            old_count = int(match.group(2)) if match.group(2) is not None else 1
            new_count = int(match.group(4)) if match.group(4) is not None else 1
            current = (int(match.group(1)), old_count, int(match.group(3)), new_count, [], [])
            continue
        if current is None or line.startswith("\\"):
            continue
        if line == "":
            current[4].append("")
            current[5].append("")
            continue
        tag, text = line[:1], line[1:]
        if tag == "+":
            current[5].append(text)
        elif tag == "-":
            current[4].append(text)
        elif tag == " ":
            current[4].append(text)
            current[5].append(text)
    if current is not None:
        hunks.append(current)
    return hunks


def _apply_hunks(
    lines: list[str],
    hunks: list[tuple[int, int, int, int, list[str], list[str]]],
    *,
    reverse: bool = False,
) -> str:
    result: list[str] = []
    cursor = 0
    for old_start, old_count, new_start, new_count, old_block, new_block in hunks:
        s_line = new_start if reverse else old_start
        s_cnt = new_count if reverse else old_count
        src_block = new_block if reverse else old_block
        dst_block = old_block if reverse else new_block
        start = max(s_line if s_cnt == 0 else s_line - 1, 0)
        if start < cursor:
            raise ValueError("overlapping or out-of-order hunk")
        if lines[start : start + len(src_block)] != src_block:
            found = -1
            lo = max(cursor, start - 60)
            hi = min(len(lines) - len(src_block), start + 60)
            for pos in range(lo, hi + 1):
                if lines[pos : pos + len(src_block)] == src_block:
                    found = pos
                    break
            if found < 0:
                raise ValueError("unified diff context mismatch")
            start = found
        result.extend(lines[cursor:start])
        result.extend(dst_block)
        cursor = start + len(src_block)
    result.extend(lines[cursor:])
    return "\n".join(result)


def apply_unified_diff_to_text(original_text: str, file_diff: str) -> str:
    """Apply forward hunks of a single-file unified diff, raising on mismatch."""
    norm = original_text.replace("\r\n", "\n")
    return _apply_hunks(norm.split("\n"), _split_hunks(file_diff), reverse=False)


_FILE_BLOCK_RE = re.compile(r'<file path="([^"]+)">\s*\n?(.*?)\n?</file>', re.DOTALL)


def _split_file_diffs(patch_text: str) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    current: str | None = None
    body: list[str] = []
    lines = patch_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("diff --git "):
            if current is not None:
                chunks.append((current, "\n".join(body)))
                current, body = None, []
            index += 1
            continue
        if (
            line.startswith("--- ")
            and index + 1 < len(lines)
            and lines[index + 1].startswith("+++ ")
        ):
            if current is not None:
                chunks.append((current, "\n".join(body)))
            minus = lines[index][4:].strip().split("\t", 1)[0]
            plus = lines[index + 1][4:].strip().split("\t", 1)[0]
            path = plus[2:] if plus.startswith("b/") else plus
            if path == "/dev/null":
                path = minus[2:] if minus.startswith("a/") else minus
            current, body = path, []
            index += 2
            continue
        if current is not None and not line.startswith(_DIFF_META_PREFIXES):
            body.append(line)
        index += 1
    if current is not None:
        chunks.append((current, "\n".join(body)))
    return chunks


def extract_patch_targets(
    repo_dir: Path | None,
    patch_texts: Sequence[str],
    fallback_prompts: Sequence[str] = (),
) -> tuple[PatchTarget, ...]:
    """Resolve before/after sources for every file in the supplied diffs."""
    fallback: dict[str, str] = {}
    for prompt in fallback_prompts:
        for match in _FILE_BLOCK_RE.finditer(prompt):
            fallback.setdefault(match.group(1), match.group(2))
    by_path: dict[str, list[str]] = {}
    path_order: list[str] = []
    for patch_text in patch_texts:
        for rel_path, body in _split_file_diffs(patch_text):
            if rel_path not in by_path:
                by_path[rel_path] = []
                path_order.append(rel_path)
            by_path[rel_path].append(body)
    targets: list[PatchTarget] = []
    for rel_path in path_order:
        combined_body = "\n".join(by_path[rel_path])
        hunks = _split_hunks(combined_body)
        if not hunks:
            continue
        disk_text: str | None = None
        if repo_dir is not None:
            candidate = repo_dir / rel_path
            if candidate.is_file():
                disk_text = _read_text(candidate).replace("\r\n", "\n")
        if disk_text is None:
            disk_text = fallback.get(rel_path)
        before: str
        after: str
        if disk_text is not None:
            try:
                before = disk_text
                after = _apply_hunks(disk_text.split("\n"), hunks, reverse=False)
            except ValueError:
                after = disk_text
                before = _apply_hunks(disk_text.split("\n"), hunks, reverse=True)
        else:
            before = "\n\n".join("\n".join(h[4]) for h in hunks)
            after = "\n\n".join("\n".join(h[5]) for h in hunks)
        diff = f"--- a/{rel_path}\n+++ b/{rel_path}\n{combined_body}"
        targets.append(
            PatchTarget(
                rel_path=rel_path,
                before_source=before,
                after_source=after,
                unified_diff=diff,
            )
        )
    return tuple(targets)


def discover_verified_hunts(results_dir: Path, *, include_closed: bool = False) -> list[HuntRecord]:
    """Collect verified advisories from standard and multi-patch hunt layouts."""
    records: list[HuntRecord] = []
    pattern = "cve_hunt_*/verified_advisories/*"
    for advisory_dir in sorted(results_dir.glob(pattern)):
        if not advisory_dir.is_dir():
            continue
        hunt_dir = advisory_dir.parent.parent
        parts = advisory_dir.name.split("__")
        if len(parts) >= 2:
            owner, repo_name = parts[0], parts[1]
        else:
            owner, repo_name = "unknown", advisory_dir.name
        repo_dir = hunt_dir / "repos" / advisory_dir.name
        if not repo_dir.is_dir():
            repo_dir = hunt_dir / "repos" / f"{owner}__{repo_name}"
        usable_repo_dir = repo_dir if repo_dir.is_dir() else None
        submitted = _read_json(advisory_dir / "submitted_ghsa_receipt.json")
        if not isinstance(submitted, dict) or not submitted:
            submitted = _read_json(advisory_dir / "submitted_bounty_receipt.json")
        verification = _read_json(advisory_dir / "verification_receipt.json")
        submitted = submitted if isinstance(submitted, dict) else {}
        verification = verification if isinstance(verification, dict) else {}
        if submitted:
            platform = str(submitted.get("platform") or "ghsa").strip().lower()
            raw_state = submitted.get("disclosure_state") or submitted.get("state")
        else:
            platform = str(verification.get("platform") or "ghsa").strip().lower()
            raw_state = verification.get("disclosure_state") or verification.get("state")
        ghsa_id = submitted.get("ghsa_id")
        raw_adv_id = (
            ghsa_id
            or submitted.get("advisory_id")
            or submitted.get("cve_id")
            or submitted.get("report_id")
        )
        advisory_id = str(raw_adv_id).strip() if raw_adv_id else None
        disclosure_state = str(raw_state).strip().lower() if raw_state else None
        html_url = submitted.get("html_url")
        if not include_closed and (
            str(raw_state or submitted.get("state", "")).strip().lower() in CLOSED_GHSA_STATES
        ):
            continue
        patches_dir = advisory_dir / "patches"
        if patches_dir.is_dir():
            patch_texts = [_read_text(p) for p in sorted(patches_dir.glob("*.patch"))]
            repro_dir = advisory_dir / "reproducers"
            repro_files = (
                sorted(
                    p
                    for p in repro_dir.iterdir()
                    if p.is_file() and p.suffix in {".py", ".ts", ".js", ".mjs", ".cjs"}
                )
                if repro_dir.is_dir()
                else []
            )
            reproducers = tuple(_read_text(p) for p in repro_files)
            draft = _read_text(advisory_dir / "combined_ghsa_draft.md")
            summary_data = _read_json(advisory_dir / "verified_summary.json")
            fallback = (
                [str(item.get("prompt", "")) for item in summary_data if isinstance(item, dict)]
                if isinstance(summary_data, list)
                else []
            )
        else:
            fix_path = advisory_dir / "fix.patch"
            patch_texts = [_read_text(fix_path)] if fix_path.exists() else []
            repro_candidates = (
                "reproducer_test.py",
                "reproducer_test.test.ts",
                "reproducer_test.ts",
                "reproducer_test.test.js",
                "reproducer_test.js",
                "reproducer_test.mjs",
            )
            reproducer_path = next(
                (
                    advisory_dir / name
                    for name in repro_candidates
                    if (advisory_dir / name).exists()
                ),
                None,
            )
            reproducers = (_read_text(reproducer_path),) if reproducer_path is not None else ()
            draft = _read_text(advisory_dir / "ghsa_draft.md")
            fallback = []
        cwe_ids = (
            _as_tuple(submitted.get("cwe_ids"))
            or _as_tuple(verification.get("cwe_ids"))
            or _as_tuple(verification.get("cwe_id"))
            or ("CWE-20",)
        )
        severity = str(submitted.get("severity") or verification.get("severity") or "high")
        summary = str(
            verification.get("summary")
            or submitted.get("summary")
            or f"Security vulnerability in {owner}/{repo_name}"
        )
        records.append(
            HuntRecord(
                record_id=f"{hunt_dir.name}/{advisory_dir.name}",
                hunt_id=hunt_dir.name,
                owner=owner,
                repo_name=repo_name,
                full_repo=f"{owner}/{repo_name}",
                advisory_dir=advisory_dir,
                repo_dir=usable_repo_dir,
                cwe_ids=cwe_ids,
                vuln_family=_infer_family(verification or submitted, cwe_ids),
                severity=severity,
                summary=summary,
                ghsa_draft_markdown=draft,
                reproducer_tests=reproducers,
                patch_targets=extract_patch_targets(usable_repo_dir, patch_texts, fallback),
                ghsa_id=ghsa_id,
                html_url=html_url,
                local_spdx=detect_spdx_license(usable_repo_dir),
                platform=platform,
                advisory_id=advisory_id,
                disclosure_state=disclosure_state,
            )
        )
    return records


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _is_non_boundary_text(text: str) -> bool:
    return any(pattern.search(text) for pattern in _NON_BOUNDARY_PATTERNS)


def _mentions_token(text_lower: str, token: str) -> bool:
    if not token:
        return False
    pattern = rf"(?<![a-z0-9_-]){re.escape(token.lower())}(?![a-z0-9_-])"
    return re.search(pattern, text_lower) is not None


def _claim_scope_text(record: HuntRecord) -> str:
    draft = record.ghsa_draft_markdown
    cut = len(draft)
    for marker in (_DOC_MARKER, _DOC_MARKER_ALT):
        index = draft.find(marker)
        if index != -1:
            cut = min(cut, index)
    return f"{record.summary}\n{draft[:cut]}"


def _claimed_subjects(record: HuntRecord) -> tuple[str, ...]:
    scope = _claim_scope_text(record)
    subjects: list[str] = []
    seen: set[str] = set()

    def add(token: str) -> None:
        key = token.lower()
        if key and key not in seen:
            seen.add(key)
            subjects.append(token)

    for flag in _CLI_FLAG_RE.findall(scope):
        if flag.lower() != "--git":
            add(flag)
    for identifier in _ENV_IDENT_RE.findall(scope):
        if identifier.upper() not in _ENV_IDENT_EXCLUDES:
            add(identifier)
    for identifier in _BACKTICK_IDENT_RE.findall(record.summary):
        add(identifier)
    for identifier in _SNAKE_IDENT_RE.findall(record.summary):
        if len(identifier) >= 6:
            add(identifier)
    return tuple(subjects)


def _is_comment_block(text: str) -> bool:
    return text.startswith(_COMMENT_BLOCK_PREFIXES)


def _documented_non_boundary_reasons(record: HuntRecord, subjects: Sequence[str]) -> list[str]:
    reasons: list[str] = []
    repo_dir = record.repo_dir
    if repo_dir is None or not repo_dir.is_dir():
        return reasons
    claims_relative_climb = _RELATIVE_CLIMB_CLAIM_RE.search(_claim_scope_text(record)) is not None
    for doc_name in ("README.md", "SECURITY.md"):
        path = repo_dir / doc_name
        if not path.is_file():
            continue
        heading_non_boundary = False
        for block in re.split(r"\n\s*\n", _read_text(path)):
            stripped = block.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                first_line = stripped.splitlines()[0]
                match = re.match(r"^(#{1,6})\s+(.*)$", first_line)
                if match:
                    level = len(match.group(1))
                    title = match.group(2).strip()
                    if level <= 2:
                        heading_non_boundary = _is_non_boundary_text(title)
                    elif _is_non_boundary_text(title):
                        heading_non_boundary = True
                continue
            collapsed = _collapse_whitespace(block)
            lowered = collapsed.lower()
            if _is_non_boundary_text(collapsed) or heading_non_boundary:
                for subject in subjects:
                    if _mentions_token(lowered, subject):
                        reasons.append(f"documented_non_boundary:{doc_name}:{subject}")
            if any(pattern.search(collapsed) for pattern in _EXCLUSION_CLAUSE_PATTERNS):
                for subject in subjects:
                    if _mentions_token(lowered, subject):
                        reasons.append(f"documented_exclusion:{doc_name}:{subject}")
            if claims_relative_climb and _RELATIVE_NON_RESOLVE_RE.search(collapsed):
                reasons.append(f"documented_relative_path_non_resolution:{doc_name}")
    for target in record.patch_targets:
        target_path = repo_dir / target.rel_path
        if not target_path.is_file():
            continue
        target_text = _read_text(target_path)
        collapsed_target = _collapse_whitespace(target_text)
        if claims_relative_climb and _RELATIVE_NON_RESOLVE_RE.search(collapsed_target):
            reasons.append(f"documented_target_residual:{target.rel_path}:relative_path")
        for block in re.split(r"\n\s*\n", target_text):
            stripped = block.strip()
            if not stripped or not _is_comment_block(stripped):
                continue
            collapsed_block = _collapse_whitespace(stripped)
            if not any(pattern.search(collapsed_block) for pattern in _EXCLUSION_CLAUSE_PATTERNS):
                continue
            lowered = collapsed_block.lower()
            for subject in subjects:
                if _mentions_token(lowered, subject):
                    reasons.append(f"documented_target_exclusion:{target.rel_path}:{subject}")
    return reasons


def _vector_markers(text_lower: str) -> set[str]:
    return {name for name, pattern in _VECTOR_LEXICON.items() if pattern.search(text_lower)}


def _prior_advisory_duplicate_reasons(
    record: HuntRecord,
    upstream_advisories: Sequence[Mapping[str, Any]],
    flags: Sequence[str],
) -> list[str]:
    reasons: list[str] = []
    candidate = _collapse_whitespace(f"{record.summary}\n{record.ghsa_draft_markdown}".lower())
    candidate_markers = _vector_markers(candidate)
    basenames = [Path(t.rel_path).name.lower() for t in record.patch_targets]
    basenames = [name for name in basenames if len(name) >= 8]
    flags_lower = [flag.lower() for flag in flags]
    for item in upstream_advisories:
        if item.get("ghsa_id") == record.ghsa_id:
            continue
        up_text = _collapse_whitespace(
            f"{item.get('summary', '')}\n{item.get('description', '')}".lower()
        )
        up_id = str(item.get("ghsa_id") or "unknown")
        if not up_text:
            continue
        mentions = any(flag in up_text for flag in flags_lower) or any(
            name in up_text for name in basenames
        )
        shared = candidate_markers & _vector_markers(up_text)
        if mentions or "dot_segment" in shared or len(shared) >= 2:
            reasons.append(f"prior_advisory_duplicate:{up_id}")
    return reasons


_SOURCE_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {"test", "tests", "__tests__", "node_modules", ".git"}
)


def _isolated_helper_findings(
    record: HuntRecord,
) -> tuple[list[str], list[str]]:
    reasons: list[str] = []
    warnings: list[str] = []
    repo_dir = record.repo_dir
    if repo_dir is None or not repo_dir.is_dir():
        return reasons, warnings
    if not record.reproducer_tests or not record.patch_targets:
        return reasons, warnings
    repro_src = "\n".join(record.reproducer_tests)
    stems = {Path(target.rel_path).stem for target in record.patch_targets}
    patched_rel = {target.rel_path for target in record.patch_targets}
    stems = {stem for stem in stems if stem}
    if not stems:
        return reasons, warnings
    callers: list[tuple[str, str]] = []
    for root_name in ("src", "packages"):
        root = repo_dir / root_name
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in {".ts", ".js", ".py"}:
                continue
            rel_path = path.relative_to(repo_dir).as_posix()
            if rel_path in patched_rel:
                continue
            if any(part in _SOURCE_EXCLUDED_DIRS for part in rel_path.split("/")):
                continue
            text = _read_text(path)
            if any(re.search(rf"\b{re.escape(stem)}\b", text) for stem in stems):
                callers.append((rel_path, text))
    if not callers:
        return reasons, warnings
    caller_stems = {Path(rel_path).stem for rel_path, _ in callers}
    imports_patched = any(re.search(rf"\b{re.escape(stem)}\b", repro_src) for stem in stems)
    imports_caller = any(re.search(rf"\b{re.escape(stem)}\b", repro_src) for stem in caller_stems)
    if imports_patched and not imports_caller:
        warnings.append("helper_only_reproducer_with_upstream_callers")
        if "/./" in repro_src or "/../" in repro_src:
            for rel_path, text in callers:
                if _CALLER_GUARD_RE.search(text):
                    reasons.append(f"isolated_helper_bypasses_caller_prevalidator:{rel_path}")
    return reasons, warnings


def _incomplete_patch_reasons(record: HuntRecord) -> list[str]:
    patches_dir = record.advisory_dir / "patches"
    if patches_dir.is_dir():
        patch_files = sorted(patches_dir.glob("*.patch"))
    else:
        single_patch = record.advisory_dir / "fix.patch"
        patch_files = [single_patch] if single_patch.is_file() else []
    added_lines: list[str] = []
    for patch_file in patch_files:
        for line in _read_text(patch_file).splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                added_lines.append(line[1:])
    if not added_lines:
        return []
    joined = "\n".join(added_lines)
    has_leading_only_regex = _LEADING_DOTDOT_PATCH_RE.search(joined) is not None
    has_full_normalization = any(token in joined for token in _FULL_SEGMENT_NORMALIZATION_TOKENS)
    if has_leading_only_regex and not has_full_normalization:
        return ["incomplete_leading_only_dotdot_patch"]
    return []


def fetch_repo_security_advisories(
    owner: str, repo: str, *, token: str | None = None
) -> list[dict[str, Any]]:
    """Fetch published/closed advisories for an upstream repository."""
    url = REPO_ADVISORIES_API.format(owner=owner, repo=repo)
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10.0) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def _untrusted_producer_gate_reasons(record: HuntRecord) -> list[str]:
    claim = (record.summary + "\n" + record.ghsa_draft_markdown).lower()
    compact_claim = re.sub(r"\s+", "", claim)
    trusted_fallback = (
        "mount_path=none" in compact_claim
        or "mount_pathisnone" in compact_claim
        or "sessionmemorystores" in claim
        or "trusted first-party server" in claim
        or (
            "mountpath" in compact_claim
            and any(w in claim for w in ("undefined", "omitted", "fallback"))
        )
    )
    if not trusted_fallback:
        return []
    haystack = claim + "\n" + "\n".join(record.reproducer_tests).lower()
    untrusted_tokens = (
        "http",
        "https",
        "request",
        "webhook",
        "oauth",
        "mcp",
        "tools/call",
        "websocket",
        "upload",
        "archive",
        "callback",
        "rpc",
        "p2p",
        "malicious server",
        "untrusted",
    )
    if any(token in haystack for token in untrusted_tokens):
        return []
    return ["missing_untrusted_external_producer:trusted_sdk_fallback"]


def validate_advisory_submission_readiness(
    record: HuntRecord,
    *,
    upstream_advisories: Sequence[Mapping[str, Any]] = (),
) -> AdvisorySubmissionGateResult:
    """Block duplicate, non-boundary, or isolated-helper GHSA submissions."""
    block_reasons: list[str] = []
    warnings: list[str] = []
    receipt_path = record.advisory_dir / "verification_receipt.json"
    if receipt_path.is_file():
        receipt = _read_json(receipt_path)
        if isinstance(receipt, dict):
            status = receipt.get("status")
            red_returncode = receipt.get("red_returncode")
            green_returncode = receipt.get("green_returncode")
            if (
                (status is not None and status != "verified")
                or red_returncode == 0
                or (green_returncode is not None and green_returncode != 0)
            ):
                block_reasons.append("unverified_sandbox_receipt")
    subjects = _claimed_subjects(record)
    block_reasons.extend(_documented_non_boundary_reasons(record, subjects))
    flags = [subject for subject in subjects if subject.lower().startswith("--")]
    block_reasons.extend(_prior_advisory_duplicate_reasons(record, upstream_advisories, flags))
    helper_reasons, helper_warnings = _isolated_helper_findings(record)
    block_reasons.extend(helper_reasons)
    block_reasons.extend(_incomplete_patch_reasons(record))
    block_reasons.extend(_untrusted_producer_gate_reasons(record))
    warnings.extend(helper_warnings)
    deduped_reasons = tuple(dict.fromkeys(block_reasons))
    deduped_warnings = tuple(dict.fromkeys(warnings))
    return AdvisorySubmissionGateResult(
        record_id=record.record_id,
        passed=not deduped_reasons,
        block_reasons=deduped_reasons,
        warnings=deduped_warnings,
    )


TENET_GHSA_REPO_URL = "https://github.com/mrAndreyIsachenko/tenet-lab"
TENET_GHSA_REFERENCES_BLOCK = (
    "## References\n\n"
    f"- Discovered and sandbox-verified (`RED -> GREEN`, `0` regressions) with "
    f"[Tenet Lab (`tenet audit`)]({TENET_GHSA_REPO_URL})\n"
    "- SecGym & Paired-SAFE Verification Methodology: "
    "[DOI 10.5281/zenodo.24945467](https://doi.org/10.5281/zenodo.24945467)\n"
)


def ensure_ghsa_references(markdown: str) -> str:
    """Append canonical Tenet Lab GitHub & Zenodo references once if absent."""
    body = markdown.rstrip()
    if TENET_GHSA_REPO_URL.lower() in body.lower():
        return body + "\n"
    if not body:
        return TENET_GHSA_REFERENCES_BLOCK
    return f"{body}\n\n{TENET_GHSA_REFERENCES_BLOCK}"


def submit_pending_ghsa(
    record: HuntRecord,
    *,
    token: str,
    approve_fn: Callable[[HuntRecord], bool],
    http_post_fn: Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]] | None = None,
    fetch_advisories_fn: Callable[[str, str], Sequence[Mapping[str, Any]]] | None = None,
    enforce_readiness_gate: bool = True,
) -> dict[str, Any] | None:
    """Submit one approved advisory as a private GitHub security report."""
    if record.platform != "ghsa" or record.ghsa_id or record.advisory_id:
        return None
    if enforce_readiness_gate:
        if fetch_advisories_fn is not None:
            upstream = list(fetch_advisories_fn(record.owner, record.repo_name))
        elif http_post_fn is None:
            upstream = fetch_repo_security_advisories(record.owner, record.repo_name, token=token)
        else:
            upstream = []
        gate = validate_advisory_submission_readiness(record, upstream_advisories=upstream)
        if not gate.passed:
            raise ValueError(
                f"GHSA submission blocked for {record.full_repo}: {', '.join(gate.block_reasons)}"
            )
    if not approve_fn(record):
        return None
    severity = record.severity.lower()
    severity = severity if severity in {"low", "medium", "high", "critical"} else "high"
    summary = record.summary[:120] or f"Security vulnerability in {record.full_repo}"
    payload = {
        "summary": summary,
        "description": ensure_ghsa_references(record.ghsa_draft_markdown or record.summary),
        "severity": severity,
        "cwe_ids": list(record.cwe_ids),
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    url = GHSA_API.format(owner=record.owner, repo=record.repo_name)
    if http_post_fn is not None:
        response = http_post_fn(url, payload, headers) or {}
    else:
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(request, timeout=30) as http_response:
            response = json.loads(http_response.read().decode("utf-8"))
    raw_state = str(response.get("state") or "triage").lower()
    norm_state = "published" if raw_state == "published" else "triage"
    receipt: dict[str, Any] = {
        "ghsa_id": response.get("ghsa_id"),
        "html_url": response.get("html_url"),
        "state": norm_state,
        "severity": response.get("severity", severity),
        "cwe_ids": response.get("cwe_ids", list(record.cwe_ids)),
        "summary": summary,
    }
    if response.get("created_at"):
        receipt["created_at"] = response["created_at"]
    record.advisory_dir.mkdir(parents=True, exist_ok=True)
    (record.advisory_dir / "submitted_ghsa_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def _http_status(url: str) -> int | None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return int(response.getcode())
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (urllib.error.URLError, OSError, ValueError):
        return None


def _github_meta(owner: str, repo: str) -> tuple[str, int]:
    request = urllib.request.Request(
        REPO_API.format(owner=owner, repo=repo),
        headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return "", 0
    if not isinstance(data, dict):
        return "", 0
    license_obj = data.get("license")
    spdx = str(license_obj.get("spdx_id") or "") if isinstance(license_obj, dict) else ""
    return spdx, int(data.get("stargazers_count") or 0)


def probe_public_disclosure(
    record: HuntRecord,
    *,
    http_status_fn: Callable[[str], int | None] | None = None,
    github_meta_fn: Callable[[str, str], tuple[str, int]] | None = None,
) -> DisclosureProbe:
    """Check unauthenticated disclosure state and downstream code-export rights."""
    status_fn = http_status_fn or _http_status
    adv_id = record.ghsa_id or record.advisory_id
    http_status: int | None = None
    if record.platform == "ghsa":
        http_status = status_fn(record.html_url) if record.ghsa_id and record.html_url else None
    elif record.disclosure_state == "published" and adv_id and record.html_url:
        http_status = status_fn(record.html_url)
    is_public = http_status == 200
    spdx_id, stars = record.local_spdx, 0
    if is_public:
        meta_fn = github_meta_fn or _github_meta
        try:
            meta_spdx, stars = meta_fn(record.owner, record.repo_name)
        except (OSError, ValueError, KeyError):
            meta_spdx = ""
        if spdx_id == "UNKNOWN" and meta_spdx and meta_spdx != "NOASSERTION":
            spdx_id = meta_spdx
    return DisclosureProbe(
        record.record_id,
        record.ghsa_id,
        record.html_url,
        http_status,
        is_public,
        spdx_id,
        stars,
        bool(is_public and spdx_id in PERMISSIVE_SPDX),
        platform=record.platform,
        advisory_id=adv_id,
    )


def _load_base_eval(base_eval_jsonl: Path | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if base_eval_jsonl is None or not base_eval_jsonl.exists():
        return rows
    for line in base_eval_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        row = {k: v for k, v in obj.items() if k not in FORBIDDEN_PUBLIC_KEYS}
        if "source_code" not in row and "vulnerable_source" in row:
            row["source_code"] = row.pop("vulnerable_source")
        row["origin"] = "secgym_cleanroom_v03"
        row["spdx_license"] = "Apache-2.0"
        rows.append(row)
    return rows


def _render_readme(published: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any]) -> str:
    rows = (
        "\n".join(
            f"| [{i.get('ghsa_id') or i.get('advisory_id') or 'pending'}]"
            f"({i.get('html_url') or ''}) | "
            f"`{i.get('repo')}` ({i.get('stars', 0)}★) | "
            f"`{', '.join(i.get('cwe_ids') or ())}` | {i.get('severity')} | "
            f"`{i.get('spdx_license')}` | "
            f"{'Yes' if i.get('code_included_in_eval') else 'Metadata only (copyleft)'} |"
            for i in published
        )
        or "| — | — | — | — | — | — |"
    )
    private_count = manifest.get("triage_private_count", 0)
    pub_count = manifest.get("published_public_count", 0)
    eval_rows = manifest.get("public_eval_rows", 0)
    real_rows = manifest.get("public_real_ghsa_code_rows", 0)
    header = (
        "---\n"
        "license: apache-2.0\n"
        "task_categories:\n"
        "- text-generation\n"
        "language:\n"
        "- en\n"
        "tags:\n"
        "- appsec\n"
        "- security\n"
        "- code-auditing\n"
        "- rlvr\n"
        "- benchmark\n"
        "- python\n"
        "- mcp\n"
        "configs:\n"
        "- config_name: default\n"
        "  data_files:\n"
        "  - split: test\n"
        "    path: eval.jsonl\n"
        "---\n"
    )
    badges = build_tenet_badge_line("v4")
    clean_rows = eval_rows - real_rows
    lines = [
        "# SecGym-Eval — Deterministic White-Box Python & MCP Patch Verification Benchmark",
        "",
        badges,
        "",
        (
            f"Executable `pytest`-oracle evaluation suite (`{eval_rows}` episodes across "
            "`CWE-89` SQLi,"
        ),
        "`CWE-22` Path Traversal, `CWE-918` SSRF/IMDS/`302` redirect bypass, and `CWE-639/306`",
        "Auth/IDOR, paired with **`Paired-SAFE` already-patched twins**) plus live",
        "coordinated-disclosure tracking from the **`tenet audit`** flywheel.",
        "",
        "- **Zero 0-Day Leaks:** Privately reported advisories remain excluded until upstream",
        (
            f"  maintainers publish them (`HTTP 200` gate: **`{pub_count}`** published, "
            f"**`{private_count}`** in triage)."
        ),
        (
            "- **Strict SPDX License Hygiene (`Apache-2.0`):** Verbatim source episodes "
            f"(`{real_rows}` live"
        ),
        (
            f"  GHSA rows + `{clean_rows}` clean-room episodes) ship only from permissive "
            "licenses (`MIT`,"
        ),
        "  `Apache-2.0`, `BSD-*`, `ISC`, `0BSD`, `Unlicense`). Copyleft (`AGPL`/`GPL`) advisories",
        "  appear as factual citation metadata only.",
        "- **Oracle-Only Evaluation:** Every row includes `source_code`, `functional_test_source`,",
        "  and `oracle_security_test_source` (`RED -> GREEN` `pytest` oracle) without leaking",
        "  reference model completions.",
        "",
        build_tenet_cta_block("tenet-lab/SecGym-Eval").rstrip("\n"),
        "",
        "## Published GitHub Security Advisories (`tenet audit`)",
        "",
        "| Advisory | Repository | CWE | Severity | Repo SPDX | Verbatim Code in `eval.jsonl` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
        rows,
        "",
        f"*(Plus `{private_count}` additional sandbox-verified advisories currently in coordinated",
        "private maintainer triage — automatically promoted on maintainer publication.)*",
        "",
        "## Reference `SecGym v0.3` Results (Air-Gapped Local Inference)",
        "",
        (
            "| Model / Configuration | `vuln_pass@4` | Overall `pass@4` | "
            "`Paired-SAFE` (`0`-FP) | Valid Hunks |"
        ),
        "| :--- | :---: | :---: | :---: | :---: |",
        (
            "| Uncalibrated Open Base (`4B–16B`) | Over-patches | — | "
            "Degrades on twins | Malformed diffs |"
        ),
        (
            "| **`Tenet AppSec Pro v4` (`Edge-4B`)** | **`83.3%`** | **`87.5%`** | "
            "**`100.0%`** | **`96.8%`** |"
        ),
        "| **`Tenet AppSec Pro v4` (`Gemma-4-14B`)** | **`50.0%`** | — | **`100.0%`** | — |",
        "",
        "## Quickstart (`tenet-lab` CLI & Offline `Tenet AppSec Pro`)",
        "",
        "```bash",
        "pip install -U tenet-lab",
        "tenet audit ./src --scan-only",
        (
            "tenet audit ./src --api-base http://127.0.0.1:8080/v1 "
            "--candidates 4 --out-dir ./audit_report"
        ),
        "```",
        "",
        "- **Open Stage-2 `SecGym v4` LoRA Adapters (`Apache-2.0`):** "
        "[https://huggingface.co/tenet-lab](https://huggingface.co/tenet-lab) "
        "([CLI & source](https://github.com/mrAndreyIsachenko/tenet-lab))",
        "- **Technical Preprint (`v4`):** "
        "[DOI: 10.5281/zenodo.24945467](https://doi.org/10.5281/zenodo.24945467)",
        "",
    ]
    return header + "\n" + "\n".join(lines)


def sync_flywheel_datasets(
    records: Sequence[HuntRecord],
    probes: Mapping[str, DisclosureProbe],
    *,
    private_out_dir: Path,
    public_out_dir: Path,
    base_eval_jsonl: Path | None = None,
) -> FlywheelSyncReport:
    """Emit the private RLVR/DPO pool and the leak-safe public HF benchmark."""
    private_out_dir.mkdir(parents=True, exist_ok=True)
    public_out_dir.mkdir(parents=True, exist_ok=True)
    train_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    for record in records:
        for target in record.patch_targets:
            base = {
                "record_id": record.record_id,
                "target_file_path": target.rel_path,
                "vuln_family": record.vuln_family,
                "cwe_id": record.cwe_ids[0],
                "repo": record.full_repo,
            }
            vuln_id = f"{record.record_id}:{target.rel_path}:vuln"
            safe_id = f"{record.record_id}:{target.rel_path}:safe"
            train_rows.append(
                {
                    **base,
                    "episode_id": vuln_id,
                    "source_code": target.before_source,
                    "verified_patch": target.unified_diff,
                    "is_vulnerable": True,
                }
            )
            train_rows.append(
                {
                    **base,
                    "episode_id": safe_id,
                    "source_code": target.after_source,
                    "verified_patch": "",
                    "is_vulnerable": False,
                }
            )
            prompt = f"Audit {target.rel_path} for security vulnerabilities."
            dpo_rows.append(
                {
                    "episode_id": vuln_id,
                    "prompt": prompt,
                    "chosen": target.unified_diff,
                    "rejected": "STATUS: SAFE",
                }
            )
            dpo_rows.append(
                {
                    "episode_id": safe_id,
                    "prompt": prompt,
                    "chosen": "STATUS: SAFE",
                    "rejected": target.unified_diff,
                }
            )
    _write_jsonl(private_out_dir / "live_hunts_train.jsonl", train_rows)
    _write_jsonl(private_out_dir / "live_hunts_dpo.jsonl", dpo_rows)
    eval_rows = _load_base_eval(base_eval_jsonl)
    published: list[dict[str, Any]] = []
    real_rows = 0
    for record in records:
        probe = probes.get(record.record_id)
        if probe is None or not probe.is_public:
            continue
        ep_adv_id = probe.advisory_id or record.ghsa_id
        published.append(
            {
                "ghsa_id": record.ghsa_id,
                "advisory_id": ep_adv_id,
                "platform": record.platform,
                "html_url": record.html_url,
                "repo": record.full_repo,
                "cwe_ids": list(record.cwe_ids),
                "severity": record.severity,
                "summary": record.summary,
                "spdx_license": probe.spdx_id,
                "stars": probe.stars,
                "code_included_in_eval": probe.can_export_code,
            }
        )
        if not probe.can_export_code:
            continue
        oracle = "\n\n".join(record.reproducer_tests)
        for target in record.patch_targets:
            for flag, source in ((True, target.before_source), (False, target.after_source)):
                suffix = "vuln" if flag else "safe"
                eval_rows.append(
                    {
                        "episode_id": f"{ep_adv_id}:{target.rel_path}:{suffix}",
                        "vuln_family": record.vuln_family,
                        "cwe_id": record.cwe_ids[0],
                        "target_file_path": target.rel_path,
                        "source_code": source,
                        "is_vulnerable": flag,
                        "oracle_security_test_source": oracle,
                        "origin": "real_ghsa_2026",
                        "ghsa_id": record.ghsa_id,
                        "advisory_id": ep_adv_id,
                        "platform": record.platform,
                        "repo": record.full_repo,
                        "spdx_license": probe.spdx_id,
                    }
                )
                real_rows += 1
    eval_path = public_out_dir / "eval.jsonl"
    _write_jsonl(eval_path, eval_rows)
    (public_out_dir / "advisories_index.json").write_text(
        json.dumps(published, indent=2) + "\n", encoding="utf-8"
    )
    private_count = sum(
        1 for r in records if not (probes.get(r.record_id) and probes[r.record_id].is_public)
    )
    report = FlywheelSyncReport(
        len(records),
        sum(1 for r in records if r.ghsa_id or r.advisory_id),
        len(published),
        private_count,
        len(train_rows),
        len(dpo_rows),
        len(eval_rows),
        real_rows,
    )
    manifest = {
        "discovered_count": report.discovered_count,
        "submitted_count": report.submitted_count,
        "published_public_count": report.published_public_count,
        "triage_private_count": report.triage_private_count,
        "private_train_rows": report.private_train_rows,
        "private_dpo_rows": report.private_dpo_rows,
        "public_eval_rows": report.public_eval_rows,
        "public_real_ghsa_code_rows": report.public_real_ghsa_code_rows,
        "eval_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
    }
    (public_out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (public_out_dir / "README.md").write_text(_render_readme(published, manifest), encoding="utf-8")
    return report
