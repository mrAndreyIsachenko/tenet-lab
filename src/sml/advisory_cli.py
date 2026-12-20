"""Advisory ledger synchronization CLI (`tenet advisory sync`).

Reconciles local GHSA submission receipts into ``configs/project_facts.toml``
while enforcing the 90-day PVR embargo rule and regenerating citation
manifests via ``scripts/sync_project_facts.py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

INACTIVE_STATES = frozenset({"closed", "withdrawn", "duplicate", "rejected"})
FACTS_REL = Path("configs/project_facts.toml")
MASK = "[advisories_summary]"
_URL_RE = re.compile(
    r"^https?://github\.com/([^/\s]+)/([^/\s?#]+)/security/advisories/GHSA-[A-Za-z0-9-]+"
)


def _extract_repo_slug_from_url(url: str) -> str:
    match = _URL_RE.match((url or "").strip())
    if not match:
        return ""
    owner, repo = match.group(1), match.group(2).removesuffix(".git")
    return f"{owner}/{repo}"


def _redact_pvr_target(
    state: str,
    existing_target: str | None,
    repo_slug: str,
    category_hint: str | None = None,
) -> str:
    if state == "published":
        return repo_slug or existing_target or "published upstream target"
    if existing_target and "withheld under 90d PVR" in existing_target:
        repo_name = repo_slug.split("/")[-1].lower()
        if not repo_slug or (
            repo_slug.lower() not in existing_target.lower()
            and repo_name not in existing_target.lower()
        ):
            return existing_target
    return f"{category_hint or 'Upstream OSS target'} (withheld under 90d PVR)"


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"Unsupported TOML value: {value!r}")


def _render_advisory_section(summary: dict[str, Any], advisories: list[dict[str, Any]]) -> str:
    lines = [MASK]
    for key in (
        "total_count",
        "published_count",
        "triage_count",
        "critical_count",
        "high_count",
        "medium_count",
    ):
        lines.append(f"{key} = {_toml_value(summary[key])}")
    for adv in advisories:
        lines.append("")
        lines.append("[[advisories]]")
        lines.append(f"ghsa_id = {_toml_value(adv['ghsa_id'])}")
        lines.append(f"state = {_toml_value(adv['state'])}")
        lines.append(f"severity = {_toml_value(adv['severity'])}")
        lines.append(f"cwe_ids = {_toml_value(list(adv.get('cwe_ids') or []))}")
        lines.append(f"public_target = {_toml_value(adv.get('public_target', ''))}")
        if adv.get("public_url"):
            lines.append(f"public_url = {_toml_value(adv['public_url'])}")
    return "\n".join(lines) + "\n"


def _discover_receipts(
    repo_root: Path, extra_receipts_dir: Path | None
) -> list[tuple[Path, dict[str, Any]]]:
    paths: list[Path] = []
    results_dir = repo_root / "results"
    if results_dir.is_dir():
        pattern = "cve_hunt_*/verified_advisories/*/submitted_ghsa_receipt.json"
        paths.extend(sorted(results_dir.glob(pattern)))
    if extra_receipts_dir is not None:
        extra = Path(extra_receipts_dir)
        if extra.exists():
            paths.extend(sorted(extra.rglob("submitted_ghsa_receipt.json")))
    seen: set[Path] = set()
    receipts: list[tuple[Path, dict[str, Any]]] = []
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        receipts.append((path, json.loads(path.read_text(encoding="utf-8"))))
    return receipts


def _load_sync_module(repo_root: Path) -> Any | None:
    script = repo_root / "scripts" / "sync_project_facts.py"
    if not script.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_tenet_sync_project_facts", script)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _summarize(advisories: list[dict[str, Any]]) -> dict[str, int]:
    total = len(advisories)
    published = sum(1 for a in advisories if a.get("state") == "published")
    return {
        "total_count": total,
        "published_count": published,
        "triage_count": total - published,
        "critical_count": sum(1 for a in advisories if a.get("severity") == "critical"),
        "high_count": sum(1 for a in advisories if a.get("severity") == "high"),
        "medium_count": sum(1 for a in advisories if a.get("severity") == "medium"),
    }


def sync_advisories_ssot(
    repo_root: Path,
    *,
    extra_receipts_dir: Path | None = None,
    check: bool = False,
) -> dict[str, Any]:
    repo_root = Path(repo_root)
    facts_path = repo_root / FACTS_REL
    if not facts_path.exists():
        raise FileNotFoundError(f"Missing facts file: {facts_path}")
    raw_text = facts_path.read_text(encoding="utf-8")
    facts = tomllib.loads(raw_text)
    old_advisories: list[dict[str, Any]] = list(facts.get("advisories", []))
    old_summary = dict(facts.get("advisories_summary", {}))

    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for adv in old_advisories:
        ghsa_id = str(adv.get("ghsa_id", ""))
        if ghsa_id:
            by_id[ghsa_id] = dict(adv)
            order.append(ghsa_id)
    original_by_id = {k: dict(v) for k, v in by_id.items()}

    pruned_ids: list[str] = []
    updated_ids: list[str] = []
    for _path, receipt in _discover_receipts(repo_root, extra_receipts_dir):
        ghsa_id = str(receipt.get("ghsa_id", "")).strip()
        if not ghsa_id:
            continue
        state = str(receipt.get("state", "")).strip().lower()
        if state in INACTIVE_STATES:
            if ghsa_id in by_id:
                del by_id[ghsa_id]
                if ghsa_id in order:
                    order.remove(ghsa_id)
                pruned_ids.append(ghsa_id)
            continue
        existing = by_id.get(ghsa_id, {})
        html_url = str(receipt.get("html_url") or "").strip()
        repo_slug = _extract_repo_slug_from_url(html_url)
        severity = str(receipt.get("severity") or existing.get("severity") or "medium").lower()
        rec_cwes = list(receipt.get("cwe_ids") or [])
        ex_cwes = list(existing.get("cwe_ids") or [])
        cwe_ids = (
            ex_cwes if (ex_cwes and rec_cwes in ([], ["CWE-20"])) else (rec_cwes or ["CWE-20"])
        )
        target = _redact_pvr_target(
            state,
            existing.get("public_target"),
            repo_slug,
            receipt.get("category_hint") or receipt.get("category"),
        )
        entry: dict[str, Any] = {
            "ghsa_id": ghsa_id,
            "state": state,
            "severity": severity,
            "cwe_ids": cwe_ids,
            "public_target": target,
        }
        if state == "published" and html_url:
            entry["public_url"] = html_url
        by_id[ghsa_id] = entry
        if ghsa_id not in order:
            order.append(ghsa_id)
        if original_by_id.get(ghsa_id) != entry:
            updated_ids.append(ghsa_id)

    new_advisories = [by_id[g] for g in order if g in by_id]
    new_summary = _summarize(new_advisories)
    facts_drifted = new_summary != old_summary or new_advisories != old_advisories

    if facts_drifted and not check:
        idx = raw_text.find(MASK)
        prefix = raw_text[:idx] if idx != -1 else raw_text.rstrip("\n") + "\n\n"
        rendered = _render_advisory_section(new_summary, new_advisories)
        facts_path.write_text(prefix + rendered, encoding="utf-8")

    manifest_drift = False
    sync_mod = _load_sync_module(repo_root)
    if sync_mod is not None:
        changed = sync_mod.sync_project_facts(repo_root, check=check)
        manifest_drift = bool(changed)

    return {
        "schema": "tenet.advisory_sync.v1",
        "drifted": bool(facts_drifted or manifest_drift),
        "total_count": new_summary["total_count"],
        "published_count": new_summary["published_count"],
        "triage_count": new_summary["triage_count"],
        "pruned_ids": pruned_ids,
        "updated_ids": updated_ids,
        "manifest_drift": manifest_drift,
    }


def build_advisory_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tenet advisory",
        description="Synchronize GHSA advisory receipts with the project SSOT.",
    )
    parser.add_argument(
        "action",
        nargs="?",
        default="sync",
        choices=("sync",),
        help="Action to perform (default: sync).",
    )
    parser.add_argument("--repo-root", default=".", help="Repository root directory.")
    parser.add_argument(
        "--receipts-dir",
        default=None,
        help="Optional extra directory to scan for submitted GHSA receipts.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Report drift without writing files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON output.",
    )
    return parser


def run_advisory_cli(argv: list[str] | None = None) -> int:
    parser = build_advisory_parser()
    args = parser.parse_args(argv)
    try:
        report = sync_advisories_ssot(
            Path(args.repo_root),
            extra_receipts_dir=Path(args.receipts_dir) if args.receipts_dir else None,
            check=bool(args.check),
        )
    except (FileNotFoundError, ValueError) as exc:
        if args.json_output:
            print(json.dumps({"schema": "tenet.advisory_sync.v1", "error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 78
    if args.json_output:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        state = "drifted" if report["drifted"] else "clean"
        print(
            f"advisory sync {state}: total={report['total_count']} "
            f"published={report['published_count']} triage={report['triage_count']} "
            f"updated={len(report['updated_ids'])} pruned={len(report['pruned_ids'])}"
        )
    if args.check and report["drifted"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run_advisory_cli())
