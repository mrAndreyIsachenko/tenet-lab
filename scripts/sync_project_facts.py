"""Synchronize project identity and citation facts from a single manifest."""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
FACTS_PATH = Path("configs/project_facts.toml")
CITATIONS_PATH = Path("src/sml/hub/citations.toml")
CFF_PATH = Path("CITATION.cff")
ZENODO_PATH = Path(".zenodo.json")
INACTIVE_ADVISORY_STATES = frozenset({"closed", "withdrawn", "duplicate", "rejected"})


def load_project_facts(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    with (repo_root / FACTS_PATH).open("rb") as handle:
        return tomllib.load(handle)


def load_pyproject_version(repo_root: Path = REPO_ROOT) -> str:
    with (repo_root / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    return str(pyproject["project"]["version"])


def discover_local_ghsa_receipts(repo_root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    results_dir = repo_root / "results"
    if not results_dir.exists():
        return []
    receipts: list[dict[str, Any]] = []
    pattern = "cve_hunt_*/verified_advisories/*/submitted_ghsa_receipt.json"
    for path in sorted(results_dir.glob(pattern)):
        with path.open(encoding="utf-8") as handle:
            receipts.append(json.load(handle))
    return receipts


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float, str)):
        return json.dumps(value) if isinstance(value, str) else str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"Unsupported TOML value: {value!r}")


def render_citations_toml(facts: dict[str, Any]) -> str:
    identity = facts["identity"]
    citation = facts["citations"]
    values = {
        "version": identity["pypi_version"],
        "year": identity["year"],
        "author_bibtex": identity["author_bibtex"],
        "author_display": identity["author_display"],
        "github_url": identity["github_url"],
        "hub_url": identity["hf_org_url"],
        "website_url": identity["website_url"],
        "software_title": citation["software_title"],
        "zenodo_title": citation["zenodo_title"],
        "paper_title": citation["paper_title"],
        "v4_paper_title": citation["v4_paper_title"],
        "v5_paper_title": citation["v5_paper_title"],
        "stratified72_title": citation["stratified72_title"],
        "stratified72_zenodo_doi": citation["stratified72_zenodo_doi"],
        "stratified72_concept_doi": citation["stratified72_concept_doi"],
        "arxiv_id": citation["arxiv_id"],
        "hal_id": citation["v3_hal_id"],
        "v4_hal_id": citation["v4_hal_id"],
        "v5_hal_id": citation["v5_hal_id"],
        "orcid": identity["orcid"],
        "zenodo_doi": citation["v3_zenodo_doi"],
        "v4_zenodo_doi": citation["v4_zenodo_doi"],
        "v4_latest_zenodo_doi": citation["v4_latest_zenodo_doi"],
        "v4_concept_doi": citation["v4_concept_doi"],
        "v5_zenodo_doi": citation["v5_zenodo_doi"],
        "v5_concept_doi": citation["v5_concept_doi"],
        "concept_doi": citation["concept_doi"],
        "software_doi": citation["software_doi"],
    }
    lines = [f"{key} = {_toml_value(value)}" for key, value in values.items()]
    return "\n".join(lines) + "\n"


def render_citation_cff(facts: dict[str, Any]) -> str:
    identity = facts["identity"]
    citation = facts["citations"]
    family, given = (part.strip() for part in identity["author_bibtex"].split(",", 1))
    document = {
        "cff-version": "1.2.0",
        "title": citation["software_title"],
        "message": (
            "If you use Tenet models, Lancet/Strata subspace surgery, CKA-GGUF / "
            "Strata-MLX recipes, or Tenet benchmarks/datasets, please cite this work."
        ),
        "type": "software",
        "authors": [
            {
                "given-names": given,
                "family-names": family,
                "alias": identity["author_alias"],
                "affiliation": identity["project_name"],
                "orcid": f"https://orcid.org/{identity['orcid']}",
            }
        ],
        "repository-code": identity["github_url"],
        "url": identity["website_url"],
        "license": "Apache-2.0",
        "version": identity["pypi_version"],
        "doi": citation["software_doi"],
        "date-released": identity["release_date"],
        "keywords": citation["keywords"],
        "abstract": citation["abstract"],
        "references": [
            {
                "type": "report",
                "title": citation["paper_title"],
                "authors": [{"given-names": given, "family-names": family}],
                "year": identity["year"],
                "doi": citation["v3_zenodo_doi"],
            },
            {
                "type": "report",
                "title": citation["v4_paper_title"],
                "authors": [{"given-names": given, "family-names": family}],
                "year": identity["year"],
                "doi": citation["v4_zenodo_doi"],
            },
            {
                "type": "report",
                "title": citation["v5_paper_title"],
                "authors": [{"given-names": given, "family-names": family}],
                "year": 2027,
                "doi": citation["v5_zenodo_doi"],
            },
            {
                "type": "dataset",
                "title": citation["stratified72_title"],
                "authors": [{"given-names": given, "family-names": family}],
                "year": identity["year"],
                "doi": citation["stratified72_zenodo_doi"],
            },
        ],
    }
    return yaml.safe_dump(document, sort_keys=False, allow_unicode=True)


def render_zenodo_json(facts: dict[str, Any]) -> str:
    identity = facts["identity"]
    citation = facts["citations"]
    document = {
        "title": citation["zenodo_title"],
        "upload_type": "software",
        "license": "Apache-2.0",
        "version": identity["pypi_version"],
        "publication_date": identity["release_date"],
        "creators": [
            {
                "name": identity["author_bibtex"],
                "affiliation": identity["project_name"],
                "orcid": identity["orcid"],
            }
        ],
        "keywords": citation["keywords"],
        "related_identifiers": [
            {
                "identifier": identity["github_url"],
                "relation": "isSupplementTo",
                "scheme": "url",
            },
            {
                "identifier": identity["hf_org_url"],
                "relation": "isCompiledBy",
                "scheme": "url",
            },
            {
                "identifier": "https://github.com/tenet-lab/SecGym-Eval",
                "relation": "isCompiledBy",
                "scheme": "url",
            },
            {
                "identifier": citation["v3_zenodo_doi"],
                "relation": "isSupplementTo",
                "scheme": "doi",
            },
            {
                "identifier": citation["v4_zenodo_doi"],
                "relation": "isSupplementTo",
                "scheme": "doi",
            },
            {
                "identifier": citation["v4_latest_zenodo_doi"],
                "relation": "isSupplementTo",
                "scheme": "doi",
            },
            {
                "identifier": citation["v5_zenodo_doi"],
                "relation": "isSupplementTo",
                "scheme": "doi",
            },
            {
                "identifier": citation["stratified72_zenodo_doi"],
                "relation": "isSupplementTo",
                "scheme": "doi",
            },
            {
                "identifier": citation["stratified72_concept_doi"],
                "relation": "references",
                "scheme": "doi",
            },
        ],
        "description": citation["zenodo_description"],
    }
    return json.dumps(document, indent=2) + "\n"


def _validate_advisories(facts: dict[str, Any], repo_root: Path) -> None:
    advisories = facts.get("advisories", [])
    summary = facts.get("advisories_summary", {})
    counts = {
        "total_count": len(advisories),
        "published_count": sum(a["state"] == "published" for a in advisories),
        "triage_count": sum(a["state"] == "triage" for a in advisories),
        "critical_count": sum(a["severity"] == "critical" for a in advisories),
        "high_count": sum(a["severity"] == "high" for a in advisories),
        "medium_count": sum(a["severity"] == "medium" for a in advisories),
    }
    if counts != summary:
        raise SystemExit(f"advisories_summary mismatch: {summary!r} != {counts!r}")
    expected = {a["ghsa_id"]: a for a in advisories}
    for receipt in discover_local_ghsa_receipts(repo_root):
        ghsa_id = receipt.get("ghsa_id")
        receipt_state = str(receipt.get("state", "")).strip().lower()
        if receipt_state in INACTIVE_ADVISORY_STATES:
            if ghsa_id in expected:
                raise SystemExit(
                    f"inactive GHSA receipt {ghsa_id} ({receipt_state}) "
                    "must not remain in project_facts.toml"
                )
            continue
        advisory = expected.get(ghsa_id)
        if advisory is None:
            raise SystemExit(f"local GHSA receipt not in manifest: {ghsa_id}")
        if any(receipt.get(f) != advisory.get(f) for f in ("state", "severity")):
            raise SystemExit(f"local GHSA receipt {ghsa_id} mismatch")


def sync_project_facts(repo_root: Path = REPO_ROOT, *, check: bool = False) -> list[str]:
    facts = load_project_facts(repo_root)
    version = facts["identity"]["pypi_version"]
    pyproject_version = load_pyproject_version(repo_root)
    if version != pyproject_version:
        raise SystemExit(f"pypi_version mismatch: {version!r} != {pyproject_version!r}")
    _validate_advisories(facts, repo_root)
    rendered = {
        CITATIONS_PATH: render_citations_toml(facts),
        CFF_PATH: render_citation_cff(facts),
        ZENODO_PATH: render_zenodo_json(facts),
    }
    changed: list[str] = []
    for relative, content in rendered.items():
        path = repo_root / relative
        existing = path.read_text(encoding="utf-8") if path.exists() else None
        if existing == content:
            continue
        changed.append(relative.as_posix())
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without writing")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    changed = sync_project_facts(args.repo_root, check=args.check)
    action = "drifted" if args.check else "updated"
    for relative in changed:
        print(f"{action}: {relative}")
    if args.check and changed:
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
