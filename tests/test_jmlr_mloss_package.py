"""JMLR MLOSS submission gate for ``paper/jmlr_mloss/``."""

from __future__ import annotations

import json
import re
import tomllib
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper" / "jmlr_mloss"
TEX, BIB = PAPER_DIR / "main.tex", PAPER_DIR / "refs.bib"
COVER, PDF = PAPER_DIR / "cover_letter.txt", PAPER_DIR / "main.pdf"
FACTS_PATH = REPO_ROOT / "configs" / "project_facts.toml"
RESULTS_DIR = REPO_ROOT / "results"
REQUIRED_FILES = (
    PAPER_DIR / "jmlr2e.sty",
    TEX,
    PAPER_DIR / "main.bbl",
    BIB,
    COVER,
    PDF,
    PAPER_DIR / "jmlr_mloss_submission.tar.gz",
)
METRIC_KEYS = (
    "compact_qwen36_source_params_b",
    "compact_qwen36_target_params_b",
    "compact_qwen36_reduction_pct",
    "compact_qwen36_q4_gib",
    "compact_qwen36_iq3_gib",
    "compact_qwen36_retention_pct",
    "secgym_overall_pass_at_4_pct",
    "secgym_vuln_pass_at_4_pct",
    "secgym_vuln_pass_at_1_pct",
    "secgym_safe_abstention_pct",
    "secgym_mean_cot_words",
)
ADVISORY_COUNT_KEYS = (
    "total_count",
    "critical_count",
    "high_count",
    "medium_count",
    "triage_count",
)
FORBIDDEN_TERMS = ("abliterat", "uncensored")
BIB_KEY_RE = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")
CITE_RE = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}")
PAGE_RE = rb"/Type\s*/Page\b"
STREAM_RE = rb"stream\r?\n(.*?)\r?\nendstream"
REPO_SHAPE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
GITHUB_REPO_RE = re.compile(r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _facts() -> dict[str, Any]:
    return tomllib.loads(_read(FACTS_PATH))


def _citation_keys(tex: str) -> set[str]:
    return {
        part.strip() for group in CITE_RE.findall(tex) for part in group.split(",") if part.strip()
    }


def _bib_keys() -> set[str]:
    return set(BIB_KEY_RE.findall(_read(BIB)))


def _pdf_page_count(data: bytes) -> int:
    count = len(re.findall(PAGE_RE, data))
    for match in re.finditer(STREAM_RE, data, re.DOTALL):
        try:
            payload = zlib.decompress(match.group(1))
        except zlib.error:
            continue
        count += len(re.findall(PAGE_RE, payload))
    return count


def _walk_json(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [item for child in value.values() for item in _walk_json(child)]
    if isinstance(value, list):
        return [item for child in value for item in _walk_json(child)]
    return []


def _receipt_repos(data: dict[str, Any]) -> set[tuple[str, str]]:
    repos: set[tuple[str, str]] = set()
    for text in _walk_json(data):
        for owner, name in GITHUB_REPO_RE.findall(text):
            repos.add((owner, name.removesuffix(".git").rstrip("/")))
        candidate = text.strip().rstrip("/")
        if REPO_SHAPE.match(candidate):
            owner, name = candidate.split("/", 1)
            repos.add((owner, name.removesuffix(".git")))
    for owner_key in ("owner", "repo_owner"):
        for name_key in ("repo", "repository", "repo_name", "name"):
            owner, name = data.get(owner_key), data.get(name_key)
            if isinstance(owner, str) and isinstance(name, str):
                repos.add((owner.strip(), name.strip().removesuffix(".git")))
    return {(o, n) for o, n in repos if len(n) >= 8}


def test_submission_files_exist_and_are_non_empty() -> None:
    for path in REQUIRED_FILES:
        assert path.is_file(), f"missing submission artifact: {path}"
        assert path.stat().st_size > 0, f"empty submission artifact: {path}"
    assert PDF.stat().st_size > 40_000, "main.pdf is unexpectedly small"


def test_cover_letter_identifies_submission_and_ssot() -> None:
    facts = _facts()
    identity, text = facts["identity"], _read(COVER)
    required = (
        "Submitted to the JMLR MLOSS special track",
        "Apache-2.0",
        identity["pypi_version"],
        identity["github_url"],
        facts["citations"]["software_doi"],
    )
    for value in required:
        assert value in text, f"cover_letter.txt is missing {value!r}"


def test_tex_uses_jmlr2e_and_has_required_environment() -> None:
    tex = _read(TEX)
    assert "\\usepackage" in tex and "jmlr2e" in tex, "main.tex must use jmlr2e"
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.DOTALL)
    assert abstract is not None, "main.tex must define an abstract environment"
    body = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", abstract.group(1))
    words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", body)
    assert 50 <= len(words) <= 200, f"abstract has {len(words)} words, expected 50-200"
    assert "\\begin{keywords}" in tex and "\\end{keywords}" in tex
    assert "\\acks{" in tex, "main.tex must include a JMLR acknowledgements block"


def test_citations_and_bibtex_are_bidirectionally_consistent() -> None:
    defined = _bib_keys()
    assert defined, "refs.bib defines no BibTeX keys"
    cited = _citation_keys(_read(TEX))
    assert cited == defined, (
        f"missing citations: {sorted(defined - cited)}; "
        f"undefined citations: {sorted(cited - defined)}"
    )


def test_paper_metrics_match_project_facts_ssot() -> None:
    facts, tex = _facts(), _read(TEX)
    assert facts["identity"]["pypi_version"] in tex, "main.tex must cite version"
    for key in METRIC_KEYS:
        value = str(facts["metrics"][key])
        assert value in tex, f"main.tex is missing SSOT metric {key}={value}"
    for key in ADVISORY_COUNT_KEYS:
        value = str(facts["advisories_summary"][key])
        assert value in tex, f"main.tex is missing advisory count {key}={value}"
    for advisory in facts["advisories"]:
        if advisory.get("state") == "published":
            assert advisory["ghsa_id"] in tex, f"main.tex is missing advisory {advisory['ghsa_id']}"


def test_no_forbidden_terms_urls_or_embargoed_repositories() -> None:
    facts = _facts()
    texts = {"main.tex": _read(TEX), "refs.bib": _read(BIB), "cover_letter.txt": _read(COVER)}
    lowered = {name: text.lower() for name, text in texts.items()}
    for name, text in lowered.items():
        for term in FORBIDDEN_TERMS:
            assert term not in text, f"{name} contains forbidden term {term!r}"
        for url in facts["identity"]["forbidden_urls"]:
            assert url.lower() not in text, f"{name} references forbidden URL {url}"
    for path in RESULTS_DIR.glob("cve_hunt_*/verified_advisories/*/submitted_ghsa_receipt.json"):
        receipt = json.loads(_read(path))
        if receipt.get("state") == "published":
            continue
        for owner, repo in _receipt_repos(receipt):
            slug = f"{owner}/{repo}".lower()
            for name, text in lowered.items():
                assert slug not in text, f"{name} leaks embargoed repository {slug}"


def test_pdf_page_count_is_within_jmlr_mloss_window() -> None:
    pages = _pdf_page_count(PDF.read_bytes())
    assert 5 <= pages <= 8, f"main.pdf has {pages} pages, expected 5-8"
