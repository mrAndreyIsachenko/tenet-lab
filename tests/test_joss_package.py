"""JOSS 2026 submission gate for ``paper/joss/paper.md`` and ``CONTRIBUTING.md``.

Checks community guidelines, YAML frontmatter, heading order, body word count,
bidirectional BibTeX citation integrity, and SSOT metric parity with
``configs/project_facts.toml``. Zero network access.
"""

from __future__ import annotations

import re
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_MD = REPO_ROOT / "paper" / "joss" / "paper.md"
PAPER_BIB = REPO_ROOT / "paper" / "joss" / "paper.bib"
CONTRIBUTING = REPO_ROOT / "CONTRIBUTING.md"
FACTS_PATH = REPO_ROOT / "configs" / "project_facts.toml"

CANONICAL_ISSUES_URL = "https://github.com/mrAndreyIsachenko/tenet-lab/issues"
FORBIDDEN_URLS = (
    "github.com/mr-andrey-isachenko/tenet-lab",
    "huggingface.co/mr-andrey-isachenko",
)
FORBIDDEN_TERMS = ("abliterat", "uncensored")

REQUIRED_HEADINGS = (
    "Summary",
    "Statement of need",
    "State of the field",
    "Software design",
    "Research impact statement",
    "AI usage disclosure",
    "Acknowledgements",
    "References",
)

REQUIRED_METRICS = (
    "35.95",
    "17.37",
    "51.69",
    "9.74",
    "7.23",
    "96.5",
    "87.5",
    "83.3",
    "100.0",
    "GHSA-r6vv-4vqv-8m75",
)

HEADING_RE = re.compile(r"^# (.+)$", re.MULTILINE)
BIB_KEY_RE = re.compile(r"@\w+\{([^,\s]+),")
CITE_RE = re.compile(r"@([A-Za-z0-9_:-]+)")
EMAIL_RE = re.compile(r"\S+@\S+\.\w+")
DATE_RE = re.compile(r"^\d{1,2} [A-Z][a-z]+ \d{4}$")

MIN_WORDS = 900
MAX_WORDS = 1650


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _facts() -> dict[str, Any]:
    with FACTS_PATH.open("rb") as handle:
        return tomllib.load(handle)


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    assert text.startswith("---\n"), "paper.md must start with YAML frontmatter"
    _, rest = text.split("---\n", 1)
    raw, body = rest.split("\n---\n", 1)
    data = yaml.safe_load(raw)
    assert isinstance(data, dict), "YAML frontmatter must parse to a mapping"
    return data, body


def _frontmatter() -> dict[str, Any]:
    return _split_frontmatter(_read(PAPER_MD))[0]


def _body() -> str:
    return _split_frontmatter(_read(PAPER_MD))[1]


def _citation_keys(text: str) -> set[str]:
    without_emails = EMAIL_RE.sub(" ", text)
    keys = CITE_RE.findall(without_emails)
    # Drop metric tokens such as ``pass@4`` that share the Pandoc ``@`` prefix.
    return {key for key in keys if any(char.isalpha() for char in key)}


def _bib_keys() -> set[str]:
    return set(BIB_KEY_RE.findall(_read(PAPER_BIB)))


def _assert_clean_prose(name: str, text: str) -> None:
    lowered = text.lower()
    for url in FORBIDDEN_URLS:
        assert url not in lowered, f"{name} references forbidden URL {url}"
    for term in FORBIDDEN_TERMS:
        assert term not in lowered, f"{name} contains forbidden term {term!r}"


def test_contributing_guidelines_are_joss_complete() -> None:
    text = _read(CONTRIBUTING)
    lowered = text.lower()
    for required in (
        "apache-2.0",
        "uv sync",
        "pytest",
        "ruff",
        "SECURITY.md",
        CANONICAL_ISSUES_URL,
    ):
        assert required.lower() in lowered, f"CONTRIBUTING.md is missing {required!r}"
    assert "generative ai" in lowered, "CONTRIBUTING.md must document AI disclosure for PRs"
    assert "assistance" in lowered, "CONTRIBUTING.md must request AI-assistance disclosure"
    _assert_clean_prose("CONTRIBUTING.md", text)


def test_frontmatter_contract_matches_ssot() -> None:
    front = _frontmatter()
    identity = _facts()["identity"]

    title = front["title"]
    assert isinstance(title, str) and title.strip()
    assert "`" not in title, "title must be plain text without backticks"

    author = front["authors"][0]
    assert author["name"] == "Andrey Isachenko"
    assert author["orcid"] == identity["orcid"], "ORCID must match project_facts.toml"
    assert author["affiliation"] == 1
    assert front["affiliations"][0]["index"] == 1
    assert "Dubai, United Arab Emirates" in front["affiliations"][0]["name"]

    date = front["date"]
    assert isinstance(date, str), "date must be a string, not a YAML timestamp"
    assert DATE_RE.match(date), f"date {date!r} must match 'D Month YYYY'"
    datetime.strptime(date, "%d %B %Y")

    assert front["bibliography"] == "paper.bib"
    assert {"name", "orcid", "corresponding", "affiliation"} <= set(author)


def test_required_headings_appear_in_exact_order() -> None:
    headings = [match.strip() for match in HEADING_RE.findall(_body())]
    assert headings == list(REQUIRED_HEADINGS), f"unexpected headings: {headings}"


def test_body_word_count_is_within_joss_window() -> None:
    words = len(_body().split())
    assert MIN_WORDS <= words <= MAX_WORDS, f"body has {words} words, expected 900-1650"


def test_bibtex_and_citations_are_bidirectionally_consistent() -> None:
    defined = _bib_keys()
    assert defined, "paper/joss/paper.bib defines no BibTeX keys"
    cited = _citation_keys(_body())
    assert cited == defined, (
        f"missing citations: {sorted(defined - cited)}; "
        f"undefined citations: {sorted(cited - defined)}"
    )
    _assert_clean_prose("paper/joss/paper.bib", _read(PAPER_BIB))
    assert "shortdoi.org" not in _read(PAPER_BIB).lower()


def test_paper_text_parity_with_project_facts() -> None:
    text = _read(PAPER_MD)
    identity = _facts()["identity"]
    for metric in REQUIRED_METRICS:
        assert metric in text, f"paper.md is missing SSOT metric {metric}"
    assert identity["pypi_version"] in text, "paper.md must cite the release version"
    assert "Apache-2.0" in text
    for found in re.findall(r"https?://huggingface\.co/[^\s\"';,)\]]*", text):
        assert found.startswith(identity["hf_org_url"]), f"paper.md -> {found}"
    _assert_clean_prose("paper/joss/paper.md", text)
    assert "shortdoi.org" not in text.lower()
