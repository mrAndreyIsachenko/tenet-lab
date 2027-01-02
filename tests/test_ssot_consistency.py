"""SSOT consistency gate: block version / metric / URL / 90-day-PVR drift.

Fast, zero-network checks driven by ``configs/project_facts.toml``.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FACTS_PATH = REPO_ROOT / "configs" / "project_facts.toml"

IDENTITY_SURFACES = (
    "README.md",
    "CITATION.cff",
    ".zenodo.json",
    "pyproject.toml",
    "site/index.html",
    "site/legal.html",
    "site/llms.txt",
    "site/sitemap.xml",
    "paper/tenet_appsec_v4/main.tex",
    "paper/joss/paper.md",
)
PAPER_TEX = "paper/tenet_appsec_v4/main.tex"
JOSS_MD = "paper/joss/paper.md"
MANIFEST_PATHS = (
    "CITATION.cff",
    ".zenodo.json",
    "pyproject.toml",
    "src/sml/hub/citations.toml",
)
STALE_VERSIONS = ("0.3.6", "0.3.7", "0.3.8", "0.3.17")
STALE_PARAMS = ("15.30B", "15.3B")
STALE_LICENSE = "DED Sole Professional License"
README_BANNED = ("Hiring Callout", "full-time Research Engineer", "8.57 GiB")
RECEIPT_GLOB = "cve_hunt_*/verified_advisories/*/submitted_ghsa_receipt.json"


def _load_facts() -> dict[str, Any]:
    with FACTS_PATH.open("rb") as handle:
        return tomllib.load(handle)


def _read(relative: str | Path) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


def _load_sync_module() -> ModuleType:
    path = REPO_ROOT / "scripts" / "sync_project_facts.py"
    spec = importlib.util.spec_from_file_location("_ssot_sync_project_facts", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _receipts() -> list[dict[str, Any]]:
    results_dir = REPO_ROOT / "results"
    if not results_dir.is_dir():
        return []
    receipts: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob(RECEIPT_GLOB)):
        receipts.append(json.loads(path.read_text(encoding="utf-8")))
    return receipts


def _grant_files() -> list[Path]:
    grants = REPO_ROOT / "results" / "grants"
    if not grants.is_dir():
        return []
    return sorted([*grants.glob("*.md"), *grants.glob("*.tex")])


def _grant_texts() -> list[tuple[str, str]]:
    return [(path.relative_to(REPO_ROOT).as_posix(), _read(path)) for path in _grant_files()]


def test_sync_project_facts_check_is_clean() -> None:
    sync = _load_sync_module()
    try:
        drifted = sync.sync_project_facts(REPO_ROOT, check=True)
    except SystemExit as exc:  # version / GHSA receipt drift raises
        pytest.fail(f"sync_project_facts check failed: {exc}")
    assert drifted == [], f"generated citation manifests drifted: {drifted}"


def test_no_forbidden_urls_or_stale_versions_across_surfaces() -> None:
    facts = _load_facts()
    identity = facts["identity"]
    forbidden = identity["forbidden_urls"]
    canonical = (identity["hf_org_url"], identity["website_url"])
    grant_texts = _grant_texts()
    surfaces = [(rel, _read(rel)) for rel in IDENTITY_SURFACES] + grant_texts

    for name, text in surfaces:
        for url in forbidden:
            assert url not in text, f"{name} references forbidden URL {url}"

    hf_prefix = "huggingface.co/" + identity["author_alias"]
    hf_pattern = r"https?://huggingface\.co/[^\s\"';,)\]]*"
    for rel in MANIFEST_PATHS:
        text = _read(rel)
        assert hf_prefix not in text, f"{rel} references retired HF namespace"
        for found in re.findall(hf_pattern, text):
            assert found.startswith(identity["hf_org_url"]), f"{rel} -> {found}"

    for rel in ("CITATION.cff", ".zenodo.json", "src/sml/hub/citations.toml"):
        text = _read(rel)
        assert any(url in text for url in canonical), f"{rel} lacks canonical URL"
    for rel in ("CITATION.cff", ".zenodo.json"):
        assert "abliteration" not in _read(rel).lower(), f"{rel} mentions abliteration"

    stale_targets = [
        ("README.md", _read("README.md")),
        ("SECURITY.md", _read("SECURITY.md")),
        ("action.yml", _read("action.yml")),
        ("site/index.html", _read("site/index.html")),
        ("site/llms.txt", _read("site/llms.txt")),
        (PAPER_TEX, _read(PAPER_TEX)),
        (JOSS_MD, _read(JOSS_MD)),
        *grant_texts,
    ]
    current_ver = identity["pypi_version"]
    ver_re = re.compile(r"(?:tenet-lab(?:==|@v|\s+>=?\s*|\s+v?)|\\texttt\{v)(0\.\d+\.\d+)")
    for name, text in stale_targets:
        if name != "README.md":
            for version in STALE_VERSIONS:
                assert version not in text, f"{name} has stale PyPI version {version}"
        for matched_ver in ver_re.findall(text):
            assert matched_ver == current_ver, (
                f"{name} cites version {matched_ver} != {current_ver}"
            )
        for params in STALE_PARAMS:
            assert params not in text, f"{name} has stale params {params}"
        assert STALE_LICENSE not in text, f"{name} has retired DED license"

    readme = _read("README.md")
    for phrase in README_BANNED:
        assert phrase not in readme, f"README.md still contains {phrase!r}"

    site = _read("site/index.html")
    if facts["advisories_summary"]["medium_count"] > 0:
        assert "7 verified upstream High GHSAs" not in site
    versions = re.findall(r'"softwareVersion"\s*:\s*"([^"]+)"', site)
    assert versions, "site/index.html JSON-LD is missing softwareVersion"
    assert all(v == identity["pypi_version"] for v in versions), versions


def test_deploy_pages_bundles_all_paper_pdfs() -> None:
    citations = _load_facts()["citations"]
    deploy = _read(".github/workflows/deploy-pages.yml")
    sitemap = _read("site/sitemap.xml")
    for key in ("v3_paper_pdf", "v4_paper_pdf", "v5_paper_pdf", "stratified72_paper_pdf"):
        source = REPO_ROOT / citations[key]
        assert source.is_file(), f"{citations[key]} is missing"
        assert source.stat().st_size > 40_000, f"{citations[key]} unpublished"
        assert citations[key] in deploy, f"deploy-pages.yml misses {citations[key]}"
    for key in ("v3_site_pdf", "v4_site_pdf", "v5_site_pdf", "stratified72_site_pdf"):
        site_pdf = citations[key]
        assert site_pdf in deploy, f"deploy-pages.yml does not bundle {site_pdf}"
        assert Path(site_pdf).name in sitemap, f"sitemap.xml misses {site_pdf}"
    for site_html in (
        "papers/index.html",
        "papers/strata-lancet-v3.html",
        "papers/tenet-appsec-v4.html",
        "papers/engram-moe-v5.html",
        "papers/stratified-72.html",
    ):
        html_file = REPO_ROOT / "site" / site_html
        assert html_file.is_file() and html_file.stat().st_size > 1_000, (
            f"site/{site_html} is missing or empty"
        )
        assert site_html in deploy, f"deploy-pages.yml does not verify {site_html}"
        assert site_html in sitemap, f"sitemap.xml misses {site_html}"


def test_sitemap_excludes_noindex_and_cross_host_urls() -> None:
    website_url = _load_facts()["identity"]["website_url"].rstrip("/")
    root = ET.fromstring(_read("site/sitemap.xml"))
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locs = {el.text.strip() for el in root.findall("sm:url/sm:loc", ns) if el.text}
    assert locs, "site/sitemap.xml contains no <loc> entries"
    for loc in locs:
        assert loc.startswith(f"{website_url}/"), (
            f"site/sitemap.xml has cross-host URL {loc} (must stay under {website_url}/)"
        )
        assert not loc.endswith(".txt"), (
            f"site/sitemap.xml must not submit raw .txt manifest {loc} to Google Web Search"
        )

    noindex_re = re.compile(
        r'<meta\b[^>]*\bname=["\']robots["\'][^>]*\bcontent=["\'][^"\']*\bnoindex\b',
        re.IGNORECASE,
    )
    site_dir = REPO_ROOT / "site"
    for html_path in sorted(site_dir.rglob("*.html")):
        rel = html_path.relative_to(site_dir).as_posix()
        canonical_url = f"{website_url}/" if rel == "index.html" else f"{website_url}/{rel}"
        html = html_path.read_text(encoding="utf-8")
        if noindex_re.search(html):
            assert canonical_url not in locs, (
                f"noindex page site/{rel} must never be submitted in site/sitemap.xml"
            )
        else:
            assert canonical_url in locs, (
                f"indexable page site/{rel} is missing from site/sitemap.xml"
            )


def test_verified_advisories_trophy_wall_lists_all_ghsas() -> None:
    site = _read("site/index.html")
    facts = _load_facts()
    start = site.find('id="advisories"')
    assert start != -1, "site/index.html is missing the #advisories Trophy Wall"
    wall = site[start:]
    for adv in facts["advisories"]:
        ghsa_id = adv["ghsa_id"]
        assert ghsa_id in wall, f"#advisories Trophy Wall is missing {ghsa_id}"
    assert "7 real-world sandbox-verified" not in site


def test_pvr_90day_embargo_withholds_triage_repo_names() -> None:
    withheld = [r for r in _receipts() if r.get("state") != "published"]
    if not withheld:
        return

    slugs: set[str] = set()
    for receipt in withheld:
        url = str(receipt.get("html_url", ""))
        match = re.search(r"github\.com/([^/\s]+)/([^/\s?#]+)", url)
        if not match:
            continue
        owner, repo = match.group(1), match.group(2).removesuffix(".git")
        slugs.add(f"{owner}/{repo}")
        slugs.add(repo)

    texts = [("configs/project_facts.toml", _read("configs/project_facts.toml"))]
    for rel in (
        "README.md",
        "site/index.html",
        "site/edere.html",
        "site/llms.txt",
        "site/papers/index.html",
        "site/papers/stratified-72.html",
        PAPER_TEX,
        JOSS_MD,
    ):
        texts.append((rel, _read(rel)))
    texts.extend(_grant_texts())

    for name, text in texts:
        lowered = text.lower()
        for slug in slugs:
            probe = slug.lower()
            if "/" not in probe and len(probe) < 8:
                continue
            assert probe not in lowered, f"{name} leaks embargoed repo {slug}"


def test_private_grants_and_advisories_never_tracked_in_git() -> None:
    gitignore = _read(".gitignore")
    for required_rule in ("results/grants/", "results/cve_hunt_*/", "results/secgym_private/"):
        assert required_rule in gitignore, f".gitignore missing {required_rule}"
    if not (REPO_ROOT / ".git").exists():
        return
    proc = subprocess.run(
        ["git", "ls-files", "results/grants", "results/secgym_private", "results/cve_hunt_*"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line for line in proc.stdout.splitlines() if line.strip()]
    assert not tracked, f"Private grant/advisory files must never be git-tracked: {tracked}"


def test_joss_and_zenodo_lineage_match_ssot() -> None:
    facts = _load_facts()
    summary = facts["advisories_summary"]
    citations = facts["citations"]
    joss = _read(JOSS_MD)
    expected_summary = (
        f"{summary['total_count']} coordinated upstream security disclosures, "
        f"{summary['critical_count']} Critical, {summary['high_count']} High, "
        f"and {summary['medium_count']} Medium"
    )
    assert expected_summary in joss, f"{JOSS_MD} drifted from advisories_summary"
    for adv in facts["advisories"]:
        if adv["state"] == "published":
            assert adv["ghsa_id"] in joss, f"{JOSS_MD} missing published {adv['ghsa_id']}"
    zenodo = json.loads(_read(".zenodo.json"))
    rel_ids = {item["identifier"] for item in zenodo.get("related_identifiers", [])}
    assert citations["v3_zenodo_doi"] in rel_ids
    assert citations["v4_zenodo_doi"] in rel_ids
    assert citations["v4_latest_zenodo_doi"] in rel_ids
    assert citations["v5_zenodo_doi"] in rel_ids
    assert citations["stratified72_zenodo_doi"] in rel_ids
    assert citations["stratified72_concept_doi"] in rel_ids
    for tex_rel in ("paper/tenet_appsec_v4/main.tex", "paper/engram_moe_v5/main.tex"):
        assert r"\newif\ifanon" in _read(tex_rel), f"{tex_rel} missing \\ifanon Double-Blind toggle"


def test_edere_storefront_v2_contracts_match_ssot() -> None:
    facts = _load_facts()
    edere_html = _read("site/edere.html")
    assert facts["citations"]["stratified72_zenodo_doi"] in edere_html
    assert "https://github.com/apps/edere-guard" in edere_html
    assert "https://foundry.tenet-lab.org/api/v1/edere/unlock" in edere_html
    assert "Contents: Read-only" in edere_html
    assert "up to 5 pushes/PR included" in edere_html
    assert "npx edere-eval init" in edere_html
    assert "https://github.com/mrAndreyIsachenko/edere-eval" in edere_html
    assert "uvx ereme-box diff-test" not in edere_html
    for expected_ep in (
        "featbit/featbit/pull/1094",
        "GHSA-965c-763c-88jm",
        "WordPress/wordpress-playground/pull/5009",
    ):
        assert expected_ep in edere_html
    assert "https://foundry.tenet-lab.org/api/v1/edere/public-pr-check" in edere_html
    assert 'id="pr-check-form"' in edere_html
    assert 'id="pr-url-input"' in edere_html
    assert "featbit/featbit#1094" in edere_html
    assert "GHSA-9x8x" in edere_html
