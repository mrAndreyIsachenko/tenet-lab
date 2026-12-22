"""CPU regression tests for the Tenet v4 static HF Space and hub surfaces."""

# ruff: noqa: E501

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
for _entry in (ROOT, ROOT / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import scripts.hub.create_profile_readme as _profile_mod  # noqa: E402
from scripts.hub.create_tenet_collection import V4_ITEMS  # noqa: E402
from scripts.hub.deploy_tenet_v4_space import (  # noqa: E402
    FORBIDDEN,
    V4_MODEL_SPECS,
    build_space_bundle,
    deploy_space,
)

FACTS_PATH = ROOT / "configs" / "project_facts.toml"
RECEIPT_GLOB = "cve_hunt_*/verified_advisories/*/submitted_ghsa_receipt.json"
SPACE_ID = "tenet-lab/tenet-fit-and-secgym"
PAYLOAD_RE = re.compile(
    r'<script id="tenet-data" type="application/json">(.*?)</script>', re.DOTALL
)
CWE_IDS = {"CWE-22", "CWE-918", "CWE-89", "CWE-639"}
PLE_SPECS = {
    "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF",
}
FUNNEL = (
    "https://huggingface.co/tenet-lab",
    "https://github.com/tenet-lab/SecGym-Eval",
    "/edere.html",
)
FORBIDDEN_FUNNEL = ("?buy=", "?early=", "#pricing", "#early-access")


def _facts() -> dict[str, Any]:
    return tomllib.loads(FACTS_PATH.read_text(encoding="utf-8"))


def _bundle(tmp_path: Path) -> tuple[str, str]:
    build_space_bundle(tmp_path)
    return (tmp_path / "README.md").read_text(encoding="utf-8"), (
        tmp_path / "index.html"
    ).read_text(encoding="utf-8")


def _payload(html: str) -> dict[str, Any]:
    match = PAYLOAD_RE.search(html)
    assert match is not None, "index.html is missing the #tenet-data JSON payload"
    return json.loads(match.group(1).replace("<\\/", "</"))


def _receipt_slugs() -> set[str]:
    results = ROOT / "results"
    if not results.is_dir():
        return set()
    slugs: set[str] = set()
    for path in sorted(results.glob(RECEIPT_GLOB)):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt.get("state") == "published":
            continue
        match = re.search(r"github\.com/([^/\s]+)/([^/\s?#]+)", str(receipt.get("html_url", "")))
        if match:
            owner, repo = match.group(1), match.group(2).removesuffix(".git")
            slugs.update({f"{owner}/{repo}", repo})
    return slugs


def test_space_bundle_frontmatter_and_hub_links(tmp_path: Path) -> None:
    readme, _ = _bundle(tmp_path)
    frontmatter = yaml.safe_load(readme.split("---", 2)[1])
    expected_models = [spec["repo_id"] for spec in V4_MODEL_SPECS]
    assert frontmatter["sdk"] == "static"
    assert frontmatter["colorFrom"] in {
        "red",
        "yellow",
        "green",
        "blue",
        "indigo",
        "purple",
        "pink",
        "gray",
    }
    assert len(frontmatter["short_description"]) <= 60
    assert frontmatter["license"] == "apache-2.0"
    assert frontmatter["datasets"] == ["tenet-lab/SecGym-Eval"]
    assert frontmatter["models"] == expected_models
    assert len(expected_models) == 6
    assert all(
        repo.startswith("tenet-lab/") and repo.endswith("-v4-GGUF") for repo in expected_models
    )
    assert (SPACE_ID, "space") in {(item_id, kind) for item_id, kind, _ in V4_ITEMS}
    org_builder = getattr(_profile_mod, "build_org_profile_readme", None)
    if callable(org_builder):
        assert f"huggingface.co/spaces/{SPACE_ID}" in org_builder()


def test_space_html_payload_ssot_and_funnel_ctas(tmp_path: Path) -> None:
    readme, html = _bundle(tmp_path)
    data = _payload(html)
    facts = _facts()
    identity = facts["identity"]
    models = data["models"]
    assert len(models) == 6
    ple_specs = {m["repo_id"]: m for m in models if m["has_ple"]}
    assert set(ple_specs) == PLE_SPECS
    assert all(m["ple_ram_gib"] == 10.73 for m in ple_specs.values())
    episodes = data["episodes"]
    assert len(episodes) == 8
    assert len([e for e in episodes if e["is_vulnerable"]]) == 4
    assert len([e for e in episodes if not e["is_vulnerable"]]) == 4
    assert {e["cwe_id"] for e in episodes} == CWE_IDS
    advisories = data["advisories"]
    assert len(advisories) == facts["advisories_summary"]["total_count"]
    assert {a["ghsa_id"] for a in advisories} == {a["ghsa_id"] for a in facts["advisories"]}
    assert identity["pypi_version"] in html
    assert identity["github_url"] in html
    assert facts["citations"]["v4_zenodo_doi"] in html
    assert facts["citations"]["v3_zenodo_doi"] in html
    for marker in FUNNEL:
        assert marker in html, f"index.html is missing funnel marker {marker}"
    for label, text in (("README.md", readme), ("index.html", html)):
        for forbidden in FORBIDDEN_FUNNEL:
            assert forbidden not in text, f"{label} contains forbidden funnel marker {forbidden!r}"


def test_space_grant_safe_and_90day_pvr_guard(tmp_path: Path) -> None:
    readme, html = _bundle(tmp_path)
    for label, text in (("README.md", readme), ("index.html", html)):
        lowered = text.lower()
        for bad in FORBIDDEN:
            assert bad not in lowered, f"{label} contains forbidden string {bad!r}"
    for slug in _receipt_slugs():
        probe = slug.lower()
        if "/" not in probe and len(probe) < 8:
            continue
        assert probe not in readme.lower(), f"README.md leaks embargoed repo {slug}"
        assert probe not in html.lower(), f"index.html leaks embargoed repo {slug}"


class _FakeHfApi:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.uploaded: list[dict[str, Any]] = []

    def create_repo(self, **kwargs: Any) -> None:
        self.created.append(kwargs)

    def upload_file(self, **kwargs: Any) -> None:
        self.uploaded.append(kwargs)


def test_deploy_space_mock_hf_api(tmp_path: Path, monkeypatch: Any) -> None:
    import scripts.hub.deploy_tenet_v4_space as space_mod

    monkeypatch.setattr(space_mod, "EVAL_PATH", tmp_path / "missing_eval.jsonl")
    monkeypatch.setattr(space_mod, "H2H_PATH", tmp_path / "missing_h2h.json")
    fake_api = _FakeHfApi()
    url = deploy_space(tmp_path, api=fake_api, token="hf_dummy")
    assert url == f"https://huggingface.co/spaces/{SPACE_ID}"
    assert fake_api.created == [
        {"repo_id": SPACE_ID, "repo_type": "space", "space_sdk": "static", "exist_ok": True}
    ]
    assert {item["path_in_repo"] for item in fake_api.uploaded} == {"README.md", "index.html"}
    assert all(
        item["repo_id"] == SPACE_ID and item["repo_type"] == "space" for item in fake_api.uploaded
    )
    assert all(Path(item["path_or_fileobj"]).is_file() for item in fake_api.uploaded)
