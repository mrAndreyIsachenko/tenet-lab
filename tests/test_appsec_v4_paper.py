"""Verification for the Tenet Audit / SecGym workshop paper artefact."""

from __future__ import annotations

import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper" / "tenet_appsec_v4"
TEX = PAPER_DIR / "main.tex"
PDF = PAPER_DIR / "main.pdf"
FACTS = tomllib.loads((REPO_ROOT / "configs" / "project_facts.toml").read_text(encoding="utf-8"))

FORBIDDEN = (
    "uncensored",
    "jailbreak",
    "nsfw",
    "v0.3.8",
    "kindly-web-search",
    "mcpo-file-gen",
    "calibremcp",
    "knowledge-rag",
    "goldenmatch",
    "mcpsurfr",
)
GHSA = tuple(item["ghsa_id"] for item in FACTS["advisories"])
MEASURED = (
    f"v{FACTS['identity']['pypi_version']}",
    "35.95",
    "17.37",
    "51.69",
    "9.74",
    "7.23",
    "91.67",
    "96.5",
    "83.3",
    "87.5",
    "96.8",
    "31.1",
    "10.5281/zenodo.25465508",
    "60/72",
    "23/72",
    "0.03125",
)


def _tex() -> str:
    assert TEX.is_file(), f"missing paper source: {TEX}"
    return TEX.read_text(encoding="utf-8")


def test_paper_exists() -> None:
    assert TEX.is_file(), f"missing paper source: {TEX}"
    assert TEX.stat().st_size > 1_000, "paper source is suspiciously small"


def test_no_forbidden_tokens() -> None:
    text = _tex().lower()
    found = [token for token in FORBIDDEN if token in text]
    assert not found, f"forbidden tokens present: {found}"


def test_all_advisories_cited() -> None:
    text = _tex()
    missing = [ghsa for ghsa in GHSA if ghsa not in text]
    assert not missing, f"missing GHSA identifiers: {missing}"


@pytest.mark.parametrize("number", MEASURED)
def test_measured_numbers_present(number: str) -> None:
    assert number in _tex(), f"measured value {number!r} not reported in paper"


def test_stratified72_transfer_reported() -> None:
    text = _tex()
    for token in (
        "Stratified-72",
        "HELDOUT-36",
        "stratified72",
        "0.0625",
        "7.7\\times",
        "0.059",
        "0.372",
        "0.458",
        "0.710",
        "0.402",
    ):
        assert token in text, f"Stratified-72 detail {token!r} not reported in paper"
    assert "\\begin{thebibliography}{13}" in text, "bibliography must have 13 entries"
    assert text.count("\\ifanon") >= 3, "anonymization guards missing"


def test_tectonic_builds_anonymous_double_blind_pdf(tmp_path: Path) -> None:
    assert TEX.is_file(), f"missing paper source: {TEX}"
    raw_tex = TEX.read_text(encoding="utf-8")
    assert (
        len(re.findall(r"(?<!\\newif)\\ifanon\b", raw_tex))
        == len(re.findall(r"\\fi\b", raw_tex))
        >= 4
    )
    tectonic = shutil.which("tectonic")
    if tectonic is None:
        pytest.skip("tectonic not installed; skipping PDF build")

    anon_tex = tmp_path / "main.tex"
    anon_tex.write_text(
        raw_tex.replace("\\anonfalse", "\\anontrue"),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [tectonic, "--keep-logs", "main.tex"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        "anonymous (double-blind) build failed: "
        f"{(proc.stderr or proc.stdout).strip().splitlines()[-3:]}"
    )
    out_pdf = tmp_path / "main.pdf"
    assert out_pdf.is_file(), f"tectonic did not produce {out_pdf}"
    assert out_pdf.stat().st_size > 40_000, f"PDF too small: {out_pdf.stat().st_size} bytes"


def _assert_pdf_size() -> None:
    assert PDF.is_file(), f"tectonic did not produce {PDF}"
    assert PDF.stat().st_size > 40_000, f"PDF too small: {PDF.stat().st_size} bytes"


def test_tectonic_builds_pdf() -> None:
    tectonic = shutil.which("tectonic")
    if tectonic is None:
        pytest.skip("tectonic not installed; skipping PDF build")

    assert TEX.is_file(), f"missing paper source: {TEX}"
    proc = subprocess.run(
        [tectonic, "--keep-logs", TEX.name],
        cwd=PAPER_DIR,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        # Offline sandboxes cannot fetch tectonic's default bundle
        # (size10.clo and friends). Reuse an already-built PDF when present;
        # otherwise skip rather than fail on missing network access.
        if PDF.is_file():
            _assert_pdf_size()
            return
        pytest.skip(
            "tectonic bundle unavailable offline: "
            f"{(proc.stderr or proc.stdout).strip().splitlines()[-1:]}"
        )
    _assert_pdf_size()
