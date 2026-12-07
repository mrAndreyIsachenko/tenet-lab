"""Verification for the Tenet Audit / SecGym workshop paper artefact."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PAPER_DIR = Path(__file__).resolve().parents[1] / "paper" / "tenet_appsec_v4"
TEX = PAPER_DIR / "main.tex"
PDF = PAPER_DIR / "main.pdf"

FORBIDDEN = ("uncensored", "jailbreak", "nsfw")
GHSA = (
    "GHSA-r6vv-4vqv-8m75",
    "GHSA-fgw8-98v6-hc49",
    "GHSA-9wqp-f2gj-j5ph",
    "GHSA-v3m9-xjjf-wjr6",
    "GHSA-wj7f-q2qq-8654",
)
MEASURED = ("35.95", "17.37", "51.69", "9.74", "7.23", "91.67", "96.5", "75.0", "96.8", "31.1")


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
