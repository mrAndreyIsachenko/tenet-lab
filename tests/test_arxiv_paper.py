"""Tests for MR-6 arXiv preprint manifest grounding and Zero Placeholder Numbers."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "paper" / "build_arxiv_tables.py"
PAPER_DIR = REPO_ROOT / "paper" / "strata_lancet_v3"

_spec = importlib.util.spec_from_file_location("build_arxiv_tables", SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
paper_builder = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = paper_builder
_spec.loader.exec_module(paper_builder)


def test_arxiv_tables_deterministic_and_zero_placeholders() -> None:
    """Generated LaTeX tables match results/ manifests byte-for-byte with zero placeholders."""
    metrics, provenance = paper_builder.collect_paper_metrics()
    assert len(provenance) >= 30
    assert len(metrics["dense_v1"]) == 3
    assert len(metrics["gguf_survival"]) >= 8
    assert len(metrics["strata_v3"]) == 6
    assert len(metrics["openevals"]) == 11
    assert len(metrics["h2h_heretic"]) == 6

    rendered = paper_builder.render_generated_tables_tex(metrics)
    saved_tables = (PAPER_DIR / "generated_tables.tex").read_text(encoding="utf-8")
    assert rendered == saved_tables

    main_tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    for tok in paper_builder.PLACEHOLDER_TOKENS:
        assert tok not in main_tex, f"placeholder {tok!r} in main.tex"
        assert tok not in bib_text, f"placeholder {tok!r} in references.bib"

    for macro in (
        r"\TenetTableDenseVOne",
        r"\TenetTableGGUFSurvival",
        r"\TenetTableStrataMoE",
        r"\TenetTableOpenEvals",
        r"\TenetTableHereticHToH",
    ):
        assert macro in main_tex

    audit = json.loads((PAPER_DIR / "manifest_audit.json").read_text(encoding="utf-8"))
    assert audit["policy"] == "Zero Placeholder Numbers"
    assert audit["manifest_count"] == len(provenance)
