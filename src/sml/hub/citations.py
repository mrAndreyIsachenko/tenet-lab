"""Citation metadata resolution and rendering for Tenet model/dataset cards.

Stdlib-only (no torch, no third-party imports) so it can be loaded
standalone in torch-free virtualenvs (``.tools/mlx-venv``).
"""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path
from typing import Any

_ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")


def load_citations_manifest() -> dict[str, Any]:
    """Load the sibling ``citations.toml`` manifest."""
    return tomllib.loads(Path(__file__).with_name("citations.toml").read_text(encoding="utf-8"))


def normalize_arxiv_id(raw: str | None) -> str | None:
    """Normalize an arXiv identifier, returning ``None`` when unset."""
    if raw is None:
        return None
    value = raw.strip()
    if not value:
        return None
    lowered = value.lower()
    if lowered.startswith("arxiv:"):
        value = value[len("arxiv:") :].strip()
    elif lowered.startswith("https://arxiv.org/abs/"):
        value = value[len("https://arxiv.org/abs/") :].strip()
    elif lowered.startswith("http://arxiv.org/abs/"):
        value = value[len("http://arxiv.org/abs/") :].strip()
    if not _ARXIV_RE.match(value):
        raise ValueError(f"invalid arXiv id: {raw!r}")
    return value


def normalize_doi(raw: str | None) -> str | None:
    """Normalize a DOI, returning ``None`` when unset."""
    if raw is None:
        return None
    value = raw.strip()
    if not value:
        return None
    lowered = value.lower()
    if lowered.startswith("doi:"):
        value = value[len("doi:") :].strip()
    elif lowered.startswith("https://doi.org/"):
        value = value[len("https://doi.org/") :].strip()
    elif lowered.startswith("http://doi.org/"):
        value = value[len("http://doi.org/") :].strip()
    if not _DOI_RE.match(value):
        raise ValueError(f"invalid DOI: {raw!r}")
    return value


def resolve_citation_metadata(
    *,
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_manifest: bool = False,
) -> dict[str, str | None]:
    """Resolve the (arxiv_id, doi) pair from args, env vars and the manifest."""
    if not use_manifest:
        return {"arxiv_id": normalize_arxiv_id(arxiv_id), "doi": normalize_doi(doi)}
    manifest = load_citations_manifest()
    raw_arxiv = (
        arxiv_id
        if arxiv_id is not None
        else (os.environ.get("TENET_ARXIV_ID") or manifest.get("arxiv_id"))
    )
    raw_doi = (
        doi
        if doi is not None
        else (os.environ.get("TENET_ZENODO_DOI") or manifest.get("zenodo_doi"))
    )
    return {
        "arxiv_id": normalize_arxiv_id(raw_arxiv if isinstance(raw_arxiv, str) else None),
        "doi": normalize_doi(raw_doi if isinstance(raw_doi, str) else None),
    }


def citation_tags(
    *,
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_manifest: bool = False,
) -> list[str]:
    """Return hub tags (``arxiv:<id>``, ``doi:<doi>``) for resolved metadata."""
    meta = resolve_citation_metadata(arxiv_id=arxiv_id, doi=doi, use_manifest=use_manifest)
    tags: list[str] = []
    if meta.get("arxiv_id"):
        tags.append(f"arxiv:{meta['arxiv_id']}")
    if meta.get("doi"):
        tags.append(f"doi:{meta['doi']}")
    return tags


def render_citation_section(
    *,
    repo_url: str = "https://github.com/mrAndreyIsachenko/tenet-lab",
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_manifest: bool = False,
    dataset_mode: bool = False,
) -> str:
    """Render a ``## Citation`` section with links plus a BibTeX fence."""
    meta = resolve_citation_metadata(arxiv_id=arxiv_id, doi=doi, use_manifest=use_manifest)
    manifest = load_citations_manifest()
    resolved_arxiv = meta.get("arxiv_id")
    resolved_doi = meta.get("doi")

    lines: list[str] = ["## Citation", ""]
    if resolved_arxiv:
        lines.append(f"- Paper: <https://arxiv.org/abs/{resolved_arxiv}>")
    if resolved_doi:
        lines.append(f"- Zenodo DOI: <https://doi.org/{resolved_doi}>")
    lines.append(f"- Code: <{repo_url}>")
    lines.append("")
    lines.append("```bibtex")

    if resolved_arxiv:
        entry_type = "article"
    elif dataset_mode:
        entry_type = "misc"
    else:
        entry_type = "software"

    lines.append(f"@{entry_type}{{isachenko2026tenet,")
    lines.append(f"  author = {{{manifest.get('author_bibtex', 'Isachenko, Andrey')}}},")
    lines.append(f"  title = {{{manifest.get('paper_title')}}},")
    lines.append(f"  year = {{{manifest.get('year', 2026)}}},")
    if resolved_arxiv:
        lines.append(f"  eprint = {{{resolved_arxiv}}},")
        lines.append("  archivePrefix = {arXiv},")
        lines.append("  primaryClass = {cs.CL},")
    if resolved_doi:
        lines.append(f"  doi = {{{resolved_doi}}},")
    lines.append(f"  howpublished = {{\\url{{{repo_url}}}}},")
    lines.append("}")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)
