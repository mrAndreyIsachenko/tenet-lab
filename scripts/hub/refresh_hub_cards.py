#!/usr/bin/env python3
"""Refresh README.md model cards across all Tenet Hugging Face repos.

Fixes:
1. GGUF ``base_model`` YAML array ``[upstream_base, parent_tenet_repo]`` so
   GGUFs appear in the Quantizations tree on upstream model pages.
2. Removes stale ``MATH-500 | 0.00`` rows and adds full OpenEvals tables +
   ``model-index`` frontmatter from ``results/external_evals/<id>.json``.
3. Fixes hardcoded ``Tenet v1 Collection`` links on v2/v3 cards, adds
   ``language: [en, zh, ru]``, and adds ``mtp``/``speculative-decoding`` tags
   for MTP-capable models.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from scripts.hub.build_gguf_ladder import BASE_MODELS  # noqa: E402

from sml.hub import citations as _citations  # noqa: E402
from sml.hub.model_card import (  # noqa: E402
    COMMUNITY_BASALT_BUILDS,
    TENET_MLX_REPOS,
    TENET_V2_GGUF_REPOS,
    _basalt_inference_section,
    _community_gguf_section,
    _external_benchmarks_section,
    _gguf_callout_section,
    _is_moe_for_card,
    _is_mtp_model,
    _tenet_cli_callout_section,
    _why_tenet_table,
    apply_unified_tenet_card_chrome,
    generate_tenet_gguf_model_card,
    generate_tenet_mlx_model_card,
    infer_tenet_collection_version,
    render_model_index_yaml,
)
from sml.hub.validator import verify_gguf_repo_metadata  # noqa: E402

HF_NAMESPACE = "mr-andrey-isachenko"

# The CKA-GGUF recipe repo predates the ``TENET_V2_GGUF_REPOS`` registry and
# is not tracked there, so it is seeded explicitly.
_LEGACY_GGUF_REPOS: dict[str, tuple[str, str]] = {
    "Tenet-8B-Llama3.1-Unslop-v1-CKA-GGUF": (
        "Tenet-8B-Llama3.1-Unslop-v1",
        "meta-llama/Llama-3.1-8B-Instruct",
    ),
}

GGUF_REPOS: dict[str, tuple[str, str]] = {
    **_LEGACY_GGUF_REPOS,
    **{
        gguf_name: (model_id, BASE_MODELS[model_id])
        for model_id, gguf_name in TENET_V2_GGUF_REPOS.items()
        if model_id in BASE_MODELS
    },
}

MLX_REPOS: dict[str, tuple[str, str]] = {
    mlx_name: (model_id, BASE_MODELS.get(model_id, ""))
    for model_id, mlx_name in TENET_MLX_REPOS.items()
}


def _load_day0_specs_safe() -> dict[str, dict[str, Any]]:
    """Load dynamic Day-0 model specs, tolerating a missing registry module."""
    try:
        from sml.hub.day0_registry import load_all_day0_specs
    except ImportError:
        return {}
    try:
        specs = load_all_day0_specs()
    except Exception:  # pragma: no cover - defensive against malformed specs
        return {}
    return specs if isinstance(specs, dict) else {}


def _merged_gguf_repos() -> dict[str, tuple[str, str]]:
    """Return the static GGUF registry merged with dynamic Day-0 specs."""
    merged = dict(GGUF_REPOS)
    for model_id, spec in _load_day0_specs_safe().items():
        repo_name = spec.get("gguf_repo_name")
        base_model = spec.get("base_model") or BASE_MODELS.get(model_id, "")
        if repo_name:
            merged[str(repo_name)] = (model_id, str(base_model))
    return merged


def _merged_mlx_repos() -> dict[str, tuple[str, str]]:
    """Return the static MLX registry merged with dynamic Day-0 specs."""
    merged = dict(MLX_REPOS)
    for model_id, spec in _load_day0_specs_safe().items():
        repo_name = spec.get("mlx_repo_name")
        base_model = spec.get("base_model") or BASE_MODELS.get(model_id, "")
        if repo_name:
            merged[str(repo_name)] = (model_id, str(base_model))
    return merged


COLLECTION_LINKS = {
    "v3": (
        "[Tenet v3 Collection]"
        "(https://huggingface.co/collections/mr-andrey-isachenko/"
        "tenet-v3-strata-and-tier-aware-moe-lancet-h21-h22-6b095c687e525659415bd6f1)"
    ),
    "v2": (
        "[Tenet v2 Collection]"
        "(https://huggingface.co/collections/mr-andrey-isachenko/"
        "tenet-v2-thinking-safe-tri-anchor-unslop-and-domain-cka-gguf-6b00aec98d01429c224654d4)"
    ),
    "v1": (
        "[Tenet v1 Collection]"
        "(https://huggingface.co/collections/mr-andrey-isachenko/"
        "tenet-v1-bi-projected-unslop-and-fp8-safe-llm-family-6afed2048ba13a74fb7e0fac)"
    ),
}


def _load_env_token() -> str:
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v.strip("\"'"))
    return os.environ["HF_TOKEN"]


def _load_eval_metrics(model_id: str) -> dict[str, Any] | None:
    eval_path = Path("results/external_evals") / f"{model_id}.json"
    if not eval_path.exists():
        return None
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    arms = data.get("arms")
    comparison = (
        {"arms": arms, "deltas_vs_naive": data.get("deltas_vs_naive")}
        if isinstance(arms, dict)
        else None
    )
    after = data.get("after")
    if isinstance(after, dict) and isinstance(after.get("scores"), dict):
        merged = dict(after)
        if isinstance(data.get("external_benchmarks"), dict):
            merged.setdefault("external_benchmarks", data["external_benchmarks"])
        if comparison is not None:
            merged.setdefault("external_benchmarks_comparison", comparison)
        return merged
    if comparison is not None:
        merged = dict(data)
        merged.setdefault("external_benchmarks_comparison", comparison)
        return merged
    return data


def _load_foundry_metrics(model_id: str) -> dict[str, Any]:
    for root in (Path("results/tenet_releases"), Path("results/tenet_v3_foundry")):
        summary_path = root / model_id / "foundry_summary.json"
        if not summary_path.exists():
            continue
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        merged: dict[str, Any] = {}
        for section in ("h21", "h22", "fight_card_gate"):
            if isinstance(data.get(section), dict):
                merged[section] = data[section]
                merged.update(data[section])
        if merged:
            return merged
    return {}


def _extract_quant_from_filename(filename: str) -> str | None:
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", Path(filename).stem)
    for q in (
        "IQ2_XS",
        "Q8_0",
        "Q6_K",
        "Q5_K_M",
        "Q4_K_M",
        "IQ4_XS",
        "IQ3_M",
        "Q3_K_M",
        "Q2_K",
        "BF16",
        "F16",
    ):
        if stem.endswith(f"-{q}") or stem.endswith(f"-{q.lower()}"):
            return q
    return None


def _refresh_gguf_repo(
    api: HfApi,
    repo_name: str,
    parent_model_id: str,
    base_model: str,
    *,
    dry_run: bool,
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = False,
) -> str:
    repo_id = f"{HF_NAMESPACE}/{repo_name}"
    try:
        tree = list(api.list_repo_tree(repo_id=repo_id, recursive=False))
    except HfHubHTTPError:
        return "not_found"
    quant_files: dict[str, dict[str, Any]] = {}
    all_files: list[str] = []
    mmproj_filename = "mmproj-model-f16.gguf"
    for item in tree:
        path = getattr(item, "path", "")
        all_files.append(path)
        if path.endswith(".gguf"):
            size_bytes = getattr(item, "size", None) or 0
            if Path(path).name.lower().startswith("mmproj"):
                mmproj_filename = path
                quant_files["MMPROJ"] = {
                    "path": path,
                    "size": f"{size_bytes / 1e9:.2f} GB" if size_bytes else None,
                    "size_bytes": size_bytes,
                }
                continue
            q = _extract_quant_from_filename(path)
            if q:
                entry = quant_files.setdefault(q, {"path": path, "size_bytes": 0, "shards": []})
                entry["size_bytes"] += size_bytes
                entry["shards"].append(path)
                entry["path"] = sorted(entry["shards"])[0]

    for q, entry in quant_files.items():
        if q == "MMPROJ":
            continue
        shards = sorted(entry.get("shards") or [])
        entry["shards"] = shards
        entry["shard_count"] = len(shards)
        total_bytes = entry.get("size_bytes") or 0
        if len(shards) <= 1:
            entry["size"] = f"{total_bytes / 1e9:.2f} GB" if total_bytes else None
        else:
            entry["size"] = None

    cka_recipe: dict[str, Any] | None = None
    if "cka_quant_recipe.json" in all_files:
        local_recipe = hf_hub_download(repo_id=repo_id, filename="cka_quant_recipe.json")
        cka_recipe = json.loads(Path(local_recipe).read_text(encoding="utf-8"))

    metrics = _load_eval_metrics(parent_model_id)
    new_readme = generate_tenet_gguf_model_card(
        parent_model_id,
        base_model,
        hf_namespace=HF_NAMESPACE,
        gguf_repo_name=repo_name,
        quant_files=quant_files or None,
        cka_recipe=cka_recipe,
        metrics=metrics,
        has_mmproj="MMPROJ" in quant_files,
        mmproj_filename=mmproj_filename,
        arxiv_id=arxiv_id,
        doi=doi,
        use_citation_manifest=use_citation_manifest,
    )

    report = verify_gguf_repo_metadata(
        new_readme,
        expected_parent_repo=f"{HF_NAMESPACE}/{parent_model_id}",
        expected_base_model=base_model,
    )
    if not report["ready"]:
        raise RuntimeError(f"Validation failed for {repo_id}: {report['errors']}")

    old_readme = ""
    try:
        old_path = hf_hub_download(repo_id=repo_id, filename="README.md")
        old_readme = Path(old_path).read_text(encoding="utf-8")
    except (EntryNotFoundError, HfHubHTTPError):
        pass

    if new_readme.strip() == old_readme.strip():
        return "unchanged"

    if not dry_run:
        api.upload_file(
            path_or_fileobj=new_readme.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message=(
                "SEO & model-index refresh: link upstream base_model, OpenEvals, language, MTP tags"
            ),
        )
    return "updated"


def _patch_base_readme(
    model_id: str,
    text: str,
    eval_metrics: dict[str, Any] | None,
    foundry_metrics: dict[str, Any] | None = None,
    *,
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = False,
) -> str:
    if not text.startswith("---\n"):
        return text
    parts = text.split("\n---\n", 1)
    if len(parts) != 2:
        return text
    fm_raw, body = parts[0][4:], parts[1]
    fm_raw = fm_raw.rstrip() + "\n"

    m_rev = re.search(r"-v(\d+)(?:\.\d+)?$", model_id)
    major_rev = int(m_rev.group(1)) if m_rev else 0

    # 0. Drop previously injected citation tags so they can be re-applied
    # idempotently from the current args / manifest.
    fm_raw = re.sub(r"^[ \t]*- (?:arxiv|doi):[^\n]*\n?", "", fm_raw, flags=re.MULTILINE)

    # 1. Add language: [en, zh, ru] if missing
    if not re.search(r"^language:", fm_raw, flags=re.MULTILINE):
        fm_raw = re.sub(
            r"^(license:[^\n]*\n)",
            r"\1language: [en, zh, ru]\n",
            fm_raw,
            count=1,
            flags=re.MULTILINE,
        )

    # 1.5. Link official Tenet datasets if missing
    if not re.search(r"^datasets:", fm_raw, flags=re.MULTILINE):
        ds_line = (
            f"datasets: [{HF_NAMESPACE}/Tenet-Contrast-TriAnchor, "
            f"{HF_NAMESPACE}/Tenet-Unslop-Arena-Bench, "
            f"{HF_NAMESPACE}/Tenet-Incident-SQL-RLVR]\n"
        )
        fm_raw = re.sub(
            r"^(license:[^\n]*\n)",
            rf"\1{ds_line}",
            fm_raw,
            count=1,
            flags=re.MULTILINE,
        )

    # 2. Add mtp / speculative-decoding tags if MTP model
    if _is_mtp_model(model_id):
        for tag in ("mtp", "speculative-decoding"):
            if f"\n- {tag}" not in fm_raw:
                fm_raw = re.sub(
                    r"(^tags:\n(?:- [^\n]+\n)+)",
                    rf"\1- {tag}\n",
                    fm_raw,
                    count=1,
                    flags=re.MULTILINE,
                )

    # 2.5. Add basalt tag for community Basalt build models
    if model_id in COMMUNITY_BASALT_BUILDS and "\n- basalt" not in fm_raw:
        fm_raw = re.sub(
            r"(^tags:\n(?:- [^\n]+\n)+)",
            r"\1- basalt\n",
            fm_raw,
            count=1,
            flags=re.MULTILINE,
        )

    # 2.6. Apply citation tags from args / manifest (idempotent).
    cite_tags = _citations.citation_tags(
        arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
    )
    if cite_tags:
        tag_lines = "".join(f"- {tag}\n" for tag in cite_tags)
        if re.search(r"^tags:", fm_raw, flags=re.MULTILINE):
            fm_raw = re.sub(
                r"(^tags:\n(?:[ \t]*- [^\n]*\n)+)",
                lambda match: match.group(1) + tag_lines,
                fm_raw,
                count=1,
                flags=re.MULTILINE,
            )
        else:
            fm_raw = f"{fm_raw.rstrip()}\ntags:\n{tag_lines}"

    # 3. Inject/replace model-index if we have local eval metrics
    if eval_metrics:
        model_index_block = render_model_index_yaml(model_id, eval_metrics).strip()
        if model_index_block:
            fm_stripped = re.sub(
                r"\n?model-index:\n(?:[ \t]+[^\n]*\n?|- [^\n]*\n?)*",
                "\n",
                fm_raw,
            ).rstrip()
            fm_raw = f"{fm_stripped}\n{model_index_block}"

    # 3.5 Ensure base_model_relation & pure-safetensors tags for v3+ base repos
    if major_rev >= 3:
        fm_raw = re.sub(r"^[ \t]*-[ \t]+gguf[ \t]*\n", "", fm_raw, flags=re.MULTILINE)
        if re.search(r"^base_model:", fm_raw, flags=re.MULTILINE) and not re.search(
            r"^base_model_relation:", fm_raw, flags=re.MULTILINE
        ):
            fm_raw = re.sub(
                r"^(base_model:[^\n]*\n)",
                r"\1base_model_relation: finetune\n",
                fm_raw,
                count=1,
                flags=re.MULTILINE,
            )

    # 4. Fix collection link in body
    if major_rev >= 3:
        col_link = COLLECTION_LINKS["v3"]
    elif "-v2" in model_id:
        col_link = COLLECTION_LINKS["v2"]
    else:
        col_link = COLLECTION_LINKS["v1"]

    body = body.replace(
        "[Tenet v1 Collection (`mr-andrey-isachenko`)](https://huggingface.co/mr-andrey-isachenko)",
        col_link,
    )

    # 5. Strip stale MATH-500 | 0.00 row
    body = re.sub(r"^\| MATH-500 \| 0\.00 \|\n", "", body, flags=re.MULTILINE)

    # 6. Refresh or insert ## External Benchmarks from local eval JSON
    if eval_metrics:
        ext_sec = _external_benchmarks_section(eval_metrics).strip()
        if ext_sec:
            if "## External Benchmarks" in body:
                body = re.sub(
                    r"## External Benchmarks\n.*?(?=\n## |\Z)",
                    ext_sec + "\n",
                    body,
                    count=1,
                    flags=re.DOTALL,
                )
            elif "## Quickstart" in body:
                body = body.replace(
                    "## Quickstart",
                    f"{ext_sec}\n\n## Quickstart",
                    1,
                )
            elif "## Limitations" in body:
                body = body.replace(
                    "## Limitations",
                    f"{ext_sec}\n\n## Limitations",
                    1,
                )

    # 6.2. Replace ## Why Tenet instead of Naive Abliteration? using local foundry telemetry
    if foundry_metrics and "## Why Tenet instead of Naive Abliteration?" in body:
        why_sec = _why_tenet_table({**(eval_metrics or {}), **foundry_metrics}).strip()
        if why_sec:
            body = re.sub(
                r"## Why Tenet instead of Naive Abliteration\?\n.*?(?=\n## |\Z)",
                why_sec + "\n",
                body,
                count=1,
                flags=re.DOTALL,
            )

    # 6.4a. Resolve the upstream base model early for Screen #1 + CLI callouts.
    try:
        parsed_fm = yaml.safe_load(fm_raw) or {}
    except yaml.YAMLError:
        parsed_fm = {}
    raw_bm = parsed_fm.get("base_model") if isinstance(parsed_fm, dict) else None
    if isinstance(raw_bm, list):
        raw_bm = raw_bm[0] if raw_bm else None
    resolved_bm = (
        str(raw_bm)
        if isinstance(raw_bm, str) and raw_bm
        else (
            BASE_MODELS.get(model_id)
            or _load_day0_specs_safe().get(model_id, {}).get("base_model")
            or f"{HF_NAMESPACE}/{model_id}"
        )
    )

    # 6.4b. Apply the unified Tenet v4 badge bar and GitHub CTA blockquote.
    body = apply_unified_tenet_card_chrome(
        body,
        repo_or_model_id=model_id,
        collection_version=infer_tenet_collection_version(model_id, default="v1"),
    )

    # 6.5. Inject or upgrade Official GGUF + anti-bot banner on parent repo
    banner = _gguf_callout_section(model_id, HF_NAMESPACE).strip()
    if banner:
        if "Official GGUF quants available" not in body:
            if "\n## " in body:
                body = body.replace("\n## ", f"\n{banner}\n\n## ", 1)
        elif "Note on third-party automated quants" not in body or (
            model_id in TENET_MLX_REPOS and TENET_MLX_REPOS[model_id] not in body
        ):
            body = re.sub(
                r"> \*\*Official GGUF quants available:\*\*.*?(?=\n## |\Z)",
                banner + "\n",
                body,
                count=1,
                flags=re.DOTALL,
            )

    # 6.4c. Upgrade the Community GGUF section on parent repos with an
    # official companion GGUF registry entry.
    if model_id in TENET_V2_GGUF_REPOS and "## Community GGUF / Local Inference" in body:
        body = re.sub(
            r"## Community GGUF / Local Inference[^\n]*\n.*?(?=\n## |\Z)",
            _community_gguf_section(model_id, HF_NAMESPACE).strip() + "\n",
            body,
            count=1,
            flags=re.DOTALL,
        )

    # 6.4d. Inject or refresh the native Blackwell (Basalt) inference section.
    basalt_sec = _basalt_inference_section(model_id).strip()
    if basalt_sec:
        if "## Native Blackwell Inference (Basalt" in body:
            body = re.sub(
                r"## Native Blackwell Inference \(Basalt[^\n]*\n.*?(?=\n## |\Z)",
                basalt_sec + "\n",
                body,
                count=1,
                flags=re.DOTALL,
            )
        elif "## Deployment & inference" in body:
            body = body.replace(
                "## Deployment & inference", f"{basalt_sec}\n\n## Deployment & inference", 1
            )
        elif "## Intended Use & Safety Alignment Scope" in body:
            body = body.replace(
                "## Intended Use & Safety Alignment Scope",
                f"{basalt_sec}\n\n## Intended Use & Safety Alignment Scope",
                1,
            )
        else:
            body = f"{body.rstrip()}\n\n{basalt_sec}\n"

    # 8. Inject or refresh the Tenet CLI callout section.
    cli_sec = _tenet_cli_callout_section(resolved_bm, is_moe=_is_moe_for_card(model_id)).strip()
    if cli_sec:
        if "## Run Tenet on Custom Models & Merges (Apache-2.0 CLI)" in body:
            body = re.sub(
                r"## Run Tenet on Custom Models & Merges \(Apache-2\.0 CLI\)\n"
                r".*?(?=\n## |\Z)",
                lambda _m: cli_sec + "\n",
                body,
                count=1,
                flags=re.DOTALL,
            )
        else:
            body = f"{body.rstrip()}\n\n{cli_sec}\n"

    # 9. Inject or refresh the Citation section when requested or present.
    if arxiv_id or doi or use_citation_manifest or "## Citation" in body:
        citation_sec = _citations.render_citation_section(
            arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
        ).strip()
        if "## Citation" in body:
            body = re.sub(
                r"## Citation\n.*?(?=\n## |\Z)",
                lambda _m: citation_sec + "\n",
                body,
                count=1,
                flags=re.DOTALL,
            )
        else:
            body = f"{body.rstrip()}\n\n{citation_sec}\n"

    # Validate YAML frontmatter parses cleanly
    yaml.safe_load(fm_raw)
    return f"---\n{fm_raw.rstrip()}\n---\n{body}"


def _refresh_base_repo(
    api: HfApi,
    model_id: str,
    *,
    dry_run: bool,
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = False,
) -> str:
    repo_id = f"{HF_NAMESPACE}/{model_id}"
    try:
        old_path = hf_hub_download(repo_id=repo_id, filename="README.md")
    except (EntryNotFoundError, HfHubHTTPError):
        return "no_readme"
    old_readme = Path(old_path).read_text(encoding="utf-8")
    eval_metrics = _load_eval_metrics(model_id)
    foundry_metrics = _load_foundry_metrics(model_id)
    new_readme = _patch_base_readme(
        model_id,
        old_readme,
        eval_metrics,
        foundry_metrics,
        arxiv_id=arxiv_id,
        doi=doi,
        use_citation_manifest=use_citation_manifest,
    )
    if new_readme.strip() == old_readme.strip():
        return "unchanged"
    if not dry_run:
        api.upload_file(
            path_or_fileobj=new_readme.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message=(
                "SEO & OpenEvals refresh: collection link, language, MTP tags, model-index"
            ),
        )
    return "updated"


def _patch_mlx_readme(
    mlx_repo_name: str,
    parent_id: str,
    base_model: str,
    text: str,
    *,
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = False,
) -> str:
    """Idempotently refresh an MLX companion card without breaking metadata."""
    if not text.startswith("---\n"):
        text = f"---\n---\n{text}"
    parts = text.split("\n---\n", 1)
    if len(parts) != 2:
        return text
    fm_raw, body = parts[0][4:], parts[1]
    fm_raw = fm_raw.rstrip() + "\n"
    fm_raw = re.sub(r"^[ \t]*- (?:arxiv|doi):[^\n]*\n?", "", fm_raw, flags=re.MULTILINE)

    # Quantized MLX repos must keep these keys exact.
    if not re.search(r"^library_name:\s*mlx\s*$", fm_raw, flags=re.MULTILINE):
        fm_raw = f"{fm_raw.rstrip()}\nlibrary_name: mlx\n"
    if not re.search(r"^base_model_relation:\s*quantized\s*$", fm_raw, flags=re.MULTILINE):
        if re.search(r"^base_model:", fm_raw, flags=re.MULTILINE):
            fm_raw = re.sub(
                r"^(base_model:[^\n]*\n)",
                r"\1base_model_relation: quantized\n",
                fm_raw,
                count=1,
                flags=re.MULTILINE,
            )
        else:
            fm_raw = f"{fm_raw.rstrip()}\nbase_model_relation: quantized\n"

    cite_tags = _citations.citation_tags(
        arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
    )
    if cite_tags:
        tag_lines = "".join(f"- {tag}\n" for tag in cite_tags)
        if re.search(r"^tags:", fm_raw, flags=re.MULTILINE):
            fm_raw = re.sub(
                r"(^tags:\n(?:[ \t]*- [^\n]*\n)+)",
                lambda match: match.group(1) + tag_lines,
                fm_raw,
                count=1,
                flags=re.MULTILINE,
            )
        else:
            fm_raw = f"{fm_raw.rstrip()}\ntags:\n{tag_lines}"

    resolved_bm = (
        base_model
        or BASE_MODELS.get(parent_id)
        or _load_day0_specs_safe().get(parent_id, {}).get("base_model")
        or f"{HF_NAMESPACE}/{parent_id}"
    )
    cli_sec = _tenet_cli_callout_section(resolved_bm, is_moe=_is_moe_for_card(parent_id)).strip()
    if cli_sec:
        if "## Run Tenet on Custom Models & Merges (Apache-2.0 CLI)" in body:
            body = re.sub(
                r"## Run Tenet on Custom Models & Merges \(Apache-2\.0 CLI\)\n"
                r".*?(?=\n## |\Z)",
                lambda _m: cli_sec + "\n",
                body,
                count=1,
                flags=re.DOTALL,
            )
        else:
            body = f"{body.rstrip()}\n\n{cli_sec}\n"

    # 8b. Apply the unified Tenet v4 badge bar and GitHub CTA blockquote.
    body = apply_unified_tenet_card_chrome(
        body,
        repo_or_model_id=mlx_repo_name,
        collection_version=infer_tenet_collection_version(parent_id, default="v2"),
    )

    if arxiv_id or doi or use_citation_manifest or "## Citation" in body:
        citation_sec = _citations.render_citation_section(
            arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
        ).strip()
        if "## Citation" in body:
            body = re.sub(
                r"## Citation\n.*?(?=\n## |\Z)",
                lambda _m: citation_sec + "\n",
                body,
                count=1,
                flags=re.DOTALL,
            )
        else:
            body = f"{body.rstrip()}\n\n{citation_sec}\n"

    yaml.safe_load(fm_raw)
    return f"---\n{fm_raw.rstrip()}\n---\n{body}"


def _refresh_dataset_repo(
    api: HfApi,
    dataset_key: str,
    *,
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = False,
    dry_run: bool = False,
) -> str:
    """Refresh a public Tenet dataset card from its remote split table."""
    from scripts.data.export_tenet_datasets import (
        TENET_PUBLIC_DATASETS,
        render_dataset_card,
    )

    spec = TENET_PUBLIC_DATASETS.get(dataset_key)
    if not spec:
        for key, candidate in TENET_PUBLIC_DATASETS.items():
            if candidate.get("repo_name") == dataset_key:
                dataset_key = key
                spec = candidate
                break
    if not spec:
        return "unknown"
    repo_id = f"{HF_NAMESPACE}/{spec['repo_name']}"
    old_readme = ""
    try:
        readme_path = hf_hub_download(repo_id=repo_id, filename="README.md", repo_type="dataset")
        old_readme = Path(readme_path).read_text(encoding="utf-8")
    except (EntryNotFoundError, HfHubHTTPError):
        pass

    split_counts: dict[str, int] = {}
    for match in re.finditer(r"^\|\s*`([^`]+)`\s*\|\s*(\d+)\s*\|$", old_readme, flags=re.MULTILINE):
        split_counts[match.group(1)] = int(match.group(2))
    if not split_counts:
        split_counts = {"train": 1}

    new_readme = render_dataset_card(
        dataset_key,
        split_counts,
        HF_NAMESPACE,
        arxiv_id=arxiv_id,
        doi=doi,
        use_citation_manifest=use_citation_manifest,
    )
    if new_readme.strip() == old_readme.strip():
        return "unchanged"
    if not dry_run:
        api.upload_file(
            path_or_fileobj=new_readme.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Refresh dataset card: splits, citation, Tenet CLI callout",
        )
    return "updated"


CUSTOM_DATASET_REPO_IDS = (
    "mr-andrey-isachenko/Tenet-Unslop-Preference",
    "mr-andrey-isachenko/Tenet-Benign-SecOps",
    "mr-andrey-isachenko/Tenet-Agentic-Coder-Sample-1K",
    "tenet-lab/SecGym-Eval",
)

_SECGYM_OLD_PRICING = (
    "- **Offline `Tenet AppSec Pro` Weights & Docker Runner (`$39 – $149`):** "
    "[https://tenet-lab.org/#pricing](https://tenet-lab.org/#pricing)"
)
_SECGYM_NEW_PRICING = (
    "- **Open Stage-2 `SecGym v4` LoRA Adapters (`Apache-2.0`):** "
    "<https://huggingface.co/tenet-lab> "
    "([CLI & source](https://github.com/mrAndreyIsachenko/tenet-lab))"
)


def _refresh_custom_dataset_chrome(
    api: HfApi,
    repo_id: str,
    *,
    dry_run: bool = False,
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = False,
) -> str:
    """Refresh chrome (badge bar + CTA + pricing/GHSA facts) on a custom dataset card."""
    try:
        readme_path = hf_hub_download(repo_id=repo_id, filename="README.md", repo_type="dataset")
        old_readme = Path(readme_path).read_text(encoding="utf-8")
    except (EntryNotFoundError, HfHubHTTPError):
        return "not_found"

    frontmatter = ""
    body = old_readme
    if old_readme.startswith("---\n"):
        end = old_readme.find("\n---\n", 4)
        if end != -1:
            frontmatter = old_readme[: end + len("\n---\n")]
            body = old_readme[end + len("\n---\n") :]

    body = apply_unified_tenet_card_chrome(
        body,
        repo_or_model_id=repo_id,
        collection_version="v4",
    )

    if repo_id.endswith("SecGym-Eval"):
        body = body.replace(_SECGYM_OLD_PRICING, _SECGYM_NEW_PRICING)
        body = re.sub(
            r"^- \*\*Offline `Tenet AppSec Pro v4` Pack \(\$49[^\n]*$",
            lambda _match: _SECGYM_NEW_PRICING,
            body,
            flags=re.MULTILINE,
        )
        body = re.sub(
            r"`1`\*\* published, \*\*`6`\*\* in triage",
            "`1`** published, **`10`** in 90-day PVR triage — `11` Official GHSAs total",
            body,
        )
        body = body.replace("Plus `6` additional", "Plus `10` additional")

    new_readme = frontmatter + body
    if new_readme.strip() == old_readme.strip():
        return "unchanged"
    if not dry_run:
        api.upload_file(
            path_or_fileobj=new_readme.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message="Refresh dataset card: unified Tenet v4 chrome",
        )
    return "updated"


def _refresh_mlx_repo(
    api: HfApi,
    repo_name: str,
    parent_model_id: str,
    base_model: str,
    *,
    dry_run: bool,
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = False,
) -> str:
    repo_id = f"{HF_NAMESPACE}/{repo_name}"
    try:
        tree = list(api.list_repo_tree(repo_id=repo_id, recursive=False))
    except HfHubHTTPError:
        return "not_found"
    all_files = [getattr(item, "path", "") for item in tree]
    safetensors_bytes = sum(
        (getattr(item, "size", None) or 0)
        for item in tree
        if str(getattr(item, "path", "")).endswith(".safetensors")
        and getattr(item, "path", "") != "lancet_basis.safetensors"
    )

    old_readme = ""
    try:
        old_path = hf_hub_download(repo_id=repo_id, filename="README.md")
        old_readme = Path(old_path).read_text(encoding="utf-8")
    except (EntryNotFoundError, HfHubHTTPError):
        pass

    quant_summary: dict[str, Any] = {}
    bpw_match = re.search(r"Average bitrate:\*\*\s*`([^`]+)`", old_readme)
    if bpw_match:
        quant_summary["avg_bpw"] = bpw_match.group(1)
    size_match = re.search(r"Total converted size:\*\*\s*`([^`]+)`", old_readme)
    if size_match:
        quant_summary["total_size_gb"] = size_match.group(1)
    elif safetensors_bytes > 0:
        quant_summary["total_size_gb"] = f"{safetensors_bytes / 1e9:.2f}"

    cka_recipe: dict[str, Any] | None = None
    if "cka_quant_recipe.json" in all_files:
        local_recipe = hf_hub_download(repo_id=repo_id, filename="cka_quant_recipe.json")
        cka_recipe = json.loads(Path(local_recipe).read_text(encoding="utf-8"))

    metrics = _load_eval_metrics(parent_model_id)
    new_readme = generate_tenet_mlx_model_card(
        parent_model_id,
        base_model,
        mlx_repo_name=repo_name,
        hf_namespace=HF_NAMESPACE,
        quant_summary=quant_summary or None,
        cka_recipe=cka_recipe,
        metrics=metrics,
        arxiv_id=arxiv_id,
        doi=doi,
        use_citation_manifest=use_citation_manifest,
    )
    new_readme = _patch_mlx_readme(
        repo_name,
        parent_model_id,
        base_model,
        new_readme,
        arxiv_id=arxiv_id,
        doi=doi,
        use_citation_manifest=use_citation_manifest,
    )
    if new_readme.strip() == old_readme.strip():
        return "unchanged"
    if not dry_run:
        api.upload_file(
            path_or_fileobj=new_readme.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="SEO & cross-link refresh: text-generation tag & GGUF companion link",
        )
    return "updated"


def _is_companion_repo(repo_name: str) -> bool:
    """Return True for GGUF / MLX / profile companion repos (not base models)."""
    return repo_name.endswith(("-GGUF", "-CKA-GGUF", "-MLX-4bit"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Refresh Tenet HF model cards.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--arxiv-id", default=None)
    parser.add_argument("--doi", default=None)
    parser.add_argument("--refresh-mlx", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--refresh-datasets", action="store_true")
    parser.add_argument("--refresh-profile", action="store_true")
    args = parser.parse_args(argv)

    citation_kwargs = {
        "arxiv_id": args.arxiv_id,
        "doi": args.doi,
        "use_citation_manifest": True,
    }

    token = _load_env_token()
    api = HfApi(token=token)

    gguf_map = _merged_gguf_repos()
    mlx_map = _merged_mlx_repos()

    print("=== Refreshing GGUF repos ===")
    for repo_name, (parent_id, base_model) in gguf_map.items():
        status = _refresh_gguf_repo(
            api,
            repo_name,
            parent_id,
            base_model,
            dry_run=args.dry_run,
            **citation_kwargs,
        )
        print(f"  {repo_name}: {status}")

    if args.refresh_mlx:
        print("=== Refreshing MLX repos ===")
        for repo_name, (parent_id, base_model) in mlx_map.items():
            status = _refresh_mlx_repo(
                api,
                repo_name,
                parent_id,
                base_model,
                dry_run=args.dry_run,
                **citation_kwargs,
            )
            print(f"  {repo_name}: {status}")

    if args.refresh_datasets:
        from scripts.data.export_tenet_datasets import TENET_PUBLIC_DATASETS

        print("=== Refreshing dataset repos ===")
        for dataset_key in TENET_PUBLIC_DATASETS:
            status = _refresh_dataset_repo(
                api,
                dataset_key,
                dry_run=args.dry_run,
                **citation_kwargs,
            )
            print(f"  {dataset_key}: {status}")
        for custom_ds in (
            f"{HF_NAMESPACE}/Tenet-Unslop-Preference",
            f"{HF_NAMESPACE}/Tenet-Benign-SecOps",
            f"{HF_NAMESPACE}/Tenet-Agentic-Coder-Sample-1K",
            "tenet-lab/SecGym-Eval",
        ):
            status = _refresh_custom_dataset_chrome(
                api,
                custom_ds,
                dry_run=args.dry_run,
                **citation_kwargs,
            )
            print(f"  {custom_ds}: {status}")

    if args.refresh_profile:
        print("=== Profile refresh requested (handled by create_profile_readme.py) ===")

    print("=== Refreshing Base Tenet repos ===")
    companion_repos = set(gguf_map) | set(mlx_map)
    models = sorted(
        m.id.split("/", 1)[1]
        for m in api.list_models(author=HF_NAMESPACE)
        if m.id.split("/", 1)[1] not in companion_repos
        and m.id.split("/", 1)[1] not in gguf_map
        and m.id.split("/", 1)[1] not in mlx_map
        and not _is_companion_repo(m.id.split("/", 1)[1])
    )
    for model_id in models:
        status = _refresh_base_repo(
            api,
            model_id,
            dry_run=args.dry_run,
            **citation_kwargs,
        )
        print(f"  {model_id}: {status}")


if __name__ == "__main__":
    main()
