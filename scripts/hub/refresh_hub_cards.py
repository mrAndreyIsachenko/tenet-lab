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
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

from sml.hub.model_card import (
    COMMUNITY_BASALT_BUILDS,
    TENET_MLX_REPOS,
    TENET_V2_GGUF_REPOS,
    _basalt_inference_section,
    _community_gguf_section,
    _external_benchmarks_section,
    _gguf_callout_section,
    _is_mtp_model,
    _solo_lab_support_callout,
    _why_tenet_table,
    generate_tenet_gguf_model_card,
    generate_tenet_mlx_model_card,
    render_model_index_yaml,
)
from sml.hub.validator import verify_gguf_repo_metadata

HF_NAMESPACE = "mr-andrey-isachenko"

GGUF_REPOS: dict[str, tuple[str, str]] = {
    "Tenet-8B-Llama3.1-Unslop-v1-CKA-GGUF": (
        "Tenet-8B-Llama3.1-Unslop-v1",
        "meta-llama/Llama-3.1-8B-Instruct",
    ),
    "Tenet-Qwen2.5-3B-Instruct-Abliterated-Unslop-v1-GGUF": (
        "Tenet-3B-Qwen2.5-Unslop-v1",
        "Qwen/Qwen2.5-3B-Instruct",
    ),
    "Tenet-Mistral-Nemo-Instruct-2407-Abliterated-Unslop-v1-GGUF": (
        "Tenet-12B-Nemo-Unslop-v1",
        "mistralai/Mistral-Nemo-Instruct-2407",
    ),
    "Tenet-Qwen2.5-32B-Instruct-Abliterated-Unslop-v1-GGUF": (
        "Tenet-32B-Qwen2.5-Unslop-v1",
        "Qwen/Qwen2.5-32B-Instruct",
    ),
    "Tenet-Qwen3-4B-Abliterated-Unslop-v2-GGUF": (
        "Tenet-4B-Qwen3-Unslop-v2",
        "Qwen/Qwen3-4B",
    ),
    "Tenet-Qwen3-8B-Abliterated-Unslop-v2-GGUF": (
        "Tenet-8B-Qwen3-Unslop-v2",
        "Qwen/Qwen3-8B",
    ),
    "Tenet-Qwen3-14B-Abliterated-Unslop-v2-GGUF": (
        "Tenet-14B-Qwen3-Unslop-v2",
        "Qwen/Qwen3-14B",
    ),
    "Tenet-Qwen3-32B-Abliterated-Unslop-v2-GGUF": (
        "Tenet-32B-Qwen3-Unslop-v2",
        "Qwen/Qwen3-32B",
    ),
    "Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-GGUF": (
        "Tenet-24B-Mistral3.1-Unslop-v2",
        "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    ),
    "Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF": (
        "Tenet-26B-A4B-Gemma4-Unslop-v2",
        "google/gemma-4-26B-A4B-it",
    ),
    "Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-GGUF": (
        "Tenet-30B-A3B-GLM4.7-Unslop-v3",
        "zai-org/GLM-4.7-Flash",
    ),
    "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF": (
        "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
        "Qwen/Qwen3.6-35B-A3B",
    ),
    "Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF": (
        "Tenet-26B-A3B-Inkling2-Unslop-v3",
        "thinkingmachines/Inkling-2-Mini",
    ),
    "Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF": (
        "Tenet-106B-A12B-GLM4.5-Unslop-v3",
        "zai-org/GLM-4.5-Air",
    ),
    "Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF": (
        "Tenet-125B-A6B-Qwen3.8-Unslop-v3",
        "Qwen/Qwen3.8-Flash-Next",
    ),
}

MLX_REPOS: dict[str, tuple[str, str]] = {
    "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-MLX-4bit": (
        "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
        "Qwen/Qwen3.6-35B-A3B",
    ),
    "Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-MLX-4bit": (
        "Tenet-30B-A3B-GLM4.7-Unslop-v3",
        "zai-org/GLM-4.7-Flash",
    ),
    "Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-MLX-4bit": (
        "Tenet-26B-A3B-Inkling2-Unslop-v3",
        "thinkingmachines/Inkling-2-Mini",
    ),
    "Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit": (
        "Tenet-26B-A4B-Gemma4-Unslop-v2",
        "google/gemma-4-26B-A4B-it",
    ),
    "Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-MLX-4bit": (
        "Tenet-24B-Mistral3.1-Unslop-v2",
        "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    ),
}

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
) -> str:
    if not text.startswith("---\n"):
        return text
    parts = text.split("\n---\n", 1)
    if len(parts) != 2:
        return text
    fm_raw, body = parts[0][4:], parts[1]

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

    # 3.5 Ensure base_model_relation for v3 base repos (no root .gguf files)
    if (
        "-v3" in model_id
        and re.search(r"^base_model:", fm_raw, flags=re.MULTILINE)
        and not re.search(r"^base_model_relation:", fm_raw, flags=re.MULTILINE)
    ):
        fm_raw = re.sub(
            r"^(base_model:[^\n]*\n)",
            r"\1base_model_relation: finetune\n",
            fm_raw,
            count=1,
            flags=re.MULTILINE,
        )

    # 4. Fix collection link in body
    if "-v3" in model_id:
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

    # 6.4b. Inject the solo-lab Like/Follow support callout above the fold.
    if "Independent 1-person research lab" not in body:
        support = _solo_lab_support_callout(HF_NAMESPACE).strip()
        insert_at = -1
        for marker in ("\n> **Official GGUF", "\n## "):
            index = body.find(marker)
            if index != -1:
                insert_at = index
                break
        if insert_at == -1:
            body = f"{body.rstrip()}\n\n{support}\n"
        else:
            body = body[:insert_at] + "\n" + support + "\n\n" + body[insert_at:].lstrip("\n")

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

    # Validate YAML frontmatter parses cleanly
    yaml.safe_load(fm_raw)
    return f"---\n{fm_raw.rstrip()}\n---\n{body}"


def _refresh_base_repo(api: HfApi, model_id: str, *, dry_run: bool) -> str:
    repo_id = f"{HF_NAMESPACE}/{model_id}"
    try:
        old_path = hf_hub_download(repo_id=repo_id, filename="README.md")
    except (EntryNotFoundError, HfHubHTTPError):
        return "no_readme"
    old_readme = Path(old_path).read_text(encoding="utf-8")
    eval_metrics = _load_eval_metrics(model_id)
    foundry_metrics = _load_foundry_metrics(model_id)
    new_readme = _patch_base_readme(model_id, old_readme, eval_metrics, foundry_metrics)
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


def _refresh_mlx_repo(
    api: HfApi,
    repo_name: str,
    parent_model_id: str,
    base_model: str,
    *,
    dry_run: bool,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh Tenet HF model cards.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    token = _load_env_token()
    api = HfApi(token=token)

    print("=== Refreshing GGUF repos ===")
    for repo_name, (parent_id, base_model) in GGUF_REPOS.items():
        status = _refresh_gguf_repo(api, repo_name, parent_id, base_model, dry_run=args.dry_run)
        print(f"  {repo_name}: {status}")

    print("=== Refreshing MLX repos ===")
    for repo_name, (parent_id, base_model) in MLX_REPOS.items():
        status = _refresh_mlx_repo(api, repo_name, parent_id, base_model, dry_run=args.dry_run)
        print(f"  {repo_name}: {status}")

    print("=== Refreshing Base Tenet repos ===")
    companion_repos = set(GGUF_REPOS) | set(MLX_REPOS)
    models = sorted(
        m.id.split("/", 1)[1]
        for m in api.list_models(author=HF_NAMESPACE)
        if m.id.split("/", 1)[1] not in companion_repos
    )
    for model_id in models:
        status = _refresh_base_repo(api, model_id, dry_run=args.dry_run)
        print(f"  {model_id}: {status}")


if __name__ == "__main__":
    main()
