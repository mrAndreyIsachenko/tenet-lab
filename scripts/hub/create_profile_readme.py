#!/usr/bin/env python3
"""Create or update the Hugging Face profile README Space (mr-andrey-isachenko/README)."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from sml.hub import citations as _citations  # noqa: E402

HF_NAMESPACE = "mr-andrey-isachenko"
SPACE_ID = f"{HF_NAMESPACE}/README"

PROFILE_README = """---
title: Tenet Lab — Profile Overview
emoji: 🔬
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
---

# Tenet Lab — Sparse MoE Subspace Calibration, CKA-GGUF / Strata-MLX & Verifiable AppSec RL

[![Website](https://img.shields.io/badge/Website-tenet--lab.org-0F172A.svg)](https://tenet-lab.org) [![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24845085.svg)](https://doi.org/10.5281/zenodo.24845085) [![ORCID](https://img.shields.io/badge/ORCID-0009--0008--0461--4954-a6ce39.svg)](https://orcid.org/0009-0008-0461-4954) [![PyPI](https://img.shields.io/pypi/v/tenet-lab.svg)](https://pypi.org/project/tenet-lab/) [![GitHub Stars](https://img.shields.io/github/stars/mrAndreyIsachenko/tenet-lab?style=social)](https://github.com/mrAndreyIsachenko/tenet-lab) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/blob/main/notebooks/tenet_1click_colab_t4.ipynb) [![Tenet Foundry](https://img.shields.io/badge/Tenet_Foundry-Dataset_Linter_%26_SFT%2FDPO-DF7C59)](https://foundry.tenet-lab.org)

> ⚡ **Open-source ML systems, over-refusal calibration & white-box AppSec lab (`Apache-2.0`):** run single-pass Sparse MoE / `<think>` calibration (`39.6×` faster than 100-trial Optuna search, zero packed 3D-MoE crashes), audit Python repos with `tenet audit`, lint SFT/DPO datasets on **[Tenet Foundry](https://foundry.tenet-lab.org)**, or launch the **[1-Click Free 16 GB Colab T4 `.gguf` LoRA Studio](https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/blob/main/notebooks/tenet_1click_colab_t4.ipynb)**:

```bash
pip install -U tenet-lab
tenet Qwen/Qwen4-35B-A3B --load-in-4bit --export-lora --lora-format gguf
tenet audit ./my-service --scan-only --sarif-out audit.sarif.json
tenet lint ./dataset.jsonl --json
```

**Tenet** checkpoints combine **Lancet & Strata** (`H9–H23`: post-`</think>` Tri-Anchor orthogonal subspace calibration, routing-frequency MoE expert selectivity + Ally Column Gating leaving `90%–96%` of cold experts at exact `0.0` drift, and coupled `MTP` speculative drafter sync) + **Subspace-Safe Verifiable RL (`GRPO` on SQL & White-Box AppSec)** + **CKA-Protected Mixed-Precision GGUF & Strata-MLX**. Zero `trust_remote_code`, zero `auto_map` — drop-in for `llama.cpp`, `ollama`, `LM Studio`, `mlx-lm` / `mlx-vlm` (Apple Silicon), `vLLM`, and `SGLang`.

---

## Quick Picker: Which Model & Quant for Your Hardware?

| Hardware / VRAM | Recommended Model | Quant | Active / Total Params | Highlights |
| --- | --- | --- | --- | --- |
{QUICK_PICKER_ROWS}
{JUST_DROPPED}
---

## Collections, Open Benchmarks & Developer Tooling

- **[Preprint v3.1.0 (`Lancet & Strata`, DOI: `10.5281/zenodo.24845085`)](https://doi.org/10.5281/zenodo.24845085)** — 23 pre-registered hypotheses (`H1–H23`) across `3B–125B` Dense & Hybrid MoE models, `Qwen4-35B-A3B` Day-0 results, and controlled `tenet.h2h.v1` head-to-head benchmarks
- **[Tenet v3 Collection](https://huggingface.co/collections/mr-andrey-isachenko/tenet-v3-strata-and-tier-aware-moe-lancet-h21-h22-6b095c687e525659415bd6f1)** — Strata Tier-Aware MoE (`H21–H23`) + MTP-synced checkpoints (`Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`, `GLM-4.7-Flash`, `GLM-4.5-Air-106B`, `Qwen3.8-125B`, `Inkling-2`)
- **[Tenet v2 Collection](https://huggingface.co/collections/mr-andrey-isachenko/tenet-v2-thinking-safe-tri-anchor-unslop-and-domain-cka-gguf-6b00aec98d01429c224654d4)** — Thinking-Safe Tri-Anchor Calibration, Domain CKA-GGUF & Strata-MLX (`Qwen3`, `Mistral-Small-3.1`, `Gemma-4`)
- **[Tenet v1 Collection](https://huggingface.co/collections/mr-andrey-isachenko/tenet-v1-bi-projected-unslop-and-fp8-safe-llm-family-6afed2048ba13a74fb7e0fac)** — Bi-Projected & FP8-Safe Dense LLM Family
- **Open Verifiable Datasets:** [Tenet-Contrast-TriAnchor](https://huggingface.co/datasets/mr-andrey-isachenko/Tenet-Contrast-TriAnchor) · [Tenet-Unslop-Arena-Bench](https://huggingface.co/datasets/mr-andrey-isachenko/Tenet-Unslop-Arena-Bench) · [Tenet-Incident-SQL-RLVR](https://huggingface.co/datasets/mr-andrey-isachenko/Tenet-Incident-SQL-RLVR)
- **[FP8 & Subspace Survival Inspector Space](https://huggingface.co/spaces/mr-andrey-isachenko/fp8-abliteration-inspector)** — Interactive layer-wise projection telemetry, crest-factor audit & `tenet.h2h.v1` comparisons
- **[PyPI: `pip install tenet-lab`](https://pypi.org/project/tenet-lab/)** · **[GitHub: mrAndreyIsachenko/tenet-lab](https://github.com/mrAndreyIsachenko/tenet-lab)** · **[tenet-lab.org](https://tenet-lab.org)** — MoE/`<think>` calibration CLI, white-box `tenet audit` security patch verifier, SFT/DPO dataset linter, CKA-GGUF & Strata-MLX builders
"""

NEW_V3_GGUF_REPOS = (
    "Tenet-Qwen4-35B-A3B-Abliterated-Unslop-v3-GGUF",
    "Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF",
    "Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF",
    "Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF",
)

NEW_MLX_REPOS = (
    "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-MLX-4bit",
    "Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-MLX-4bit",
    "Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-MLX-4bit",
    "Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit",
    "Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-MLX-4bit",
)

QUICK_PICKER_ROWS = """| **16–24 GB VRAM / 32 GB Mac** | [Tenet-Qwen4-35B-A3B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-Qwen4-35B-A3B-Abliterated-Unslop-v3-GGUF) | `IQ3_M` / `Q4_K_M` | 3B / 35B MoE | **Day-0 Qwen 4 Flagship**, 95.8% experts untouched, synced MTP + `mmproj` + `281 KB` `.gguf` LoRA, GPQA 69.7% (`+1.52 pp`), MATH-500 86.8% |
| **8–12 GB VRAM / 16 GB Mac** | [Tenet-Qwen3-8B-Abliterated-Unslop-v2-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-Qwen3-8B-Abliterated-Unslop-v2-GGUF) | `Q4_K_M` / `Q6_K` | 8B Dense | Fast daily driver, thinking-safe |
| **8 GB VRAM / Laptop** | [Tenet-Qwen3-4B-Abliterated-Unslop-v2-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-Qwen3-4B-Abliterated-Unslop-v2-GGUF) | `Q8_0` | 4B Dense | Compact & near-lossless `Q8_0` |
| **16–24 GB VRAM / 32 GB Mac** | [Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF) | `IQ3_M` / `Q4_K_M` | 3B / 35B MoE | **Flagship v3**, MTP speculative decoding, `IQ3_M` fits 24 GB, MATH-500 82.4% |
| **16–24 GB VRAM / 32 GB Mac** | [Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-GGUF) | `IQ3_M` / `Q4_K_M` | 3B / 30B MoE | Fast MoE + MTP, `IQ3_M` for 24 GB cards, strong coding & tool-use |
| **16–24 GB VRAM / 32 GB Mac** | [Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF) | `IQ3_M` / `Q4_K_M` | 4B / 26B MoE | Gemma-4 MoE with router freeze, `IQ3_M` runs in 24 GB |
| **16–24 GB VRAM / 32 GB Mac** | [Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-GGUF) | `Q4_K_M` | 24B Dense | Strong instruction following & creative writing |
| **24–36 GB+ Apple Silicon Mac (`MLX`)** | [Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-MLX-4bit](https://huggingface.co/mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-MLX-4bit) · [Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-MLX-4bit](https://huggingface.co/mr-andrey-isachenko/Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-MLX-4bit) · [Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-MLX-4bit](https://huggingface.co/mr-andrey-isachenko/Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-MLX-4bit) | `Strata-MLX 4-bit` | 3B / 26B–35B MoE | Native Apple Silicon (`mlx-lm` / `mlx-vlm` / LM Studio), frozen BF16 routers & vision tower, 6-bit surgical layers |
| **16–32 GB Apple Silicon Mac (`MLX`)** | [Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit](https://huggingface.co/mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit) · [Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-MLX-4bit](https://huggingface.co/mr-andrey-isachenko/Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-MLX-4bit) | `Strata-MLX 4-bit` | 4B–24B | Multimodal Apple Silicon `mlx-vlm` & LM Studio weights |
| **32–48+ GB VRAM / 64 GB+ Mac** | [Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF) | `Q6_K` / `Q8_0` | 3B / 35B MoE | Near-FP8 quality with MoE speed |
| **Server / Multi-GPU (`vLLM` / `SGLang`)** | [Tenet-106B-A12B-GLM4.5-Unslop-v3](https://huggingface.co/mr-andrey-isachenko/Tenet-106B-A12B-GLM4.5-Unslop-v3) · [Tenet-125B-A6B-Qwen3.8-Unslop-v3](https://huggingface.co/mr-andrey-isachenko/Tenet-125B-A6B-Qwen3.8-Unslop-v3) | `BF16` / `FP8` | 6B–12B active | Frontier-scale open-weight MoEs |
| **48–64 GB VRAM / Unified Memory** | [Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF) · [Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF) | `IQ2_XS` / `IQ3_M` | 6B–12B active | Frontier MoEs on a single workstation — `IQ2_XS` for 48 GB, `IQ3_M` for 64 GB |"""

JUST_DROPPED = """**Just dropped:** [Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF), [Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF), and [Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF) — full v3 GGUF ladders + native Apple Silicon **Strata-MLX 4-bit** companions.

"""


def _new_v3_repo_present(name: str, existing_repos: set[str] | None) -> bool:
    """Check whether `name` exists on the Hub (bare or namespaced)."""
    if existing_repos is None:
        return True
    return name in existing_repos or f"{HF_NAMESPACE}/{name}" in existing_repos


def build_profile_readme(
    existing_repos: set[str] | None = None,
    *,
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = False,
) -> str:
    """Render the profile README, optionally filtered to uploaded repos."""
    gated_repos = (*NEW_V3_GGUF_REPOS, *NEW_MLX_REPOS)
    all_rows = [row for row in QUICK_PICKER_ROWS.splitlines() if row.strip()]
    rows: list[str] = []
    for row in all_rows:
        if any(name in row for name in gated_repos) and not _new_v3_repo_present_row(
            row, existing_repos
        ):
            continue
        rows.append(row)

    just_dropped_links = [
        f"[{name}](https://huggingface.co/{HF_NAMESPACE}/{name})"
        for name in NEW_V3_GGUF_REPOS
        if _new_v3_repo_present(name, existing_repos)
    ]
    mlx_links = [
        f"[{name}](https://huggingface.co/{HF_NAMESPACE}/{name})"
        for name in NEW_MLX_REPOS[:3]
        if _new_v3_repo_present(name, existing_repos)
    ]
    parts: list[str] = []
    if just_dropped_links:
        parts.append(
            "**Just dropped (GGUF):** "
            + ", ".join(just_dropped_links)
            + " — full v3 GGUF ladders with low-bit options for 48–64 GB rigs."
        )
    if mlx_links:
        parts.append(
            "🍎 **New for Apple Silicon (Strata-MLX 4-bit):** "
            + ", ".join(mlx_links)
            + " — frozen BF16 MoE routers & vision towers with 6-bit CKA surgical layers."
        )
    just_dropped = ("\n\n".join(parts) + "\n") if parts else ""
    rendered = PROFILE_README.replace("{QUICK_PICKER_ROWS}", "\n".join(rows)).replace(
        "{JUST_DROPPED}", just_dropped
    )
    if arxiv_id or doi or use_citation_manifest:
        rendered = (
            rendered.rstrip("\n")
            + "\n\n"
            + _citations.render_citation_section(
                arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
            )
        )
    return rendered


def _new_v3_repo_present_row(row: str, existing_repos: set[str] | None) -> bool:
    """A mixed row survives when at least one of its gated repos exists."""
    if existing_repos is None:
        return True
    mentioned = [name for name in (*NEW_V3_GGUF_REPOS, *NEW_MLX_REPOS) if name in row]
    if not mentioned:
        return True
    return any(_new_v3_repo_present(name, existing_repos) for name in mentioned)


def _load_env_token() -> str:
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v.strip("\"'"))
    return os.environ["HF_TOKEN"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arxiv-id", default=None)
    parser.add_argument("--doi", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(
            build_profile_readme(
                None,
                arxiv_id=args.arxiv_id,
                doi=args.doi,
                use_citation_manifest=True,
            )
        )
        return 0
    api = HfApi(token=_load_env_token())
    api.create_repo(
        repo_id=SPACE_ID,
        repo_type="space",
        space_sdk="static",
        exist_ok=True,
    )
    existing_repos: set[str] | None
    try:
        existing_repos = {m.id for m in api.list_models(author=HF_NAMESPACE)}
    except Exception:  # pragma: no cover - offline / rate-limited fallback
        existing_repos = None
    readme = build_profile_readme(
        existing_repos,
        arxiv_id=args.arxiv_id,
        doi=args.doi,
        use_citation_manifest=True,
    )
    api.upload_file(
        path_or_fileobj=readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=SPACE_ID,
        repo_type="space",
        commit_message="Refresh Tenet Lab profile README",
    )
    print(f"Profile Space updated: https://huggingface.co/spaces/{SPACE_ID}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
