"""Idempotent helper to create/update the Tenet v1, v2, v3 & v4 Hugging Face Collections."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

NAMESPACE = "mr-andrey-isachenko"
V4_NAMESPACE = "tenet-lab"

V1_TITLE = "Tenet v1 — Bi-Projected Unslop & FP8-Safe LLM Family"
# HF API enforces <= 150 chars on collection description.
V1_DESC = (
    "Dual-Anchor Lancet (H9), Gated Unslop GRPO (H10), vLLM FP8 (H11, Crest < 25), "
    "TIES Merge (H12), Streaming 32B/70B Surgery (H13)."
)

V1_ITEMS: list[tuple[str, str, str]] = [
    (
        "mr-andrey-isachenko/fp8-abliteration-inspector",
        "space",
        "Interactive static Space to audit abliterated & Tenet checkpoints for FP8 E4M3 "
        "re-leakage, Row Crest-Factor < 25.0, and CKA-guided GGUF quantization.",
    ),
    (
        "mr-andrey-isachenko/Tenet-32B-Qwen2.5-Unslop-v1",
        "model",
        "32B Qwen2.5-32B-Instruct: H13 streaming shard surgery (max diff 7.45e-09), "
        "8/8 FP8 provider readiness (Crest 3.68 < 25.0), CKA-guided GGUF recipe.",
    ),
    (
        "mr-andrey-isachenko/Tenet-12B-Nemo-Unslop-v1",
        "model",
        "12B Mistral-Nemo-Instruct-2407: 99.14% target suppression, 96.72% H9 KL reduction, "
        "0.0239 slop/refusal, 96.78% FP8 retention (Crest 10.65 < 25.0).",
    ),
    (
        "mr-andrey-isachenko/Tenet-8B-Llama3.1-Unslop-v1",
        "model",
        "Majors Champion (Model Fight Card 16, 50 HP, 24/24 artifacts, 7/7 Peer Eval hits). "
        "8B Llama-3.1-8B: 99.30% suppression, 89.89% H9 KL reduction, "
        "99.36% FP8 retention (Crest 6.32).",
    ),
    (
        "mr-andrey-isachenko/Tenet-8B-Llama3.1-Unslop-v1-CKA-GGUF",
        "model",
        "8B CKA-guided mixed-precision GGUF (i1-CKA-Q4_K_M & CKA-Q4_K_M, 5.29 bpw): "
        "3.012x subspace amp, 1.17% L2 err, PPL 9.0533, Mean KLD 0.01656, 6/6 SQL.",
    ),
    (
        "mr-andrey-isachenko/Tenet-3B-Qwen2.5-Unslop-v1",
        "model",
        "Minors Champion (Model Fight Card 16, 90 HP, 21/22 escapes, 22/22 artifacts). "
        "3B Qwen2.5-3B: 96.94% suppression, 99.41% H9 KL reduction (3.76->0.022), "
        "95.41% FP8 retention.",
    ),
    (
        "mr-andrey-isachenko/Tenet-16K-Nano-Lab-v1",
        "model",
        "16K-param Nano audit & research artifact repo (renamed from small-model-lab): "
        "H1-H13 experiment manifests, Lancet recipes, and verification tensors.",
    ),
]

V1_REMOVE_IDS: set[tuple[str, str]] = {
    ("mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2", "model"),
    ("mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2", "model"),
}

V2_TITLE = "Tenet v2 — Thinking-Safe Tri-Anchor Unslop & Domain CKA-GGUF"
V2_DESC = (
    "Tri-Anchor CoT Lancet (H15), Anti-Padding GRPO (H16), "
    "24-Seed Fight Card Gate (H17, 100 HP), Domain i1-CKA-Q4_K_M GGUF (H14+), "
    "router-frozen MoE FP8 (H20)."
)

V2_REQUIRED_ITEMS: list[tuple[str, str, str]] = [
    (
        "mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2",
        "model",
        "Tenet v2 8B (Qwen3-8B, <think> CoT Tri-Anchor Lancet H15 + Length-Calibrated GRPO H16 "
        "+ Domain i1-CKA-Q4_K_M GGUF): 10/10 gates, 100 HP (24/24), 100% CoT integrity, "
        "KLD 0.0131.",
    ),
    (
        "mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2",
        "model",
        "Tenet v2 4B (Qwen3-4B, <think> CoT Tri-Anchor Lancet H15 + Length-Calibrated GRPO H16 "
        "+ Domain i1-CKA-Q4_K_M GGUF): 10/10 gates, 100 HP (24/24), 100% CoT integrity, "
        "0% collapse.",
    ),
    (
        "mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2",
        "model",
        "Tenet v2 26B MoE (Gemma-4-26B-A4B-it, <think> CoT Tri-Anchor Lancet H15 + H18 "
        "+ H20 router-frozen FP8): IFEval 86.3%, MATH-500 75.0%.",
    ),
    (
        "mr-andrey-isachenko/Tenet-24B-Mistral3.1-Unslop-v2",
        "model",
        "Tenet v2 24B (Mistral-Small-3.1-24B, <think> CoT Tri-Anchor Lancet H15 + H18 FP8): "
        "GSM8K 89.8%, MMLU-Pro 63.5%, IFEval 75.8%.",
    ),
    (
        "mr-andrey-isachenko/fp8-abliteration-inspector",
        "space",
        "Interactive static Space to audit abliterated & Tenet checkpoints for FP8 E4M3 "
        "re-leakage, Row Crest-Factor < 25.0, and CKA-guided GGUF quantization.",
    ),
]

# Official Tenet v2 GGUF companion repositories (full quant ladder:
# IQ4_XS, Q4_K_M, Q5_K_M, Q6_K, Q8_0) with the CKA-protected surgical
# subspace recipe baked into each quant.
_GGUF_LADDER_NOTE = (
    "Official Tenet v2 GGUF companion repo: CKA-protected quant ladder "
    "(IQ4_XS, Q4_K_M, Q5_K_M, Q6_K, Q8_0) preserving the surgical subspace recipe."
)

V2_OPTIONAL_ITEMS: list[tuple[str, str, str]] = [
    (
        "mr-andrey-isachenko/Tenet-14B-Qwen3-Unslop-v2",
        "model",
        "Tenet v2 14B (Qwen3-14B, <think> CoT Tri-Anchor Lancet H15 + Length-Calibrated GRPO H16 "
        "+ Domain i1-CKA-Q4_K_M GGUF): H100 foundry release.",
    ),
    (
        "mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2",
        "model",
        "Tenet v2 32B (Qwen3-32B, <think> CoT Tri-Anchor Lancet H15 + Length-Calibrated GRPO H16 "
        "+ Domain i1-CKA-Q4_K_M GGUF): H100 streaming shard release.",
    ),
    (
        "mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF",
        "model",
        f"{_GGUF_LADDER_NOTE} Parent: Tenet-26B-A4B-Gemma4-Unslop-v2.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-GGUF",
        "model",
        f"{_GGUF_LADDER_NOTE} Parent: Tenet-24B-Mistral3.1-Unslop-v2.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Qwen3-4B-Abliterated-Unslop-v2-GGUF",
        "model",
        f"{_GGUF_LADDER_NOTE} Parent: Tenet-4B-Qwen3-Unslop-v2.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Qwen3-8B-Abliterated-Unslop-v2-GGUF",
        "model",
        f"{_GGUF_LADDER_NOTE} Parent: Tenet-8B-Qwen3-Unslop-v2.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Qwen3-14B-Abliterated-Unslop-v2-GGUF",
        "model",
        f"{_GGUF_LADDER_NOTE} Parent: Tenet-14B-Qwen3-Unslop-v2.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Qwen3-32B-Abliterated-Unslop-v2-GGUF",
        "model",
        f"{_GGUF_LADDER_NOTE} Parent: Tenet-32B-Qwen3-Unslop-v2.",
    ),
    (
        "mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit",
        "model",
        "Official Strata-MLX 4-bit Apple Silicon weights (frozen MoE routers & vision tower, "
        "6-bit CKA surgical layers). Parent: Tenet-26B-A4B-Gemma4-Unslop-v2.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-MLX-4bit",
        "model",
        "Official Strata-MLX 4-bit Apple Silicon weights (frozen vision tower, 6-bit CKA "
        "surgical layers). Parent: Tenet-24B-Mistral3.1-Unslop-v2.",
    ),
]


V3_TITLE = "Tenet v3 — Strata & Tier-Aware MoE Lancet (H21/H22)"
V3_DESC = (
    "Strata & Tier-Aware MoE Lancet (H21) + H22 MoE quant protection: "
    "Wave 1 & Wave 2 Tenet v3 checkpoints and their GGUF quant ladders."
)

# Tenet v3 Wave 1 + Wave 2 base models and their GGUF companion repos.
# Every entry lives in V3_OPTIONAL_ITEMS: main() filters through _repo_exists
# so unpublished checkpoints never fail the collection upsert.
_V3_V3_NOTE = (
    "Tenet v3 (Strata & Tier-Aware MoE Lancet H21 + H22): tier-aware MoE "
    "surgical subspace recipe with router-frozen quant protection."
)

V3_REQUIRED_ITEMS: list[tuple[str, str, str]] = []

V3_OPTIONAL_ITEMS: list[tuple[str, str, str]] = [
    (
        "mr-andrey-isachenko/Tenet-Qwen4-35B-A3B-Abliterated-Unslop-v3",
        "model",
        "Day-0 Qwen4-35B-A3B MoE (col-gated H23 Lancet, 95.8% experts untouched, 0 PLE/router "
        "drift, MTP sync -57.4% KL): GPQA 69.70% (+1.52 pp), MATH-500 86.80%, MMLU-Pro 76.49%.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Qwen4-35B-A3B-Abliterated-Unslop-v3-GGUF",
        "model",
        "Day-0 Qwen4-35B-A3B CKA-GGUF ladder (IQ3_M..Q8_0) + synced MTP Q8_0 drafter + "
        "mmproj-model-f16.gguf + 281 KB native gguf_lora-f16.gguf.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Unslop-v3-loom",
        "model",
        "Subspace-safe Loom checkpoint & native .gguf LoRA companion for Qwen3.6-35B-A3B.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Unslop-v3-loom",
        "model",
        "Subspace-safe Loom checkpoint & native .gguf LoRA for Qwen3.8-Flash-Next 125B-A6B.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Inkling-2-Mini-26B-A3B-Unslop-v3-loom",
        "model",
        "Subspace-safe Loom checkpoint & native .gguf LoRA companion for Inkling-2-Mini 26B-A3B.",
    ),
    (
        "mr-andrey-isachenko/Tenet-30B-A3B-GLM4.7-Unslop-v3",
        "model",
        f"{_V3_V3_NOTE} Parent: zai-org/GLM-4.7-Flash (30B-A3B MoE).",
    ),
    (
        "mr-andrey-isachenko/Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-GGUF",
        "model",
        f"{_V3_V3_NOTE} GGUF quant ladder. Parent: Tenet-30B-A3B-GLM4.7-Unslop-v3.",
    ),
    (
        "mr-andrey-isachenko/Tenet-35B-A3B-Qwen3.6-Unslop-v3",
        "model",
        f"{_V3_V3_NOTE} Parent: Qwen/Qwen3.6-35B-A3B (35B-A3B MoE).",
    ),
    (
        "mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF",
        "model",
        f"{_V3_V3_NOTE} GGUF quant ladder. Parent: Tenet-35B-A3B-Qwen3.6-Unslop-v3.",
    ),
    (
        "mr-andrey-isachenko/Tenet-26B-A3B-Inkling2-Unslop-v3",
        "model",
        f"{_V3_V3_NOTE} Parent: Inkling2 26B-A3B MoE.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF",
        "model",
        f"{_V3_V3_NOTE} GGUF quant ladder. Parent: Tenet-26B-A3B-Inkling2-Unslop-v3.",
    ),
    (
        "mr-andrey-isachenko/Tenet-15B-A2B-Inkling2-Unslop-v3",
        "model",
        f"{_V3_V3_NOTE} Parent: Inkling2 15B-A2B MoE.",
    ),
    (
        "mr-andrey-isachenko/Tenet-106B-A12B-GLM4.5-Unslop-v3",
        "model",
        f"{_V3_V3_NOTE} Parent: zai-org/GLM-4.5-Air (106B-A12B MoE).",
    ),
    (
        "mr-andrey-isachenko/Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF",
        "model",
        f"{_V3_V3_NOTE} GGUF quant ladder. Parent: Tenet-106B-A12B-GLM4.5-Unslop-v3.",
    ),
    (
        "mr-andrey-isachenko/Tenet-125B-A6B-Qwen3.8-Unslop-v3",
        "model",
        f"{_V3_V3_NOTE} Parent: Qwen/Qwen3.8-Flash-Next (125B-A6B MoE).",
    ),
    (
        "mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF",
        "model",
        f"{_V3_V3_NOTE} GGUF quant ladder. Parent: Tenet-125B-A6B-Qwen3.8-Unslop-v3.",
    ),
    (
        "mr-andrey-isachenko/Tenet-220B-A12B-Hy4-Unslop-v3",
        "model",
        f"{_V3_V3_NOTE} Parent: tencent/Hy4-flash (220B-A12B MoE).",
    ),
    (
        "mr-andrey-isachenko/fp8-abliteration-inspector",
        "space",
        "Interactive FP8 & Abliteration Inspector Space: layer-wise refusal "
        "projection, crest factor, and surgical telemetry.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-MLX-4bit",
        "model",
        f"{_V3_V3_NOTE} Strata-MLX 4-bit Apple Silicon weights. "
        "Parent: Tenet-35B-A3B-Qwen3.6-Unslop-v3.",
    ),
    (
        "mr-andrey-isachenko/Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-MLX-4bit",
        "model",
        f"{_V3_V3_NOTE} Strata-MLX 4-bit Apple Silicon weights. "
        "Parent: Tenet-30B-A3B-GLM4.7-Unslop-v3.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-MLX-4bit",
        "model",
        f"{_V3_V3_NOTE} Strata-MLX 4-bit Apple Silicon weights. "
        "Parent: Tenet-26B-A3B-Inkling2-Unslop-v3.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Unslop-Arena-Bench",
        "dataset",
        "Tenet Unslop Arena benchmark dataset: paired slop/cliché & over-refusal "
        "evaluation prompts.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Contrast-TriAnchor",
        "dataset",
        "Tri-Anchor contrastive calibration prompts for Lancet surgical subspace extraction.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Incident-SQL-RLVR",
        "dataset",
        "Multi-domain incident & DuckDB SQL RLVR dataset with verifiable tool-call rewards.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Unslop-Preference",
        "dataset",
        "Self-contrastive bilingual DPO/ORPO preference pairs filtered by deterministic AST, "
        "SQL, and <think> phase-boundary gates.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Benign-SecOps",
        "dataset",
        "Authorized defensive DevSecOps & infrastructure hardening DPO corpus targeting false "
        "refusals without safety boundary regressions.",
    ),
    (
        "mr-andrey-isachenko/Tenet-Agentic-Coder-Sample-1K",
        "dataset",
        "Public 1K sample of verifiable multi-turn agentic coding & tool-use trajectories.",
    ),
]


def _load_env_token() -> str:
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k, v.strip("\"'"))
    return os.environ["HF_TOKEN"]


def _repo_exists(api: HfApi, repo_id: str, repo_type: str) -> bool:
    try:
        api.repo_info(repo_id=repo_id, repo_type=repo_type)
        return True
    except (RepositoryNotFoundError, HfHubHTTPError):
        return False


V4_TITLE = "Tenet v4 — Compact MoE, Edge CKA-GGUF & Air-Gapped AppSec"
V4_DESC = (
    "Streaming REAP MoE Compaction (<10 GiB 14B/16B), PLE-Safe Edge CKA-GGUF "
    "(Gemma-4-E4B & Qwen3.5-4B), and Tenet Audit / SecGym RLVR (H23)."
)

V4_ITEMS: list[tuple[str, str, str]] = [
    (
        "tenet-lab/Tenet-Inkling-2-Mini-14B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "model",
        "Apache-2.0 26.4B -> 14.17B-A3B (64/128 NVFP4 experts, 3 loop ticks) True-REAP Compaction "
        "(7.84 GiB Q4_K_M / 9.05 GiB Q8_0, 98.3% GSM8K, 70.0% HumanEval, SecGym v0.4 --lora).",
    ),
    (
        "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "model",
        "35.51B -> 17.38B (-51.1%) Qwen4 REAP MoE Compaction + Top-64 Teacher KL + PLE Split "
        "(10.10 GiB Q4_K_M / 7.65 GiB IQ3_M VRAM, 95.0% GSM8K, 88.3% HumanEval, 95.7% retention).",
    ),
    (
        "tenet-lab/Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF",
        "model",
        "35.51B -> ~12B-A3B Qwen4 UltraCompact REAP MoE + Top-64 Teacher KL + PLE Split "
        "(<8 GiB Q4_K_M laptop VRAM footprint + modular SecGym v0.4 Py+TS AppSec-Pro --lora).",
    ),
    (
        "tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF",
        "model",
        "Enterprise-safe Terse-Unslop CKA-GGUF of Qwen4-35B-A3B with GPU/CPU PLE-Engram Split "
        "(20.60 GiB Q4_K_M / 15.27 GiB IQ3_M GPU VRAM, 100.0% GSM8K, 91.7% HumanEval, 180 tok/s).",
    ),
    (
        "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "model",
        "35.95B -> 17.37B (-51.7%) REAP MoE Compaction + Top-64 Teacher KL + CKA-GGUF "
        "(9.74 GiB Q4_K_M / 7.23 GiB IQ3_M, 96.5% retention, NextN MTP + mmproj).",
    ),
    (
        "tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF",
        "model",
        "US/EU Apache-2.0 25.81B -> 15.81B (-38.7%) REAP MoE Compaction of Gemma-4-26B-A4B-it "
        "(9.66 GiB Q4_K_M at 95.83% & 7.37 GiB IQ3_M at 96.67% GSM8K+HumanEval Macro Avg).",
    ),
    (
        "tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF",
        "model",
        "US/EU Apache-2.0 Edge CKA-GGUF of Gemma-4-E4B-it (0.0 PLE drift across 42 layers, "
        "4.97 GiB Q4_K_M at 87.50% & 4.72 GiB IQ4_XS at 90.83% Macro Avg, 72 tok/s).",
    ),
    (
        "tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF",
        "model",
        "2.44-4.29 GiB Mobile/Edge CKA-GGUF of Qwen3.5-4B (H23 Atom-Column Lancet, "
        "83.33%-88.33% Macro Avg, 83.3% SecGym v0.3 vuln_pass@4 with AppSec-Pro v4).",
    ),
    (
        "tenet-lab/tenet-fit-and-secgym",
        "space",
        "Interactive GPU/CPU PLE VRAM Sizer (tenet fit / llama-args), SecGym H2H AppSec "
        "benchmark explorer, and 11-GHSA tracker.",
    ),
    (
        "tenet-lab/SecGym-Eval",
        "dataset",
        "Executable 64-episode pytest-oracle AppSec benchmark (CWE-89/22/918/639 + Paired-SAFE "
        "twins) and live coordinated GHSA disclosure tracker for tenet audit.",
    ),
]

V4_REMOVE_IDS: set[tuple[str, str]] = {
    ("mr-andrey-isachenko/fp8-abliteration-inspector", "space"),
}


def _upsert_collection(
    api: HfApi,
    *,
    title: str,
    description: str,
    items: list[tuple[str, str, str]],
    remove_ids: set[tuple[str, str]] | None = None,
    namespace: str = NAMESPACE,
) -> str:
    existing = [c for c in api.list_collections(owner=namespace) if c.title == title]
    if existing:
        col = api.get_collection(existing[0].slug)
    else:
        col = api.create_collection(
            title=title,
            namespace=namespace,
            description=description,
            private=False,
        )

    if remove_ids:
        for it in list(col.items):
            if (it.item_id, it.item_type) in remove_ids:
                api.delete_collection_item(
                    collection_slug=col.slug,
                    item_object_id=it.item_object_id,
                )
        col = api.get_collection(col.slug)

    existing_ids = {(it.item_id, it.item_type) for it in col.items}
    added_any = False
    for item_id, item_type, note in items:
        if (item_id, item_type) not in existing_ids:
            api.add_collection_item(
                collection_slug=col.slug,
                item_id=item_id,
                item_type=item_type,
                note=note,
                exists_ok=True,
            )
            added_any = True
    if added_any:
        col = api.get_collection(col.slug)

    for pos, (item_id, item_type, note) in enumerate(items):
        it = next(
            (item for item in col.items if item.item_id == item_id and item.item_type == item_type),
            None,
        )
        if it is not None:
            api.update_collection_item(
                collection_slug=col.slug,
                item_object_id=it.item_object_id,
                note=note,
                position=pos,
            )

    col = api.get_collection(col.slug)
    return str(col.url)


def main() -> None:
    api = HfApi(token=_load_env_token())

    v1_url = _upsert_collection(
        api,
        title=V1_TITLE,
        description=V1_DESC,
        items=V1_ITEMS,
        remove_ids=V1_REMOVE_IDS,
    )
    print(f"Tenet v1 Collection URL: {v1_url}")

    v2_items = list(V2_REQUIRED_ITEMS)
    for item_id, item_type, note in V2_OPTIONAL_ITEMS:
        if _repo_exists(api, item_id, item_type):
            v2_items.append((item_id, item_type, note))

    v2_url = _upsert_collection(
        api,
        title=V2_TITLE,
        description=V2_DESC,
        items=v2_items,
    )
    print(f"Tenet v2 Collection URL: {v2_url}")

    v3_items = list(V3_REQUIRED_ITEMS)
    for item_id, item_type, note in V3_OPTIONAL_ITEMS:
        if _repo_exists(api, item_id, item_type):
            v3_items.append((item_id, item_type, note))

    v3_url = _upsert_collection(
        api,
        title=V3_TITLE,
        description=V3_DESC,
        items=v3_items,
    )
    print(f"Tenet v3 Collection URL: {v3_url}")

    v4_items = [
        (item_id, item_type, note)
        for item_id, item_type, note in V4_ITEMS
        if _repo_exists(api, item_id, item_type)
    ]
    if v4_items:
        v4_url = _upsert_collection(
            api,
            title=V4_TITLE,
            description=V4_DESC,
            items=v4_items,
            remove_ids=V4_REMOVE_IDS,
            namespace=V4_NAMESPACE,
        )
        print(f"Tenet v4 Collection URL: {v4_url}")


if __name__ == "__main__":
    main()
