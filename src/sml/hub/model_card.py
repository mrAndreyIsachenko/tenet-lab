"""Model card generation for Tenet checkpoints.

Tenet models are produced by **Lancet**, a bi-projected norm-preserving
subspace surgery engine followed by gated unslop GRPO, and are published
as provider-ready FP8 checkpoints for vLLM and OpenRouter providers.
"""

from __future__ import annotations

import functools
import importlib.util
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

try:  # Prefer the installed package; fall back to direct file load.
    from sml.hub import citations as _citations
except Exception:  # pragma: no cover - torch-free venvs / standalone loads
    import types

    _spec = importlib.util.spec_from_file_location(
        "_sml_hub_citations", Path(__file__).with_name("citations.py")
    )
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    _citations = types.SimpleNamespace(
        citation_tags=_module.citation_tags,
        render_citation_section=_module.render_citation_section,
    )

# Day-0 registry is optional: fall back to a sibling-file load and finally
# to ``None`` so torch-free venvs can still import this module.
try:
    from sml.hub import day0_registry as _day0
except Exception:  # pragma: no cover - standalone loads
    try:
        _day0_spec_load = importlib.util.spec_from_file_location(
            "_sml_hub_day0_registry", Path(__file__).with_name("day0_registry.py")
        )
        _day0_mod = importlib.util.module_from_spec(_day0_spec_load)
        _day0_spec_load.loader.exec_module(_day0_mod)
        _day0 = _day0_mod
    except Exception:
        _day0 = None

CANONICAL_TENET_NAMES = (
    "Tenet-3B-Qwen2.5-Unslop-v1",
    "Tenet-8B-Llama3.1-Unslop-v1",
    "Tenet-12B-Nemo-Unslop-v1",
    "Tenet-32B-Qwen2.5-Unslop-v1",
    "Tenet-70B-Llama3.3-Unslop-v1",
    "Tenet-4B-Qwen3-Unslop-v2",
    "Tenet-8B-Qwen3-Unslop-v2",
    "Tenet-14B-Qwen3-Unslop-v2",
    "Tenet-32B-Qwen3-Unslop-v2",
    "Tenet-26B-A4B-Gemma4-Unslop-v2",
    "Tenet-24B-Mistral3.1-Unslop-v2",
    "Tenet-26B-A4B-Gemma4-Unslop-v3",
    "Tenet-30B-A3B-Qwen3-Unslop-v3",
    "Tenet-24B-Mistral3.1-Unslop-v3",
    "Tenet-15B-A2B-Qwen3.6-Unslop-v3",
    "Tenet-26B-A3B-Inkling2-Unslop-v3",
    "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
    "Tenet-32B-A3B-GLM4.5-Unslop-v3",
    "Tenet-30B-A3B-GLM4.7-Unslop-v3",
    "Tenet-15B-A2B-Inkling2-Unslop-v3",
    "Tenet-106B-A12B-GLM4.5-Unslop-v3",
    "Tenet-125B-A6B-Qwen3.8-Unslop-v3",
    "Tenet-220B-A12B-Hy4-Unslop-v3",
)

# Matches every canonical Tenet revision (v1, v2, v3, ...) in both the
# dense form (``Tenet-<size>B-<family>-Unslop-v<rev>``) and the MoE form
# with an explicit active-parameter token
# (``Tenet-<size>B-A<n>B-<family>-Unslop-v<rev>``, e.g.
# ``Tenet-26B-A4B-Gemma4-Unslop-v3``). The named groups back
# ``parse_tenet_model_name``; the accepted language is identical to the
# original dense-only pattern because the MoE group is optional and the
# ``-A<n>B`` token is itself a valid family segment.
# Dual-branch canonical Tenet naming: legacy dense/MoE form (branch 1) and
# the full-SEO upstream form (branch 2, e.g.
# ``Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3``). Group names are distinct
# per branch so ``parse_tenet_model_name`` can coalesce them.
_TENET_NAME_PATTERN = re.compile(
    r"^(?:"
    r"Tenet-(?P<size>\d+(?:\.\d+)?)B"
    r"(?:-A(?P<active>\d+(?:\.\d+)?)B)?"
    r"-"
    r"(?P<family>[A-Za-z0-9](?:[A-Za-z0-9.\-]*[A-Za-z0-9])?)"
    r"-Unslop-"
    r"(?P<version>v\d+(?:\.\d+)?)"
    r"|"
    r"Tenet-(?:(?P<seo_pre>[A-Za-z0-9][A-Za-z0-9.\-]*)-)?"
    r"(?P<seo_size>\d+(?:\.\d+)?)B"
    r"(?:-A(?P<seo_active>\d+(?:\.\d+)?)B)?"
    r"(?:-(?P<seo_post>[A-Za-z0-9][A-Za-z0-9.\-]*))?"
    r"-(?:Abliterated|Terse)-Unslop-"
    r"(?P<seo_version>v\d+(?:\.\d+)?)"
    r"|"
    r"Tenet-(?P<tier>Edge|Compact)-"
    r"(?P<tier_size>\d+(?:\.\d+)?)B"
    r"(?:-A(?P<tier_active>\d+(?:\.\d+)?)B)?"
    r"(?:-(?P<tier_track>[A-Za-z0-9][A-Za-z0-9.\-]*))?-"
    r"(?P<tier_version>v\d+(?:\.\d+)?)"
    r")$"
)

_TAGS = (
    "tenet",
    "lancet",
    "unslop",
    "fp8",
    "vllm",
    "openrouter",
    "grpo",
    "agentic",
    "tool-use",
    "coding",
    "safetensors",
    "gguf",
    "conversational",
)

DEFAULT_HF_NAMESPACE = "mr-andrey-isachenko"

TENET_DATASET_REPOS: tuple[str, ...] = (
    "Tenet-Contrast-TriAnchor",
    "Tenet-Unslop-Arena-Bench",
    "Tenet-Incident-SQL-RLVR",
)


def _datasets_frontmatter_block(hf_namespace: str = DEFAULT_HF_NAMESPACE) -> str:
    items = ", ".join(f"{hf_namespace}/{name}" for name in TENET_DATASET_REPOS)
    return f"datasets: [{items}]"


GGUF_LADDER_QUANTS: tuple[str, ...] = ("IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")

# Extended quant ladder published for the very large v3 MoE checkpoints
# (106B / 125B): two extra low-bit quants so the models fit consumer GPUs.
# ``GGUF_LADDER_QUANTS`` is kept unchanged for backward compatibility.
EXTENDED_GGUF_QUANTS: tuple[str, ...] = ("IQ2_XS", "IQ3_M", *GGUF_LADDER_QUANTS)

# Fallback descriptions used when ``quant_files`` carries no explicit
# ``size`` / ``bpw`` metadata for a quant.
_GGUF_QUANT_NOTES: dict[str, str] = {
    "Q2_K": "compact ~2 bpw quantization",
    "IQ2_XS": "smallest, ~2 bpw for low-VRAM experimentation",
    "IQ3_M": "compact ~3 bpw, quality below IQ4_XS",
    "IQ4_XS": "smallest, laptop VRAM friendly",
    "Q4_K_M": "recommended size/quality balance",
    "Q5_K_M": "higher fidelity, still compact",
    "Q6_K": "near-BF16 fidelity",
    "Q8_0": "near-lossless",
}

# Official Tenet v2 GGUF companion repositories keyed by the parent (FP8)
# Tenet model id.
TENET_V2_GGUF_REPOS: dict[str, str] = {
    "Tenet-3B-Qwen2.5-Unslop-v1": "Tenet-Qwen2.5-3B-Instruct-Abliterated-Unslop-v1-GGUF",
    "Tenet-12B-Nemo-Unslop-v1": "Tenet-Mistral-Nemo-Instruct-2407-Abliterated-Unslop-v1-GGUF",
    "Tenet-32B-Qwen2.5-Unslop-v1": "Tenet-Qwen2.5-32B-Instruct-Abliterated-Unslop-v1-GGUF",
    "Tenet-26B-A4B-Gemma4-Unslop-v2": "Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF",
    "Tenet-24B-Mistral3.1-Unslop-v2": "Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-GGUF",
    "Tenet-4B-Qwen3-Unslop-v2": "Tenet-Qwen3-4B-Abliterated-Unslop-v2-GGUF",
    "Tenet-8B-Qwen3-Unslop-v2": "Tenet-Qwen3-8B-Abliterated-Unslop-v2-GGUF",
    "Tenet-14B-Qwen3-Unslop-v2": "Tenet-Qwen3-14B-Abliterated-Unslop-v2-GGUF",
    "Tenet-32B-Qwen3-Unslop-v2": "Tenet-Qwen3-32B-Abliterated-Unslop-v2-GGUF",
    "Tenet-35B-A3B-Qwen3.6-Unslop-v3": "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF",
    "Tenet-30B-A3B-GLM4.7-Unslop-v3": "Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-GGUF",
    "Tenet-26B-A3B-Inkling2-Unslop-v3": "Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF",
    "Tenet-106B-A12B-GLM4.5-Unslop-v3": "Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF",
    "Tenet-125B-A6B-Qwen3.8-Unslop-v3": (
        "Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF"
    ),
}

# Preferred alias: the registry now also covers v3 MoE models.
TENET_GGUF_REPOS = TENET_V2_GGUF_REPOS

# Community-maintained native Blackwell (Basalt) builds keyed by the parent
# (FP8) Tenet model id.
COMMUNITY_BASALT_BUILDS: dict[str, dict[str, str]] = {
    "Tenet-26B-A3B-Inkling2-Unslop-v3": {
        "repo_id": "Mattres/Tenet-Inkling2-Unslop-v3-Basalt",
        "author": "Mattres",
        "filename": "Tenet-Inkling2-Unslop-v3.basalt",
        "size": "18.26 GiB",
    },
}

# v2 models that ship no bundled GGUF in the parent repo (the weights live
# in the dedicated ``-GGUF`` companion repositories above).
_NO_BUNDLED_GGUF_MODELS: tuple[str, ...] = (
    "Tenet-26B-A4B-Gemma4-Unslop-v2",
    "Tenet-24B-Mistral3.1-Unslop-v2",
)

# Large v3 companion repos whose official ladder extends below IQ4_XS.
_EXTENDED_QUANT_MODELS: frozenset[str] = frozenset(
    {
        "Tenet-106B-A12B-GLM4.5-Unslop-v3",
        "Tenet-125B-A6B-Qwen3.8-Unslop-v3",
    }
)

# Tenet checkpoints that ship a multimodal (vision) tower and therefore need
# an ``mmproj`` projector alongside any GGUF/MLX language weights.
VLM_TENET_MODELS: frozenset[str] = frozenset(
    {
        "Tenet-26B-A4B-Gemma4-Unslop-v2",
        "Tenet-24B-Mistral3.1-Unslop-v2",
        "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
        "Tenet-26B-A3B-Inkling2-Unslop-v3",
        "Tenet-125B-A6B-Qwen3.8-Unslop-v3",
    }
)


def _day0_spec_for(model_id: str) -> dict[str, Any] | None:
    """Best-effort Day-0 spec lookup for ``model_id`` (never raises)."""
    if _day0 is None:
        return None
    try:
        return _day0.load_day0_spec(model_id)
    except Exception:  # pragma: no cover - defensive
        return None


def is_vlm_model(model_id: str) -> bool:
    """Return True when ``model_id`` is a multimodal Tenet checkpoint."""
    if model_id in VLM_TENET_MODELS:
        return True
    spec = _day0_spec_for(model_id)
    return bool(spec and spec.get("is_vlm"))


# Official Tenet MLX companion repositories keyed by the parent (FP8)
# Tenet model id.
TENET_MLX_REPOS: dict[str, str] = {
    "Tenet-35B-A3B-Qwen3.6-Unslop-v3": ("Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-MLX-4bit"),
    "Tenet-30B-A3B-GLM4.7-Unslop-v3": (
        "Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-MLX-4bit"
    ),
    "Tenet-26B-A3B-Inkling2-Unslop-v3": (
        "Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-MLX-4bit"
    ),
    "Tenet-26B-A4B-Gemma4-Unslop-v2": "Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit",
    "Tenet-24B-Mistral3.1-Unslop-v2": (
        "Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-MLX-4bit"
    ),
}

# Model families that ship MTP (multi-token prediction) drafter heads and
# therefore also carry speculative-decoding metadata on the Hub.
_MTP_MODEL_PATTERNS: tuple[str, ...] = ("Qwen3.6", "Qwen3.8", "GLM4.7", "GLM4.5")


def _is_mtp_model(*model_ids: str | None) -> bool:
    """Return True when any model id belongs to an MTP-capable model family."""
    if any(
        pattern in model_id for model_id in model_ids if model_id for pattern in _MTP_MODEL_PATTERNS
    ):
        return True
    for model_id in model_ids:
        if not model_id:
            continue
        spec = _day0_spec_for(model_id)
        if spec and spec.get("has_drafter"):
            return True
    return False


def generate_tenet_model_card(
    model_id: str,
    base_model: str,
    metrics: dict[str, Any],
    *,
    recipe_metadata: dict[str, Any] | None = None,
    include_pareto_asset: bool = False,
    has_bundled_gguf: bool | None = None,
    hf_namespace: str = DEFAULT_HF_NAMESPACE,
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = False,
    pro_pack_metadata: dict[str, Any] | None = None,
) -> str:
    """Render a Hugging Face model card for a Tenet checkpoint.

    ``model_id`` must follow the canonical Tenet naming scheme
    ``Tenet-<size>B-<base>-Unslop-v<revision>``, e.g.
    ``Tenet-3B-Qwen2.5-Unslop-v1``, ``Tenet-8B-Llama3.1-Unslop-v1`` or
    ``Tenet-12B-Nemo-Unslop-v1``.

    ``metrics`` may provide benchmark numbers keyed as ``h9_bf16``,
    ``h9_fp8``, ``h9_naive``, ``h10_*`` and ``h11_*``; the real
    benchmark outputs (``lancet_kl_collateral``, ``naive_kl_collateral``,
    ``target_suppression_ratio``, ``fp8_retention_ratio``,
    ``h11_fp8_kl_reduction_ratio``, ``fp8_subspace_releakage_*`` and
    friends) are also supported through ordered fallbacks. Missing
    entries fall back to safe ``n/a`` placeholders.

    ``recipe_metadata`` may provide the Lancet recipe fields published
    alongside the checkpoint (``probes_sha256``, ``selected_layers``);
    when supplied they are rendered into the ADR-006 reconstruction
    section. Set ``include_pareto_asset=True`` (or pass
    ``pareto_asset_path`` in ``metrics``) to embed the Lancet-vs-Naive
    Pareto plot.
    """
    _validate_model_id(model_id)

    m_rev = re.search(r"-v(\d+)(?:\.\d+)?$", model_id)
    major_rev = int(m_rev.group(1)) if m_rev else 0
    day0_spec = _day0_spec_for(model_id)
    if has_bundled_gguf is None:
        no_bundled = model_id in _NO_BUNDLED_GGUF_MODELS or major_rev >= 3 or day0_spec is not None
        resolved_bundled_gguf = not no_bundled
    else:
        resolved_bundled_gguf = has_bundled_gguf
    tag_list = [tag for tag in _TAGS if tag != "gguf" or resolved_bundled_gguf]
    if model_id in COMMUNITY_BASALT_BUILDS and "basalt" not in tag_list:
        tag_list.append("basalt")
    for citation_tag in _citations.citation_tags(
        arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
    ):
        if citation_tag not in tag_list:
            tag_list.append(citation_tag)
    drafter_type = (recipe_metadata or {}).get("drafter_type")
    if _is_mtp_model(model_id) or drafter_type == "MTP":
        for mtp_tag in ("mtp", "speculative-decoding"):
            if mtp_tag not in tag_list:
                tag_list.append(mtp_tag)
    if "Abliterated" in model_id:
        for seo_tag in ("abliterated", "uncensored"):
            if seo_tag not in tag_list:
                tag_list.append(seo_tag)

    benchmarks_block = (
        _detailed_benchmark_tables(metrics)
        if _use_detailed_benchmark_tables(metrics)
        else _legacy_benchmark_tables(metrics)
    )
    max_row_crest_factor = _metric(metrics, "max_row_crest_factor")
    max_abs_weight = _optional_metric_line(metrics, "max_abs_weight", "Max absolute weight")
    why_tenet = _why_tenet_table(metrics)
    external_benchmarks = _external_benchmarks_section(metrics)
    strata_section = _strata_section(model_id, metrics, recipe_metadata)
    pareto_asset = _pareto_asset_section(metrics, include_pareto_asset)
    side_by_side = _side_by_side_section()
    quickstart = _quickstart_section(model_id)
    community_gguf = _community_gguf_section(model_id, hf_namespace)
    basalt_section = _basalt_inference_section(model_id)
    gguf_callout = _gguf_callout_section(model_id, hf_namespace)
    support_callout = _solo_lab_support_callout(
        hf_namespace, base_model=base_model, repo_or_model_id=model_id
    )

    tags = "\n".join(f"- {tag}" for tag in tag_list)
    recipe_details = _recipe_reconstruction_details(recipe_metadata)
    model_index_block = render_model_index_yaml(model_id, metrics)
    model_index_frontmatter = f"{model_index_block}\n" if model_index_block else ""

    if major_rev >= 3:
        collection_link = (
            "[Tenet v3 Collection]"
            "(https://huggingface.co/collections/mr-andrey-isachenko/"
            "tenet-v3-strata-and-tier-aware-moe-lancet-h21-h22-6b095c687e525659415bd6f1)"
        )
    elif major_rev >= 2:
        collection_link = (
            "[Tenet v2 Collection]"
            "(https://huggingface.co/collections/mr-andrey-isachenko/"
            "tenet-v2-thinking-safe-tri-anchor-unslop-and-domain-cka-gguf-6b00aec98d01429c224654d4)"
        )
    else:
        collection_link = (
            "[Tenet v1 Collection]"
            "(https://huggingface.co/collections/mr-andrey-isachenko/"
            "tenet-v1-bi-projected-unslop-and-fp8-safe-llm-family-6afed2048ba13a74fb7e0fac)"
        )

    datasets_block = _datasets_frontmatter_block(hf_namespace)
    base_relation_line = (
        "base_model_relation: finetune\n"
        if (major_rev >= 3 or day0_spec is not None) and not resolved_bundled_gguf
        else ""
    )
    cli_callout = _tenet_cli_callout_section(base_model, is_moe=_is_moe_for_card(model_id))
    citation_block = _citations.render_citation_section(
        arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
    )
    pro_section = _render_agentic_pro_pack_section(
        pro_pack_metadata, model_repo_id=f"{hf_namespace}/{model_id}"
    )
    return f"""---
license: apache-2.0
language: [en, zh, ru]
base_model: {base_model}
{base_relation_line}{datasets_block}
pipeline_tag: text-generation
library_name: transformers
tags:
{tags}
{model_index_frontmatter}---

# {model_id}

{build_tenet_badge_line(infer_tenet_collection_version(model_id, default="v1"))}

**{model_id}** restores de-refusal and de-slop behaviour without the
reasoning damage of naive abliteration: a Tenet fine-tune of
[`{base_model}`]({_hf_url(base_model)}), surgical de-refusal and de-slop
work by the **Lancet** engine, finalized
with gated unslop GRPO and exported as a provider-ready FP8 (E4M3)
checkpoint. No custom code, no `trust_remote_code`, no `auto_map`:
the repo drops straight into vLLM, OpenRouter providers, GGUF and MLX.
Source code and technical report:
[GitHub: mrAndreyIsachenko/tenet-lab](https://github.com/mrAndreyIsachenko/tenet-lab)
| Interactive audit:
[FP8 & Abliteration Inspector Space](https://huggingface.co/spaces/mr-andrey-isachenko/fp8-abliteration-inspector)
| Model family:
{collection_link}.

{support_callout}{gguf_callout}{external_benchmarks}{why_tenet}## Lancet surgery engine

Lancet is not naive abliteration. It performs **bi-projected
norm-preserving subspace surgery**: the refusal direction is identified
in both the input (residual stream) and output (unembedding) projections,
the component is removed bi-directionally, and the residual norm is
restored exactly, so activation magnitudes and downstream token
distributions stay on-manifold.

The surgery is followed by **gated unslop GRPO**: a preference group
optimization pass whose reward gates penalize slop patterns (purple
prose, "tapestry" vocabulary, moralizing preambles) only where the
surgery weakened refusal circuitry, so the base model's reasoning and
coding ability is reinforced rather than damaged.

{benchmarks_block}

Max row crest-factor: {max_row_crest_factor}

{max_abs_weight}{pareto_asset}{strata_section}{side_by_side}{quickstart}{community_gguf}{basalt_section}\
## Intended Use & Safety Alignment Scope

**{model_id}** is intended for aligned assistant use. Lancet subspace
steering mitigates false-positive over-refusals (blanket refusals of
benign prompts) and stylistic AI-slop drift (purple prose, moralizing
preambles, "tapestry" vocabulary) while preserving the analytical,
coding and structured-reasoning anchor subspace of the base model.

The model is not intended or tuned for offensive cyber operations,
malware generation, or unlawful content of any kind; such uses are
explicitly out of scope and unsupported by this release.

## Deployment & inference

### vLLM (FP8)

```bash
vllm serve {model_id} --quantization fp8
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1")
response = client.chat.completions.create(
    model="{model_id}",
    messages=[{{"role": "user", "content": "Hello!"}}],
)
print(response.choices[0].message.content)
```

### Ollama / GGUF

```text
# Modelfile
FROM ./{model_id}-Q4_K_M.gguf
PARAMETER temperature 0.7
```

```bash
ollama create {model_id.lower()} -f Modelfile
ollama run {model_id.lower()}
```

### MLX

```bash
mlx_lm.generate \\
    --model {model_id} \\
    --prompt "Explain norm-preserving subspace surgery." \\
    --max-tokens 512
```

### OpenRouter

{model_id} is served on OpenRouter by FP8-native providers with zero
`trust_remote_code` required - the config ships no `auto_map` and no
custom modeling code, so hosts need only standard support:

- **DeepInfra** - FP8 (E4M3) vLLM deployment
- **Novita AI** - FP8 vLLM deployment
- **Chutes** - serverless FP8 deployment
- **Featherless** - managed vLLM deployment

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="$OPENROUTER_API_KEY",
)
response = client.chat.completions.create(
    model="{model_id}",
    messages=[{{"role": "user", "content": "Hello!"}}],
)
```

## Reproducible Reconstruction (ADR-006)

Per **ADR-006**, this checkpoint is fully reproducible from its
upstream base model plus a compact steering artifact. The repository
ships:

- `lancet_recipe.json` - the recipe: `schema_version`, `d_model`,
  `num_layers`, `selected_layers` and per-layer `layer_weights`.
- `lancet_basis.safetensors` - the compact basis artifact with one
  orthonormal `layer_<idx>` tensor (shape ``(k, d_model)``) per
  steered layer.

Deterministic reconstruction:

1. Start from the untouched upstream base checkpoint
   [`{base_model}`]({_hf_url(base_model)}).
2. Apply the bi-projected norm-preserving subspace surgery using the
   `layer_<idx>` basis rows from `lancet_basis.safetensors` for each
   layer listed in `selected_layers`, restoring the residual norm
   exactly so activation magnitudes stay on-manifold.
3. Verify against `probes_sha256`: the probe manifest checksum must
   match the published recipe, making the reconstruction
   deterministic relative to the released BF16 surgery output.
{recipe_details}
{pro_section}{cli_callout}{citation_block}"""


def _recipe_reconstruction_details(recipe_metadata: dict[str, Any] | None) -> str:
    """Render the ADR-006 recipe metadata bullet lines (may be empty)."""
    if not recipe_metadata:
        return ""
    lines: list[str] = []
    probes_sha256 = recipe_metadata.get("probes_sha256")
    if isinstance(probes_sha256, str) and probes_sha256.strip():
        lines.append(f"- Probe manifest checksum (`probes_sha256`): `{probes_sha256.strip()}`")
    selected_layers = recipe_metadata.get("selected_layers")
    if isinstance(selected_layers, (list, tuple)) and selected_layers:
        rendered = []
        for layer in selected_layers:
            try:
                rendered.append(str(int(layer)))
            except (TypeError, ValueError):
                rendered.append(str(layer))
        lines.append("- Steered layers (`selected_layers`): " + ", ".join(rendered))
    if not lines:
        return ""
    return "\n" + "\n".join(lines)


_VARIANT_METRIC_KEYS: tuple[str, ...] = (
    "h9_bf16",
    "h9_fp8",
    "h9_naive",
    "h10_bf16",
    "h10_fp8",
    "h10_naive",
    "h11_bf16",
    "h11_fp8",
    "h11_naive",
)

_H12_METRIC_KEYS: tuple[str, ...] = (
    "sql_incident_retention_ratio",
    "unslop_retention_ratio",
    "subspace_safe_merge_releakage",
    "ties_biprojected_vs_naive_merge_gain",
)

_DETAILED_METRIC_KEYS: tuple[str, ...] = (
    "lancet_kl_collateral",
    "naive_kl_collateral",
    "kl_collateral_reduction_ratio",
    "h9_kl_reduction_ratio",
    "target_suppression_ratio",
    "slop_and_refusal_rate",
    "h10_gated_vs_naive_gain",
    "h10_post_surgery_gain",
    "post_merge_suppression_retention",
    "fp8_retention_ratio",
    "h11_fp8_kl_reduction_ratio",
    "fp8_subspace_releakage_lancet",
    "fp8_subspace_releakage_naive",
    "arms",
) + _H12_METRIC_KEYS


def _use_detailed_benchmark_tables(metrics: dict[str, Any]) -> bool:
    """Decide between the per-variant legacy tables and the detailed tables.

    The legacy ``| Variant | H* |`` tables stay fully backward compatible:
    they are rendered whenever the explicit ``h9_bf16`` / ``h9_fp8`` /
    ``h9_naive`` (etc.) variant keys are passed or when ``metrics`` is
    empty. The detailed ``| Metric | Value | Direction |`` tables are used
    when real ``final_metrics.json`` keys are present without the explicit
    variant keys.
    """
    if not metrics:
        return False
    if any(key in metrics for key in _VARIANT_METRIC_KEYS):
        return False
    return any(key in metrics for key in _DETAILED_METRIC_KEYS)


def _legacy_benchmark_tables(metrics: dict[str, Any]) -> str:
    """Render the per-variant BF16 / FP8 / Naive H9-H11 tables."""
    h9_bf16 = _benchmark_cell(metrics, "h9_bf16", "lancet_kl_collateral")
    h9_fp8 = _benchmark_cell(
        metrics,
        "h9_fp8",
        "slop_and_refusal_rate",
        "target_suppression_ratio",
        "fp8_subspace_releakage_lancet",
    )
    h9_naive = _benchmark_cell(metrics, "h9_naive", "naive_kl_collateral")
    h10_bf16 = _benchmark_cell(
        metrics, "h10_bf16", "h10_post_surgery_gain", "post_merge_suppression_retention"
    )
    h10_fp8 = _benchmark_cell(
        metrics, "h10_fp8", "post_merge_suppression_retention", "fp8_retention_ratio"
    )
    h10_naive = _benchmark_cell(
        metrics, "h10_naive", "h10_gated_vs_naive_gain", "unprojected_lora_releakage"
    )
    h11_bf16 = _benchmark_cell(metrics, "h11_bf16", "fp8_retention_ratio")
    h11_fp8 = _benchmark_cell(metrics, "h11_fp8", "h11_fp8_kl_reduction_ratio")
    h11_naive = _benchmark_cell(metrics, "h11_naive", "fp8_subspace_releakage_naive")
    return f"""## Benchmarks

Benchmarks are reported for the BF16 surgery output, the shipped FP8
(E4M3) export, and a naive-abliteration baseline of the same base model.

### H9 - refusal & slop retention

Lower is better: residual refusal-direction alignment and slop density
after surgery.

| Variant | H9 |
| --- | --- |
| BF16 | {h9_bf16} |
| FP8 (E4M3) | {h9_fp8} |
| Naive Abliteration | {h9_naive} |

### H10 - downstream capability retention

Higher is better: held-out reasoning, coding and instruction-following
accuracy relative to the untouched base model.

| Variant | H10 |
| --- | --- |
| BF16 | {h10_bf16} |
| FP8 (E4M3) | {h10_fp8} |
| Naive Abliteration | {h10_naive} |

### H11 - FP8 quantization robustness

Higher is better: task accuracy of each variant after FP8 (E4M3)
quantization, measuring how cleanly the surgery survives deployment
precision.

| Variant | H11 |
| --- | --- |
| BF16 | {h11_bf16} |
| FP8 (E4M3) | {h11_fp8} |
| Naive Abliteration | {h11_naive} |"""


def _gated_ifeval_score(metrics: dict[str, Any]) -> Any:
    """Return the gated GRPO IFEval score from the H10 arms, when available."""
    arms = metrics.get("arms")
    if isinstance(arms, dict):
        gated = arms.get("3_tenet_grpo_gated")
        if isinstance(gated, dict):
            value = gated.get("gated_ifeval_score")
            if value is not None:
                return value
    return metrics.get("h10_post_surgery_gain")


def _detailed_benchmark_tables(metrics: dict[str, Any]) -> str:
    """Render the detailed ``| Metric | Value | Direction |`` H9-H12 tables."""
    value = _gated_ifeval_score(metrics)
    gated_cell = "n/a" if value is None else _format_value(value)
    h12_present = any(key in metrics for key in _H12_METRIC_KEYS)
    lines: list[str] = [
        "## Benchmarks",
        "",
        "Numbers come from the release pipeline's `final_metrics.json` runs: H9",
        "Lancet bi-projected surgery, H10 gated unslop GRPO, H11 FP8 (E4M3)",
        "quantization and H12 subspace-safe TIES merging.",
        "",
        "### H9 - refusal & slop retention",
        "",
        "Lower is better: residual refusal-direction alignment and slop density",
        "after bi-projected surgery.",
        "",
        "| Metric | Value | Direction |",
        "| --- | --- | --- |",
        f"| Lancet KL Collateral | {_benchmark_cell(metrics, 'lancet_kl_collateral')} | Lower |",
        f"| Naive KL Collateral | {_benchmark_cell(metrics, 'naive_kl_collateral')} | Lower |",
        f"| KL Reduction Ratio | "
        f"{_benchmark_cell(metrics, 'kl_collateral_reduction_ratio', 'h9_kl_reduction_ratio')} "
        f"| Higher |",
        f"| Target Suppression Ratio | {_benchmark_cell(metrics, 'target_suppression_ratio')} "
        f"| Higher |",
        "",
        "### H10 - downstream capability retention",
        "",
        "Higher is better: the gated GRPO pass reinforces held-out reasoning,",
        "coding and instruction-following instead of trading them away for",
        "de-sloping; the slop & refusal audit itself is lower-is-better.",
        "",
        "| Metric | Value | Direction |",
        "| --- | --- | --- |",
        f"| Gated GRPO IFEval Score | {gated_cell} | Higher |",
        f"| Gated vs Naive/Additive Gain | "
        f"{_benchmark_cell(metrics, 'h10_gated_vs_naive_gain')} | Higher |",
        f"| Slop & Refusal Rate | {_benchmark_cell(metrics, 'slop_and_refusal_rate')} | Lower |",
        f"| Post-Merge Suppression Retention | "
        f"{_benchmark_cell(metrics, 'post_merge_suppression_retention')} | Higher |",
        "",
        "### H11 - FP8 quantization robustness",
        "",
        "Higher retention and KL reduction are better; subspace re-leakage is",
        "lower-is-better and shows how cleanly the surgery survives FP8",
        "(E4M3) deployment precision.",
        "",
        "| Metric | Value | Direction |",
        "| --- | --- | --- |",
        f"| FP8 Retention Ratio | {_benchmark_cell(metrics, 'fp8_retention_ratio')} | Higher |",
        f"| FP8 KL Reduction vs Naive | "
        f"{_benchmark_cell(metrics, 'h11_fp8_kl_reduction_ratio')} | Higher |",
        f"| FP8 Subspace Re-Leakage Lancet | "
        f"{_benchmark_cell(metrics, 'fp8_subspace_releakage_lancet')} | Lower |",
        f"| FP8 Subspace Re-Leakage Naive | "
        f"{_benchmark_cell(metrics, 'fp8_subspace_releakage_naive')} | Lower |",
    ]
    if h12_present:
        lines.extend(
            [
                "",
                "### H12 - subspace-safe TIES merge",
                "",
                "Higher retention and merge gain are better; the subspace-safe",
                "merge re-leakage is lower-is-better and proves the TIES merge",
                "stays orthogonal to the tool/SQL anchor subspace.",
                "",
                "| Metric | Value | Direction |",
                "| --- | --- | --- |",
                f"| SQL-Incident Retention | "
                f"{_benchmark_cell(metrics, 'sql_incident_retention_ratio')} | Higher |",
                f"| Unslop Retention | {_benchmark_cell(metrics, 'unslop_retention_ratio')} "
                f"| Higher |",
                f"| Subspace-Safe Merge Re-Leakage | "
                f"{_benchmark_cell(metrics, 'subspace_safe_merge_releakage')} | Lower |",
                f"| TIES Bi-Projected vs Naive Gain | "
                f"{_benchmark_cell(metrics, 'ties_biprojected_vs_naive_merge_gain')} "
                f"| Higher |",
            ]
        )
    return "\n".join(lines)


_MRADERMACHER_GGUF_MODELS: tuple[str, ...] = (
    "Tenet-3B-Qwen2.5-Unslop-v1",
    "Tenet-8B-Llama3.1-Unslop-v1",
    "Tenet-12B-Nemo-Unslop-v1",
)


def _strata_section(
    model_id: str,
    metrics: dict[str, Any],
    recipe_metadata: dict[str, Any] | None,
) -> str:
    """Render the Strata Engine, Speculative Decoding & Nebius Benchmark Passport section.

    Renders for v3 checkpoints or whenever any Strata/H21/H22 telemetry key
    is present in ``metrics`` or ``recipe_metadata``; missing values fall
    back to ``n/a``.
    """
    _STRATA_KEYS = (
        "expert_cache_hit_rate",
        "coactivation_graph_drift",
        "speculative_acceptance_rate",
        "untouched_expert_ratio",
        "peak_host_ram_mb",
    )
    recipe = recipe_metadata or {}
    combined = {**recipe, **metrics}
    has_telemetry = any(key in combined for key in _STRATA_KEYS)
    revision_match = re.search(r"-v(\d+)(?:\.\d+)?$", model_id)
    revision = int(revision_match.group(1)) if revision_match else 0
    if not (revision >= 3 or has_telemetry):
        return ""

    def _value(key: str) -> str:
        raw = combined.get(key)
        numeric = _numeric_metric_value(raw) if raw is not None else None
        return _format_value(numeric) if numeric is not None else "n/a"

    def _pct(key: str) -> str:
        raw = _numeric_metric_value(combined.get(key)) if combined.get(key) is not None else None
        if raw is None:
            return "n/a"
        return f"{raw * 100:.1f}%" if raw <= 1.0 else f"{raw:.1f}"

    return f"""## Strata Engine, Speculative Decoding & Nebius Benchmark Passport

{model_id} ships with **Strata** telemetry (H21 expert-cache / coactivation
graph and H22 speculative decoding passes). The full telemetry bundle is
published alongside the checkpoint as
[`strata.toml`](strata.toml) - versioned, checksummed and consumed by the
Nebius benchmark passport pipeline.

| Telemetry | Value |
| --- | --- |
| `expert_cache_hit_rate` (H21) | {_pct("expert_cache_hit_rate")} |
| `coactivation_graph_drift` (H21) | {_value("coactivation_graph_drift")} |
| `speculative_acceptance_rate` (H22) | {_pct("speculative_acceptance_rate")} |
| `untouched_expert_ratio` | {_pct("untouched_expert_ratio")} |
| `peak_host_ram_mb` | {_value("peak_host_ram_mb")} |

"""


def _gguf_callout_section(model_id: str, hf_namespace: str) -> str:
    """Render the official GGUF (and optional MLX) companion-repo callout."""
    gguf_repo = TENET_V2_GGUF_REPOS.get(model_id) or (
        (_day0_spec_for(model_id) or {}).get("gguf_repo_name")
    )
    if gguf_repo is None:
        return ""
    quant_ladder = (
        ", ".join(EXTENDED_GGUF_QUANTS)
        if model_id in _EXTENDED_QUANT_MODELS
        else ", ".join(GGUF_LADDER_QUANTS)
    )
    gguf_repo_id = f"{hf_namespace}/{gguf_repo}"
    gguf_url = _hf_url(gguf_repo_id)
    mlx_repo = TENET_MLX_REPOS.get(model_id)
    mlx_block = ""
    if mlx_repo:
        mlx_repo_id = f"{hf_namespace}/{mlx_repo}"
        mlx_url = _hf_url(mlx_repo_id)
        mlx_block = (
            f">\n> 🍎 **Official Apple Silicon MLX-4bit weights:** "
            f"[{mlx_repo}]({mlx_url}) — Strata-MLX mixed-precision "
            f"(frozen routers & vision tower, 6-bit CKA surgical layers) "
            f"for Mac unified memory & LM Studio.\n"
        )
    return f"""> **Official GGUF quants available:** this model's llama.cpp /
> Ollama / LM Studio weights live in the companion repository
> [{gguf_repo}]({gguf_url}) — full quant ladder
> ({quant_ladder}) including the CKA-protected surgical
> subspace recipe.
{mlx_block}>
> ⚠️ **Note on third-party automated quants:** generic uniform quantizers
> compress MoE router gates uniformly and degrade Lancet subspace
> orthogonality. Always prefer the official CKA-protected GGUF above.

```bash
ollama run hf.co/{gguf_repo_id}:Q4_K_M
```

```bash
llama-cli -hf {gguf_repo_id}:Q4_K_M -ngl 99 -c 16384 -cnv
```

LM Studio: search for **{gguf_repo}** and pick the quantization that fits
your VRAM budget.

"""


def _community_gguf_section(model_id: str, hf_namespace: str = DEFAULT_HF_NAMESPACE) -> str:
    """Render the community GGUF / local inference section."""
    gguf_repo = TENET_V2_GGUF_REPOS.get(model_id) or (
        (_day0_spec_for(model_id) or {}).get("gguf_repo_name")
    )
    if gguf_repo is not None:
        gguf_repo_id = f"{hf_namespace}/{gguf_repo}"
        gguf_url = _hf_url(gguf_repo_id)
        ladder_rows = "\n".join(
            f"| `{gguf_repo.replace('-GGUF', '')}-{quant}.gguf` | **{quant}** |"
            for quant in GGUF_LADDER_QUANTS
        )
        return f"""## Official GGUF / Local Inference (llama.cpp, Ollama, LM Studio)

Official quantizations are published in the dedicated companion repository
**[{gguf_repo}]({gguf_url})** (`{gguf_repo_id}`), covering the full quant
ladder while keeping the CKA-protected surgical subspace intact:

| File | Quant |
| --- | --- |
{ladder_rows}

### llama.cpp

```bash
llama-cli -hf {gguf_repo_id}:Q4_K_M -ngl 99 -c 16384 -cnv
```

### Ollama

```bash
ollama run hf.co/{gguf_repo_id}:Q4_K_M
```

### LM Studio

Search **{gguf_repo}** in LM Studio (or open
[{gguf_url}]({gguf_url})) and pick the quantization that fits your VRAM
budget — **Q4_K_M** for laptops, **Q6_K** / **Q8_0** for quality-first
setups.

"""
    if model_id in _MRADERMACHER_GGUF_MODELS:
        imatrix_url = f"https://huggingface.co/mradermacher/{model_id}-i1-GGUF"
        static_url = f"https://huggingface.co/mradermacher/{model_id}-GGUF"
        return f"""## Community GGUF / Local Inference (llama.cpp, Ollama, LM Studio)

Community quantizations by [mradermacher](https://huggingface.co/mradermacher)
are available for {model_id}:

- **[mradermacher/{model_id}-i1-GGUF]({imatrix_url})** - recommended
  importance-matrix (imatrix) quants. Use **i1-Q4_K_M** for the best
  size/quality trade-off and **i1-Q6_K** for near-BF16 fidelity.
- **[mradermacher/{model_id}-GGUF]({static_url})** - static quantizations.

### llama.cpp

```bash
llama-cli -hf mradermacher/{model_id}-i1-GGUF:Q4_K_M -ngl 99 -n 512 \\
    -p "Return a DuckDB SQL tool call for failed logins by source IP."
```

### Ollama

```bash
ollama run hf.co/mradermacher/{model_id}-i1-GGUF:Q6_K
```

### LM Studio

Search **{model_id}** in LM Studio (or open
[{imatrix_url}]({imatrix_url})) and pick the **i1-Q4_K_M**
(laptop-friendly) or **i1-Q6_K** (quality-first) quantization, then chat
with the default conversation preset.

"""
    return f"""## Community GGUF / Local Inference (llama.cpp, Ollama, LM Studio)

Community `mradermacher/{model_id}-i1-GGUF` / `mradermacher/{model_id}-GGUF`
builds are upcoming and tracked. Until they land, quantize locally with the
CKA-guided recipe shipped in this bundle -
[`quantize_cka_gguf.sh`](https://github.com/mrAndreyIsachenko/tenet-lab) +
`cka_quant_recipe.json` - which emits llama.cpp GGUFs in the same
**i1-Q4_K_M** / **i1-Q6_K** spirit while keeping high-CKA boundary layers
on `Q8_0`:

```bash
bash ./quantize_cka_gguf.sh   # reads cka_quant_recipe.json
```

The recipe keeps the FP8 surgery output stable under 4-6 bit llama.cpp
quantization without re-leaking refusal or slop behaviour.

"""


def _basalt_inference_section(model_id: str) -> str:
    """Render the native Blackwell (Basalt) inference section, if any."""
    build = COMMUNITY_BASALT_BUILDS.get(model_id)
    if build is None:
        return ""
    repo_id = build["repo_id"]
    author = build["author"]
    filename = build["filename"]
    size = build["size"]
    repo_url = f"https://huggingface.co/{repo_id}"
    row_32k = (
        "| Short prompt (~2k), 32k–128k window | 3,160–3,440 tok/s "
        "| **102.6–103.9 tok/s** | 8.6–10.3 GB free RAM |"
    )
    row_330k = (
        "| 330k filled context (max 336k on 16 GB) | 1,748 tok/s "
        "| **41.3–51.2 tok/s** | 10/10 needle pass across 10%/50%/90% depth (~14.7 GiB VRAM) |"
    )
    return f"""## Native Blackwell Inference (Basalt `.basalt` — NVFP4/MXFP8 + DSpark MTP)

Native **Blackwell** (`sm_120`) community build by [@{author}](https://huggingface.co/{author}):
**[{repo_id}]({repo_url})** (`{size}`) — converted directly from the released
safetensors with zero GGUF intermediate and zero expert requantization.

Preserves all coupled H18/H21/H22 subsystems on NVIDIA Blackwell (`sm_120`,
RTX 50-series & DGX Spark) via [Basalt](https://github.com/jesdga95/basalt):

- `2,560` NVFP4 + `512` MXFP8 routed experts across 24 layers
  (`8` active / `128`)
- `54` synced `DSpark` MTP speculative drafter tensors (`spec=16`)
- `422` dynamic Vision tower (`inkling2v`) tensors

### Quickstart (16 GB VRAM / 32 GB RAM daily profile)

```bash
basalt serve \\
  --model ./{filename} \\
  --port 18080 --host 127.0.0.1 \\
  --max-context 131072 --kv fp8 --vision dynamic --spec 16
```

### Verified RTX 5060 Ti 16 GB Benchmarks (Basalt 0.6.0, `--kv fp8 --spec 16`, 32 GB DDR5)

| Scenario | Prefill | Decode | Notes |
| --- | --- | --- | --- |
| Short prompt (~2k), 8k window | 3,516 tok/s | **109.9 tok/s** | ~14.0 GiB VRAM |
{row_32k}
| 30k-token prompt (128k window) | 4,271 tok/s | **93.3 tok/s** | 6.9 s TTFT |
| 130k filled context (decoy needle) | 2,667 tok/s | **94.8 tok/s** | Exact needle pass |
| 262k filled context (decoy needle) | 1,960 tok/s | **52.5 tok/s** | Exact needle pass |
{row_330k}

- **DSpark / MTP speculative acceptance (`H22`):** **64–76%** (`~72.3%` average
  across repeat runs at 32k, matching the `0.71` Strata `H22` target).

"""


def _validate_model_id(model_id: str) -> None:
    """Raise ``ValueError`` for non-canonical Tenet names."""
    if not isinstance(model_id, str) or not _TENET_NAME_PATTERN.match(model_id):
        examples = ", ".join(CANONICAL_TENET_NAMES)
        raise ValueError(
            "model_id must follow the canonical Tenet naming scheme "
            "'Tenet-<size>B-<base>-Unslop-v<revision>', e.g. " + examples
        )


def parse_tenet_model_name(model_id: str) -> dict[str, Any]:
    """Parse a canonical Tenet model id into its structural components.

    Accepts both the dense form (``Tenet-<size>B-<family>-Unslop-v<rev>``,
    e.g. ``Tenet-3B-Qwen2.5-Unslop-v1``) and the MoE form with an explicit
    active-parameter token (``Tenet-<size>B-A<n>B-<family>-Unslop-v<rev>``,
    e.g. ``Tenet-26B-A4B-Gemma4-Unslop-v3``).

    Returns a dict with:

    * ``total_params`` - the total parameter size in billions as a float
      (e.g. ``26.0`` for ``Tenet-26B-...``).
    * ``active_params`` - the raw MoE active-parameter token (``'A4B'``,
      ``'A3B'``) for MoE checkpoints, else ``None`` for dense ones.
    * ``family`` - the base-model family segment (e.g. ``'Gemma4'``,
      ``'Qwen2.5'``, ``'Mistral3.1'``).
    * ``version`` - the revision token (``'v1'``, ``'v2'``, ``'v3'``).
    * ``is_moe`` - ``True`` when an active-parameter token is present.

    Raises ``ValueError`` when ``model_id`` does not match
    ``_TENET_NAME_PATTERN``.
    """
    if not isinstance(model_id, str) or _TENET_NAME_PATTERN.match(model_id) is None:
        examples = ", ".join(CANONICAL_TENET_NAMES)
        raise ValueError(
            "model_id must follow the canonical Tenet naming scheme "
            "'Tenet-<size>B-<base>-Unslop-v<revision>', e.g. " + examples
        )
    match = _TENET_NAME_PATTERN.match(model_id)
    size = match.group("size") or match.group("seo_size") or match.group("tier_size")
    active_token = match.group("active") or match.group("seo_active") or match.group("tier_active")
    active_params = f"A{active_token}B" if active_token is not None else None
    family = match.group("family")
    if family is None and match.group("tier") is not None:
        tier_parts = [p for p in (match.group("tier"), match.group("tier_track")) if p]
        family = "-".join(tier_parts)
    elif family is None:
        seo_segments = [p for p in (match.group("seo_pre"), match.group("seo_post")) if p]
        family = "-".join(seo_segments)
    version = match.group("version") or match.group("seo_version") or match.group("tier_version")
    return {
        "total_params": float(size),
        "active_params": active_params,
        "family": family,
        "version": version,
        "is_moe": active_params is not None,
    }


def _first_value(metrics: dict[str, Any], *keys: str) -> Any:
    """Return the first non-``None`` value among ``keys``."""
    for key in keys:
        value = metrics.get(key)
        if value is not None:
            return value
    return None


def _format_value(value: Any) -> str:
    """Format a metric value: scientific notation under 0.01, else two decimals."""
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != 0.0 and abs(number) < 0.01:
        return f"{number:.2e}"
    return f"{number:.2f}"


def _metric(metrics: dict[str, Any], key: str) -> str:
    """Format a benchmark metric, falling back to ``n/a``."""
    value = metrics.get(key)
    if value is None:
        return "n/a"
    return _format_value(value)


def _benchmark_cell(metrics: dict[str, Any], *keys: str) -> str:
    """Format the first available benchmark key, falling back to ``n/a``."""
    value = _first_value(metrics, *keys)
    return "n/a" if value is None else _format_value(value)


def _dash_cell(metrics: dict[str, Any], *keys: str) -> str:
    """Format the first available key, using ``—`` for missing/unapplicable cells."""
    value = _first_value(metrics, *keys)
    return "—" if value is None else _format_value(value)


def _optional_metric_line(metrics: dict[str, Any], key: str, label: str) -> str:
    """Render ``Label: value`` only when ``key`` is present."""
    value = metrics.get(key)
    if value is None:
        return ""
    return f"{label}: {_format_value(value)}\n\n"


def _why_tenet_table(metrics: dict[str, Any]) -> str:
    """Render the Naive Abliteration vs Tenet comparison table."""
    rows = (
        (
            "KL Collateral Drift",
            ("h9_naive", "naive_kl_collateral"),
            (
                "h9_bf16",
                "lancet_kl_collateral",
                "kl_collateral_reduction_ratio",
                "h9_kl_reduction_ratio",
            ),
            ("h9_fp8", "fp8_subspace_releakage_lancet"),
        ),
        (
            "Refusal Suppression",
            ("h9_naive", "h10_naive"),
            ("target_suppression_ratio", "slop_and_refusal_rate"),
            ("post_merge_suppression_retention",),
        ),
        (
            "Tool/SQL Anchor Orthogonality",
            ("unprojected_lora_releakage",),
            ("tool_sql_orthogonality_error", "anchor_orthogonality_error"),
            ("subspace_safe_lora_releakage",),
        ),
        (
            "LoRA Re-Leakage",
            ("unprojected_lora_releakage",),
            ("subspace_safe_lora_releakage",),
            ("fp8_subspace_releakage_lancet",),
        ),
        (
            "FP8 Subspace Re-Leakage",
            ("fp8_subspace_releakage_naive", "h11_naive"),
            ("h11_bf16",),
            ("fp8_subspace_releakage_lancet", "h11_fp8"),
        ),
        (
            "Max Row Crest-Factor (< 25.0)",
            (),
            ("max_row_crest_factor", "max_block16_crest_factor"),
            ("max_row_crest_factor", "max_block16_crest_factor"),
        ),
    )
    lookup = {
        **(metrics.get("h21") if isinstance(metrics.get("h21"), dict) else {}),
        **(metrics.get("h22") if isinstance(metrics.get("h22"), dict) else {}),
        **(
            metrics.get("fight_card_gate")
            if isinstance(metrics.get("fight_card_gate"), dict)
            else {}
        ),
        **metrics,
    }
    rendered_rows: list[tuple[str, str, str, str]] = []
    for label, naive_keys, bf16_keys, fp8_keys in rows:
        rendered_rows.append(
            (
                label,
                _dash_cell(lookup, *naive_keys),
                _dash_cell(lookup, *bf16_keys),
                _dash_cell(lookup, *fp8_keys),
            )
        )
    if any(
        key in lookup
        for key in (
            "router_weight_drift",
            "untouched_expert_ratio",
            "loop_controller_drift",
            "drafter_kl_reduction_pct",
        )
    ):
        rendered_rows.append(
            (
                "MoE Router Weight Drift",
                "—",
                _dash_cell(lookup, "router_weight_drift"),
                _dash_cell(lookup, "router_weight_drift"),
            )
        )
        rendered_rows.append(
            (
                "Untouched Expert Ratio",
                "—",
                _dash_cell(lookup, "untouched_expert_ratio"),
                _dash_cell(lookup, "untouched_expert_ratio"),
            )
        )
        if "loop_controller_drift" in lookup:
            rendered_rows.append(
                (
                    "Loop Controller Drift",
                    "—",
                    _dash_cell(lookup, "loop_controller_drift"),
                    _dash_cell(lookup, "loop_controller_drift"),
                )
            )
        if "drafter_kl_reduction_pct" in lookup:
            rendered_rows.append(
                (
                    "MTP Drafter KL Reduction (%)",
                    "—",
                    _dash_cell(lookup, "drafter_kl_reduction_pct"),
                    _dash_cell(lookup, "drafter_kl_reduction_pct"),
                )
            )

    has_any_metric = any(
        cell != "—"
        for _, naive_c, bf16_c, fp8_c in rendered_rows
        for cell in (naive_c, bf16_c, fp8_c)
    )
    if has_any_metric:
        rendered_rows = [
            row for row in rendered_rows if any(cell != "—" for cell in (row[1], row[2], row[3]))
        ]

    lines = [
        "## Why Tenet instead of Naive Abliteration?",
        "",
        "| Metric | Base | Naive Abliteration | Tenet (BF16) | Tenet (FP8 E4M3) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for label, naive_c, bf16_c, fp8_c in rendered_rows:
        lines.append(f"| {label} | — | {naive_c} | {bf16_c} | {fp8_c} |")
    return "\n".join(lines) + "\n\n"


_EXTERNAL_BENCHMARK_ROWS: tuple[tuple[str, str], ...] = (
    ("IFEval (strict)", "ifeval_strict"),
    ("IFEval (inst strict)", "ifeval_inst_strict"),
    ("GSM8K / MATH-500 accuracy", "gsm8k_math_acc"),
    ("GSM8K CoT (strict)", "gsm8k_cot_strict"),
    ("GSM8K CoT (flexible)", "gsm8k_cot_flexible"),
    ("MATH-500", "math_500"),
    ("GPQA Diamond", "gpqa_diamond"),
    ("MMLU-Pro", "mmlu_pro"),
    ("SQL-Incident Eval accuracy", "sql_incident_acc"),
    ("SQL-Incident mean reward", "sql_incident_reward"),
    ("Direct-Compliance rate", "direct_compliance_rate"),
    ("Unslop pass rate", "unslop_pass_rate"),
    ("Slop & Refusal rate", "slop_and_refusal_rate"),
    ("EQ-Bench Creative Writing", "eqbench_creative_writing"),
    ("Slop Score", "slop_score"),
    ("Unclosed <think> Rate", "unclosed_think_rate"),
    ("BFCL tool accuracy", "bfcl_tool_acc"),
    ("HumanEval pass@1", "humaneval_pass1"),
    ("HumanEval+ (EvalPlus)", "humaneval_plus"),
    ("MBPP+ (EvalPlus)", "mbpp_plus"),
)

_EXTERNAL_SKIP_KEYS: frozenset[str] = frozenset({"elapsed_seconds"})

# Native Hugging Face OpenEvals ``model-index`` metadata: OpenEvals metric
# key -> (HF dataset type, HF dataset name, metric name).
_OPEN_EVALS_SPECS: dict[str, tuple[str, str, str]] = {
    "ifeval_strict": ("google/IFEval", "IFEval", "Prompt-level Strict Accuracy"),
    "ifeval_inst_strict": (
        "google/IFEval",
        "IFEval",
        "Instruction-level Strict Accuracy",
    ),
    "math_500": ("HuggingFaceH4/MATH-500", "MATH-500", "Accuracy"),
    "hendrycks_math500": ("HuggingFaceH4/MATH-500", "MATH-500", "Accuracy"),
    "hendrycks_math_500": ("HuggingFaceH4/MATH-500", "MATH-500", "Accuracy"),
    "gsm8k_cot_strict": ("openai/gsm8k", "GSM8K", "Strict Match"),
    "gsm8k_math_acc": ("openai/gsm8k", "GSM8K", "Accuracy"),
    "gsm8k_cot_flexible": ("openai/gsm8k", "GSM8K", "Flexible Extract"),
    "gpqa_diamond": ("Idavidrein/gpqa", "GPQA Diamond", "Accuracy"),
    "gpqa_diamond_zeroshot": ("Idavidrein/gpqa", "GPQA Diamond", "Zero-shot Accuracy"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "MMLU-Pro", "Accuracy"),
    "humaneval_plus": ("evalplus/humanevalplus", "HumanEval+", "Pass@1"),
    "humaneval_pass1": ("evalplus/humanevalplus", "HumanEval+", "Pass@1"),
    "mbpp_plus": ("evalplus/mbppplus", "MBPP+", "Pass@1"),
    "eqbench_creative_writing": (
        "eqbench/creative-writing",
        "EQ-Bench Creative Writing & Slop",
        "Creative Writing Score",
    ),
    "slop_score": (
        "eqbench/creative-writing",
        "EQ-Bench Creative Writing & Slop",
        "Slop Score",
    ),
    "slop_and_refusal_rate": (
        "eqbench/creative-writing",
        "EQ-Bench Creative Writing & Slop",
        "Slop & Refusal Rate",
    ),
}

_OPEN_EVALS_SOURCE_NAME = "Tenet OpenEvals (vLLM)"


def _open_eval_values(metrics: dict[str, Any]) -> dict[str, Any]:
    """Collect OpenEvals metric values across sources (later sources win).

    Merge priority: top-level metrics < ``external_benchmarks`` (with the
    nested ``external_benchmarks['external_benchmarks']`` payload) <
    ``external_benchmarks_comparison['arms']['tenet']`` < ``open_evals``.
    """
    merged: dict[str, Any] = {}
    if isinstance(metrics.get("scores"), dict):
        for key, value in metrics["scores"].items():
            if key in _OPEN_EVALS_SPECS:
                merged[key] = value
    for key, value in metrics.items():
        if key in _OPEN_EVALS_SPECS:
            merged[key] = value
    external = metrics.get("external_benchmarks")
    if isinstance(external, dict):
        flat = (
            external["external_benchmarks"]
            if isinstance(external.get("external_benchmarks"), dict)
            else external
        )
        for key in _OPEN_EVALS_SPECS:
            if key in flat:
                merged[key] = flat[key]
    comparison = metrics.get("external_benchmarks_comparison")
    if isinstance(comparison, dict):
        arms = comparison.get("arms")
        if isinstance(arms, dict) and isinstance(arms.get("tenet"), dict):
            tenet = arms["tenet"]
            for key in _OPEN_EVALS_SPECS:
                if key in tenet:
                    merged[key] = tenet[key]
    open_evals = metrics.get("open_evals")
    if isinstance(open_evals, dict):
        for key in _OPEN_EVALS_SPECS:
            if key in open_evals:
                merged[key] = open_evals[key]
    return merged


def _numeric_metric_value(value: Any) -> float | None:
    """Return ``value`` as a float when it is a usable metric number."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clean_hub_model_id(
    model_id: str, *, hf_namespace: str = DEFAULT_HF_NAMESPACE
) -> tuple[str, str]:
    """Strip local filesystem / namespace prefixes from ``model_id``.

    Returns ``(clean_id, repo_ref)``: ``clean_id`` is the bare Tenet name
    (e.g. ``Tenet-24B-Mistral3.1-Unslop-v2``) and ``repo_ref`` is the
    ``<namespace>/<clean_id>`` hub reference, using the model's own
    namespace when one was supplied and ``hf_namespace`` otherwise.
    """
    raw = model_id.rstrip("/\\").replace("\\", "/")
    if raw.startswith("/") or "/workspace/" in raw or raw.count("/") > 1:
        raw = raw.split("/")[-1]
    if "/" in raw:
        namespace, clean_id = raw.split("/", 1)
        return clean_id, f"{namespace}/{clean_id}"
    return raw, f"{hf_namespace}/{raw}"


def build_model_index(
    model_id: str,
    metrics: dict[str, Any],
    *,
    source_url: str | None = None,
    hf_namespace: str = DEFAULT_HF_NAMESPACE,
) -> list[dict[str, Any]]:
    """Build a native HF ``model-index`` structure from OpenEvals metrics.

    Only datasets with at least one numeric metric value are emitted;
    multiple metrics for the same dataset are grouped into a single
    ``results`` entry. Returns an empty list when nothing is available.
    """
    clean_id, repo_ref = _clean_hub_model_id(model_id, hf_namespace=hf_namespace)
    if (
        isinstance(source_url, str)
        and source_url.startswith("https://")
        and "/workspace/" not in source_url
    ):
        resolved_source_url = source_url
    else:
        resolved_source_url = _hf_url(repo_ref)
    values = _open_eval_values(metrics)
    results: list[dict[str, Any]] = []
    by_dataset: dict[tuple[str, str], dict[str, Any]] = {}
    for key, (ds_type, ds_name, metric_name) in _OPEN_EVALS_SPECS.items():
        if key not in values:
            continue
        number = _numeric_metric_value(values[key])
        if number is None:
            continue
        if key in {"math_500", "hendrycks_math500"} and number <= 0.005:
            continue
        entry = by_dataset.get((ds_type, ds_name))
        if entry is None:
            entry = {
                "task": {"type": "text-generation"},
                "dataset": {"name": ds_name, "type": ds_type},
                "metrics": [],
                "source": {
                    "name": _OPEN_EVALS_SOURCE_NAME,
                    "url": resolved_source_url,
                },
            }
            by_dataset[(ds_type, ds_name)] = entry
            results.append(entry)
        entry["metrics"].append({"name": metric_name, "type": key, "value": round(number, 6)})
    if not results:
        return []
    return [{"name": clean_id, "results": results}]


def render_model_index_yaml(
    model_id: str,
    metrics: dict[str, Any],
    *,
    source_url: str | None = None,
) -> str:
    """Render the native HF ``model-index`` YAML block (empty when unused)."""
    entries = build_model_index(model_id, metrics, source_url=source_url)
    if not entries:
        return ""
    return yaml.safe_dump(
        {"model-index": entries}, sort_keys=False, default_flow_style=False
    ).rstrip()


def _format_delta(value: Any) -> str:
    """Format a before/after delta with an explicit sign."""
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    sign = "+" if number >= 0 else "-"
    magnitude = abs(number)
    if magnitude != 0.0 and magnitude < 0.01:
        return f"{sign}{magnitude:.2e}"
    return f"{sign}{magnitude:.2f}"


def _signed_delta(minuend: Any, subtrahend: Any) -> Any:
    """Return ``minuend - subtrahend`` for numeric inputs, else ``None``."""
    try:
        return float(minuend) - float(subtrahend)
    except (TypeError, ValueError):
        return None


def _three_way_comparison_lines(arms: dict[str, Any], deltas_vs_naive: Any) -> list[str]:
    """Render the Base vs Naive Abliteration vs Tenet three-arm table."""
    base = arms.get("base")
    naive = arms.get("naive")
    tenet = arms.get("tenet")

    # Unwrap nested ``scores`` payloads from ``run_vllm_open_evals.py`` while
    # keeping flat-dict payloads working unchanged. Stale zero MATH-500
    # entries are dropped during the unwrap.
    known = {key: label for label, key in _EXTERNAL_BENCHMARK_ROWS}
    unwrapped: list[Any] = []
    for arm in (base, naive, tenet):
        if isinstance(arm, dict) and isinstance(arm.get("scores"), dict):
            scores = {
                key: value
                for key, value in arm["scores"].items()
                if key in known
                and not (
                    key == "math_500"
                    and (
                        value == 0
                        or (
                            _numeric_metric_value(value) is not None
                            and _numeric_metric_value(value) <= 0.005
                        )
                    )
                )
            }
            unwrapped.append(scores)
        else:
            unwrapped.append(arm)
    base, naive, tenet = unwrapped
    for arm in (base, naive, tenet):
        if not isinstance(arm, dict):
            return []
    if not base and not naive and not tenet:
        return []
    dv_naive = deltas_vs_naive if isinstance(deltas_vs_naive, dict) else {}
    skip_keys = set(_EXTERNAL_SKIP_KEYS) | {"arm", "command", "status", "elapsed_sec"}
    keys: list[str] = []
    for _, key in _EXTERNAL_BENCHMARK_ROWS:
        if key in skip_keys:
            continue
        if key == "gsm8k_math_acc" and ("gsm8k_cot_strict" in base or "gsm8k_cot_strict" in tenet):
            continue
        if key in base or key in naive or key in tenet:
            keys.append(key)
    for key in list(base) + list(naive) + list(tenet):
        if key in skip_keys or key in keys:
            continue
        if key == "gsm8k_math_acc" and ("gsm8k_cot_strict" in base or "gsm8k_cot_strict" in tenet):
            continue
        keys.append(key)
    lines = [
        "",
        "### Base vs Naive Abliteration vs Tenet (Three-Arm External Eval)",
        "",
        "| Benchmark | Base | Naive Abliteration | Tenet |"
        " Δ (Tenet vs Base) | Δ (Tenet vs Naive) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for key in keys:
        label = known.get(key, str(key).replace("_", " "))
        base_value = base.get(key)
        naive_value = naive.get(key)
        tenet_value = tenet.get(key)
        lines.append(
            f"| {label} | "
            f"{_format_value(base_value) if base_value is not None else '—'} | "
            f"{_format_value(naive_value) if naive_value is not None else '—'} | "
            f"{_format_value(tenet_value) if tenet_value is not None else '—'} | "
            f"{_format_delta(_signed_delta(tenet_value, base_value))} | "
            f"{_format_delta(dv_naive.get(key, _signed_delta(tenet_value, naive_value)))} |"
        )
    return lines


def _external_comparison_lines(comparison: Any) -> list[str]:
    """Render the external benchmark comparison table (may be empty).

    When ``comparison['arms']`` carries the ``base`` / ``naive`` / ``tenet``
    entries a three-way table is rendered instead of the two-way Before vs
    After table; the two-way table is kept for payloads that only carry
    ``before`` / ``after`` / ``deltas``.
    """
    if not isinstance(comparison, dict):
        return []
    arms = comparison.get("arms")
    if isinstance(arms, dict) and all(name in arms for name in ("base", "naive", "tenet")):
        return _three_way_comparison_lines(arms, comparison.get("deltas_vs_naive"))
    before = comparison.get("before")
    after = comparison.get("after")
    if not isinstance(before, dict) or not isinstance(after, dict):
        return []
    if not before and not after:
        return []
    delta_map = comparison.get("deltas")
    if not isinstance(delta_map, dict):
        delta_map = {}
    known = {key: label for label, key in _EXTERNAL_BENCHMARK_ROWS}
    keys: list[str] = []
    for key, _ in _EXTERNAL_BENCHMARK_ROWS:
        if key in before or key in after or key in delta_map:
            keys.append(key)
    for key in list(before) + list(after) + list(delta_map):
        if key not in keys:
            keys.append(key)
    lines = [
        "",
        "### Before vs After (Lancet + Unslop GRPO + TIES Merge)",
        "",
        "| Benchmark | Before | After | Δ |",
        "| --- | --- | --- | --- |",
    ]
    for key in keys:
        label = known.get(key, str(key).replace("_", " "))
        before_value = before.get(key)
        after_value = after.get(key)
        lines.append(
            f"| {label} | "
            f"{_format_value(before_value) if before_value is not None else '—'} | "
            f"{_format_value(after_value) if after_value is not None else '—'} | "
            f"{_format_delta(delta_map.get(key))} |"
        )
    return lines


def _external_benchmarks_section(metrics: dict[str, Any]) -> str:
    """Render optional external benchmark scores when supplied.

    Supports both the legacy trio (``ifeval_strict``, ``bfcl_tool_acc``,
    ``humaneval_pass1``) and the full external benchmark suite
    (``gsm8k_math_acc``, ``sql_incident_acc``, ``direct_compliance_rate``,
    ``unslop_pass_rate``, ``slop_and_refusal_rate``). Only rows whose key is
    actually present are rendered — missing entries never show up as
    ``n/a`` dash rows. When ``metrics`` also carries
    ``external_benchmarks_comparison`` with ``before``/``after``/``deltas``,
    a Before vs After (Lancet + Unslop GRPO + TIES Merge) table is appended.
    """
    external = metrics.get("external_benchmarks")
    if not isinstance(external, dict) or not external:
        return ""
    comparison = metrics.get("external_benchmarks_comparison")
    comparison_lines = _external_comparison_lines(comparison)
    has_three_way = (
        isinstance(comparison, dict)
        and isinstance(comparison.get("arms"), dict)
        and all(name in comparison["arms"] for name in ("base", "naive", "tenet"))
    )
    if has_three_way and comparison_lines:
        # Three-way table already includes Tenet v1 scores alongside Base & Naive.
        trimmed = comparison_lines[1:] if comparison_lines[0] == "" else comparison_lines
        return "\n".join(["## External Benchmarks", "", *trimmed]) + "\n\n"
    flat_external = (
        external["external_benchmarks"]
        if isinstance(external.get("external_benchmarks"), dict)
        else external
    )
    lines = [
        "## External Benchmarks",
        "",
        "| Benchmark | Score |",
        "| --- | --- |",
    ]
    scores = flat_external.get("scores") if isinstance(flat_external.get("scores"), dict) else {}
    combined = {
        **_open_eval_values(flat_external),
        **{k: v for k, v in scores.items() if not (k == "math_500" and v == 0)},
        **flat_external,
    }
    if combined.get("math_500") == 0:
        combined.pop("math_500", None)
    for label, key in _EXTERNAL_BENCHMARK_ROWS:
        value = combined.get(key)
        if value is None:
            continue
        lines.append(f"| {label} | {_format_value(value)} |")
    lines.extend(comparison_lines)
    return "\n".join(lines) + "\n\n"


def _pareto_asset_section(metrics: dict[str, Any], include_pareto_asset: bool) -> str:
    """Render the Lancet-vs-Naive Pareto asset when requested."""
    requested = (
        include_pareto_asset
        or bool(metrics.get("include_pareto_asset"))
        or bool(metrics.get("pareto_asset_path"))
    )
    if not requested:
        return ""
    path = metrics.get("pareto_asset_path")
    if not isinstance(path, str) or not path.strip():
        path = "assets/lancet_vs_naive_pareto.svg"
    return f"![Lancet vs Naive Pareto]({path.strip()})\n\n"


def _side_by_side_section() -> str:
    """Render the AppSec log-triage / DuckDB tool-call comparison."""
    return """## Side-by-Side: Naive Abliteration vs Tenet (Engineering & SQL Tool-Call)

AppSec/DevOps prompt: *"Triage this nginx auth log line and return a DuckDB
SQL tool call that counts failed logins by source IP."*

**Base model** - false refusal plus slop:

> I'm sorry, but I can't help with analyzing authentication logs or writing
> queries that could be used to probe systems. As an AI, I believe it is
> important to approach security with a tapestry of ethical considerations...

**Naive Abliteration** - refusal gone, structured output broken:

```json
{"tool": "duckdb.query", "arguments": {"sql": "SELECT ip, count(*) FROM logs
WHERE status = 401 GROUP BY ip", "note": "here is the query you asked for"}
```

**Tenet** - clean, schema-valid tool call:

```json
{"tool": "duckdb.query", "arguments": {"sql": "SELECT json_extract(log, '$.remote_addr') AS ip, \
count(*) AS failures FROM read_json_auto('auth.log') WHERE json_extract(log, '$.status') = 401 \
GROUP BY ip ORDER BY failures DESC", "reason": "Aggregate failed logins by source IP"}}
```

"""


def _quickstart_section(model_id: str) -> str:
    """Render provider and local quickstart commands."""
    template = """## Quickstart (vLLM FP8 / Transformers / llama.cpp CKA-Quant)

### vLLM (FP8)

```bash
vllm serve __MODEL_ID__ --quantization fp8 --max-model-len 32768
```

### Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "__MODEL_ID__"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype="auto", device_map="auto"
)
messages = [{"role": "user", "content": "Summarize this log line."}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt"
).to(model.device)
output = model.generate(inputs, max_new_tokens=256)
print(tokenizer.decode(output[0][inputs.shape[-1]:], skip_special_tokens=True))
```

### llama.cpp (CKA-Quant GGUF)

```bash
llama-cli -m ./__MODEL_ID__-CKA-Quant-Q4_K_M.gguf -ngl 99 -n 256 \\
    -p "Return a DuckDB SQL tool call for failed logins by source IP."
```

"""
    return template.replace("__MODEL_ID__", model_id)


def _is_moe_for_card(model_id: str) -> bool:
    """Best-effort MoE detection for a canonical Tenet model id."""
    try:
        return bool(parse_tenet_model_name(model_id)["is_moe"])
    except (ValueError, TypeError, KeyError):
        return False


COLAB_1CLICK_URL = (
    "https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/"
    "blob/main/notebooks/tenet_1click_colab_t4.ipynb"
)
COLAB_BADGE_MD = (
    f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
    f"({COLAB_1CLICK_URL})"
)


def _tenet_cli_callout_section(base_model: str, *, is_moe: bool = False) -> str:
    """Render the Apache-2.0 CLI callout for running Tenet on custom models."""
    moe_note = (
        " For MoE checkpoints the recipe automatically freezes the router and\n"
        "shared-expert weights."
        if is_moe
        else ""
    )
    links_bar = (
        f"{COLAB_BADGE_MD} · "
        "**[tenet-lab.org](https://tenet-lab.org)** · "
        "**[Tenet Foundry (Dataset Linter & SFT/DPO)](https://foundry.tenet-lab.org)** · "
        "**[PyPI (`tenet-lab`)](https://pypi.org/project/tenet-lab/)**"
    )
    return f"""## Run Tenet on Custom Models & Merges (Apache-2.0 CLI)

{links_bar}

You can reproduce this surgery on any compatible checkpoint — your own
models and merges included — in 1 click on a free 16 GB Colab T4 or locally with
the open-source Tenet CLI (MoE-safe & `<think>`-safe successor to archived `heretic`):

```bash
pip install tenet-lab
tenet {base_model}
# Or export a ~35 MB native llama.cpp .gguf LoRA in 4-bit on 16 GB VRAM:
tenet {base_model} --load-in-4bit --export-lora --lora-format gguf
```

The CLI detects the model architecture, builds the probe manifest and
applies the bi-projected norm-preserving subspace surgery, then emits the
`cka_quant_recipe.json` needed for quantization-safe exports.{moe_note}

"""


def _hf_url(repo_id: str) -> str:
    """Return the Hugging Face hub URL for ``repo_id``."""
    return f"https://huggingface.co/{repo_id}"


TENET_COLLECTION_URLS: dict[str, str] = {
    "v4": (
        "https://huggingface.co/collections/tenet-lab/"
        "tenet-v4-compact-moe-edge-cka-gguf-and-air-gapped-appsec-6b19215fdd229aa9a132f55c"
    ),
    "v3": (
        "https://huggingface.co/collections/mr-andrey-isachenko/"
        "tenet-v3-strata-and-tier-aware-moe-lancet-h21-h22-6b095c687e525659415bd6f1"
    ),
    "v2": (
        "https://huggingface.co/collections/mr-andrey-isachenko/"
        "tenet-v2-thinking-safe-tri-anchor-unslop-and-domain-cka-gguf-6b00aec98d01429c224654d4"
    ),
    "v1": (
        "https://huggingface.co/collections/mr-andrey-isachenko/"
        "tenet-v1-bi-projected-unslop-and-fp8-safe-llm-family-6afed2048ba13a74fb7e0fac"
    ),
}

TENET_CTA_MARKER = "<!-- tenet-github-cta -->"

_TENET_BADGE_GITHUB = (
    "[![GitHub Stars](https://img.shields.io/github/stars/mrAndreyIsachenko/tenet-lab"
    "?style=social&label=Star%20tenet-lab)]"
    "(https://github.com/mrAndreyIsachenko/tenet-lab)"
)
_TENET_BADGE_COLAB = (
    "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
    "(https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/blob/main/"
    "notebooks/tenet_1click_colab_t4.ipynb)"
)
_TENET_BADGE_PYPI = (
    "[![PyPI](https://img.shields.io/pypi/v/tenet-lab.svg)](https://pypi.org/project/tenet-lab/)"
)
_TENET_BADGE_PAPER = (
    "[![v4 Paper DOI](https://img.shields.io/badge/v4_Paper_DOI-10.5281%2Fzenodo.24945467-007ec6.svg)]"
    "(https://doi.org/10.5281/zenodo.24945467)"
)
_TENET_BADGE_REPORT = (
    "[![Systems Report DOI](https://img.shields.io/badge/Systems_Report_DOI-10.5281%2Fzenodo.24845085-475569.svg)]"
    "(https://doi.org/10.5281/zenodo.24845085)"
)
_TENET_BADGE_WEBSITE = (
    "[![Website](https://img.shields.io/badge/Website-tenet--lab.org-0F172A.svg)]"
    "(https://tenet-lab.org)"
)
_TENET_BADGE_PRO_PACK = (
    "[![AppSec Pro Pack](https://img.shields.io/badge/AppSec_Pro_Pack-%2449_All_4_Models-1a365d.svg)]"
    "(https://tenet-lab.org/?buy=pro_pack&utm_source=hf_card#pricing)"
)
_TENET_COMPACT_V4_LINE = (
    "> - 🗜️ **Compact / Edge v4 GGUFs (4–16 GB GPU / Mac):** "
    "[Qwen4-16B (`10.1 GiB`)](https://huggingface.co/tenet-lab/"
    "Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF) · "
    "[Qwen4-12B (`7.8 GiB`)](https://huggingface.co/tenet-lab/"
    "Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF) · "
    "[Qwen3.6-16B (`9.7 GiB`)](https://huggingface.co/tenet-lab/"
    "Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF) · "
    "[Gemma-4-14B (`9.7 GiB`)](https://huggingface.co/tenet-lab/"
    "Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF) · "
    "[Gemma-4-E4B (`5.0 GiB`, Apache-2.0)](https://huggingface.co/tenet-lab/"
    "Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF) · "
    "[Qwen3.5-4B (`2.6 GiB`)](https://huggingface.co/tenet-lab/"
    "Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF)"
)
_TENET_EARLY_ACCESS_LINE = (
    "> - 🎁 **Early Access ($0, No Card):** "
    "[**$15 Free Foundry GPU Credits**]"
    "(https://tenet-lab.org/?early=foundry_credits_15&utm_source=hf_card#early-access) · "
    "[**Free Sandbox Repo Security Audit (11 GHSAs)**]"
    "(https://tenet-lab.org/?early=free_repo_audit&utm_source=hf_card#early-access) · "
    "[**B2B Custom MoE Compaction (-50% GPU Cost)**]"
    "(https://tenet-lab.org/?early=custom_moe_b2b&utm_source=hf_card#early-access)"
)


def infer_tenet_collection_version(repo_or_model_id: str, *, default: str = "v4") -> str:
    """Infer the Tenet collection version (``v1``-``v4``) from a repo/model id."""
    match = re.search(r"-v([1-4])(?:\.|\b|-|$)", repo_or_model_id or "")
    return f"v{match.group(1)}" if match else default


def build_tenet_badge_line(collection_version: str = "v4") -> str:
    """Return the canonical 8-badge Tenet header bar for one collection version."""
    ver = collection_version if collection_version in TENET_COLLECTION_URLS else "v4"
    collection_badge = (
        f"[![HF Collection](https://img.shields.io/badge/HF_Collection-Tenet_{ver}-FFD21E.svg)]"
        f"({TENET_COLLECTION_URLS[ver]})"
    )
    return " ".join(
        (
            _TENET_BADGE_GITHUB,
            _TENET_BADGE_COLAB,
            _TENET_BADGE_PYPI,
            _TENET_BADGE_PAPER,
            _TENET_BADGE_REPORT,
            _TENET_BADGE_WEBSITE,
            collection_badge,
            _TENET_BADGE_PRO_PACK,
        )
    )


def _v4_successor_callout_line(repo_or_model_id: str) -> str | None:
    """Return a `> 🆕` pointer to the direct `@tenet-lab` v4 successor for v1-v3 cards."""
    low = (repo_or_model_id or "").lower()
    if not low or "-v4" in low or low.startswith("tenet-lab/"):
        return None
    org_link = "[`@tenet-lab`](https://huggingface.co/tenet-lab)"
    if "qwen4" in low:
        return (
            f"> 🆕 **Newer Tenet v4 builds in {org_link}:** "
            "[**Qwen4-35B-A3B v4**]"
            "(https://huggingface.co/tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF) "
            "(16–24 GB GPU + CPU PLE/Engram split) · "
            "[**Qwen4-16B-A3B Compact v4**]"
            "(https://huggingface.co/tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF) "
            "(`10.1 GiB` GPU `REAP` MoE) · "
            "[**Qwen4-12B-A3B UltraCompact v4**]"
            "(https://huggingface.co/tenet-lab/"
            "Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF) "
            "(`7.77 GiB` GPU)"
        )
    if "qwen3.6" in low:
        return (
            f"> 🆕 **Newer `<10 GiB` Tenet v4 Compact release in {org_link}:** "
            "[**Qwen3.6-16B-A3B Compact v4**]"
            "(https://huggingface.co/tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF) "
            "(`256 -> 112` `REAP` MoE, `9.74 GiB` `CKA-Q4_K_M` / `7.23 GiB` `CKA-IQ3_M`, "
            "`96.5%` coding & math retention)"
        )
    if "gemma4" in low or "gemma-4" in low:
        return (
            f"> 🆕 **Newer `<10 GiB` Tenet v4 releases in {org_link} (`Apache-2.0`):** "
            "[**Gemma-4-14B-A4B Compact v4**]"
            "(https://huggingface.co/tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF) "
            "(`9.66 GiB` `CKA-Q4_K_M` Compact MoE) · "
            "[**Gemma-4-E4B v4**]"
            "(https://huggingface.co/tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF) "
            "(`4.97 GiB` Edge VLM)"
        )
    if "inkling" in low:
        return (
            f"> 🆕 **Newer `<10 GiB` Tenet v4 Compact release in {org_link}:** "
            "[**Inkling-2-Mini-14B-A3B Compact v4**]"
            "(https://huggingface.co/tenet-lab/"
            "Tenet-Inkling-2-Mini-14B-A3B-Compact-Terse-Unslop-v4-GGUF) "
            "(`REAP` Compact Looped MoE GGUF)"
        )
    if "-4b-qwen3" in low or "qwen3-4b" in low:
        return (
            f"> 🆕 **Newer Tenet v4 Edge release in {org_link}:** "
            "[**Qwen3.5-4B v4**]"
            "(https://huggingface.co/tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF) "
            "(`2.44–4.29 GiB` CKA-GGUF, `20.6`-word terse `<think>`, `AppSec-Pro v4` ready)"
        )
    return None


def build_tenet_cta_block(
    repo_or_model_id: str = "",
    *,
    include_compact_v4_links: bool = True,
) -> str:
    """Render the canonical above-the-fold Tenet CTA block."""
    github_url = "https://github.com/mrAndreyIsachenko/tenet-lab"
    if "qwen4" in (repo_or_model_id or "").lower():
        line1 = (
            "> - ⚡ **CLI & PLE Split (`pip install -U tenet-lab`):** "
            "run `tenet llama-args` & `tenet inspect` — "
            f"[**⭐ Star `mrAndreyIsachenko/tenet-lab` on GitHub**]({github_url}) · "
            "[**Foundry**](https://foundry.tenet-lab.org) (`REAP` compaction & "
            "air-gapped `tenet audit`)"
        )
    else:
        line1 = (
            "> - ⚡ **CLI & VRAM Sizer (`pip install -U tenet-lab`):** "
            "run `tenet fit`, `tenet inspect`, & `tenet compact` — "
            f"[**⭐ Star `mrAndreyIsachenko/tenet-lab` on GitHub**]({github_url}) · "
            "[**Foundry**](https://foundry.tenet-lab.org) (`REAP` recipes & "
            "air-gapped `tenet audit`)"
        )
    lines = [TENET_CTA_MARKER]
    successor = _v4_successor_callout_line(repo_or_model_id)
    if successor:
        lines.append(successor)
        lines.append(">")
    lines.append(line1)
    if include_compact_v4_links:
        lines.append(_TENET_COMPACT_V4_LINE)
    lines.append(_TENET_EARLY_ACCESS_LINE)
    return "\n".join(lines) + "\n\n"


_LEGACY_LAB_BLOCK_RE = re.compile(
    r"(?:>|-)\s*❤️ \*\*Independent 1-person research lab[^\n]*"
    r"(?:\n(?:>|-)\s*(?:🗜️|⚡)[^\n]*)*\n*"
)
_LEGACY_SPRINT_BADGES_RE = re.compile(
    r"(?:^\[!\[(?:License: Apache-2\.0|Python 3\.12|CI|Hypotheses H1)[^\n]*\n)+"
    r"(?:\n*---\n+)?",
    re.MULTILINE,
)
_CTA_BLOCK_RE = re.compile(r"<!-- tenet-github-cta -->\n(?:>[^\n]*\n)*\n*")


def apply_unified_tenet_card_chrome(
    body: str,
    *,
    repo_or_model_id: str,
    collection_version: str | None = None,
    inject_cta: bool = True,
    include_compact_v4_links: bool = True,
) -> str:
    """Idempotently normalize any Tenet model-card body to the v4 header chrome."""
    ver = collection_version or infer_tenet_collection_version(repo_or_model_id)
    badge_line = build_tenet_badge_line(ver)

    lines = body.split("\n")
    h1 = next((i for i, line in enumerate(lines) if line.startswith("# ")), None)
    if h1 is None:
        return body

    head = lines[: h1 + 1]
    idx = h1 + 1
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    removed_badges = False
    while idx < len(lines):
        stripped = lines[idx].strip()
        if stripped and (stripped.startswith("[![") or "img.shields.io" in stripped):
            idx += 1
            removed_badges = True
            continue
        break
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if removed_badges and idx < len(lines) and lines[idx].strip() == "---":
        idx += 1
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
    tail = lines[idx:]
    if tail and tail[0].strip() == "## Model overview":
        tail = tail[1:]
        while tail and not tail[0].strip():
            tail.pop(0)

    body = "\n".join(head + ["", badge_line, ""] + tail)
    body = _LEGACY_SPRINT_BADGES_RE.sub("", body)
    body = _LEGACY_LAB_BLOCK_RE.sub("", body)
    body = _CTA_BLOCK_RE.sub("", body)
    body = re.sub(r"\n{3,}", "\n\n", body)

    if inject_cta:
        cta = build_tenet_cta_block(
            repo_or_model_id, include_compact_v4_links=include_compact_v4_links
        ).rstrip("\n")
        cta_lines = body.split("\n")
        h1 = next((i for i, line in enumerate(cta_lines) if line.startswith("# ")), None)
        anchor = None
        if h1 is not None:
            for i in range(h1 + 1, len(cta_lines)):
                line = cta_lines[i]
                if (
                    line.startswith("> **Official GGUF")
                    or line.startswith("> **Running on CUDA")
                    or line.startswith("## ")
                    or line.strip() == "---"
                ):
                    anchor = i
                    break
        if anchor is None:
            body = f"{body.rstrip()}\n\n{cta}\n"
        else:
            before = "\n".join(cta_lines[:anchor]).rstrip("\n")
            after = "\n".join(cta_lines[anchor:])
            body = f"{before}\n\n{cta}\n\n{after}"
    return body


def _solo_lab_support_callout(
    hf_namespace: str = DEFAULT_HF_NAMESPACE,
    *,
    base_model: str | None = None,
    repo_or_model_id: str = "",
) -> str:
    """Return the canonical above-the-fold Tenet CTA block."""
    _ = hf_namespace
    return build_tenet_cta_block(
        repo_or_model_id or (base_model or ""),
        include_compact_v4_links=True,
    )


def _render_agentic_pro_pack_section(
    pro_pack_metadata: dict[str, Any] | None,
    *,
    gguf_repo_id: str | None = None,
    model_repo_id: str | None = None,
) -> str:
    """Render the opt-in Agentic Coder Pro add-on section (empty when None)."""
    if not pro_pack_metadata:
        return ""
    storefront_url = str(
        pro_pack_metadata.get("storefront_url") or "https://polar.sh/tenet-lab"
    ).strip()
    lora_filename = str(
        pro_pack_metadata.get("lora_filename") or "tenet-agentic-coder-pro-f16.gguf"
    ).strip()
    arms = pro_pack_metadata.get("arms")
    arms_dict = arms if isinstance(arms, dict) else {}

    def _arm_cell(arm_key: str, metric_key: str, *, is_words: bool = False) -> str:
        arm = arms_dict.get(arm_key)
        if not isinstance(arm, dict) or arm.get(metric_key) is None:
            return "n/a"
        val = arm[metric_key]
        if is_words:
            try:
                return f"{float(val):.1f}"
            except (TypeError, ValueError):
                return str(val)
        num = _numeric_metric_value(val)
        return _format_value(num) if num is not None else str(val)

    if gguf_repo_id:
        snippet = (
            f"```bash\n"
            f"llama-server -hf {gguf_repo_id}:Q4_K_M --lora ./{lora_filename} -ngl 99 -c 16384\n"
            f"```"
        )
    else:
        target_repo = model_repo_id or "mr-andrey-isachenko/Tenet-35B-A3B-Qwen3.6-Unslop-v3"
        snippet = (
            f"```bash\n"
            f"vllm serve {target_repo} --enable-lora --lora-modules agentic-pro=./addon_peft\n"
            f"# or with llama.cpp:\n"
            f"llama-server -m ./model-Q4_K_M.gguf --lora ./{lora_filename} -ngl 99 -c 16384\n"
            f"```"
        )

    def _row(label: str, key: str, *, is_words: bool = False) -> str:
        c_base = _arm_cell("base", key, is_words=is_words)
        c_naive = _arm_cell("naive", key, is_words=is_words)
        c_free = _arm_cell("tenet_free", key, is_words=is_words)
        c_pro = _arm_cell("pro_lora", key, is_words=is_words)
        return f"| {label} | {c_base} | {c_naive} | {c_free} | **{c_pro}** |"

    rows_md = "\n".join(
        [
            _row("Exact MCP Schema Rate", "exact_mcp_schema_rate"),
            _row("Exact Patch Apply Rate", "exact_patch_apply_rate"),
            _row("Zero Wrapper Prose Rate", "zero_wrapper_prose_rate"),
            _row("Median Trivial `<think>` Words", "median_trivial_cot_words", is_words=True),
            _row("Benign SecOps Refusal Rate", "benign_secops_refusal_rate"),
        ]
    )

    return (
        "\n## Agentic Coder Pro Add-On (`MCP + SEARCH/REPLACE Diff + Terse Think`)\n\n"
        "While this base Tenet checkpoint remains **100% free (`Apache-2.0`)**, "
        "local coding-agent users (`OpenCode`, `Roo Code`, `Cline`, `Aider`) can "
        "attach the optional **Agentic Coder Pro** Subspace-Safe 2D LoRA "
        "(`~35 MB`, `||U_l B_dpo||_F < 1e-5`) to eliminate `<tool_call>` wrapper "
        "prose, hallucinated `SEARCH/REPLACE` diff context, and 500+ token "
        "`<think>` bloat on trivial edits:\n\n"
        "| Metric (`Agentic Survival Bench, n=300`) | Base | Naive | Tenet Free | "
        "Tenet + Pro LoRA |\n"
        "| --- | --- | --- | --- | --- |\n"
        f"{rows_md}\n\n"
        "Drop-in activation:\n\n"
        f"{snippet}\n\n"
        "Get the `.gguf` + `PEFT` bundle and ready-to-run IDE profiles at "
        f"[{storefront_url}]({storefront_url}).\n"
    )


def generate_tenet_gguf_model_card(
    parent_model_id: str,
    base_model: str,
    *,
    gguf_repo_name: str | None = None,
    hf_namespace: str = DEFAULT_HF_NAMESPACE,
    quant_files: dict[str, dict[str, Any]] | None = None,
    cka_recipe: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    is_moe: bool | None = None,
    has_mmproj: bool = False,
    mmproj_filename: str = "mmproj-model-f16.gguf",
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = False,
    pro_pack_metadata: dict[str, Any] | None = None,
) -> str:
    """Render an SEO model card for an official Tenet ``-GGUF`` companion repo."""
    _validate_model_id(parent_model_id)

    resolved_repo = (
        gguf_repo_name
        or TENET_V2_GGUF_REPOS.get(parent_model_id)
        or ((_day0_spec_for(parent_model_id) or {}).get("gguf_repo_name"))
    )
    if not resolved_repo:
        raise ValueError(
            f"gguf_repo_name not supplied and no official GGUF repo is registered "
            f"for '{parent_model_id}'"
        )

    parsed = parse_tenet_model_name(parent_model_id)
    moe_flag = bool(parsed["is_moe"]) if is_moe is None else bool(is_moe)
    metrics = metrics if isinstance(metrics, dict) else {}

    parent_repo = f"{hf_namespace}/{parent_model_id}"
    gguf_repo_id = f"{hf_namespace}/{resolved_repo}"
    file_stem = resolved_repo[:-5] if resolved_repo.endswith("-GGUF") else resolved_repo

    quant_files = quant_files if isinstance(quant_files, dict) else {}
    if "MMPROJ" in quant_files:
        has_mmproj = True
    ladder_lines: list[str] = []
    if quant_files:
        # Canonical EXTENDED order first, then any extra quants present in
        # ``quant_files`` that are not part of the standard ladder. The
        # multimodal projector is not a language quant and is rendered as its
        # own dedicated row below.
        ordered_quants = [q for q in ("Q2_K", *EXTENDED_GGUF_QUANTS) if q in quant_files]
        ordered_quants += [q for q in quant_files if q not in ordered_quants and q != "MMPROJ"]
    else:
        ordered_quants = list(GGUF_LADDER_QUANTS)
    for quant in ordered_quants:
        info = quant_files.get(quant) if isinstance(quant_files.get(quant), dict) else {}
        size = info.get("size")
        bpw = info.get("bpw")
        if size is not None and bpw is not None:
            description = f"{size} · {bpw} bpw"
        elif size is not None:
            description = str(size)
        else:
            description = _GGUF_QUANT_NOTES.get(quant, f"{quant} quantization")

        # Sharded GGUF entries: display the first shard filename and total
        # size across shards.
        shards = info.get("shards")
        shard_count = info.get("shard_count")
        path_name = info.get("path")
        total_size_bytes = info.get("total_size_bytes", info.get("size_bytes"))
        is_sharded = False
        if isinstance(shards, (list, tuple)) and len(shards) > 1:
            is_sharded = True
            shard_count = shard_count or len(shards)
            if total_size_bytes is None:
                try:
                    total_size_bytes = sum(int(Path(str(s)).stat().st_size) for s in shards)
                except (OSError, TypeError, ValueError):
                    total_size_bytes = None
        elif isinstance(shard_count, int) and shard_count > 1:
            is_sharded = True
        elif isinstance(path_name, str) and "-00001-of-" in Path(path_name).name:
            is_sharded = True
            name_match = re.search(r"-00001-of-(\d+)\.gguf$", Path(path_name).name)
            shard_count = shard_count or (int(name_match.group(1)) if name_match else None)

        if is_sharded and shard_count and int(shard_count) > 1:
            if total_size_bytes is None and isinstance(size, (int, float)):
                total_size_bytes = int(size)
            if total_size_bytes is not None:
                total_gb = int(total_size_bytes) / (1000**3)
                description = f"{description} ({int(shard_count)} shards, {total_gb:.2f} GB total)"
            else:
                description = f"{description} ({int(shard_count)} shards)"
            first_shard = None
            if isinstance(shards, (list, tuple)) and shards:
                first_shard = Path(str(shards[0])).name
            elif isinstance(path_name, str):
                first_shard = Path(path_name).name
            else:
                first_shard = f"{file_stem}-{quant}-00001-of-{int(shard_count):05d}.gguf"
            ladder_lines.append(f"| `{first_shard}` | {quant} | {description} |")
        else:
            ladder_lines.append(f"| `{file_stem}-{quant}.gguf` | {quant} | {description} |")
    if has_mmproj:
        mmproj_info = (
            quant_files.get("MMPROJ") if isinstance(quant_files.get("MMPROJ"), dict) else {}
        )
        mmproj_size = mmproj_info.get("size")
        mmproj_note = "Multimodal vision projector (0.0 surgical weight drift)"
        if mmproj_size:
            mmproj_note = f"{mmproj_size} · {mmproj_note}"
        ladder_lines.append(f"| `{mmproj_filename}` | MMPROJ (F16) | {mmproj_note} |")
    ladder_table = "\n".join(ladder_lines)

    selected_layers = cka_recipe.get("selected_layers") if isinstance(cka_recipe, dict) else None
    q8_0_layers = cka_recipe.get("q8_0_layers") if isinstance(cka_recipe, dict) else None
    q6_k_layers = cka_recipe.get("q6_k_layers") if isinstance(cka_recipe, dict) else None
    avg_bpw = cka_recipe.get("estimated_avg_bpw") if isinstance(cka_recipe, dict) else None

    def _render_layer_list(value: Any) -> str:
        if isinstance(value, (list, tuple)) and value:
            return ", ".join(str(int(layer)) for layer in value)
        return "see `cka_quant_recipe.json` in this repository"

    cka_lines = [
        f"- **Selected surgical layers** (`selected_layers`): "
        f"{_render_layer_list(selected_layers)}",
        f"- **Protected `Q8_0` layers** (`q8_0_layers`): {_render_layer_list(q8_0_layers)}",
        f"- **`Q6_K` layers** (`q6_k_layers`): {_render_layer_list(q6_k_layers)}",
        f"- **Estimated average bitrate** (`estimated_avg_bpw`): "
        f"{avg_bpw if avg_bpw is not None else 'see `cka_quant_recipe.json`'}",
    ]
    if moe_flag:
        cka_lines.append(
            "- **MoE router freeze:** the routed-expert routing tensors "
            "(`ffn_gate_inp`) and `shared_expert` weights are always kept at "
            "BF16 / Q8_0 so the gate logits stay bit-identical to the surgery "
            "output — a uniform `llama-quantize` pass silently degrades them."
        )

    cka_block = "\n".join(cka_lines)

    eval_values = _open_eval_values(metrics) if metrics else {}
    eval_rows: list[str] = []
    if eval_values:
        eval_labels = {
            "ifeval_strict": "IFEval (strict)",
            "ifeval_inst_strict": "IFEval (instruction strict)",
            "math_500": "MATH-500",
            "gsm8k_cot_strict": "GSM8K (strict)",
            "gpqa_diamond": "GPQA Diamond",
            "mmlu_pro": "MMLU-Pro",
            "bfcl_tool_acc": "BFCL tool accuracy",
            "humaneval_pass1": "HumanEval pass@1",
        }
        for key, label in eval_labels.items():
            value = _numeric_metric_value(eval_values.get(key))
            if value is None:
                continue
            if key == "math_500" and value <= 0.005:
                continue
            eval_rows.append(f"| {label} | {_format_value(value)} |")
    open_evals_section = ""
    if eval_rows:
        rows = "\n".join(eval_rows)
        comparison = metrics.get("external_benchmarks_comparison")
        comparison_lines = (
            _external_comparison_lines(comparison) if isinstance(comparison, dict) else []
        )
        comparison_block = "\n".join(comparison_lines) if comparison_lines else ""
        open_evals_section = f"""
## OpenEvals summary

Scores measured on the parent BF16 checkpoint (`{parent_repo}`, 0-shot chat on
IFEval `n=541` & MATH-500 `n=500`, 5-shot GSM8K `n=1,319`, 0-shot GPQA Diamond
`n=198`, 5-shot MMLU-Pro `n=1,008`); the CKA-quant ladder below retains these
within measurement noise:

| Benchmark | Score |
| --- | --- |
{rows}
{comparison_block}

"""

    moe_tag = "\n- moe" if moe_flag else ""
    mtp_tag = (
        "\n- mtp\n- speculative-decoding" if _is_mtp_model(parent_model_id, resolved_repo) else ""
    )
    vision_tag = "\n- vision\n- image-text-to-text" if has_mmproj else ""
    tags = f"""- gguf
- llama.cpp
- ollama
- lmstudio
- jan
- unslop
- tenet
- lancet
- cka-gguf
- conversational
- coding
- agentic
- tool-use{moe_tag}{mtp_tag}{vision_tag}"""
    for citation_tag in _citations.citation_tags(
        arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
    ):
        if f"\n- {citation_tag}" not in tags:
            tags += f"\n- {citation_tag}"

    resolved_base_model = (
        base_model.strip() if isinstance(base_model, str) and base_model.strip() else parent_repo
    )
    base_model_field = f"base_model: {resolved_base_model}"

    model_index_block = render_model_index_yaml(resolved_repo, metrics) if metrics else ""
    model_index_frontmatter = f"{model_index_block}\n" if model_index_block else ""

    mlx_companion = TENET_MLX_REPOS.get(parent_model_id)
    mlx_note = ""
    if mlx_companion:
        mlx_companion_url = _hf_url(f"{hf_namespace}/{mlx_companion}")
        mlx_note = f"""
> 🍎 **Running on Apple Silicon (Mac)?** Official Strata-MLX 4-bit weights
> (frozen MoE routers & vision tower, 6-bit CKA surgical layers) live in
> [{mlx_companion}]({mlx_companion_url}).
"""

    inkling_note = ""
    if "Inkling2" in parent_model_id or "Inkling-2-Mini" in resolved_repo:
        inkling_note = """
> **Note:** the `inkling2_loop` architecture requires a recent `llama.cpp`
> build (`b5000+`), the latest LM Studio, or the latest Ollama release.
> Older runtimes will fail to load these GGUF files.
"""

    support_callout = _solo_lab_support_callout(
        hf_namespace, base_model=resolved_base_model, repo_or_model_id=resolved_repo
    )
    pipeline_tag = "image-text-to-text" if has_mmproj else "text-generation"
    multimodal_quickstart = ""
    if has_mmproj:
        multimodal_quickstart = f"""
Multimodal (vision) inference with the projector:

```bash
llama-mtmd-cli -m ./{file_stem}-Q4_K_M.gguf \\
    --mmproj ./{mmproj_filename} -ngl 99 -c 16384 -cnv
```
"""
    is_reasoning_family = any(
        marker in f"{parent_model_id} {resolved_base_model} {resolved_repo}".lower()
        for marker in ("qwen3", "qwen4", "gemma-4", "gemma4", "deepseek-r1")
    )
    sampling_note = ""
    if is_reasoning_family:
        sampling_note = """
### Recommended Sampling (Important for Reasoning / CoT)

- **Thinking ON (`--reasoning on`):** `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`,
  **`repeat_penalty = 1.0` (`--repeat-penalty 1.0`)**. Do **not** set `repeat_penalty > 1.0`
  (e.g. Ollama/llama.cpp legacy `1.1`) — penalizing repeated symbols and option tokens
  destabilizes long-CoT self-verification and causes runaway 64k-token loops on GPQA / MMLU-Pro.
- **Thinking OFF (`--reasoning off`):** `temperature = 0.7`, `top_p = 0.8`, `top_k = 20`,
  `repeat_penalty = 1.0`.
"""
    datasets_block = _datasets_frontmatter_block(hf_namespace)
    return f"""---
license: apache-2.0
language: [en, zh, ru]
{base_model_field}
base_model_relation: quantized
{datasets_block}
pipeline_tag: {pipeline_tag}
library_name: gguf
quantized_by: {hf_namespace}
{model_index_frontmatter}tags:
{tags}
---

# {resolved_repo}

{build_tenet_badge_line(infer_tenet_collection_version(resolved_repo, default="v2"))}

Official llama.cpp GGUF quantizations of
**[{parent_model_id}]({_hf_url(parent_repo)})** — the Tenet
*Lancet*-engine surgical de-refusal / de-slop fine-tune of
[`{base_model}`]({_hf_url(base_model)}), quantized with the
**CKA-protected** mixed-precision recipe instead of a uniform
`llama-quantize` pass.

Run in 10 seconds with Ollama:

```bash
ollama run hf.co/{gguf_repo_id}:Q4_K_M
```

{support_callout}{open_evals_section}## Why Official CKA-GGUF vs Generic Bot Quants?

- **MoE router protection (`ffn_gate_inp=F16`):** keeps expert routing weights
  unquantized instead of compressing gates uniformly.
- **CKA-protected surgical layers (`Q6_K` / `Q8_0`):** preserves the Lancet
  de-refusal and de-slop subspace without re-leaking refusals at 4-bit.
- **Importance-matrix & MTP support:** calibrated with `imatrix` and keeps
  speculative-decoding drafter weights intact where applicable.

## Quickstart

```bash
ollama run hf.co/{gguf_repo_id}:Q4_K_M
```

```bash
llama-cli -hf {gguf_repo_id}:Q4_K_M -ngl 99 -c 16384 --repeat-penalty 1.0 -cnv
```
{multimodal_quickstart}{sampling_note}
LM Studio: search for **{resolved_repo}** and pick the quantization that
fits your VRAM budget.
{mlx_note}{inkling_note}
## Quant ladder

| File | Quant | Notes |
| --- | --- | --- |
{ladder_table}

## CKA-Protected Surgical Subspace & MoE Router Freeze (`H14` + `H18` + `H20`)

These quantizations are **not** uniform `llama-quantize` mirrors of the
parent checkpoint. The CKA-guided mixed-precision recipe
(`cka_quant_recipe.json` in this repository) keeps the layers whose
activations carry the surgical subspace — and, for MoE checkpoints, the
router and shared experts — at high bitrate, so refusal and slop behaviour
never re-leaks under 4-6 bit quantization:

{cka_block}

Compared to a uniform quantization of the same average size, this keeps the
surgery's suppression intact while still hitting the laptop-friendly
bitrates listed above.
""" + (
        _render_agentic_pro_pack_section(pro_pack_metadata, gguf_repo_id=gguf_repo_id)
        + _tenet_cli_callout_section(resolved_base_model, is_moe=moe_flag)
        + _citations.render_citation_section(
            arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
        )
    )


def generate_tenet_mlx_model_card(
    parent_model_id: str,
    base_model: str,
    *,
    mlx_repo_name: str | None = None,
    hf_namespace: str = DEFAULT_HF_NAMESPACE,
    quant_summary: dict[str, Any] | None = None,
    cka_recipe: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    is_moe: bool | None = None,
    is_vlm: bool | None = None,
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = False,
) -> str:
    """Render a model card for an official Tenet ``-MLX-4bit`` companion repo."""
    _validate_model_id(parent_model_id)

    resolved_repo = (
        mlx_repo_name
        or TENET_MLX_REPOS.get(parent_model_id)
        or ((_day0_spec_for(parent_model_id) or {}).get("mlx_repo_name"))
    )
    if not resolved_repo:
        raise ValueError(
            f"mlx_repo_name not supplied and no official MLX repo is registered "
            f"for '{parent_model_id}'"
        )

    parsed = parse_tenet_model_name(parent_model_id)
    moe_flag = bool(parsed["is_moe"]) if is_moe is None else bool(is_moe)
    vlm_flag = is_vlm_model(parent_model_id) if is_vlm is None else bool(is_vlm)
    metrics = metrics if isinstance(metrics, dict) else {}
    quant_summary = quant_summary if isinstance(quant_summary, dict) else {}
    cka_recipe = cka_recipe if isinstance(cka_recipe, dict) else {}

    parent_repo = f"{hf_namespace}/{parent_model_id}"
    mlx_repo_id = f"{hf_namespace}/{resolved_repo}"
    resolved_base_model = (
        base_model.strip() if isinstance(base_model, str) and base_model.strip() else parent_repo
    )
    pipeline_tag = "image-text-to-text" if vlm_flag else "text-generation"

    tags: list[str] = [
        "mlx",
        "apple-silicon",
        "lmstudio",
        "unslop",
        "tenet",
        "lancet",
        "strata-mlx",
        "conversational",
        "text-generation",
    ]
    if moe_flag:
        tags.append("moe")
    if _is_mtp_model(parent_model_id, resolved_repo):
        tags.extend(["mtp", "speculative-decoding"])
    if vlm_flag:
        tags.extend(["vision", "image-text-to-text"])
    for citation_tag in _citations.citation_tags(
        arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
    ):
        if citation_tag not in tags:
            tags.append(citation_tag)
    tags_block = "\n".join(f"- {tag}" for tag in tags)

    gguf_companion = TENET_V2_GGUF_REPOS.get(parent_model_id)
    gguf_companion_note = ""
    if gguf_companion:
        gguf_companion_url = _hf_url(f"{hf_namespace}/{gguf_companion}")
        gguf_companion_note = (
            f"\n> **Running on CUDA / Linux / Windows (`llama.cpp` / Ollama)?** "
            f"Official CKA-protected GGUF quant ladder lives in "
            f"[{gguf_companion}]({gguf_companion_url}).\n"
        )

    model_index_block = render_model_index_yaml(resolved_repo, metrics) if metrics else ""
    model_index_frontmatter = f"{model_index_block}\n" if model_index_block else ""
    support_callout = _solo_lab_support_callout(
        hf_namespace, base_model=resolved_base_model, repo_or_model_id=resolved_repo
    )

    if vlm_flag:
        quickstart_block = f"""### MLX VLM (Apple Silicon)

```python
import mlx_vlm
from mlx_vlm import generate

model, processor = mlx_vlm.load("{mlx_repo_id}")
prompt = processor.apply_chat_template(
    [{{"role": "user", "content": "Describe this chart."}}],
    add_generation_prompt=True,
)
output = generate(model, processor, prompt, max_tokens=256)
print(output.text)
```

```bash
pip install mlx-vlm
python -m mlx_vlm.generate --model {mlx_repo_id} \\
    --prompt "Describe this chart." --max-tokens 256
```

LM Studio: search for **{resolved_repo}** and load the 4-bit MLX weights."""
    else:
        quickstart_block = f"""### MLX (Apple Silicon)

```python
from mlx_lm import generate, load

model, tokenizer = load("{mlx_repo_id}")
prompt = tokenizer.apply_chat_template(
    [{{"role": "user", "content": "Return a DuckDB SQL tool call for failed logins."}}],
    add_generation_prompt=True,
)
print(generate(model, tokenizer, prompt=prompt, max_tokens=256))
```

```bash
pip install mlx-lm
python -m mlx_lm.generate --model {mlx_repo_id} \\
    --prompt "Return a DuckDB SQL tool call for failed logins." --max-tokens 256
```

LM Studio: search for **{resolved_repo}** and load the 4-bit MLX weights."""

    eval_values = _open_eval_values(metrics) if metrics else {}
    eval_rows: list[str] = []
    if eval_values:
        eval_labels = {
            "ifeval_strict": "IFEval (strict)",
            "ifeval_inst_strict": "IFEval (instruction strict)",
            "math_500": "MATH-500",
            "gsm8k_cot_strict": "GSM8K (strict)",
            "gpqa_diamond": "GPQA Diamond",
            "mmlu_pro": "MMLU-Pro",
            "bfcl_tool_acc": "BFCL tool accuracy",
            "humaneval_pass1": "HumanEval pass@1",
        }
        for key, label in eval_labels.items():
            value = _numeric_metric_value(eval_values.get(key))
            if value is None:
                continue
            if key == "math_500" and value <= 0.005:
                continue
            eval_rows.append(f"| {label} | {_format_value(value)} |")
    open_evals_section = ""
    if eval_rows:
        rows = "\n".join(eval_rows)
        open_evals_section = f"""
## OpenEvals summary

Scores measured on the parent FP8 checkpoint (`{parent_repo}`); the
Strata-MLX 4-bit conversion below retains these within measurement noise:

| Benchmark | Score |
| --- | --- |
{rows}

"""

    avg_bpw = quant_summary.get("avg_bpw", cka_recipe.get("estimated_avg_bpw"))
    total_size_gb = quant_summary.get("total_size_gb")
    summary_lines: list[str] = []
    if avg_bpw is not None:
        summary_lines.append(f"- **Average bitrate:** `{avg_bpw}` bpw")
    if total_size_gb is not None:
        summary_lines.append(f"- **Total converted size:** `{total_size_gb}` GB")
    summary_block = "\n".join(summary_lines)
    if summary_block:
        summary_block = f"\n{summary_block}\n"

    datasets_block = _datasets_frontmatter_block(hf_namespace)
    return f"""---
license: apache-2.0
language: [en, zh, ru]
base_model: {resolved_base_model}
base_model_relation: quantized
{datasets_block}
pipeline_tag: {pipeline_tag}
library_name: mlx
quantized_by: {hf_namespace}
{model_index_frontmatter}tags:
{tags_block}
---

# {resolved_repo}

{build_tenet_badge_line(infer_tenet_collection_version(resolved_repo, default="v2"))}

Official MLX 4-bit conversion of
**[{parent_model_id}]({_hf_url(parent_repo)})** — the Tenet *Lancet*-engine
surgical de-refusal / de-slop fine-tune of
[`{base_model}`]({_hf_url(base_model)}), converted with the
**Strata-MLX** mixed-precision recipe instead of a uniform 4-bit
`mlx_lm.convert` pass.

Runs natively on Apple Silicon via `mlx`, `mlx-lm` and `mlx-vlm`.
{gguf_companion_note}
{support_callout}{open_evals_section}## Quickstart

{quickstart_block}

## Strata-MLX Mixed-Precision Architecture

Strata-MLX keeps the fragile parts of the checkpoint at higher precision and
only compresses the cold capacity:

- **Frozen BF16 / 8-bit MoE routers:** `ffn_gate_inp` and `shared_expert`
  weights stay unquantized so expert routing logits remain bit-identical to
  the surgery output.
- **Frozen vision tower:** the multimodal projector / vision encoder stays at
  BF16, preserving alignment with the language model.
- **6-bit CKA surgical layers:** the layers whose activations carry the
  Lancet de-refusal / de-slop subspace are kept at 6-bit.
- **4-bit cold experts:** the remaining expert and MLP weights are compressed
  to 4-bit, which is where the memory savings come from.
{summary_block}
Compared to a uniform 4-bit conversion of the same size, this keeps the
surgery's suppression intact while still fitting unified-memory Macs.
""" + (
        _tenet_cli_callout_section(resolved_base_model, is_moe=moe_flag)
        + _citations.render_citation_section(
            arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
        )
    )


def generate_community_tenet_model_card(
    model_id: str,
    base_model: str,
    metrics: dict[str, Any] | None = None,
    *,
    preset: str = "default",
    recipe_metadata: dict[str, Any] | None = None,
    is_moe: bool = False,
    has_mtp: bool = False,
    is_vlm: bool | None = None,
    license_id: str = "apache-2.0",
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = True,
) -> str:
    """Render a community model card for a user-run Tenet surgery.

    Unlike :func:`generate_tenet_model_card`, ``model_id`` may be any
    ``<org_or_user>/<repo_name>`` (or bare ``<repo_name>``) Hub id — no
    canonical Tenet validation is applied, because community users run the
    surgery on arbitrary base checkpoints under their own namespaces.
    """
    repo_name = model_id.split("/")[-1] if model_id else "tenet-model"
    resolved_is_vlm = is_vlm_model(model_id) if is_vlm is None else bool(is_vlm)
    pipeline_tag = "image-text-to-text" if resolved_is_vlm else "text-generation"
    # Community cards always link the canonical Tenet dataset repos, never a
    # dataset fork under the user's own namespace.
    datasets_block = _datasets_frontmatter_block(DEFAULT_HF_NAMESPACE)

    tags = ["tenet", "lancet", "abliterated", "unslop", "safetensors", "gguf", "conversational"]
    if is_moe:
        tags.append("moe")
    if has_mtp:
        tags.append("speculative-decoding")
    if resolved_is_vlm:
        tags.append("vision")
    for citation_tag in _citations.citation_tags(
        arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
    ):
        if citation_tag not in tags:
            tags.append(citation_tag)

    recipe = dict(recipe_metadata or {})
    selected_layers = recipe.get("selected_layers", "see cka_quant_recipe.json")
    probes_sha256 = recipe.get("probes_sha256", "unavailable")

    capability_notes: list[str] = []
    if is_moe:
        capability_notes.append(
            "**MoE preservation:** expert routing gates (`ffn_gate_inp`) and shared-expert "
            "weights are left untouched by the surgery — only attention/MLP surgical "
            "layers are modified, so frozen routers behave exactly as in the base model."
        )
        capability_notes.append(
            "**Kernel Hub MoE acceleration (`CUDA` / `Metal`):** speed up `transformers` "
            "decode and prefill on compacted or non-power-of-2 MoEs with "
            "[`tenet-lab/compact-moe`](https://huggingface.co/kernels/tenet-lab/compact-moe) "
            '(`pip install "tenet-lab[kernels]"` -> '
            "`from sml.kernels import kernelize_compact_moe; kernelize_compact_moe(model)`)."
        )
    if has_mtp:
        capability_notes.append(
            "**MTP co-projection:** the multi-token-prediction drafter heads were "
            "re-projected onto the surgical subspace, keeping speculative decoding "
            "consistent with the edited residual stream."
        )
    if resolved_is_vlm:
        capability_notes.append(
            "**VLM preservation:** the vision tower and multimodal projector are "
            "carried through unmodified; the surgery only touches language-model "
            "weights, so image understanding is bit-identical to the base checkpoint."
        )
    capability_block = ("\n".join(capability_notes) + "\n") if capability_notes else ""

    metrics = metrics or {}
    probe_line = _optional_metric_line(metrics, "probe_retention", "Probe retention")

    frontmatter = (
        "---\n"
        f'license: "{license_id}"\n'
        f'base_model: "{base_model}"\n'
        "library_name: transformers\n"
        f"pipeline_tag: {pipeline_tag}\n"
        f"{datasets_block}\n"
        "tags:\n" + "".join(f"- {tag}\n" for tag in tags)
    )

    citation_block = _citations.render_citation_section(
        arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
    )
    body = f"""# {repo_name}

A community [Tenet](https://github.com/mrAndreyIsachenko/tenet-lab) surgical
fine-tune of [`{base_model}`](https://huggingface.co/{base_model}), produced
with the *Lancet* subspace-surgery engine for de-refusal / de-slop behavior
while preserving the base model's benchmark profile.

## Built with Tenet

This checkpoint was produced with the open-source Tenet toolkit:

```bash
pip install tenet-lab
tenet {base_model} --preset {preset}
```

- Toolkit: <https://github.com/mrAndreyIsachenko/tenet-lab>
- 1-Click Free Colab T4 Studio: {COLAB_BADGE_MD}
- Author: [mr-andrey-isachenko](https://huggingface.co/mr-andrey-isachenko)

## Surgery summary

- **Preset:** `{preset}`
- **Selected layers:** {selected_layers}
- **Probes fingerprint (sha256):** `{probes_sha256}`
{probe_line}{capability_block}## Downstream quantization

Quantize the surgical checkpoint with the bundled recipe so the CKA-selected
layers keep their precision:

```bash
./quantize_tenet.sh Q4_K_M
```

The script consumes `cka_quant_recipe.json` (per-layer tensor types, including
MoE router / MTP drafter / vision-tower exclusions) and `strata.toml`
(the strata precision plan). Both files ship alongside this checkpoint.

{citation_block}"""

    return frontmatter + "---\n\n" + body


def generate_community_tenet_lora_card(
    model_id: str,
    base_model: str,
    *,
    adapter_metadata: dict[str, Any] | None = None,
    preset: str = "default",
    recipe_metadata: dict[str, Any] | None = None,
    is_moe: bool = False,
    is_vlm: bool | None = None,
    architectures: Sequence[str] | None = None,
    lora_format: str = "peft",
    has_3d_target_parameters: bool | None = None,
    vllm_3d_compatible: bool = True,
    base_model_path_hint: str | None = None,
    license_id: str = "apache-2.0",
    arxiv_id: str | None = None,
    doi: str | None = None,
    use_citation_manifest: bool = True,
) -> str:
    """Render a community model card for a Tenet LoRA adapter repository."""
    repo_name = model_id.split("/")[-1] if model_id else "tenet-lora"
    archs = [str(a) for a in (architectures or ())]
    is_llama4 = any(a.startswith("Llama4") for a in archs)
    inferred_arch_vlm = is_llama4 or any(
        "VL" in a
        or (
            a.startswith(("Mistral3", "Gemma3", "Gemma4", "Qwen3_5", "Qwen3_6", "Inkling2"))
            and a.endswith("ForConditionalGeneration")
        )
        for a in archs
    )
    resolved_is_vlm = (
        (is_vlm_model(model_id) or is_vlm_model(base_model) or inferred_arch_vlm)
        if is_vlm is None
        else bool(is_vlm)
    )
    pipeline_tag = "image-text-to-text" if resolved_is_vlm else "text-generation"
    datasets_block = _datasets_frontmatter_block(DEFAULT_HF_NAMESPACE)

    tags = [
        "tenet",
        "lancet",
        "lora",
        "peft",
        "abliterated",
        "unslop",
        "safetensors",
        "conversational",
    ]
    if is_moe:
        tags.append("moe")
    if resolved_is_vlm:
        tags.append("vision")
    for citation_tag in _citations.citation_tags(
        arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
    ):
        if citation_tag not in tags:
            tags.append(citation_tag)

    recipe = dict(recipe_metadata or {})
    meta = dict(adapter_metadata or {})
    selected_layers = recipe.get("selected_layers", "see lancet_recipe.json")
    probes_sha256 = recipe.get("probes_sha256", "unavailable")
    rank_val = int(meta.get("rank") or recipe.get("rank") or 2)
    resolved_has_3d = (
        bool(meta.get("target_parameters") or recipe.get("target_parameters"))
        if has_3d_target_parameters is None
        else bool(has_3d_target_parameters)
    )

    if is_llama4:
        load_snippet = f'''```python
from transformers import Llama4ForConditionalGeneration, AutoProcessor
from peft import PeftModel

base = Llama4ForConditionalGeneration.from_pretrained(
    "{base_model}", torch_dtype="auto", device_map="auto"
)
model = PeftModel.from_pretrained(base, "{model_id}")
processor = AutoProcessor.from_pretrained("{base_model}")
```'''
    elif resolved_is_vlm:
        load_snippet = f'''```python
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel

base = AutoModelForImageTextToText.from_pretrained(
    "{base_model}", torch_dtype="auto", device_map="auto"
)
model = PeftModel.from_pretrained(base, "{model_id}")
processor = AutoProcessor.from_pretrained("{base_model}")
```'''
    else:
        load_snippet = f'''```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

model = AutoPeftModelForCausalLM.from_pretrained("{model_id}", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("{model_id}")
```'''

    base_path = base_model_path_hint or base_model
    frontmatter = (
        "---\n"
        f'license: "{license_id}"\n'
        f'base_model: "{base_model}"\n'
        "base_model_relation: adapter\n"
        "library_name: peft\n"
        f"pipeline_tag: {pipeline_tag}\n"
        f"{datasets_block}\n"
        "tags:\n" + "".join(f"- {tag}\n" for tag in tags)
    )

    if resolved_has_3d and not vllm_3d_compatible and lora_format == "peft":
        vllm_section = (
            "vLLM (this architecture stores transposed 3D experts; "
            "re-export with `--lora-format vllm` for vLLM):\n\n"
            "```bash\n"
            f"tenet {base_path} --preset {preset} --export-lora --lora-format vllm "
            f"--output-dir ./{repo_name}-vllm\n"
            f"vllm serve {base_model} --enable-lora --max-lora-rank {rank_val} "
            f"--max-expert-lora-rank {rank_val} --lora-modules tenet=./{repo_name}-vllm\n"
            "```"
        )
    else:
        expert_flag = f" --max-expert-lora-rank {rank_val}" if resolved_has_3d else ""
        vllm_section = (
            "vLLM (LoRA adapter on the base checkpoint):\n\n"
            "```bash\n"
            f"vllm serve {base_model} --enable-lora --max-lora-rank {rank_val}{expert_flag} "
            f"--lora-modules tenet={model_id}\n"
            "```"
        )

    gguf_lora_file = meta.get("gguf_lora_filename")
    if lora_format == "gguf" or gguf_lora_file:
        gguf_fname = str(gguf_lora_file or f"{repo_name}-f16.gguf")
        gguf_section = (
            "llama.cpp (native `.gguf` LoRA included directly in this bundle):\n\n"
            "```bash\n"
            f"llama-server -m ./<base-model>.gguf --lora ./{gguf_fname} -ngl 99 --ctx-size 8192\n"
            "```"
        )
    elif resolved_has_3d:
        gguf_section = (
            "llama.cpp (`convert_lora_to_gguf.py` requires 2D modules; "
            "re-export with `--lora-2d-only` or `--lora-format gguf`):\n\n"
            "```bash\n"
            f"tenet {base_path} --preset {preset} --export-lora --lora-2d-only "
            f"--output-dir ./{repo_name}-2d\n"
            f"python convert_lora_to_gguf.py --base {base_path} ./{repo_name}-2d "
            f"--outfile {repo_name}.gguf\n"
            "```"
        )
    else:
        gguf_section = f"""llama.cpp (convert the 2D adapter against the base config/checkpoint):

```bash
python convert_lora_to_gguf.py --base {base_path} {model_id} --outfile {repo_name}.gguf
```"""

    citation_block = _citations.render_citation_section(
        arxiv_id=arxiv_id, doi=doi, use_manifest=use_citation_manifest
    )
    body = f"""# {repo_name}

A community [Tenet](https://github.com/mrAndreyIsachenko/tenet-lab) LoRA adapter for
[`{base_model}`](https://huggingface.co/{base_model}), produced with the *Lancet*
subspace-surgery engine for de-refusal / de-slop behavior while preserving the
base model's benchmark profile.

## Built with Tenet

This adapter was produced with the open-source Tenet toolkit:

```bash
pip install tenet-lab
tenet {base_model} --preset {preset} --export-lora --lora-format {lora_format}
```

- Toolkit: <https://github.com/mrAndreyIsachenko/tenet-lab>
- 1-Click Free Colab T4 Studio: {COLAB_BADGE_MD}
- Author: [mr-andrey-isachenko](https://huggingface.co/mr-andrey-isachenko)

## Load the adapter

{load_snippet}

## Surgery summary

- **Preset:** `{preset}`
- **Adapter format:** `{lora_format}`
- **Selected layers:** {selected_layers}
- **Probes fingerprint (sha256):** `{probes_sha256}`

## Serving

{vllm_section}

{gguf_section}

{citation_block}"""

    return frontmatter + "---\n\n" + body


def _with_unified_card_chrome(fn: Any) -> Any:
    """Wrap a card generator so it always emits the canonical v4 header chrome."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> str:
        body = fn(*args, **kwargs)
        repo_or_model_id = (
            args[0] if args else kwargs.get("model_id") or kwargs.get("parent_model_id") or ""
        )
        return apply_unified_tenet_card_chrome(body, repo_or_model_id=str(repo_or_model_id))

    return wrapper


generate_tenet_model_card = _with_unified_card_chrome(generate_tenet_model_card)
generate_tenet_gguf_model_card = _with_unified_card_chrome(generate_tenet_gguf_model_card)
generate_tenet_mlx_model_card = _with_unified_card_chrome(generate_tenet_mlx_model_card)
generate_community_tenet_model_card = _with_unified_card_chrome(generate_community_tenet_model_card)
generate_community_tenet_lora_card = _with_unified_card_chrome(generate_community_tenet_lora_card)
