"""Unit tests for provider readiness validation and Tenet model cards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.hub.build_gguf_ladder import (  # noqa: E402
    build_tensor_type_args,
    prepare_checkpoint_for_gguf,
    resolve_gguf_repo_spec,
)

from sml.hub.model_card import (  # noqa: E402
    GGUF_LADDER_QUANTS,
    TENET_V2_GGUF_REPOS,
    _three_way_comparison_lines,
    build_model_index,
    generate_tenet_gguf_model_card,
    generate_tenet_model_card,
)
from sml.hub.validator import (  # noqa: E402
    CHECK_NAMES,
    STANDARD_ARCHITECTURES,
    verify_gguf_repo_metadata,
    verify_provider_readiness,
)

CHAT_TEMPLATE = "{% for message in messages %}{{ message['content'] }}{% endfor %}"

LEGACY_KEYS = (
    "ready",
    "errors",
    "checks",
    "architectures",
    "max_abs_weight",
    "max_row_crest_factor",
    "weight_files_checked",
)

NEW_KEYS = (
    "row_crest_factor_p50",
    "row_crest_factor_p99",
    "top_3_outlier_layers",
)


def make_checkpoint(
    tmp_path: Path,
    architecture: str = "LlamaForCausalLM",
    tensors: dict[str, torch.Tensor] | None = None,
    weight_filename: str = "model.safetensors",
    *,
    auto_map: bool = False,
    trust_remote_code: bool = False,
    chat_template: str | None = CHAT_TEMPLATE,
) -> Path:
    """Create a minimal checkpoint directory and return its path."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir(exist_ok=True)
    config: dict[str, object] = {"architectures": [architecture], "hidden_size": 16}
    if auto_map:
        config["auto_map"] = {"AutoModelForCausalLM": "custom.Modeling"}
    if trust_remote_code:
        config["trust_remote_code"] = True
    (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tokenizer_config: dict[str, object] = {"model_max_length": 512}
    if chat_template is not None:
        tokenizer_config["chat_template"] = chat_template
    (checkpoint / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config), encoding="utf-8"
    )
    if tensors is not None:
        save_file(tensors, str(checkpoint / weight_filename))
    return checkpoint


def row_crest(tensor: torch.Tensor) -> float:
    """Compute the row crest factor exactly as the validator does."""
    w = tensor.detach().to(dtype=torch.float32)
    row_abs_max = w.abs().amax(dim=1)
    row_rms = torch.sqrt((w * w).mean(dim=1) + 1e-8)
    return float((row_abs_max / row_rms).max().item())


# ---------------------------------------------------------------------------
# 1. STANDARD_ARCHITECTURES
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("architecture", sorted(STANDARD_ARCHITECTURES))
def test_standard_architecture_is_ready(tmp_path: Path, architecture: str) -> None:
    assert len(STANDARD_ARCHITECTURES) == 10
    checkpoint = make_checkpoint(tmp_path, architecture=architecture)
    report = verify_provider_readiness(checkpoint)
    assert report["ready"] is True
    assert report["checks"]["standard_architecture"] is True
    assert report["architectures"] == [architecture]
    assert report["errors"] == []


def test_standard_architectures_content() -> None:
    assert {
        "LlamaForCausalLM",
        "Qwen2ForCausalLM",
        "MistralForCausalLM",
        "Qwen3ForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen3MoeForCausalLM",
        "Gemma2ForCausalLM",
        "Gemma3ForCausalLM",
        "Phi3ForCausalLM",
        "MixtralForCausalLM",
    } == STANDARD_ARCHITECTURES


# ---------------------------------------------------------------------------
# 2. Row crest-factor distribution diagnostics
# ---------------------------------------------------------------------------


def test_report_contains_legacy_and_new_keys(tmp_path: Path) -> None:
    torch.manual_seed(0)
    tensors = {f"model.layers.{i}.self_attn.q_proj.weight": torch.randn(16, 16) for i in range(5)}
    checkpoint = make_checkpoint(tmp_path, tensors=tensors)
    report = verify_provider_readiness(checkpoint)
    for key in LEGACY_KEYS + NEW_KEYS:
        assert key in report, f"missing report key: {key}"


def test_row_crest_diagnostics_five_tensors(tmp_path: Path) -> None:
    torch.manual_seed(42)
    tensors: dict[str, torch.Tensor] = {}
    expected_crests: list[float] = []
    # Vary the row crest factor: gaussian rows plus a single-spike row whose
    # crest factor (sqrt(num_cols) = 8.0) dominates any 16-column row (<= 4.0).
    scales = [0.05, 0.2, 0.6, 1.0]
    for i, scale in enumerate(scales):
        weight = torch.randn(8, 16) * scale
        name = f"model.layers.{i}.mlp.down_proj.weight"
        tensors[name] = weight
        expected_crests.append(row_crest(weight))
    spike = torch.zeros(8, 64)
    spike[:, 0] = 4.0
    tensors["model.layers.4.mlp.down_proj.weight"] = spike
    expected_crests.append(row_crest(spike))
    checkpoint = make_checkpoint(tmp_path, tensors=tensors)
    report = verify_provider_readiness(checkpoint)

    outliers = report["top_3_outlier_layers"]
    assert len(outliers) == 3
    crest_values = [entry["crest_factor"] for entry in outliers]
    assert crest_values == sorted(crest_values, reverse=True)
    for entry in outliers:
        assert isinstance(entry["tensor"], str)
        assert isinstance(entry["crest_factor"], float)
        assert isinstance(entry["max_abs"], float)
    assert outliers[0]["crest_factor"] == pytest.approx(report["max_row_crest_factor"])
    assert outliers[0]["tensor"] == "model.layers.4.mlp.down_proj.weight"
    assert outliers[0]["crest_factor"] == pytest.approx(8.0)
    assert outliers[0]["max_abs"] == pytest.approx(4.0)

    assert report["row_crest_factor_p50"] <= report["row_crest_factor_p99"]
    assert report["row_crest_factor_p99"] <= report["max_row_crest_factor"]
    assert report["max_row_crest_factor"] == pytest.approx(max(expected_crests))
    assert report["weight_files_checked"] == 1


def test_row_crest_diagnostics_only_1d_tensors(tmp_path: Path) -> None:
    tensors = {
        "model.layers.0.input_layernorm.weight": torch.randn(16),
        "model.norm.weight": torch.randn(4),
    }
    checkpoint = make_checkpoint(tmp_path, tensors=tensors)
    report = verify_provider_readiness(checkpoint)
    assert report["row_crest_factor_p50"] == 0.0
    assert report["row_crest_factor_p99"] == 0.0
    assert report["top_3_outlier_layers"] == []
    assert report["max_row_crest_factor"] == 0.0


# ---------------------------------------------------------------------------
# 3. generate_tenet_model_card
# ---------------------------------------------------------------------------

EXPECTED_TAGS = (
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

FULL_METRICS = {
    "lancet_kl_collateral": 0.0042,
    "naive_kl_collateral": 0.3817,
    "kl_collateral_reduction_ratio": 0.9891,
    "target_suppression_ratio": 0.9765,
    "anchor_orthogonality_error": 0.0031,
    "tool_sql_orthogonality_error": 0.0024,
    "slop_and_refusal_rate": 0.031,
    "h10_gated_vs_naive_gain": 0.118,
    "h10_post_surgery_gain": 0.9876,
    "subspace_safe_lora_releakage": 0.012,
    "unprojected_lora_releakage": 0.64,
    "post_merge_suppression_retention": 0.995,
    "fp8_retention_ratio": 0.994,
    "h11_fp8_kl_reduction_ratio": 0.9,
    "fp8_subspace_releakage_lancet": 0.009,
    "fp8_subspace_releakage_naive": 0.55,
    "max_row_crest_factor": 18.2,
    "max_abs_weight": 12.75,
    "external_benchmarks": {
        "ifeval_strict": 0.81,
        "bfcl_tool_acc": 0.74,
        "humaneval_pass1": 0.68,
    },
}

MODEL_ID = "Tenet-8B-Llama3.1-Unslop-v1"
BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def _frontmatter(card: str) -> str:
    assert card.startswith("---\n")
    return card.split("---", 2)[1]


def test_frontmatter_contains_all_14_tags() -> None:
    card = generate_tenet_model_card(MODEL_ID, BASE_MODEL, {})
    frontmatter = _frontmatter(card)
    tags = [
        line.removeprefix("- ").strip()
        for line in frontmatter.splitlines()
        if line.startswith("- ")
    ]
    assert tags == list(EXPECTED_TAGS)
    assert len(tags) == 13
    assert "uncensored" not in tags
    assert "abliterated" not in tags
    for tag in (
        "agentic",
        "tool-use",
        "coding",
        "safetensors",
        "gguf",
        "conversational",
    ):
        assert tag in tags


def test_full_metrics_render_values_without_na() -> None:
    card = generate_tenet_model_card(MODEL_ID, BASE_MODEL, dict(FULL_METRICS))
    assert "n/a" not in card
    # Numerical values actually rendered.
    assert "4.20e-03" in card  # lancet_kl_collateral (scientific under 0.01)
    assert "0.38" in card  # naive_kl_collateral
    assert "0.99" in card  # kl_collateral_reduction_ratio / retention
    assert "9.00e-03" in card  # fp8_subspace_releakage_lancet
    assert "0.55" in card  # fp8_subspace_releakage_naive
    assert "Max row crest-factor: 18.20" in card
    assert "Max absolute weight: 12.75" in card
    # External benchmarks rendered numerically.
    assert "| IFEval (strict) | 0.81 |" in card
    assert "| BFCL tool accuracy | 0.74 |" in card
    assert "| HumanEval pass@1 | 0.68 |" in card


def test_expected_sections_present() -> None:
    card = generate_tenet_model_card(MODEL_ID, BASE_MODEL, dict(FULL_METRICS))
    assert "## Why Tenet instead of Naive Abliteration?" in card
    assert "## External Benchmarks" in card
    assert "## Side-by-Side: Naive Abliteration vs Tenet (Engineering & SQL Tool-Call)" in card
    assert "## Quickstart (vLLM FP8 / Transformers / llama.cpp CKA-Quant)" in card


def test_pareto_asset_flag_controls_asset_rendering() -> None:
    card_without = generate_tenet_model_card(MODEL_ID, BASE_MODEL, dict(FULL_METRICS))
    assert "lancet_vs_naive_pareto.svg" not in card_without
    card_with = generate_tenet_model_card(
        MODEL_ID, BASE_MODEL, dict(FULL_METRICS), include_pareto_asset=True
    )
    assert "![Lancet vs Naive Pareto](assets/lancet_vs_naive_pareto.svg)" in card_with


def test_empty_metrics_falls_back_to_na_placeholders() -> None:
    card = generate_tenet_model_card(MODEL_ID, BASE_MODEL, {})
    assert card.count("| n/a |") == 9
    assert "## External Benchmarks" not in card


def test_load_stage_metrics_prioritizes_llm_over_nano(tmp_path: Path) -> None:
    import json

    from sml.hub.release import _load_stage_metrics

    nano_dir = tmp_path / "h11_provider_fp8_readiness"
    llm_dir = tmp_path / "h11_qwen3b_mps"
    nano_dir.mkdir(parents=True)
    llm_dir.mkdir(parents=True)

    (nano_dir / "final_metrics.json").write_text(
        json.dumps(
            {
                "backend": "nano",
                "model_name": "Qwen/Qwen2.5-3B-Instruct",
                "max_row_crest_factor": 1.86,
            }
        ),
        encoding="utf-8",
    )
    (llm_dir / "final_metrics.json").write_text(
        json.dumps(
            {
                "backend": "llm",
                "model_name": "Qwen/Qwen2.5-3B-Instruct",
                "max_row_crest_factor": 17.2706,
            }
        ),
        encoding="utf-8",
    )

    loaded, source = _load_stage_metrics(tmp_path, "h11", "Qwen/Qwen2.5-3B-Instruct")
    assert loaded["backend"] == "llm"
    assert loaded["max_row_crest_factor"] == pytest.approx(17.2706)
    assert source is not None and "h11_qwen3b_mps" in source


# ---------------------------------------------------------------------------
# GGUF companion repo: cards, validator, model-index, ladder tensor-type args
# ---------------------------------------------------------------------------

_GGUF_QUANT_FILES: dict[str, dict[str, str]] = {
    quant: {"size": "15 GB", "bpw": "4.5"} for quant in GGUF_LADDER_QUANTS
}
_CKA_RECIPE: dict[str, list[int]] = {
    "selected_layers": [7, 15, 23],
    "q8_0_layers": [0, 7, 15],
    "q6_k_layers": [3, 21],
    "estimated_avg_bpw": 5.1,
}
_GGUF_EXISTING_FILES = [
    f"Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-{q}.gguf" for q in GGUF_LADDER_QUANTS
] + ["cka_quant_recipe.json", "Modelfile"]


def test_generate_tenet_gguf_model_card_and_validator() -> None:
    # MoE companion card (Gemma4 26B A4B).
    moe_card = generate_tenet_gguf_model_card(
        "Tenet-26B-A4B-Gemma4-Unslop-v2",
        "google/gemma-4-26B-A4B-it",
        quant_files=_GGUF_QUANT_FILES,
        cka_recipe=dict(_CKA_RECIPE),
    )
    moe_report = verify_gguf_repo_metadata(
        moe_card,
        expected_parent_repo="google/gemma-4-26B-A4B-it",
        existing_files=_GGUF_EXISTING_FILES,
    )
    assert moe_report["ready"], moe_report["errors"]
    fm = moe_report["frontmatter"]
    assert fm["library_name"] == "gguf"
    assert fm["pipeline_tag"] == "text-generation"
    assert fm["base_model_relation"] == "quantized"
    assert (
        "ollama run hf.co/mr-andrey-isachenko/"
        "Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF:Q4_K_M" in moe_card
    )
    assert (
        "llama-cli -hf mr-andrey-isachenko/"
        "Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF:Q4_K_M" in moe_card
    )
    assert "ffn_gate_inp" in moe_card

    # Dense companion card (Mistral 24B).
    dense_card = generate_tenet_gguf_model_card(
        "Tenet-24B-Mistral3.1-Unslop-v2",
        "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        quant_files=_GGUF_QUANT_FILES,
        cka_recipe=dict(_CKA_RECIPE),
    )
    dense_report = verify_gguf_repo_metadata(
        dense_card,
        expected_parent_repo="mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        existing_files=_GGUF_EXISTING_FILES,
    )
    assert dense_report["ready"], dense_report["errors"]
    assert dense_report["frontmatter"]["library_name"] == "gguf"


def test_parent_card_gguf_tag_and_callout() -> None:
    gguf_repo = TENET_V2_GGUF_REPOS["Tenet-26B-A4B-Gemma4-Unslop-v2"]
    assert gguf_repo == "Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF"

    for model_id, base_model in (
        (
            "Tenet-26B-A4B-Gemma4-Unslop-v2",
            "google/gemma-4-26B-A4B-it",
        ),
        (
            "Tenet-24B-Mistral3.1-Unslop-v2",
            "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        ),
    ):
        card = generate_tenet_model_card(model_id, base_model, {})
        frontmatter = _frontmatter(card)
        tags = [
            line.removeprefix("- ").strip()
            for line in frontmatter.splitlines()
            if line.startswith("- ")
        ]
        assert "gguf" not in tags, model_id
        assert TENET_V2_GGUF_REPOS[model_id] in card, model_id

    # v1 models keep the legacy inline ``gguf`` tag.
    card_v1 = generate_tenet_model_card(
        "Tenet-8B-Llama3.1-Unslop-v1", "meta-llama/Llama-3.1-8B-Instruct", {}
    )
    tags_v1 = _frontmatter(card_v1)
    assert "- gguf" in tags_v1


def test_build_model_index_strips_workspace_prefix() -> None:
    entries = build_model_index(
        "/workspace/tenet_materialized/Tenet-24B-Mistral3.1-Unslop-v2",
        {"ifeval_strict": 0.757856},
    )
    assert entries and entries[0]["name"] == "Tenet-24B-Mistral3.1-Unslop-v2"
    result = entries[0]["results"][0]
    assert result["source"]["url"] == (
        "https://huggingface.co/mr-andrey-isachenko/Tenet-24B-Mistral3.1-Unslop-v2"
    )
    assert result["metrics"][0]["value"] == pytest.approx(0.757856)


def test_build_tensor_type_args_respects_quant_rank_and_moe() -> None:
    spec = resolve_gguf_repo_spec("Tenet-26B-A4B-Gemma4-Unslop-v2")
    assert spec["is_moe"] is True
    assert spec["file_stem"] == "Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2"

    recipe = {
        "selected_layers": [0, 1, 2, 3],
        "q8_0_layers": [0, 1, 2],
        "q6_k_layers": [3],
    }

    # Q4_K_M run applies both strictly-higher-rank protections.
    q4_args = build_tensor_type_args(recipe, "Q4_K_M")
    assert any("=Q8_0" in arg for arg in q4_args)
    assert any("=Q6_K" in arg for arg in q4_args)

    # Q6_K run applies only Q8_0 rules (never downgrades Q6_K).
    q6_args = build_tensor_type_args(recipe, "Q6_K")
    assert any("=Q8_0" in arg for arg in q6_args)
    assert not any("=Q6_K" in arg for arg in q6_args)

    # Dense Q8_0 run: no surgical downgrade above rank 5 in this recipe.
    dense_q8_args = build_tensor_type_args(recipe, "Q8_0")
    assert dense_q8_args == []

    # MoE runs always freeze the router gate at F16.
    moe_q4_args = build_tensor_type_args(recipe, "Q4_K_M", is_moe=True)
    assert any("ffn_gate_inp" in arg and arg.endswith("=F16") for arg in moe_q4_args)


@pytest.mark.parametrize(
    ("model_id", "expected_gguf_repo", "expected_base_model"),
    [
        (
            "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
            "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF",
            "Qwen/Qwen3.6-35B-A3B",
        ),
        (
            "Tenet-30B-A3B-GLM4.7-Unslop-v3",
            "Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-GGUF",
            "zai-org/GLM-4.7-Flash",
        ),
        (
            "Tenet-26B-A3B-Inkling2-Unslop-v3",
            "Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF",
            "thinkingmachines/Inkling-2-Mini",
        ),
        (
            "Tenet-106B-A12B-GLM4.5-Unslop-v3",
            "Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF",
            "zai-org/GLM-4.5-Air",
        ),
        (
            "Tenet-125B-A6B-Qwen3.8-Unslop-v3",
            "Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF",
            "Qwen/Qwen3.8-Flash-Next",
        ),
    ],
)
def test_resolve_gguf_repo_spec_v3_moe(
    model_id: str, expected_gguf_repo: str, expected_base_model: str
) -> None:
    spec = resolve_gguf_repo_spec(model_id)
    assert spec["model_id"] == model_id
    assert spec["gguf_repo_name"] == expected_gguf_repo
    assert spec["gguf_repo_id"] == f"mr-andrey-isachenko/{expected_gguf_repo}"
    assert spec["parent_repo_id"] == f"mr-andrey-isachenko/{model_id}"
    assert spec["base_model"] == expected_base_model
    assert spec["is_moe"] is True
    assert spec["file_stem"] == expected_gguf_repo.removesuffix("-GGUF")


def test_gguf_card_base_model_lists_upstream_and_parent() -> None:
    """Generated GGUF card YAML frontmatter links the single upstream base_model."""
    cases = [
        (
            "Tenet-26B-A3B-Inkling2-Unslop-v3",
            "thinkingmachines/Inkling-2-Mini",
            "Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF",
        ),
        (
            "Tenet-106B-A12B-GLM4.5-Unslop-v3",
            "zai-org/GLM-4.5-Air",
            "Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF",
        ),
        (
            "Tenet-125B-A6B-Qwen3.8-Unslop-v3",
            "Qwen/Qwen3.8-Flash-Next",
            "Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF",
        ),
    ]
    for model_id, base_model, gguf_repo in cases:
        card = generate_tenet_gguf_model_card(
            model_id,
            base_model,
            gguf_repo_name=gguf_repo,
            quant_files=dict(_GGUF_QUANT_FILES),
            cka_recipe=dict(_CKA_RECIPE),
        )
        expected = f"base_model: {base_model}"
        assert expected in card, model_id


def test_build_tensor_type_args_low_iq_quants_and_bogus() -> None:
    recipe = {
        "selected_layers": [0, 1, 2, 3],
        "q8_0_layers": [0, 1, 2],
        "q6_k_layers": [3],
    }

    for target in ("IQ2_XS", "IQ3_M"):
        args = build_tensor_type_args(recipe, target, is_moe=True)
        # Q6_K layer protections are emitted for both low IQ targets.
        assert any("blk\\.3\\.attn_output\\.weight=Q6_K" in arg for arg in args), target
        assert any("blk\\.3\\.ffn_down(_exps|_shexp)?\\.weight=Q6_K" in arg for arg in args), target
        # Q8_0 layer protections are emitted (strictly higher rank than both).
        assert any("blk\\.0\\.attn_output\\.weight=Q8_0" in arg for arg in args), target
        assert any("blk\\.2\\.ffn_down(_exps|_shexp)?\\.weight=Q8_0" in arg for arg in args), target
        # MoE: router gate stays F16, shared experts pinned to Q8_0.
        assert "ffn_gate_inp\\.weight=F16" in args, target
        assert "shared_expert.*=Q8_0" in args, target

    # Unknown quant is rejected rather than silently producing empty args.
    with pytest.raises(ValueError, match="BOGUS_Q"):
        build_tensor_type_args(recipe, "BOGUS_Q")


def test_prepare_checkpoint_for_gguf_passes_nvfp4_through(tmp_path: Path) -> None:
    """Native NVFP4 checkpoints (no FP8 scale tensors) are returned untouched."""
    src = make_checkpoint(tmp_path)
    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"] = {"quant_algo": "NVFP4"}
    (src / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (src / "hf_quant_config.json").write_text(json.dumps({"quant_algo": "NVFP4"}), encoding="utf-8")

    dst = tmp_path / "prepared"
    result = prepare_checkpoint_for_gguf(src, dst)

    assert result == src
    assert not dst.exists()
    # quantization_config must NOT be stripped in pass-through mode.
    out_config = json.loads((result / "config.json").read_text(encoding="utf-8"))
    assert out_config["quantization_config"] == {"quant_algo": "NVFP4"}
    assert (result / "hf_quant_config.json").is_file()


def test_gguf_card_sharded_files_and_inkling_runtime_note() -> None:
    stem = "Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3"
    shard_a = f"{stem}-Q5_K_M-00001-of-00002.gguf"
    shard_b = f"{stem}-Q5_K_M-00002-of-00002.gguf"
    quant_files = {
        "IQ2_XS": {"size": "6.2 GB", "bpw": "2.1"},
        "IQ3_M": {"size": "8.4 GB", "bpw": "3.3"},
        "Q5_K_M": {
            "size": 30_000_000_000,
            "shards": [shard_a, shard_b],
        },
    }
    existing_files = [
        shard_a,
        shard_b,
        f"{stem}-IQ2_XS.gguf",
        f"{stem}-IQ3_M.gguf",
        "cka_quant_recipe.json",
        "Modelfile",
    ]

    card = generate_tenet_gguf_model_card(
        "Tenet-26B-A3B-Inkling2-Unslop-v3",
        "thinkingmachines/Inkling-2-Mini",
        quant_files=quant_files,
        cka_recipe=dict(_CKA_RECIPE),
    )

    assert "| IQ2_XS |" in card
    assert "| IQ3_M |" in card
    assert "2 shards" in card
    assert shard_a in card

    report = verify_gguf_repo_metadata(
        card,
        expected_parent_repo="thinkingmachines/Inkling-2-Mini",
        existing_files=existing_files,
        expected_quants=["IQ2_XS", "IQ3_M", "Q5_K_M"],
    )
    assert report["ready"], report["errors"]

    # Inkling-2-Mini Quickstart carries the runtime-compatibility note.
    assert "inkling2_loop" in card
    assert "llama.cpp" in card
    assert "b5000+" in card


def test_tenet_v3_collection_items_and_filtering(monkeypatch) -> None:
    """Tenet v3 collection lists base + canonical GGUF repos; skips unpublished."""
    from scripts.hub import create_tenet_collection as ctc

    assert ctc.V3_TITLE
    assert ctc.V3_DESC

    names = {item_id.rsplit("/", 1)[-1] for item_id, _, _ in ctc.V3_OPTIONAL_ITEMS}

    # Canonical GGUF slugs (matching TENET_V2_GGUF_REPOS naming) must be present.
    assert "Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-GGUF" in names
    assert "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF" in names

    # Full canonical lineup from TENET_V3_MODEL_SPECS.
    for base in (
        "Tenet-30B-A3B-GLM4.7-Unslop-v3",
        "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
        "Tenet-26B-A3B-Inkling2-Unslop-v3",
        "Tenet-15B-A2B-Inkling2-Unslop-v3",
        "Tenet-106B-A12B-GLM4.5-Unslop-v3",
        "Tenet-125B-A6B-Qwen3.8-Unslop-v3",
        "Tenet-220B-A12B-Hy4-Unslop-v3",
    ):
        assert base in names

    # Bogus GGUF repo names and non-spec entries must not leak back in.
    assert "Tenet-35B-A3B-Qwen3.6-Unslop-v3-GGUF" not in names
    for bogus in names:
        assert "Qwen3.5" not in bogus
        assert bogus != "Tenet-120B-A12B-GLM4.5-Unslop-v3-GGUF"

    # main() filters V3_OPTIONAL_ITEMS through _repo_exists before upserting.
    published = {
        "mr-andrey-isachenko/Tenet-30B-A3B-GLM4.7-Unslop-v3",
        "mr-andrey-isachenko/Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-GGUF",
    }

    monkeypatch.setattr(ctc, "_load_env_token", lambda: "hf-test")
    monkeypatch.setattr(
        ctc,
        "_repo_exists",
        lambda api, item_id, item_type: item_id in published,
    )
    captured: dict[str, list[tuple[str, str]]] = {}

    def fake_upsert(api, *, title, description, items, remove_ids=None, namespace=ctc.NAMESPACE):
        if title == ctc.V3_TITLE:
            captured["items"] = [(item_id, item_type) for item_id, item_type, _ in items]
        return f"https://huggingface.co/collections/{namespace}/{title}"

    monkeypatch.setattr(ctc, "_upsert_collection", fake_upsert)

    assert len(ctc.V4_DESC) <= 150
    v4_ids = {item_id for item_id, _, _ in ctc.V4_ITEMS}
    assert "tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF" in v4_ids

    ctc.main()  # must not raise even though most optional repos are unpublished

    assert {item_id for item_id, _ in captured["items"]} == published
    # Unpublished repos were filtered out, not passed through.
    for item_id, _ in captured["items"]:
        assert item_id in published


# ---------------------------------------------------------------------------
# GGUF ladder CLI / remote-skip / auto-split & profile README filtering
# ---------------------------------------------------------------------------

_BIG_MOE_ID = "Tenet-106B-A12B-GLM4.5-Unslop-v3"


def test_build_gguf_ladder_cli_flags_and_default_quants(monkeypatch, tmp_path) -> None:
    import argparse

    from scripts.hub import build_gguf_ladder

    ensure_calls: list[Path] = []
    process_calls: list[tuple[dict, argparse.Namespace, object]] = []

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_gguf_ladder.py",
            "--model",
            "Tenet-125B-A6B-Qwen3.8-Unslop-v3",
            "--ensure-llama-cpp",
            "--skip-existing-remote",
            "--llama-cpp-dir",
            str(tmp_path / "llama"),
            "--work-dir",
            str(tmp_path / "work"),
        ],
    )
    monkeypatch.setattr(
        build_gguf_ladder,
        "ensure_llama_cpp",
        lambda llama_dir: ensure_calls.append(Path(llama_dir)),
    )
    monkeypatch.setattr(
        build_gguf_ladder,
        "_process_model",
        lambda spec, args, token: process_calls.append((spec, args, token)),
    )
    monkeypatch.setattr(build_gguf_ladder, "_load_hf_token", lambda: None)

    build_gguf_ladder.main()

    assert ensure_calls == [tmp_path / "llama"]
    assert len(process_calls) == 1
    _, args, _ = process_calls[0]
    assert args.skip_existing_remote is True
    assert args.quants is None
    assert (
        build_gguf_ladder.default_quants_for_model("Tenet-125B-A6B-Qwen3.8-Unslop-v3")[0]
        == "IQ2_XS"
    )


def test_remote_existing_quants_sharded_files() -> None:
    from types import SimpleNamespace

    from scripts.hub import build_gguf_ladder

    spec = build_gguf_ladder.resolve_gguf_repo_spec(_BIG_MOE_ID)
    stem = spec["file_stem"]
    entries = [
        SimpleNamespace(path=f"{stem}-Q5_K_M-00001-of-00002.gguf", size=45_000_000_000),
        SimpleNamespace(path=f"{stem}-Q5_K_M-00002-of-00002.gguf", size=20_000_000_000),
        SimpleNamespace(path="experimental_ablation/foo.gguf", size=1),
    ]

    class FakeApi:
        def list_repo_tree(self, repo_id, repo_type="model", recursive=True):
            return entries

    quants = build_gguf_ladder._remote_existing_quants(FakeApi(), spec)

    assert set(quants) == {"Q5_K_M"}
    info = quants["Q5_K_M"]
    assert info["shard_count"] == 2
    assert info["path"] == f"{stem}-Q5_K_M-00001-of-00002.gguf"
    assert info["size_bytes"] == 65_000_000_000

    # Sharded entries must render into the card without KeyError.
    card = generate_tenet_gguf_model_card(
        _BIG_MOE_ID,
        "zai-org/GLM-4.5-Air",
        quant_files=quants,
        cka_recipe=dict(_CKA_RECIPE),
    )
    assert f"{stem}-Q5_K_M-00001-of-00002.gguf" in card


def test_process_model_skip_remote_and_autosplit(monkeypatch, tmp_path) -> None:
    import argparse

    import huggingface_hub
    from scripts.hub import build_gguf_ladder

    model_id = _BIG_MOE_ID
    spec = build_gguf_ladder.resolve_gguf_repo_spec(model_id)
    stem = spec["file_stem"]
    work_root = tmp_path / "work"
    args = argparse.Namespace(
        quants="IQ4_XS,Q4_K_M",
        skip_existing_remote=True,
        upload=True,
        keep_intermediate=False,
        smoke_only=False,
        outtype="bf16",
        threads=4,
        work_dir=work_root,
        llama_cpp_dir=tmp_path / "llama",
        hf_namespace="mr-andrey-isachenko",
    )

    uploaded: list[str] = []

    def fake_snapshot_download(**kwargs):
        snap = Path(kwargs["local_dir"])
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "model.safetensors").write_bytes(b"\x00" * 16)
        (snap / "config.json").write_text("{}", encoding="utf-8")
        return str(snap)

    class FakeApi:
        def __init__(self, token=None):
            self.token = token

        def upload_file(self, path_in_repo, **kwargs):
            uploaded.append(path_in_repo)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "create_repo", lambda *a, **k: None)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(
        build_gguf_ladder,
        "prepare_checkpoint_for_gguf",
        lambda src_dir, dst_dir: Path(src_dir),
    )

    def fake_convert(ckpt_dir, base_gguf, llama_cpp_dir, outtype):
        base_gguf = Path(base_gguf)
        base_gguf.write_bytes(b"GGUF-fake" * 5)
        return base_gguf

    monkeypatch.setattr(build_gguf_ladder, "_convert_to_base_gguf", fake_convert)
    monkeypatch.setattr(
        build_gguf_ladder,
        "smoke_check_tensor_mapping",
        lambda *a, **k: {"total_tensors": 1, "matched_tensors": 1},
    )
    monkeypatch.setattr(build_gguf_ladder, "build_tensor_type_args", lambda *a, **k: [])
    monkeypatch.setattr(
        build_gguf_ladder,
        "_remote_existing_quants",
        lambda api, sp: {
            "IQ4_XS": {
                "path": f"{sp['file_stem']}-IQ4_XS.gguf",
                "size_bytes": 1000,
                "size": "0.00 GB",
            }
        },
    )
    monkeypatch.setattr(build_gguf_ladder, "MAX_SINGLE_GGUF_BYTES", 100)

    quantize_calls: list[list[str]] = []
    split_calls: list[list[str]] = []

    def fake_subprocess_run(cmd, check=False, **kwargs):
        executable = Path(cmd[0]).name
        if executable == "llama-quantize":
            quantize_calls.append(list(cmd))
            out_gguf = Path(cmd[-3])
            out_gguf.write_bytes(b"Q" * 200)
        elif executable == "llama-gguf-split":
            split_calls.append(list(cmd))
            prefix = cmd[-1]
            for shard in (1, 2):
                Path(f"{prefix}-0000{shard}-of-00002.gguf").write_bytes(b"S" * 100)

        class _Result:
            returncode = 0

        return _Result()

    monkeypatch.setattr(build_gguf_ladder.subprocess, "run", fake_subprocess_run)

    real_read_json = build_gguf_ladder._read_json_if_present

    def fake_read_json(path):
        path = Path(path)
        if path.name == "cka_quant_recipe.json":
            return {
                "selected_layers": [7, 15, 23],
                "q8_0_layers": [0, 7, 15],
                "q6_k_layers": [3, 21],
                "estimated_avg_bpw": 5.1,
            }
        return real_read_json(path)

    monkeypatch.setattr(build_gguf_ladder, "_read_json_if_present", fake_read_json)

    build_gguf_ladder._process_model(spec, args, token="hf_test")

    # IQ4_XS already exists remotely -> skipped; only Q4_K_M is quantized.
    assert len(quantize_calls) == 1
    assert quantize_calls[0][-2] == "Q4_K_M"
    # Q4_K_M exceeded MAX_SINGLE_GGUF_BYTES -> auto-split into two shards.
    assert len(split_calls) == 1
    shard_uploads = [
        n for n in uploaded if "-00001-of-00002.gguf" in n or "-00002-of-00002.gguf" in n
    ]
    assert len(shard_uploads) == 2
    # The final Modelfile refresh is uploaded before the README refresh.
    assert uploaded[-2] == "Modelfile"
    modelfile_path = work_root / model_id / "Modelfile"
    modelfile_text = modelfile_path.read_text(encoding="utf-8")
    assert f"{stem}-Q4_K_M-00001-of-00002.gguf" in modelfile_text


def test_create_profile_readme_filters_unpublished_repos() -> None:
    import importlib.util

    repo_root = _REPO_ROOT
    module_path = repo_root / "scripts" / "hub" / "create_profile_readme.py"
    spec = importlib.util.spec_from_file_location("create_profile_readme", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    empty = module.build_profile_readme(set())
    for name in module.NEW_V3_GGUF_REPOS:
        assert name not in empty

    published_name = module.NEW_V3_GGUF_REPOS[0]
    partial = module.build_profile_readme({f"mr-andrey-isachenko/{published_name}"})
    assert published_name in partial
    for name in module.NEW_V3_GGUF_REPOS[1:]:
        assert name not in partial


def test_gguf_card_has_cka_vs_bot_section_and_expected_base_model() -> None:
    card = generate_tenet_gguf_model_card(
        "Tenet-26B-A3B-Inkling2-Unslop-v3",
        "thinkingmachines/Inkling-2-Mini",
        gguf_repo_name="Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF",
        quant_files=dict(_GGUF_QUANT_FILES),
        cka_recipe=dict(_CKA_RECIPE),
    )
    assert "## Why Official CKA-GGUF vs Generic Bot Quants?" in card
    assert card.index("## Why Official CKA-GGUF vs Generic Bot Quants?") < card.index(
        "## Quickstart"
    )

    ok = verify_gguf_repo_metadata(
        card,
        expected_parent_repo="mr-andrey-isachenko/Tenet-26B-A3B-Inkling2-Unslop-v3",
        expected_base_model="thinkingmachines/Inkling-2-Mini",
    )
    assert ok["ready"], ok["errors"]

    bad = verify_gguf_repo_metadata(
        card,
        expected_parent_repo="mr-andrey-isachenko/Tenet-26B-A3B-Inkling2-Unslop-v3",
        expected_base_model="wrong-org/Wrong-Model",
    )
    assert bad["ready"] is False


def test_solo_lab_support_callout_is_above_the_fold() -> None:
    from sml.hub.model_card import (
        apply_unified_tenet_card_chrome,
        build_tenet_badge_line,
        infer_tenet_collection_version,
    )

    card = generate_tenet_model_card(MODEL_ID, BASE_MODEL, dict(FULL_METRICS))
    assert "## Model overview" not in card
    assert "<!-- tenet-github-cta -->" in card
    assert "\n> - ⚡ " in card
    assert "\n> - 🗜️ " in card
    assert "\n> - 🧩 " in card
    assert "Benchmark-SecGym--Eval" in card
    assert "https://tenet-lab.org/edere.html" in card
    assert "?buy=" not in card
    assert "#pricing" not in card
    assert "Star%20tenet-lab" in card
    assert "v4_Paper_DOI" in card
    assert "Systems_Report_DOI" in card
    assert "https://foundry.tenet-lab.org" in card
    assert "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF" in card
    assert "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF" in card
    assert "tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF" in card
    assert "Independent 1-person research lab" not in card
    assert "follow @mr-andrey-isachenko" not in card
    model_ver = infer_tenet_collection_version(MODEL_ID)
    assert f"HF_Collection-Tenet_{model_ver}" in card
    assert card.index("https://foundry.tenet-lab.org") < card.index(
        "## Intended Use & Safety Alignment Scope"
    )

    gguf_card = generate_tenet_gguf_model_card(
        "Tenet-26B-A3B-Inkling2-Unslop-v3",
        "thinkingmachines/Inkling-2-Mini",
        gguf_repo_name="Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF",
    )
    assert "## Model overview" not in gguf_card
    assert "<!-- tenet-github-cta -->" in gguf_card
    assert "HF_Collection-Tenet_v3" in gguf_card
    assert "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF" in gguf_card
    assert "tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF" in gguf_card
    assert "https://tenet-lab.org" in gguf_card
    assert "https://foundry.tenet-lab.org" in gguf_card
    assert (
        "tenet thinkingmachines/Inkling-2-Mini --load-in-4bit --export-lora --lora-format gguf"
        in gguf_card
    )
    assert gguf_card.index("pip install -U tenet-lab") < gguf_card.index("## Quant ladder")
    assert gguf_card.index("<!-- tenet-github-cta -->") < gguf_card.index("## Quant ladder")
    assert "\n> - 🧩 " in gguf_card
    assert "Benchmark-SecGym--Eval" in gguf_card
    assert "https://tenet-lab.org/edere.html" in gguf_card
    assert "?buy=" not in gguf_card
    assert "#pricing" not in gguf_card

    # Idempotent normalization of legacy headers, bullets, and badge blocks.
    legacy = f"""# {MODEL_ID}

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![CI](https://img.shields.io/badge/CI-passing-brightgreen.svg)](https://github.com/mrAndreyIsachenko/tenet-lab)

---

## Model overview

Intro paragraph.

- ❤️ **Independent 1-person research lab** — click **Like** above.
- 🗜️ **Need `<10 GiB`** stale links.

<!-- tenet-github-cta -->
> stale cta

## Intended Use & Safety Alignment Scope

Body.
"""
    once = apply_unified_tenet_card_chrome(legacy, repo_or_model_id=MODEL_ID)
    twice = apply_unified_tenet_card_chrome(once, repo_or_model_id=MODEL_ID)
    assert once == twice
    assert "## Model overview" not in once
    assert "Independent 1-person research lab" not in once
    assert "License-Apache_2.0" not in once
    assert "Python-3.10" not in once
    assert build_tenet_badge_line(model_ver) in once
    assert once.count("<!-- tenet-github-cta -->") == 1
    assert "stale cta" not in once
    assert once.index("<!-- tenet-github-cta -->") < once.index(
        "## Intended Use & Safety Alignment Scope"
    )


def test_three_way_comparison_unwraps_nested_scores_and_uses_tenet_header() -> None:
    arms = {
        "base": {"scores": {"mmlu_pro": 40.00, "math_500": 0}},
        "naive": {"scores": {"mmlu_pro": 38.50}},
        "tenet": {"scores": {"mmlu_pro": 50.71}},
    }
    rendered = "\n".join(_three_way_comparison_lines(arms, None))
    assert "| Tenet |" in rendered
    assert "+10.71" in rendered
    assert "math 500" not in rendered.lower()

    card = generate_tenet_gguf_model_card(
        "Tenet-26B-A3B-Inkling2-Unslop-v3",
        "thinkingmachines/Inkling-2-Mini",
        gguf_repo_name="Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF",
        metrics={
            "open_evals": {"mmlu_pro": 50.71},
            "external_benchmarks_comparison": {"arms": arms},
        },
    )
    assert "Base vs Naive Abliteration vs Tenet" in card
    assert "| Tenet |" in card
    assert "+10.71" in card


def test_why_tenet_table_hides_dash_rows_and_maps_h22() -> None:
    from sml.hub.model_card import _why_tenet_table

    rendered = _why_tenet_table(
        {
            "h21": {
                "max_row_crest_factor": 12.4,
                "router_weight_drift": 0.0,
                "untouched_expert_ratio": 0.875,
            },
            "h22": {"loop_controller_drift": 0.0},
        }
    )
    assert "| KL Collateral Drift |" not in rendered
    assert "| Max Row Crest-Factor (< 25.0) |" in rendered
    assert "| MoE Router Weight Drift |" in rendered
    assert "| Untouched Expert Ratio |" in rendered
    assert "| Loop Controller Drift |" in rendered


def test_basalt_section_renders_for_inkling2_v3_and_absent_elsewhere() -> None:
    from sml.hub.model_card import COMMUNITY_BASALT_BUILDS, _basalt_inference_section

    assert set(COMMUNITY_BASALT_BUILDS) == {"Tenet-26B-A3B-Inkling2-Unslop-v3"}

    basalt_id = "Tenet-26B-A3B-Inkling2-Unslop-v3"
    card = generate_tenet_model_card(
        basalt_id,
        "thinkingmachines/Inkling-2-Mini",
        dict(FULL_METRICS),
    )
    expected_link = (
        "[Mattres/Tenet-Inkling2-Unslop-v3-Basalt]"
        "(https://huggingface.co/Mattres/Tenet-Inkling2-Unslop-v3-Basalt)"
    )
    assert "## Native Blackwell Inference (Basalt `.basalt` — NVFP4/MXFP8 + DSpark MTP)" in card
    assert expected_link in card
    assert "18.26 GiB" in card
    assert "2,560" in card and "512" in card and "54" in card and "422" in card
    assert "--model ./Tenet-Inkling2-Unslop-v3.basalt" in card
    assert "### Quickstart (16 GB VRAM / 32 GB RAM daily profile)" in card
    assert "### Verified RTX 5060 Ti 16 GB Benchmarks" in card
    assert "**109.9 tok/s**" in card and "**41.3–51.2 tok/s**" in card
    assert "**64–76%**" in card
    assert "- basalt" in card

    other_card = generate_tenet_model_card(MODEL_ID, BASE_MODEL, dict(FULL_METRICS))
    assert "## Native Blackwell Inference (Basalt" not in other_card
    assert "- basalt" not in other_card

    assert _basalt_inference_section(MODEL_ID) == ""
    section = _basalt_inference_section(basalt_id)
    assert section.endswith("\n\n")
    assert section.startswith("## Native Blackwell Inference (Basalt")


def test_patch_base_readme_basalt_and_community_gguf_upgrade_idempotent() -> None:
    import scripts.hub.refresh_hub_cards as refresh

    basalt_id = "Tenet-26B-A3B-Inkling2-Unslop-v3"
    assert basalt_id in refresh.COMMUNITY_BASALT_BUILDS
    assert basalt_id in refresh.TENET_V2_GGUF_REPOS

    readme = f"""---
license: apache-2.0
tags:
- llama-cpp
- gguf
---

# {basalt_id}

Some overview text.

## Community GGUF / Local Inference (llama.cpp, Ollama, LM Studio)

Stale community section with mradermacher links.

## Deployment & inference

```bash
vllm serve {basalt_id} --quantization fp8
```
"""

    once = refresh._patch_base_readme(basalt_id, readme, None)

    # Community GGUF section upgraded to the official companion registry entry.
    assert "## Official GGUF / Local Inference" in once
    assert "Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF" in once
    assert "mradermacher" not in once.split("## Official GGUF")[1].split("## ")[0]

    # Basalt section injected before ## Deployment & inference, tag added.
    assert "## Native Blackwell Inference (Basalt" in once
    assert once.index("## Native Blackwell Inference (Basalt") < once.index(
        "## Deployment & inference"
    )
    frontmatter = once.split("---\n")[1].split("\n---\n")[0]
    assert "\n- basalt" in frontmatter

    twice = refresh._patch_base_readme(basalt_id, once, None)
    assert twice == once


# ---------------------------------------------------------------------------
# Community Tenet model cards & extended architecture readiness
# ---------------------------------------------------------------------------


def test_community_tenet_model_card_frontmatter_and_datasets() -> None:
    import yaml

    from sml.hub.model_card import generate_community_tenet_model_card

    card = generate_community_tenet_model_card(
        "community-user/Qwen4-27B-Tenet",
        "Qwen/Qwen4-27B",
        preset="terse-think",
        is_moe=True,
        has_mtp=True,
        is_vlm=True,
    )

    assert card.startswith("---\n")
    frontmatter = yaml.safe_load(card.split("\n---\n", 1)[0].removeprefix("---\n"))
    assert frontmatter is not None
    assert "tenet" in frontmatter["tags"]
    assert frontmatter["pipeline_tag"] == "image-text-to-text"
    assert frontmatter["base_model"] == "Qwen/Qwen4-27B"

    for dataset in frontmatter["datasets"]:
        assert not dataset.startswith("community-user/")
    assert any(
        dataset == "mr-andrey-isachenko/Tenet-Contrast-TriAnchor"
        for dataset in frontmatter["datasets"]
    )

    assert "# Qwen4-27B-Tenet" in card
    assert "pip install tenet-lab" in card
    assert "tenet Qwen/Qwen4-27B --preset terse-think" in card
    assert "https://github.com/mrAndreyIsachenko/tenet-lab" in card
    assert "https://huggingface.co/mr-andrey-isachenko" in card
    assert "MoE" in card and "MTP" in card and "vision tower" in card
    assert "quantize_tenet.sh Q4_K_M" in card
    assert "cka_quant_recipe.json" in card and "strata.toml" in card


@pytest.mark.parametrize(
    "architecture",
    ["Qwen4ForCausalLM", "Qwen4MoeForCausalLM", "Qwen4ForConditionalGeneration"],
)
def test_qwen4_architectures_are_ready(tmp_path: Path, architecture: str) -> None:
    tensors = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 16),
        "model.layers.0.mlp.gate_proj.weight": (torch.randn(16, 16) * 200.0).to(
            torch.float8_e4m3fn
        ),
    }
    checkpoint = make_checkpoint(tmp_path, architecture=architecture, tensors=tensors)
    report = verify_provider_readiness(checkpoint)
    assert report["ready"] is True
    assert report["checks"]["standard_architecture"] is True
    assert report["architectures"] == [architecture]
    assert report["errors"] == []
    assert set(CHECK_NAMES) == set(report["checks"].keys())
    assert len(CHECK_NAMES) == 7


def test_custom_arch_and_trust_remote_code_opt_in(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path, architecture="CustomCommunityForCausalLM")
    cfg = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    cfg["auto_map"] = {"AutoModel": "modeling_custom.Custom"}
    cfg["trust_remote_code"] = True
    (checkpoint / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tok_cfg = json.loads((checkpoint / "tokenizer_config.json").read_text(encoding="utf-8"))
    tok_cfg["trust_remote_code"] = True
    (checkpoint / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")
    strict_report = verify_provider_readiness(checkpoint)
    assert strict_report["ready"] is False
    relaxed_report = verify_provider_readiness(
        checkpoint,
        allow_custom_architecture=True,
        allow_trust_remote_code=True,
    )
    assert relaxed_report["ready"] is True
    assert set(CHECK_NAMES) == set(relaxed_report["checks"].keys())


def test_build_cka_quant_recipe_moe_tensor_type_args() -> None:
    from sml.hub.release import build_cka_quant_recipe

    recipe = build_cka_quant_recipe([1, 2], 4, is_moe=True)
    args = recipe["llama_cpp_tensor_type_args"]
    assert "ffn_gate_inp\\.weight=F16" in args
    assert r"blk\.1\.ffn_down(_exps|_shexp)?\.weight=Q8_0" in args
