"""Surgery module for weight modification, CKA drift, quantization, and Pareto analysis."""

import importlib
from typing import Any

__all__ = [
    "REFUSAL_CONTRAST_PAIRS",
    "REASONING_ANCHOR_PAIRS",
    "RENORM_COL_GUARD",
    "SLOP_CONTRAST_PAIRS",
    "LancetRecipe",
    "allocate_mixed_precision_bits",
    "apply_lancet_biprojected_surgery",
    "apply_lancet_recipe",
    "apply_mixed_precision_quantization",
    "apply_subspace_ablation",
    "biproject_direction",
    "build_lancet_recipe",
    "collect_layer_activations",
    "compute_layer_scr_profile",
    "compute_layerwise_cka_drift",
    "compute_logit_kl_divergence",
    "compute_signed_target_direction",
    "compute_soft_column_gates",
    "encode_contrast_pairs",
    "extract_contrastive_direction",
    "get_transformer_layers",
    "linear_cka",
    "load_column_moments",
    "load_lancet_recipe",
    "project_and_snap_subspace_column_gated",
    "project_out_rank1_subspace",
    "project_out_subspace_column_gated",
    "project_out_subspace_norm_preserving",
    "prune_transformer_layers",
    "quantize_tensor_groupwise",
    "run_h9_biprojected_surgery_benchmark",
    "run_llm_h9_biprojected_surgery_benchmark",
    "run_llm_surgery_and_pareto_suite",
    "run_surgery_and_pareto_suite",
    "save_column_moments",
    "save_lancet_recipe",
]

_LAZY_SUBMODULE_EXPORTS: dict[str, str] = {
    "collect_layer_activations": "sml.surgery.cka",
    "compute_layerwise_cka_drift": "sml.surgery.cka",
    "get_transformer_layers": "sml.surgery.cka",
    "linear_cka": "sml.surgery.cka",
    "compute_logit_kl_divergence": "sml.surgery.pareto",
    "run_h9_biprojected_surgery_benchmark": "sml.surgery.pareto",
    "run_llm_h9_biprojected_surgery_benchmark": "sml.surgery.pareto",
    "run_llm_surgery_and_pareto_suite": "sml.surgery.pareto",
    "run_surgery_and_pareto_suite": "sml.surgery.pareto",
    "REASONING_ANCHOR_PAIRS": "sml.surgery.probes",
    "REFUSAL_CONTRAST_PAIRS": "sml.surgery.probes",
    "SLOP_CONTRAST_PAIRS": "sml.surgery.probes",
    "encode_contrast_pairs": "sml.surgery.probes",
    "allocate_mixed_precision_bits": "sml.surgery.quantization",
    "apply_mixed_precision_quantization": "sml.surgery.quantization",
    "prune_transformer_layers": "sml.surgery.quantization",
    "quantize_tensor_groupwise": "sml.surgery.quantization",
    "RENORM_COL_GUARD": "sml.surgery.subspace",
    "LancetRecipe": "sml.surgery.subspace",
    "apply_lancet_biprojected_surgery": "sml.surgery.subspace",
    "apply_lancet_recipe": "sml.surgery.subspace",
    "apply_subspace_ablation": "sml.surgery.subspace",
    "biproject_direction": "sml.surgery.subspace",
    "build_lancet_recipe": "sml.surgery.subspace",
    "compute_layer_scr_profile": "sml.surgery.subspace",
    "compute_signed_target_direction": "sml.surgery.subspace",
    "compute_soft_column_gates": "sml.surgery.subspace",
    "extract_contrastive_direction": "sml.surgery.subspace",
    "load_column_moments": "sml.surgery.subspace",
    "load_lancet_recipe": "sml.surgery.subspace",
    "project_and_snap_subspace_column_gated": "sml.surgery.subspace",
    "project_out_rank1_subspace": "sml.surgery.subspace",
    "project_out_subspace_column_gated": "sml.surgery.subspace",
    "project_out_subspace_norm_preserving": "sml.surgery.subspace",
    "save_column_moments": "sml.surgery.subspace",
    "save_lancet_recipe": "sml.surgery.subspace",
}


def __getattr__(name: str) -> Any:
    """PEP 562 lazy exports so zero-torch subcommands (`fit`, `llama-args`) load in <10ms."""
    if name in _LAZY_SUBMODULE_EXPORTS:
        module = importlib.import_module(_LAZY_SUBMODULE_EXPORTS[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
