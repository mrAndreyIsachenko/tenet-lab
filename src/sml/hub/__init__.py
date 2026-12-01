"""Hub utilities for publishing Tenet checkpoints to inference providers."""

from __future__ import annotations

from typing import Any

from sml.hub.model_card import (
    GGUF_LADDER_QUANTS,
    TENET_V2_GGUF_REPOS,
    generate_tenet_gguf_model_card,
    generate_tenet_model_card,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "build_cka_quant_recipe": ("sml.hub.release", "build_cka_quant_recipe"),
    "build_tenet_release_bundle": ("sml.hub.release", "build_tenet_release_bundle"),
    "export_hub_bundle_from_results": ("sml.hub.release", "export_hub_bundle_from_results"),
    "render_lancet_pareto_svg": ("sml.hub.release", "render_lancet_pareto_svg"),
    "verify_gguf_repo_metadata": ("sml.hub.validator", "verify_gguf_repo_metadata"),
    "verify_provider_readiness": ("sml.hub.validator", "verify_provider_readiness"),
    "verify_recipe_provenance": ("sml.hub.validator", "verify_recipe_provenance"),
}

__all__ = [
    "GGUF_LADDER_QUANTS",
    "TENET_V2_GGUF_REPOS",
    "build_cka_quant_recipe",
    "build_tenet_release_bundle",
    "export_hub_bundle_from_results",
    "generate_tenet_gguf_model_card",
    "generate_tenet_model_card",
    "render_lancet_pareto_svg",
    "verify_gguf_repo_metadata",
    "verify_provider_readiness",
    "verify_recipe_provenance",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(target[0])
    value = getattr(module, target[1])
    globals()[name] = value
    return value
