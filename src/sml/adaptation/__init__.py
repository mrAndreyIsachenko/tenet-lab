"""Sprint 3 adaptation suite: Hybrid RAG, LoRA, Distillation, and Multi-Turn GRPO."""

import importlib
from typing import Any

from sml.adaptation.lora import (
    LoRALinear,
    apply_lora_to_transformer,
    lora_parameter_summary,
    merge_lora_weights,
)
from sml.adaptation.rag import (
    HybridRunbookRetriever,
    RunbookDocument,
    build_incident_knowledge_base,
)

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "EpisodeTrajectory": ("sml.adaptation.distill", "EpisodeTrajectory"),
    "GRPOConfig": ("sml.adaptation.grpo", "GRPOConfig"),
    "LLMGRPOConfig": ("sml.adaptation.grpo", "LLMGRPOConfig"),
    "StrategyEvaluationResult": ("sml.adaptation.compare", "StrategyEvaluationResult"),
    "collect_oracle_sft_trajectories": (
        "sml.adaptation.llm_sft",
        "collect_oracle_sft_trajectories",
    ),
    "collect_rejection_sampled_trajectories": (
        "sml.adaptation.distill",
        "collect_rejection_sampled_trajectories",
    ),
    "collect_teacher_gateway_trajectories": (
        "sml.adaptation.llm_sft",
        "collect_teacher_gateway_trajectories",
    ),
    "compute_distillation_kl_loss": ("sml.adaptation.distill", "compute_distillation_kl_loss"),
    "compute_group_normalized_advantages": (
        "sml.adaptation.grpo",
        "compute_group_normalized_advantages",
    ),
    "compute_grpo_loss": ("sml.adaptation.grpo", "compute_grpo_loss"),
    "compute_masked_sft_loss": ("sml.adaptation.llm_sft", "compute_masked_sft_loss"),
    "format_trajectory_for_sft": ("sml.adaptation.distill", "format_trajectory_for_sft"),
    "run_adaptation_comparison": ("sml.adaptation.compare", "run_adaptation_comparison"),
    "run_incomplete_exploration_episode": (
        "sml.adaptation.grpo",
        "run_incomplete_exploration_episode",
    ),
    "run_llm_adaptation_comparison": (
        "sml.adaptation.compare",
        "run_llm_adaptation_comparison",
    ),
    "run_partial_rag_episode": ("sml.adaptation.grpo", "run_partial_rag_episode"),
    "run_teacher_gateway_episode": ("sml.adaptation.llm_sft", "run_teacher_gateway_episode"),
    "train_grpo_action_policy": ("sml.adaptation.grpo", "train_grpo_action_policy"),
    "train_grpo_llm_policy": ("sml.adaptation.grpo", "train_grpo_llm_policy"),
    "train_lora_sft_llm": ("sml.adaptation.llm_sft", "train_lora_sft_llm"),
}

__all__ = [
    "EpisodeTrajectory",
    "GRPOConfig",
    "HybridRunbookRetriever",
    "LLMGRPOConfig",
    "LoRALinear",
    "RunbookDocument",
    "StrategyEvaluationResult",
    "apply_lora_to_transformer",
    "build_incident_knowledge_base",
    "collect_oracle_sft_trajectories",
    "collect_rejection_sampled_trajectories",
    "collect_teacher_gateway_trajectories",
    "compute_distillation_kl_loss",
    "compute_group_normalized_advantages",
    "compute_grpo_loss",
    "compute_masked_sft_loss",
    "format_trajectory_for_sft",
    "lora_parameter_summary",
    "merge_lora_weights",
    "run_adaptation_comparison",
    "run_incomplete_exploration_episode",
    "run_llm_adaptation_comparison",
    "run_partial_rag_episode",
    "run_teacher_gateway_episode",
    "train_grpo_action_policy",
    "train_grpo_llm_policy",
    "train_lora_sft_llm",
]


def __getattr__(name: str) -> Any:
    """PEP 562 lazy access (avoids eager `sml.envs`/duckdb/sqlglot imports)."""
    if name in _LAZY_IMPORTS:
        module_name, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
