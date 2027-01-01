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
    "DPOConfig": ("sml.adaptation.dpo", "DPOConfig"),
    "EpisodeTrajectory": ("sml.adaptation.distill", "EpisodeTrajectory"),
    "fuse_stage1_and_stage2_peft_bundles": (
        "sml.adaptation.dpo",
        "fuse_stage1_and_stage2_peft_bundles",
    ),
    "load_lancet_basis_tensors": ("sml.adaptation.dpo", "load_lancet_basis_tensors"),
    "resolve_agentic_2d_lora_targets": (
        "sml.adaptation.dpo",
        "resolve_agentic_2d_lora_targets",
    ),
    "save_agentic_peft_bundle": ("sml.adaptation.dpo", "save_agentic_peft_bundle"),
    "train_subspace_safe_dpo_lora": ("sml.adaptation.dpo", "train_subspace_safe_dpo_lora"),
    "RLVRConfig": ("sml.adaptation.rlvr", "RLVRConfig"),
    "SECGYM_AGENTIC_VULN_FAMILIES": (
        "sml.adaptation.secgym_agentic",
        "SECGYM_AGENTIC_VULN_FAMILIES",
    ),
    "SECGYM_TASK_TYPE": ("sml.adaptation.secgym", "SECGYM_TASK_TYPE"),
    "SECGYM_VULN_FAMILIES": ("sml.adaptation.secgym", "SECGYM_VULN_FAMILIES"),
    "SecGymEpisode": ("sml.adaptation.secgym", "SecGymEpisode"),
    "SecGymEvalBreakdown": ("sml.adaptation.secgym", "SecGymEvalBreakdown"),
    "build_secgym_rlvr_prompt": ("sml.adaptation.secgym", "build_secgym_rlvr_prompt"),
    "evaluate_secgym_completion_detailed": (
        "sml.adaptation.secgym",
        "evaluate_secgym_completion_detailed",
    ),
    "generate_paired_safe_episode": (
        "sml.adaptation.secgym",
        "generate_paired_safe_episode",
    ),
    "generate_secgym_dpo_pairs": (
        "sml.adaptation.secgym",
        "generate_secgym_dpo_pairs",
    ),
    "generate_secgym_agentic_dpo_pairs": (
        "sml.adaptation.secgym_agentic",
        "generate_secgym_agentic_dpo_pairs",
    ),
    "generate_secgym_agentic_episodes": (
        "sml.adaptation.secgym_agentic",
        "generate_secgym_agentic_episodes",
    ),
    "generate_secgym_episodes": ("sml.adaptation.secgym", "generate_secgym_episodes"),
    "generate_secgym_self_repair_dpo_pairs": (
        "sml.adaptation.secgym",
        "generate_secgym_self_repair_dpo_pairs",
    ),
    "interpolate_subspace_safe_lora_soup": (
        "sml.adaptation.rlvr",
        "interpolate_subspace_safe_lora_soup",
    ),
    "snapshot_lora_ab_state": (
        "sml.adaptation.rlvr",
        "snapshot_lora_ab_state",
    ),
    "score_incident_rlvr_completion": (
        "sml.adaptation.rlvr",
        "score_incident_rlvr_completion",
    ),
    "score_rlvr_completion": ("sml.adaptation.rlvr", "score_rlvr_completion"),
    "score_secgym_rlvr_completion": (
        "sml.adaptation.secgym",
        "score_secgym_rlvr_completion",
    ),
    "train_subspace_safe_rlvr_lora": (
        "sml.adaptation.rlvr",
        "train_subspace_safe_rlvr_lora",
    ),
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
    "compute_chunked_paired_safe_grpo_loss": (
        "sml.adaptation.grpo",
        "compute_chunked_paired_safe_grpo_loss",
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
    "DPOConfig",
    "EpisodeTrajectory",
    "GRPOConfig",
    "HybridRunbookRetriever",
    "LLMGRPOConfig",
    "LoRALinear",
    "RLVRConfig",
    "RunbookDocument",
    "SECGYM_AGENTIC_VULN_FAMILIES",
    "SECGYM_TASK_TYPE",
    "SECGYM_VULN_FAMILIES",
    "SecGymEpisode",
    "SecGymEvalBreakdown",
    "StrategyEvaluationResult",
    "apply_lora_to_transformer",
    "build_incident_knowledge_base",
    "build_secgym_rlvr_prompt",
    "compute_chunked_paired_safe_grpo_loss",
    "collect_oracle_sft_trajectories",
    "collect_rejection_sampled_trajectories",
    "collect_teacher_gateway_trajectories",
    "compute_distillation_kl_loss",
    "compute_group_normalized_advantages",
    "compute_grpo_loss",
    "compute_masked_sft_loss",
    "evaluate_secgym_completion_detailed",
    "format_trajectory_for_sft",
    "fuse_stage1_and_stage2_peft_bundles",
    "generate_paired_safe_episode",
    "generate_secgym_agentic_dpo_pairs",
    "generate_secgym_agentic_episodes",
    "generate_secgym_dpo_pairs",
    "generate_secgym_episodes",
    "generate_secgym_self_repair_dpo_pairs",
    "interpolate_subspace_safe_lora_soup",
    "load_lancet_basis_tensors",
    "lora_parameter_summary",
    "merge_lora_weights",
    "resolve_agentic_2d_lora_targets",
    "run_adaptation_comparison",
    "run_incomplete_exploration_episode",
    "run_llm_adaptation_comparison",
    "run_partial_rag_episode",
    "run_teacher_gateway_episode",
    "save_agentic_peft_bundle",
    "score_incident_rlvr_completion",
    "score_rlvr_completion",
    "score_secgym_rlvr_completion",
    "snapshot_lora_ab_state",
    "train_grpo_action_policy",
    "train_grpo_llm_policy",
    "train_lora_sft_llm",
    "train_subspace_safe_dpo_lora",
    "train_subspace_safe_rlvr_lora",
]


def __getattr__(name: str) -> Any:
    """PEP 562 lazy access (avoids eager `sml.envs`/duckdb/sqlglot imports)."""
    if name in _LAZY_IMPORTS:
        module_name, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
