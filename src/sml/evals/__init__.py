"""Bits-per-byte (bpb), zero-shot multiple-choice harness, induction metrics, bootstrap CIs.

Also includes the H17 artifact verifier / peer eval gate.
"""

from sml.evals.agentic_bench import (
    AgenticBenchTask,
    build_agentic_survival_suite,
    evaluate_four_way_gate,
    score_agentic_bench_response,
    summarize_agentic_bench_arm,
)
from sml.evals.artifact_verifier import (
    TENET_ARENA_HOUSE_SERIES,
    ArenaHousePrompt,
    ArtifactVerificationResult,
    build_tenet_domain_imatrix_corpus,
    evaluate_arena_house_series,
    verify_house_artifact,
)
from sml.evals.harness import (
    bootstrap_confidence_interval,
    compute_bpb,
    evaluate_induction_metrics,
    evaluate_validation_bpb,
    score_multiple_choice_example,
)
from sml.evals.peer_eval import run_peer_eval_gate

__all__ = [
    "AgenticBenchTask",
    "ArenaHousePrompt",
    "ArtifactVerificationResult",
    "TENET_ARENA_HOUSE_SERIES",
    "bootstrap_confidence_interval",
    "build_agentic_survival_suite",
    "build_tenet_domain_imatrix_corpus",
    "compute_bpb",
    "evaluate_arena_house_series",
    "evaluate_four_way_gate",
    "evaluate_induction_metrics",
    "evaluate_validation_bpb",
    "run_peer_eval_gate",
    "score_agentic_bench_response",
    "score_multiple_choice_example",
    "summarize_agentic_bench_arm",
    "verify_house_artifact",
]
