"""Engram-MoE v5 (H24-H26) research orchestrator.

Pre-registered spec: ``docs/specs/engram_moe_v5.md``.

Implements the compute-memory dissociation study gates:

* ``H24`` — leftward Pareto knee shift + causal double dissociation.
* ``H25`` — tier-pinned ``mtp.0`` acceptance and ``32k`` quantization ``BPB``.
* ``H26`` — zero-drift Engram invariance and multi-tenant POSIX ``mmap`` ``PSS``.

This module has **zero top-level ``torch`` import** so the CLI and CPU-only
tests run without a GPU; ``torch`` is imported lazily inside
``zero_qwen4_ple_gates``. The ``--dry-run`` path never launches a GPU command.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

DEFAULT_OUTPUT_DIR = "results/h24_engram_moe_dissociation"
DEFAULT_EXPERT_GRID = "64,80,96,112,144,256"
DEFAULT_STEPS = "bpb,pareto,dissociation,systems,verdict"
DEFAULT_QWEN4_WAVE_SUMMARY = "results/launch_v4/qwen4_v4_wave_summary.json"
DEFAULT_QWEN36_EVAL_SUMMARY = "results/launch_v4/compact_16b_eval.json"

KIB_PER_GIB = 1024.0 * 1024.0

#: Pre-registered falsification thresholds (see spec sections 2.2-2.4).
H24_DD_THRESHOLD = 0.10
H24_KNEE_MAX_EXPERTS = 80
H25_MTP_RATIO_THRESHOLD = 0.85
H25_CTX32K_DELTA_BPB_THRESHOLD = 0.05
H26_EPSILON_GIB_THRESHOLD = 0.25
H26_THROUGHPUT_DROP_PCT_THRESHOLD = 8.0


# ---------------------------------------------------------------------------
# 1. Bits-per-byte normalization
# ---------------------------------------------------------------------------


def compute_bits_per_byte(ppl: float, num_tokens: int, num_utf8_bytes: int) -> float:
    """Return exact cross-tokenizer bits-per-byte for a corpus.

    ``BPB = (T / (B * ln 2)) * ln(PPL)`` where ``T`` is the model token count
    and ``B`` the raw UTF-8 byte length of the same corpus.
    """
    if ppl <= 0:
        raise ValueError(f"ppl must be > 0, got {ppl!r}")
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be > 0, got {num_tokens!r}")
    if num_utf8_bytes <= 0:
        raise ValueError(f"num_utf8_bytes must be > 0, got {num_utf8_bytes!r}")
    return (num_tokens / (num_utf8_bytes * math.log(2.0))) * math.log(ppl)


def bootstrap_binomial_ci95(
    successes: int,
    total: int,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return a deterministic bootstrap 95% CI for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = min(1.0, max(0.0, float(successes) / float(total)))
    rng = random.Random(seed)
    samples = sorted(
        sum(1 for _ in range(total) if rng.random() < p) / float(total)
        for _ in range(max(1, int(n_boot)))
    )
    lo_idx = max(0, int(0.025 * (len(samples) - 1)))
    hi_idx = min(len(samples) - 1, int(math.ceil(0.975 * (len(samples) - 1))))
    low = min(p, max(0.0, samples[lo_idx]))
    high = max(p, min(1.0, samples[hi_idx]))
    return (float(low), float(high))


# ---------------------------------------------------------------------------
# 2. Pareto knee selection
# ---------------------------------------------------------------------------


def select_pareto_knee(
    bpb_by_experts: Mapping[int, float],
    baseline_bpb: float,
    epsilon: float = 0.20,
) -> int | None:
    """Smallest expert count whose relative ``BPB`` inflation is ``<= epsilon``."""
    if baseline_bpb <= 0:
        raise ValueError(f"baseline_bpb must be > 0, got {baseline_bpb!r}")
    if epsilon < 0:
        raise ValueError(f"epsilon must be >= 0, got {epsilon!r}")

    for experts in sorted(bpb_by_experts):
        bpb = bpb_by_experts[experts]
        if (bpb - baseline_bpb) / baseline_bpb <= epsilon:
            return int(experts)
    return None


# ---------------------------------------------------------------------------
# 3. Double dissociation
# ---------------------------------------------------------------------------


def compute_double_dissociation(
    *,
    base_mem: float,
    base_comp: float,
    route_ablation_mem: float,
    route_ablation_comp: float,
    ple_ablation_mem: float,
    ple_ablation_comp: float,
) -> dict[str, float]:
    """Compute relative retentions and the ``Delta_DD`` crossover contrast."""
    if base_mem <= 0:
        raise ValueError(f"base_mem must be > 0, got {base_mem!r}")
    if base_comp <= 0:
        raise ValueError(f"base_comp must be > 0, got {base_comp!r}")

    r_route_mem = route_ablation_mem / base_mem
    r_route_comp = route_ablation_comp / base_comp
    r_ple_mem = ple_ablation_mem / base_mem
    r_ple_comp = ple_ablation_comp / base_comp

    route_gap = r_route_mem - r_route_comp
    ple_gap = r_ple_comp - r_ple_mem

    return {
        "r_route_mem": float(r_route_mem),
        "r_route_comp": float(r_route_comp),
        "r_ple_mem": float(r_ple_mem),
        "r_ple_comp": float(r_ple_comp),
        "route_gap": float(route_gap),
        "ple_gap": float(ple_gap),
        "delta_dd": float(route_gap + ple_gap),
    }


# ---------------------------------------------------------------------------
# 4. PLE gate zeroing hook
# ---------------------------------------------------------------------------


def _resolve_qwen4_layers(model: Any) -> list[Any]:
    """Return the model's transformer layer list, tolerating import failure."""
    try:
        from sml.surgery.qwen4_compact import unwrap_qwen4_layers
    except ImportError:  # pragma: no cover - optional dependency at import time
        unwrap_qwen4_layers = None

    if callable(unwrap_qwen4_layers):
        layers = unwrap_qwen4_layers(model)
        if layers is not None:
            return list(layers)
    return list(getattr(model, "layers", []) or [])


def _zero_module_output(output: Any) -> Any:
    """Replace tensor leaves of a hook output with zeros of the same shape."""
    import torch

    if isinstance(output, torch.Tensor):
        return torch.zeros_like(output)
    if isinstance(output, tuple):
        return tuple(_zero_module_output(item) for item in output)
    if isinstance(output, list):
        return [_zero_module_output(item) for item in output]
    return output


@contextlib.contextmanager
def zero_qwen4_ple_gates(model: Any) -> Iterator[int]:
    """Temporarily zero every layer's PLE contribution at inference.

    Registers a forward hook on ``ple_gate`` (falling back to
    ``per_layer_projection``) of each unwrapped layer, yielding the number of
    registered hooks, and always removes them on exit.
    """
    handles: list[Any] = []
    try:
        for layer in _resolve_qwen4_layers(model):
            module = getattr(layer, "ple_gate", None)
            if module is None:
                module = getattr(layer, "per_layer_projection", None)
            if module is None:
                module = getattr(layer, "ple", None)
            if module is None:
                continue

            def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
                return _zero_module_output(output)

            handles.append(module.register_forward_hook(_hook))
        yield len(handles)
    finally:
        for handle in handles:
            handle.remove()
        handles.clear()


# ---------------------------------------------------------------------------
# 5. POSIX smaps_rollup parsing and PSS sharing evaluation
# ---------------------------------------------------------------------------

_SMAPS_LINE_RE = re.compile(r"^\s*([A-Za-z_]+):\s*(\d+)\s*kB\s*$")


def parse_smaps_rollup_kib(smaps_text: str) -> dict[str, int]:
    """Parse ``/proc/<pid>/smaps_rollup`` into ``{key_lower: int_kib}``."""
    parsed: dict[str, int] = {}
    for line in smaps_text.splitlines():
        match = _SMAPS_LINE_RE.match(line)
        if match is None:
            continue
        parsed[match.group(1).lower()] = int(match.group(2))
    return parsed


def evaluate_engram_pss_sharing(
    per_process_smaps: Sequence[str],
    engram_gib: float = 10.73,
) -> dict[str, float | int | bool]:
    """Evaluate shared-``mmap`` PSS scaling across concurrent servers (H26)."""
    if not per_process_smaps:
        raise ValueError("per_process_smaps must be non-empty")
    if engram_gib <= 0:
        raise ValueError(f"engram_gib must be > 0, got {engram_gib!r}")

    total_pss_file_kib = 0
    total_rss_kib = 0
    for smaps_text in per_process_smaps:
        parsed = parse_smaps_rollup_kib(smaps_text)
        total_pss_file_kib += parsed.get("pss_file", parsed.get("pss", 0))
        total_rss_kib += parsed.get("rss", 0)

    k = len(per_process_smaps)
    total_rss_gib = total_rss_kib / KIB_PER_GIB
    total_pss_file_gib = total_pss_file_kib / KIB_PER_GIB
    epsilon_gib = max(0.0, total_pss_file_gib - engram_gib)
    ram_saved_gib = max(0.0, k * engram_gib - total_pss_file_gib)

    return {
        "k": int(k),
        "total_rss_gib": float(total_rss_gib),
        "total_pss_file_gib": float(total_pss_file_gib),
        "epsilon_gib": float(epsilon_gib),
        "ram_saved_gib": float(ram_saved_gib),
        "h26_pss_pass": bool(epsilon_gib <= H26_EPSILON_GIB_THRESHOLD),
        "working_set_stressed": bool(total_rss_gib >= engram_gib),
        "rss_to_engram_ratio": float(total_rss_gib / max(engram_gib, 1e-9)),
    }


# ---------------------------------------------------------------------------
# 6. llama-server MTP acceptance / throughput parsing
# ---------------------------------------------------------------------------

_DRAFTED_ACCEPTED_RE = re.compile(
    r"(?:n_drafted|drafted)\s*[=:]\s*(\d+)\s*[,;]?\s*(?:n_accept|accepted)\s*[=:]\s*(\d+)",
    re.IGNORECASE,
)
_ACCEPT_SLASH_RE = re.compile(
    r"accept(?:ed)?\s*[=:]\s*(\d+)\s*/\s*(\d+)",
    re.IGNORECASE,
)
_ACCEPTANCE_RATE_RE = re.compile(
    r"acceptance\s*rate\s*[=:]\s*([0-9]*\.?[0-9]+)",
    re.IGNORECASE,
)
_TOK_PER_S_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*(?:tokens?\s+per\s+second|tok/s)",
    re.IGNORECASE,
)


def parse_llama_mtp_metrics(log_text: str) -> dict[str, float]:
    """Parse speculative-decoding draft/accept counts and decode throughput."""
    drafted = 0.0
    accepted = 0.0

    match = _DRAFTED_ACCEPTED_RE.search(log_text)
    if match is not None:
        drafted = float(match.group(1))
        accepted = float(match.group(2))
    else:
        slash = _ACCEPT_SLASH_RE.search(log_text)
        if slash is not None:
            accepted = float(slash.group(1))
            drafted = float(slash.group(2))

    if drafted > 0:
        alpha_mtp = accepted / drafted
    else:
        rate = _ACCEPTANCE_RATE_RE.search(log_text)
        alpha_mtp = float(rate.group(1)) if rate is not None else 0.0

    tok_match = _TOK_PER_S_RE.search(log_text)
    tok_per_s = float(tok_match.group(1)) if tok_match is not None else 0.0

    return {
        "drafted": float(drafted),
        "accepted": float(accepted),
        "alpha_mtp": float(alpha_mtp),
        "tok_per_s": float(tok_per_s),
    }


# ---------------------------------------------------------------------------
# 7. Hypothesis verdicts
# ---------------------------------------------------------------------------


def _as_float(summary: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    value = summary.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def evaluate_v5_hypotheses(summary: Mapping[str, Any]) -> dict[str, bool]:
    """Apply the pre-registered falsification gates from spec section 2."""
    qwen4_knee_raw = summary.get("qwen4_knee")
    qwen36_knee_raw = summary.get("qwen36_knee")
    qwen4_knee = int(qwen4_knee_raw) if qwen4_knee_raw is not None else None
    qwen36_knee = int(qwen36_knee_raw) if qwen36_knee_raw is not None else None

    h24_knee_pass = (
        qwen4_knee is not None
        and qwen36_knee is not None
        and qwen4_knee < qwen36_knee
        and qwen4_knee <= H24_KNEE_MAX_EXPERTS
    )

    delta_dd = _as_float(summary, "delta_dd")
    h24_dd_pass = delta_dd > H24_DD_THRESHOLD
    h24_pass = h24_knee_pass and h24_dd_pass

    alpha_mtp_ratio = _as_float(summary, "alpha_mtp_ratio")
    h25_mtp_pass = alpha_mtp_ratio >= H25_MTP_RATIO_THRESHOLD

    delta_bpb_32k = _as_float(summary, "delta_bpb_32k")
    h25_ctx32k_pass = delta_bpb_32k <= H25_CTX32K_DELTA_BPB_THRESHOLD
    h25_pass = h25_mtp_pass and h25_ctx32k_pass

    epsilon_3_gib = _as_float(summary, "epsilon_3_gib")
    throughput_drop_pct = _as_float(summary, "throughput_drop_pct")
    h26_pass = (
        epsilon_3_gib <= H26_EPSILON_GIB_THRESHOLD
        and throughput_drop_pct <= H26_THROUGHPUT_DROP_PCT_THRESHOLD
    )

    return {
        "h24_knee_pass": bool(h24_knee_pass),
        "h24_dd_pass": bool(h24_dd_pass),
        "h24_pass": bool(h24_pass),
        "h25_mtp_pass": bool(h25_mtp_pass),
        "h25_ctx32k_pass": bool(h25_ctx32k_pass),
        "h25_pass": bool(h25_pass),
        "h26_pass": bool(h26_pass),
        "all_pass": bool(h24_pass and h25_pass and h26_pass),
    }


# ---------------------------------------------------------------------------
# 8. CLI orchestration
# ---------------------------------------------------------------------------


def _parse_expert_grid(raw: str) -> list[int]:
    experts = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not experts:
        raise ValueError(f"expert grid must contain at least one value, got {raw!r}")
    return experts


def _parse_steps(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _extract_baseline_metrics(
    qwen4_wave: Mapping[str, Any] | None,
    qwen36_eval: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Collect the baseline numbers referenced by the pre-registered spec."""
    baseline: dict[str, Any] = {}

    wave_35b = (qwen4_wave or {}).get("wave_35b")
    wave_16b = (qwen4_wave or {}).get("wave_16b")
    if isinstance(wave_35b, dict):
        baseline["qwen4_35b_ppl"] = wave_35b.get("ppl")
        baseline["qwen4_35b_gsm8k_acc"] = wave_35b.get("gsm8k_acc")
        baseline["qwen4_35b_humaneval_acc"] = wave_35b.get("humaneval_acc")
        baseline["qwen4_35b_shard1_gib"] = wave_35b.get("shard1_gib")
        baseline["qwen4_35b_shard2_gib"] = wave_35b.get("shard2_gib")
    if isinstance(wave_16b, dict):
        baseline["qwen4_16b_ppl"] = wave_16b.get("ppl")
        baseline["qwen4_16b_gsm8k_acc"] = wave_16b.get("gsm8k_acc")
        baseline["qwen4_16b_humaneval_acc"] = wave_16b.get("humaneval_acc")
    if qwen4_wave is not None:
        baseline["qwen4_sanity_passed"] = qwen4_wave.get("sanity_passed")

    if qwen36_eval is not None:
        for key in ("ppl", "gsm8k_acc", "humaneval_acc", "retention", "compact_experts"):
            if key in qwen36_eval:
                baseline[f"qwen36_{key}"] = qwen36_eval[key]

    return baseline


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Engram-MoE v5 (H24-H26) research orchestrator.",
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--expert-grid", default=DEFAULT_EXPERT_GRID)
    parser.add_argument("--epsilon", type=float, default=0.20)
    parser.add_argument("--steps", default=DEFAULT_STEPS)
    parser.add_argument("--qwen4-wave-summary", default=DEFAULT_QWEN4_WAVE_SUMMARY)
    parser.add_argument("--qwen36-eval-summary", default=DEFAULT_QWEN36_EVAL_SUMMARY)
    parser.add_argument("--qwen36-bf16-dir", default="")
    parser.add_argument("--gemma4-bf16-dir", default="")
    parser.add_argument("--unsanitized-compact-gguf", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--work-root", default="/mnt/nvme/tenet-lab")
    parser.add_argument("--gguf-root", default="/mnt/nvme/gguf_work")
    parser.add_argument("--llama-dir", default="/mnt/nvme/llama.cpp")
    parser.add_argument("--kd-steps", type=int, default=200)
    parser.add_argument("--limit", type=int, default=0, help="0 = full pre-registered counts")
    parser.add_argument("--smoke", action="store_true", help="60s Law-2 smoke gate")
    parser.add_argument(
        "--mint-12b",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export the 12B UltraCompact checkpoint at k=80.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Build the study manifest without launching GPU work on ``--dry-run``."""
    parser = build_parser()
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    expert_grid = _parse_expert_grid(args.expert_grid)
    steps = _parse_steps(args.steps)

    qwen4_wave_path = Path(args.qwen4_wave_summary)
    qwen36_eval_path = Path(args.qwen36_eval_summary)
    qwen4_wave = _load_json_if_exists(qwen4_wave_path)
    qwen36_eval = _load_json_if_exists(qwen36_eval_path)

    baseline_metrics = _extract_baseline_metrics(qwen4_wave, qwen36_eval)

    manifest: dict[str, Any] = {
        "spec": "docs/specs/engram_moe_v5.md",
        "hypotheses": ["H24", "H25", "H26"],
        "epsilon": float(args.epsilon),
        "expert_grid": expert_grid,
        "steps": steps,
        "dry_run": bool(args.dry_run),
        "resume": bool(args.resume),
        "baseline_sources": {
            "qwen4_wave_summary": {
                "path": str(qwen4_wave_path),
                "found": qwen4_wave is not None,
            },
            "qwen36_eval_summary": {
                "path": str(qwen36_eval_path),
                "found": qwen36_eval is not None,
            },
        },
        "baseline_metrics": baseline_metrics,
        "artifacts": {
            "qwen4_knee": None,
            "qwen36_knee": None,
            "alpha_mtp": None,
            "delta_bpb_32k": None,
            "epsilon_3_gib": None,
        },
        "status": "dry_run_ready" if args.dry_run else "awaiting_gpu",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "study_manifest.json"

    if not args.dry_run:
        from sml.evals.engram_v5_gpu import run_engram_v5_gpu_pipeline

        pipeline_summary = run_engram_v5_gpu_pipeline(
            output_dir=output_dir,
            steps=steps,
            expert_grid=expert_grid,
            epsilon=float(args.epsilon),
            work_root=args.work_root,
            gguf_root=args.gguf_root,
            llama_dir=args.llama_dir,
            kd_steps=int(args.kd_steps),
            limit=int(args.limit),
            smoke=bool(args.smoke),
            resume=bool(args.resume),
            mint_12b=bool(args.mint_12b),
            baseline_metrics=baseline_metrics,
            qwen36_eval=qwen36_eval,
            qwen36_bf16_dir=args.qwen36_bf16_dir,
            gemma4_bf16_dir=args.gemma4_bf16_dir,
            unsanitized_compact_gguf=args.unsanitized_compact_gguf,
        )
        summary_path = output_dir / "summary.json"
        summary_path.write_text(
            json.dumps(pipeline_summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        manifest["status"] = "completed"
        manifest["artifacts"] = {
            **manifest["artifacts"],
            **(pipeline_summary.get("artifacts") or {}),
        }
        manifest["verdict"] = pipeline_summary.get("verdict")
        manifest["summary_path"] = str(summary_path)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": manifest["status"],
                    "manifest": str(manifest_path),
                    "summary": str(summary_path),
                    "verdict": manifest["verdict"],
                },
                sort_keys=True,
            )
        )
        return 0

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary = {
        "status": manifest["status"],
        "manifest": str(manifest_path),
        "expert_grid": expert_grid,
        "steps": steps,
        "epsilon": float(args.epsilon),
        "baseline_metrics": baseline_metrics,
        "dry_run": bool(args.dry_run),
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
