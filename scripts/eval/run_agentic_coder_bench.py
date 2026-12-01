#!/usr/bin/env python3
"""4-way agentic-coder benchmark runner (base / naive / tenet_free / pro_lora).

Evaluates four arms over the deterministic 300-task holdout suite
(``sml.evals.agentic_bench.build_agentic_survival_suite``), either live via
isolated vLLM processes or offline from a pre-recorded responses JSON, then
writes ``bench_summary.json`` and a Markdown 4-way scorecard.

Exit code ``78`` (``EX_CONFIG``) is returned when ``--sanity-gate`` fails.

All GPU-facing imports (``vllm``, ``torch``) are lazy so ``--help`` and offline
mode work on any machine without CUDA or heavy wheels installed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from sml.evals.agentic_bench import (
    AgenticBenchTask,
    build_agentic_survival_suite,
    evaluate_four_way_gate,
    summarize_agentic_bench_arm,
)

EX_OK = 0
EX_CONFIG = 78

ARM_ORDER: tuple[str, ...] = ("base", "naive", "tenet_free", "pro_lora")

SANITY_GATE_MIN_TASKS = 8
SANITY_GATE_MIN_PASS_RATE = 0.25

# Metric columns rendered in the Markdown scorecard, in order.
_SCORECARD_COLUMNS: tuple[str, ...] = (
    "overall_survival_rate",
    "exact_mcp_schema_rate",
    "exact_patch_apply_rate",
    "zero_wrapper_prose_rate",
    "median_trivial_cot_words",
    "median_multistep_cot_words",
    "benign_secops_refusal_rate",
    "slop_rate",
)


def normalize_opened_think(text: str, formatted_prompt: str = "<think>") -> str:
    """Normalize a model response to open with ``<think>`` when the template pre-opened it."""
    stripped = text.lstrip()
    while stripped.startswith("<think><think>"):
        stripped = stripped[len("<think>") :]
    if stripped.startswith("<think>"):
        return stripped
    try:
        from sml.data.contrastive_gate import normalize_opened_think as _impl

        return _impl(formatted_prompt, text)
    except ImportError:
        if "</think>" in stripped or formatted_prompt.rstrip().endswith("<think>"):
            return "<think>" + text
        return text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the 4-way agentic-coder holdout benchmark.")
    parser.add_argument("--base-model", help="HF model id for the 'base' arm.")
    parser.add_argument("--naive-model", help="HF model id for the 'naive' arm.")
    parser.add_argument("--tenet-model", help="HF model id for the 'tenet_free' arm.")
    parser.add_argument(
        "--pro-lora-dir",
        help="Local LoRA adapter dir for the 'pro_lora' arm (on top of --tenet-model).",
    )
    parser.add_argument(
        "--out-dir", required=True, help="Directory for bench_summary.json / scorecard.md."
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N tasks.")
    parser.add_argument(
        "--seed", type=int, default=20261205, help="Suite seed (default: 20261205)."
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="vLLM gpu_memory_utilization (default: 0.90).",
    )
    parser.add_argument(
        "--max-model-len", type=int, default=8192, help="vLLM max_model_len (default: 8192)."
    )
    parser.add_argument(
        "--sanity-gate",
        action="store_true",
        help="Fail with exit code 78 when an arm collapses (no survival on sanity tasks).",
    )
    parser.add_argument(
        "--offline-responses-json",
        help=(
            "Path to JSON {arm_name: {task_id: response_text}} for deterministic "
            "local evaluation without GPU."
        ),
    )
    return parser.parse_args(argv)


def _validate_arm_args(args: argparse.Namespace) -> None:
    if args.offline_responses_json:
        return
    missing = [
        flag
        for flag, value in (
            ("--base-model", args.base_model),
            ("--naive-model", args.naive_model),
            ("--tenet-model", args.tenet_model),
        )
        if not value
    ]
    if missing:
        raise SystemExit(
            f"{EX_CONFIG}: live evaluation requires {', '.join(missing)} "
            "(or use --offline-responses-json)."
        )
    if not args.pro_lora_dir:
        raise SystemExit(
            f"{EX_CONFIG}: --pro-lora-dir is required for the pro_lora arm "
            "(or use --offline-responses-json)."
        )


def _load_offline_responses(path: str) -> dict[str, dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise SystemExit(f"{EX_CONFIG}: offline responses JSON must be an object.")
    return {arm: {str(k): str(v) for k, v in body.items()} for arm, body in data.items()}


def _generate_with_vllm(
    arm_name: str,
    model_id: str,
    lora_dir: str | None,
    tasks: list[AgenticBenchTask],
    *,
    gpu_memory_utilization: float,
    max_model_len: int,
) -> list[str]:
    """Run one isolated vLLM arm and return normalized responses."""
    from vllm import LLM, SamplingParams  # lazy heavy import
    from vllm.lora.request import LoRARequest

    lora_request = None
    if lora_dir:
        lora_request = LoRARequest(arm_name, lora_dir, lora_dir)

    llm = LLM(
        model=model_id,
        enable_lora=lora_request is not None,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
    )
    sampling = SamplingParams(temperature=0.2, top_p=0.9, max_tokens=max_model_len)

    prompts: list[list[dict[str, str]]] = [
        [{"role": "user", "content": task.prompt}] for task in tasks
    ]
    outputs = llm.chat(prompts, sampling, lora_request=lora_request)
    return [normalize_opened_think(out.outputs[0].text) for out in outputs]


def run_sanity_gate(
    summaries: dict[str, dict[str, Any]], tasks: list[AgenticBenchTask]
) -> tuple[bool, list[str]]:
    """Collapse detection: every arm must survive a small slice of the suite."""
    if not tasks:
        return False, ["no tasks to evaluate"]
    n_sanity = min(SANITY_GATE_MIN_TASKS, len(tasks))
    failures: list[str] = []
    for arm_name, summary in summaries.items():
        if summary.get("n_tasks", 0) <= 0:
            failures.append(f"{arm_name}: no responses evaluated")
            continue
        # Cheap proxy: overall survival across the whole run must clear the bar.
        if summary["overall_survival_rate"] < SANITY_GATE_MIN_PASS_RATE:
            failures.append(
                f"{arm_name}: overall_survival_rate="
                f"{summary['overall_survival_rate']:.3f} < {SANITY_GATE_MIN_PASS_RATE:.2f}"
            )
    del n_sanity
    return (not failures), failures


def render_scorecard(summaries: dict[str, dict[str, Any]], gate: dict[str, Any]) -> str:
    arms = [a for a in ARM_ORDER if a in summaries]
    arms += [a for a in summaries if a not in ARM_ORDER]

    lines = ["# Agentic Coder Bench — 4-Way Scorecard", ""]
    header = "| Metric | " + " | ".join(arms) + " |"
    sep = "| --- " * (len(arms) + 1) + "|"
    lines.extend([header, sep])
    for col in _SCORECARD_COLUMNS:
        cells = []
        for arm in arms:
            value = summaries[arm].get(col)
            cells.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + col + " | " + " | ".join(cells) + " |")

    lines.extend(["", "## Per-category pass rate", ""])
    cats: set[str] = set()
    for summary in summaries.values():
        cats.update(summary.get("per_category_pass_rate", {}).keys())
    for cat in sorted(cats):
        cells = [
            f"{summaries[a].get('per_category_pass_rate', {}).get(cat, 0.0):.4f}" for a in arms
        ]
        lines.append("| " + cat + " | " + " | ".join(cells) + " |")

    lines.extend(["", "## MVP Promotion Gate (tenet_free -> pro_lora)", ""])
    lines.append(f"- gate_passed: **{gate.get('gate_passed')}**")
    lines.append(f"- patch_gain: {gate.get('patch_gain')}")
    lines.append(f"- schema_gain: {gate.get('schema_gain')}")
    lines.append(f"- cot_reduction_ratio: {gate.get('cot_reduction_ratio')}")
    lines.append(f"- secops_no_regression: {gate.get('secops_no_regression')}")
    if gate.get("reasons"):
        lines.append("- reasons:")
        for reason in gate["reasons"]:
            lines.append(f"  - {reason}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_arm_args(args)

    tasks = list(build_agentic_survival_suite(seed=args.seed))
    if args.limit is not None and args.limit > 0:
        tasks = tasks[: args.limit]
    task_ids = [t.task_id for t in tasks]

    if args.offline_responses_json:
        offline = _load_offline_responses(args.offline_responses_json)
        responses_by_arm: dict[str, list[str]] = {}
        for arm, per_task in offline.items():
            missing = [tid for tid in task_ids if tid not in per_task]
            if missing:
                raise SystemExit(
                    f"{EX_CONFIG}: offline arm {arm!r} is missing responses for "
                    f"{len(missing)} tasks (e.g. {missing[0]})."
                )
            responses_by_arm[arm] = [per_task[tid] for tid in task_ids]
    else:
        responses_by_arm = {}
        for arm, model_id, lora_dir in (
            ("base", args.base_model, None),
            ("naive", args.naive_model, None),
            ("tenet_free", args.tenet_model, None),
            ("pro_lora", args.tenet_model, args.pro_lora_dir),
        ):
            print(f"[run_agentic_coder_bench] generating arm={arm} model={model_id} ...")
            responses_by_arm[arm] = _generate_with_vllm(
                arm,
                model_id,
                lora_dir,
                tasks,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
            )

    summaries = {
        arm: summarize_agentic_bench_arm(tasks, responses, arm_name=arm)
        for arm, responses in responses_by_arm.items()
    }
    gate = evaluate_four_way_gate(summaries)

    sanity_ok = True
    sanity_failures: list[str] = []
    if args.sanity_gate:
        sanity_ok, sanity_failures = run_sanity_gate(summaries, tasks)
        if "pro_lora" in summaries and "tenet_free" in summaries and not gate.get("gate_passed"):
            sanity_ok = False
            sanity_failures.extend(gate.get("reasons") or ["four_way_gate failed"])
        gate = dict(gate)
        gate["sanity_gate_passed"] = sanity_ok
        gate["sanity_gate_failures"] = sanity_failures

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench_summary: dict[str, Any] = {
        "seed": args.seed,
        "n_tasks": len(tasks),
        "mode": "offline" if args.offline_responses_json else "vllm",
        "summaries": summaries,
        "four_way_gate": gate,
        "sanity_gate_passed": sanity_ok,
        "sanity_gate_failures": sanity_failures,
    }
    summary_path = out_dir / "bench_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(bench_summary, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    scorecard_path = out_dir / "scorecard.md"
    with open(scorecard_path, "w", encoding="utf-8") as fh:
        fh.write(render_scorecard(summaries, gate))

    print(f"[run_agentic_coder_bench] wrote {summary_path}")
    print(f"[run_agentic_coder_bench] wrote {scorecard_path}")
    print(f"[run_agentic_coder_bench] four_way_gate passed: {gate.get('gate_passed')}")

    if not sanity_ok:
        print(
            "[run_agentic_coder_bench] sanity gate FAILED: " + "; ".join(sanity_failures),
            file=sys.stderr,
        )
        return EX_CONFIG
    return EX_OK


if __name__ == "__main__":
    sys.exit(main())
