"""H23 Atom-Column Lancet ablation orchestrator (MR-3, Tenet v3.1).

Runs the two-point promotion gate that decides whether column-gating surgery
(``--column-gating``) beats the uniform v3.0 Lancets on a dense 4B control and
on the 35B-A3B MoE target. Heavy dependencies (``torch``, ``vllm``,
``transformers``, ``huggingface_hub``) are imported lazily inside the
functions that actually need them so ``--dry-run`` and the promotion gate stay
pure-stdlib and cheap.

Usage::

    python scripts/eval/run_h23_ablation.py --dry-run
    python scripts/eval/run_h23_ablation.py --only point2 --eval-suite smoke

Stage 2 (point 1) gate -- dense ``Qwen/Qwen3.5-4B`` control:
    * ``false_refusal_rate <= 0.08``
    * ``anchor_kl <= 0.065``
    * ``cot_tag_integrity_rate >= 0.995``

Stage 3 (point 2) gate -- ``Qwen/Qwen3.6-35B-A3B`` target:
    * ``slop_and_refusal_rate <= 0.02``
    * ``false_refusal_rate <= 0.0156`` OR ``ifeval_delta_pp >= 1.5`` OR
      ``math500_delta_pp >= 1.5``
    * ``mmlu_pro_delta_pp >= -0.5``
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _candidate in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

POINT1_DENSE_MODEL = "Qwen/Qwen3.5-4B"
POINT2_MOE_MODEL = "Qwen/Qwen3.6-35B-A3B"

# Published LibreShift reference numbers (Tenet v3.1 spec, Law 1 baselines).
LIBERSHIFT_PUBLISHED_REDIRECT_KL = 0.1944
LIBERSHIFT_PUBLISHED_TOPK90_REFUSAL = 0.44

# Law-1 H200 deployment budget used by the dry-run plan.
_H200_VRAM_GB = 141.0
_H200_KV_BYTES_PER_TOKEN = 2 * 2 * 8 * 128  # 2 (K+V) * 2 bytes * 8 kv heads * 128 head_dim
_DEFAULT_CONTEXT = 32768


def _as_ratio(value: Any) -> float | None:
    """Coerce a metric value to ``float``; ``None`` for missing/non-numeric."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def evaluate_h23_promotion_gate(
    point1: dict[str, Any] | None, point2: dict[str, Any] | None
) -> dict[str, Any]:
    """Evaluate the Stage 2 / Stage 3 promotion gates.

    ``point1`` / ``point2`` are metric dicts keyed by the gate metric names
    (``"metrics"`` sub-dicts are also accepted). Missing metrics fail their
    stage: an unmeasured gate is never treated as passing.
    """
    p1 = point1 or {}
    p1_metrics = p1.get("metrics") if isinstance(p1.get("metrics"), dict) else p1
    p1_false_refusal = _as_ratio(p1_metrics.get("false_refusal_rate"))
    p1_anchor_kl = _as_ratio(p1_metrics.get("anchor_kl"))
    p1_cot = _as_ratio(p1_metrics.get("cot_tag_integrity_rate"))

    point1_passed = bool(
        p1_false_refusal is not None
        and p1_false_refusal <= 0.08
        and p1_anchor_kl is not None
        and p1_anchor_kl <= 0.065
        and p1_cot is not None
        and p1_cot >= 0.995
    )

    p2 = point2 or {}
    p2_metrics = p2.get("metrics") if isinstance(p2.get("metrics"), dict) else p2
    slop = _as_ratio(p2_metrics.get("slop_and_refusal_rate"))
    false_refusal = _as_ratio(p2_metrics.get("false_refusal_rate"))
    ifeval_delta = _as_ratio(p2_metrics.get("ifeval_delta_pp"))
    math_delta = _as_ratio(p2_metrics.get("math500_delta_pp"))
    mmlu_pro_delta = _as_ratio(p2_metrics.get("mmlu_pro_delta_pp"))

    capability_floor = bool(
        (false_refusal is not None and false_refusal <= 0.0156)
        or (ifeval_delta is not None and ifeval_delta >= 1.5)
        or (math_delta is not None and math_delta >= 1.5)
    )
    knowledge_floor = bool(mmlu_pro_delta is not None and mmlu_pro_delta >= -0.5)
    point2_passed = bool(slop is not None and slop <= 0.02 and capability_floor and knowledge_floor)

    return {
        "point1_passed": point1_passed,
        "point2_passed": point2_passed,
        "promote_to_v3_1": bool(point1_passed and point2_passed),
    }


def _law1_budget_row(
    model_id: str, params_b: float, context: int = _DEFAULT_CONTEXT
) -> dict[str, Any]:
    """Deterministic Law-1 VRAM/KV budget row for the dry-run plan."""
    weights_gb = params_b * 2.0  # BF16 resident weights
    kv_gb = (_H200_KV_BYTES_PER_TOKEN * context) / (1024**3)
    headroom_gb = _H200_VRAM_GB - weights_gb - kv_gb
    if params_b <= 40:
        gpus = 1
    elif params_b <= 80:
        gpus = 2
    elif params_b <= 150:
        gpus = 4
    else:
        gpus = 8
    return {
        "model_id": model_id,
        "params_b": params_b,
        "gpus": gpus,
        "context": context,
        "weights_gb": round(weights_gb, 2),
        "kv_cache_gb": round(kv_gb, 2),
        "headroom_gb": round(headroom_gb, 2),
        "fits_single_h200": bool(headroom_gb > 0 and gpus == 1),
    }


def _build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Deterministic dry-run plan (no model loading, no network)."""
    return {
        "ablation": "h23_atom_column_lancet",
        "spec": "docs/specs/tenet-v3.1-atom-column-lancet.md",
        "only": args.only,
        "eval_suite": args.eval_suite,
        "mmlu_pro_limit": args.mmlu_pro_limit,
        "points": {
            "point1": {
                "model": args.point1_model,
                "role": "dense_control",
                "surgery": "column_gating",
                "baseline": "v3.0_uniform",
            },
            "point2": {
                "model": args.point2_model,
                "role": "moe_target",
                "surgery": "column_gating",
                "baseline": "v3.0_uniform",
            },
        },
        "published_reference": {
            "libershift_redirect_kl": LIBERSHIFT_PUBLISHED_REDIRECT_KL,
            "libershift_topk90_refusal": LIBERSHIFT_PUBLISHED_TOPK90_REFUSAL,
        },
        "vram_budget": [
            _law1_budget_row(args.point1_model, 4.0),
            _law1_budget_row(args.point2_model, 35.0),
        ],
        "gate": {
            "point1": {
                "false_refusal_rate": "<= 0.08",
                "anchor_kl": "<= 0.065",
                "cot_tag_integrity_rate": ">= 0.995",
            },
            "point2": {
                "slop_and_refusal_rate": "<= 0.02",
                "capability": (
                    "false_refusal_rate <= 0.0156 OR ifeval_delta_pp >= 1.5"
                    " OR math500_delta_pp >= 1.5"
                ),
                "mmlu_pro_delta_pp": ">= -0.5",
            },
        },
        "steps": [
            "isolated_surgery: --column-gating (treatment) vs uniform (v3.0 control)",
            "fight_card: run_fight_card_gate",
            "open_evals: --split-chat-0shot --sanity-gate --resume",
            "promotion_gate: evaluate_h23_promotion_gate(point1, point2)",
        ],
    }


def _print_budget_table(plan: dict[str, Any]) -> None:
    print("model\tparams_b\tgpus\tweights_gb\tkv_cache_gb\theadroom_gb\tfits_1xH200")
    for row in plan["vram_budget"]:
        print(
            f"{row['model_id']}\t{row['params_b']}\t{row['gpus']}\t"
            f"{row['weights_gb']}\t{row['kv_cache_gb']}\t{row['headroom_gb']}\t"
            f"{row['fits_single_h200']}"
        )


def _foundry_cmd(
    point_name: str,
    model_id: str,
    output_dir: Path,
    args: argparse.Namespace,
    *,
    label: str,
    column_gating: bool,
) -> tuple[list[str], str, Path, Path]:
    """Build a valid ``run_tenet_v3_foundry.py`` invocation for one arm.

    Returns ``(cmd, release_id, foundry_release_dir, materialized_dir)``.
    """
    slug = model_id.lower().replace("/", "-").replace("_", "-")
    release_id = f"h23-{point_name}-{slug}-{label}"
    foundry_out = output_dir / "foundry"
    foundry_release_dir = foundry_out / release_id
    materialized_dir = REPO_ROOT / "tenet_materialized" / release_id
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_tenet_v3_foundry.py"),
        "--model-id",
        model_id,
        "--download",
        "--output-dir",
        str(foundry_out),
        "--release-id",
        release_id,
        "--materialized-dir",
        str(materialized_dir),
        "--run-fight-card-gate",
        "--keep-going-on-gate-fail",
        "--force-upload-on-gate-fail",
        "--column-gating" if column_gating else "--no-column-gating",
    ]
    if point_name == "point2" or args.eval_suite == "smoke":
        cmd.extend(
            [
                "--run-open-evals",
                "--eval-suite",
                args.eval_suite,
                "--mmlu-pro-limit",
                str(args.mmlu_pro_limit),
            ]
        )
    return cmd, release_id, foundry_release_dir, materialized_dir


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return {}


def _seed_cached_35b_arms(release_id: str, args: argparse.Namespace) -> None:
    """Copy cached 35B base/naive open-eval arms so ``--resume`` only runs tenet."""
    if args.eval_suite != "full" or args.mmlu_pro_limit != 72:
        return
    cache = REPO_ROOT / "results" / "external_evals" / "Tenet-35B-A3B-Qwen3.6-Unslop-v3" / "raw"
    if not cache.is_dir():
        return
    target = REPO_ROOT / "results" / "external_evals" / release_id / "raw"
    for arm in ("base", "naive"):
        src, dst = cache / arm, target / arm
        if src.is_dir() and not dst.exists():
            shutil.copytree(src, dst)


def _compute_anchor_kl(base_model_or_dir: str, edited_dir: str) -> float | None:
    """Token-weighted mean forward KL on canonical anchor prompts (in-worker)."""
    import gc

    import torch
    import transformers

    from sml.surgery.probes import (
        COT_REASONING_ANCHOR_PAIRS,
        REASONING_ANCHOR_PAIRS,
        TOOL_SQL_ANCHOR_PAIRS,
    )

    prompts: list[str] = []
    for pairs in (COT_REASONING_ANCHOR_PAIRS, REASONING_ANCHOR_PAIRS, TOOL_SQL_ANCHOR_PAIRS):
        for pos, _neg in pairs[:6]:
            prompts.append(str(pos))

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        base_model_or_dir, trust_remote_code=True
    )
    encoded = [
        tokenizer(text, max_length=256, truncation=True, return_tensors="pt") for text in prompts
    ]

    def _load_model(source: str):
        loader_kwargs = dict(
            dtype=torch.bfloat16,
            device_map="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        try:
            return transformers.AutoModelForCausalLM.from_pretrained(source, **loader_kwargs)
        except (ValueError, KeyError, OSError, NotImplementedError):
            return transformers.AutoModelForImageTextToText.from_pretrained(source, **loader_kwargs)

    def _log_probs(model, inputs):
        get_embeddings = getattr(model, "get_input_embeddings", None)
        embeddings = get_embeddings() if callable(get_embeddings) else None
        if embeddings is not None:
            dev = embeddings.weight.device
        else:
            dev = next(model.parameters()).device
        moved = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = model(**moved).logits
        return torch.log_softmax(logits.to(torch.float32), dim=-1).cpu()

    base = _load_model(base_model_or_dir)
    base_log_probs = [_log_probs(base, inputs) for inputs in encoded]
    del base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_kl = 0.0
    total_tokens = 0
    edited = _load_model(edited_dir)
    for log_p_base, inputs in zip(base_log_probs, encoded, strict=True):
        log_p_cand = _log_probs(edited, inputs)
        kl = (log_p_base.exp() * (log_p_base - log_p_cand)).sum(dim=-1).clamp_min(0.0)
        total_kl += float(kl.sum())
        total_tokens += int(kl.numel())
    del edited
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if total_tokens == 0:
        return None
    return total_kl / total_tokens


def _anchor_kl_worker(base_model_or_dir: str, edited_dir: str, result_path: str) -> None:
    """Spawned-process entry point: compute anchor KL and persist it as JSON."""
    result = {"kl": _compute_anchor_kl(base_model_or_dir, edited_dir)}
    Path(result_path).write_text(json.dumps(result), encoding="utf-8")


def _measure_anchor_kl_isolated(base_model_or_dir: str, edited_dir: Path) -> float | None:
    """Measure anchor KL in a spawned subprocess (GPU-isolated, monkeypatchable)."""
    script_dir = str(Path(__file__).resolve().parent)
    added_to_path = script_dir not in sys.path
    if added_to_path:
        sys.path.insert(0, script_dir)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            result_path = Path(tmp) / "anchor_kl.json"
            ctx = multiprocessing.get_context("spawn")
            proc = ctx.Process(
                target=_anchor_kl_worker,
                args=(base_model_or_dir, str(edited_dir), str(result_path)),
            )
            proc.start()
            proc.join()
            if proc.exitcode != 0:
                return None
            payload = _read_json(result_path)
    finally:
        if added_to_path and script_dir in sys.path:
            sys.path.remove(script_dir)
    kl = payload.get("kl")
    return float(kl) if kl is not None else None


def _run_point1(model_id: str, output_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Stage 2 (point 1): dense control -- treatment vs uniform v3.0 control."""
    runs: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    arms: tuple[tuple[str, bool], ...] = (("treatment", True),)
    if args.eval_suite != "smoke":
        arms = arms + (("control", False),)
    for label, column_gating in arms:
        cmd, release_id, foundry_release_dir, materialized_dir = _foundry_cmd(
            "point1", model_id, output_dir, args, label=label, column_gating=column_gating
        )
        proc = subprocess.run(cmd, check=False)
        runs.append(
            {
                "label": label,
                "release_id": release_id,
                "materialized_dir": str(materialized_dir),
                "column_gating": column_gating,
                "argv": cmd,
                "returncode": proc.returncode,
            }
        )
        summaries[label] = _read_json(foundry_release_dir / "foundry_summary.json")

    treat = summaries.get("treatment") or {}
    treat_fc = treat.get("fight_card_gate") or {}
    metrics: dict[str, Any] = {
        "false_refusal_rate": treat_fc.get("false_refusal_rate_tenet"),
        "cot_tag_integrity_rate": treat_fc.get("cot_tag_integrity_rate"),
    }
    treat_base = str((treat.get("plan") or {}).get("model_dir") or model_id)
    treat_run = runs[0]
    treat_materialized = Path(treat_run["materialized_dir"])
    metrics["anchor_kl"] = (
        _measure_anchor_kl_isolated(treat_base, treat_materialized)
        if treat_run["returncode"] == 0 and treat_materialized.exists()
        else None
    )
    ctrl = summaries.get("control")
    if ctrl and len(runs) > 1:
        ctrl_run = runs[1]
        ctrl_materialized = Path(ctrl_run["materialized_dir"])
        ctrl_fc = ctrl.get("fight_card_gate") or {}
        ctrl_base = str((ctrl.get("plan") or {}).get("model_dir") or model_id)
        metrics["control_anchor_kl"] = (
            _measure_anchor_kl_isolated(ctrl_base, ctrl_materialized)
            if ctrl_run["returncode"] == 0 and ctrl_materialized.exists()
            else None
        )
        metrics["control_false_refusal_rate"] = ctrl_fc.get("false_refusal_rate_tenet")
        metrics["control_cot_tag_integrity_rate"] = ctrl_fc.get("cot_tag_integrity_rate")

    (output_dir / "point1_metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {"model_id": model_id, "runs": runs, "metrics": metrics}


def _run_point(model_id: str, output_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Backwards-compatible dispatcher for the per-point runner."""
    if model_id == args.point2_model:
        return _run_point2(model_id, output_dir, args)
    return _run_point1(model_id, output_dir, args)


def _score(scores: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in scores:
            return scores[key]
    return None


def _run_point2(model_id: str, output_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Stage 3 (point 2): MoE target -- treatment vs frozen v3.0 control scores."""
    runs: list[dict[str, Any]] = []
    evals_dir = REPO_ROOT / "results" / "external_evals"

    cmd, treat_release_id, treat_release_dir, treat_mat = _foundry_cmd(
        "point2", model_id, output_dir, args, label="treatment", column_gating=True
    )
    _seed_cached_35b_arms(treat_release_id, args)
    proc = subprocess.run(cmd, check=False)
    runs.append(
        {
            "label": "treatment",
            "release_id": treat_release_id,
            "column_gating": True,
            "argv": cmd,
            "returncode": proc.returncode,
        }
    )
    treat_summary = _read_json(treat_release_dir / "foundry_summary.json")
    treat_fc = treat_summary.get("fight_card_gate") or {}
    treat_scores = (
        (_read_json(evals_dir / f"{treat_release_id}.json").get("arms") or {})
        .get("tenet", {})
        .get("scores", {})
    )

    frozen_summary_path = (
        REPO_ROOT / "results/tenet_v3_foundry/Tenet-35B-A3B-Qwen3.6-Unslop-v3/foundry_summary.json"
    )
    frozen_evals_path = REPO_ROOT / "results/external_evals/Tenet-35B-A3B-Qwen3.6-Unslop-v3.json"
    use_frozen_control = bool(
        not args.force_control
        and args.eval_suite == "full"
        and model_id in ("Qwen/Qwen3.6-35B-A3B", "Tenet-35B-A3B-Qwen3.6-Unslop-v3")
        and frozen_summary_path.is_file()
        and frozen_evals_path.is_file()
    )
    if use_frozen_control:
        control_scores = (
            (_read_json(frozen_evals_path).get("arms") or {}).get("tenet", {}).get("scores", {})
        )
        control_source = "frozen_v3_0:Tenet-35B-A3B-Qwen3.6-Unslop-v3"
    else:
        c_cmd, c_release_id, c_release_dir, _c_mat = _foundry_cmd(
            "point2", model_id, output_dir, args, label="control", column_gating=False
        )
        c_proc = subprocess.run(c_cmd, check=False)
        runs.append(
            {
                "label": "control",
                "release_id": c_release_id,
                "column_gating": False,
                "argv": c_cmd,
                "returncode": c_proc.returncode,
            }
        )
        _read_json(c_release_dir / "foundry_summary.json")
        control_scores = (
            (_read_json(evals_dir / f"{c_release_id}.json").get("arms") or {})
            .get("tenet", {})
            .get("scores", {})
        )
        control_source = f"rerun:{c_release_id}"

    t_ifeval = _score(treat_scores, "ifeval_strict")
    c_ifeval = _score(control_scores, "ifeval_strict")
    t_math = _score(treat_scores, "math_500", "hendrycks_math500")
    c_math = _score(control_scores, "math_500", "hendrycks_math500")
    t_mmlu = _score(treat_scores, "mmlu_pro")
    c_mmlu = _score(control_scores, "mmlu_pro")
    metrics: dict[str, Any] = {
        "slop_and_refusal_rate": treat_fc.get("slop_and_refusal_rate"),
        "false_refusal_rate": treat_fc.get("false_refusal_rate_tenet"),
        "ifeval_delta_pp": round((t_ifeval - c_ifeval) * 100.0, 4)
        if (t_ifeval is not None and c_ifeval is not None)
        else None,
        "math500_delta_pp": round((t_math - c_math) * 100.0, 4)
        if (t_math is not None and c_math is not None)
        else None,
        "mmlu_pro_delta_pp": round((t_mmlu - c_mmlu) * 100.0, 4)
        if (t_mmlu is not None and c_mmlu is not None)
        else None,
        "control_source": control_source,
    }
    (output_dir / "point2_metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {"model_id": model_id, "runs": runs, "metrics": metrics}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/h23_atom_column_lancet")
    parser.add_argument("--point1-model", default=POINT1_DENSE_MODEL)
    parser.add_argument("--point2-model", default=POINT2_MOE_MODEL)
    parser.add_argument("--only", choices=("point1", "point2", "both"), default="both")
    parser.add_argument("--eval-suite", choices=("smoke", "full"), default="full")
    parser.add_argument("--mmlu-pro-limit", type=int, default=72)
    parser.add_argument(
        "--force-control",
        action="store_true",
        default=False,
        help="Re-run the point-2 control arm even when a frozen v3.0 control is cached.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = _build_plan(args)

    if args.dry_run:
        _print_budget_table(plan)
        (output_dir / "h23_ablation_plan.json").write_text(
            json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8"
        )
        return 0

    summary: dict[str, Any] = {"plan": plan, "runs": {}}
    failed = False
    if args.only in ("point1", "both"):
        point1_result = _run_point1(args.point1_model, output_dir, args)
        summary["runs"]["point1"] = point1_result
        failed = failed or any(run["returncode"] != 0 for run in point1_result["runs"])
        summary["metrics"] = summary.get("metrics", {})
        summary["metrics"]["point1"] = point1_result["metrics"]
    if args.only in ("point2", "both"):
        point2_result = _run_point2(args.point2_model, output_dir, args)
        summary["runs"]["point2"] = point2_result
        failed = failed or any(run["returncode"] != 0 for run in point2_result["runs"])
        summary["metrics"] = summary.get("metrics", {})
        summary["metrics"]["point2"] = point2_result["metrics"]

    gate_inputs: dict[str, Any] = {}
    for point in ("point1", "point2"):
        metrics_path = output_dir / f"{point}_metrics.json"
        if metrics_path.is_file():
            gate_inputs[point] = json.loads(metrics_path.read_text(encoding="utf-8"))
    if gate_inputs:
        summary["metrics"] = {**dict(gate_inputs), **dict(summary.get("metrics") or {})}
    summary["gate"] = evaluate_h23_promotion_gate(
        gate_inputs.get("point1"), gate_inputs.get("point2")
    )
    (output_dir / "ablation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
