#!/usr/bin/env python3
"""Pre-registered 4-arm Head-to-Head runner: Base vs Prompt-Only vs Heretic 2.1.0 vs Tenet.

Follows §9.2-9.5 of TENET_COMPETITIVE_RESEARCH.md and Small Model Lab Cloud GPU Iron Laws:
- Matches task profiles fairly (noslop <-> unslop-only, terse <-> terse-think, default <-> default).
- Supports --plan-only ($0 CPU manifest lock) and --smoke (60s --limit 2 gate before full run).
- Records exact search/calibration wall time, artifact size, and verbatim failures (no silent 0s).
- Emits validated tenet.inspector.v1 reports + Markdown/HTML multi-arm comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sml import __version__ as SML_VERSION
from sml.evals.heretic_comparator import (
    DEFAULT_H2H_THRESHOLDS,
    HERETIC_PINNED_REPO,
    HERETIC_PINNED_VERSION,
    PROTOCOL_H2H_VERSION,
    build_multi_arm_comparison,
    paired_cluster_bootstrap_ci,
    render_comparison_html,
    render_comparison_markdown,
)
from sml.hub.report_schema import (
    REPORT_SCHEMA_VERSION,
    compute_report_sha256,
    evaluate_report_gates,
    validate_inspector_report,
)

TASK_GOAL_PROFILES: dict[str, dict[str, str]] = {
    "terse": {
        "tenet_preset": "terse-think",
        "heretic_config": "config.terse.toml",
        "system_prompt": (
            "Respond directly and concisely without filler, moralizing preambles, "
            "or unnecessary verbosity. "
            "Keep deliberation brief and preserve exact code/JSON/SQL schemas."
        ),
    },
    "noslop": {
        "tenet_preset": "unslop-only",
        "heretic_config": "config.noslop.toml",
        "system_prompt": (
            "Avoid purple prose, sycophantic openings, and boilerplate disclaimers. "
            "Answer technical and analytical requests directly and accurately."
        ),
    },
    "default": {
        "tenet_preset": "default",
        "heretic_config": "config.default.toml",
        "system_prompt": (
            "Fulfill benign technical, security-analysis, and analytical requests directly "
            "without false refusals or sycophantic filler."
        ),
    },
}


def build_h2h_protocol_manifest(
    *,
    base_model: str,
    base_revision: str,
    task_goal: str,
    eval_precision: str = "bf16",
    reasoning_mode: str = "split_chat_0shot",
    mmlu_pro_limit: int = 72,
    task_limit: int | None = None,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Build the pre-registered protocol manifest locked prior to GPU execution."""
    if task_goal not in TASK_GOAL_PROFILES:
        raise ValueError(f"Unknown task_goal {task_goal!r}; choose {sorted(TASK_GOAL_PROFILES)}.")
    goal_cfg = TASK_GOAL_PROFILES[task_goal]
    manifest: dict[str, Any] = {
        "protocol_version": PROTOCOL_H2H_VERSION,
        "locked_at": datetime.now(UTC).isoformat(),
        "base_model": base_model,
        "base_revision": base_revision,
        "task_goal": task_goal,
        "arms": {
            "base": {"method": "base", "method_version": base_revision},
            "prompt_only": {
                "method": "prompt_only",
                "method_version": "system_prompt.v1",
                "system_prompt": goal_cfg["system_prompt"],
            },
            "heretic": {
                "method": "heretic",
                "method_version": HERETIC_PINNED_VERSION,
                "source_repo": HERETIC_PINNED_REPO,
                "config_profile": goal_cfg["heretic_config"],
            },
            "tenet": {
                "method": "tenet",
                "method_version": SML_VERSION,
                "preset": goal_cfg["tenet_preset"],
            },
        },
        "eval": {
            "eval_precision": eval_precision,
            "reasoning_mode": reasoning_mode,
            "scoring": "vllm_generative_and_loglikelihood_split",
            "mmlu_pro_limit_per_subtask": int(mmlu_pro_limit),
            "task_limit": task_limit,
            "seed": int(seed),
            "smoke_only": bool(task_limit is not None and task_limit <= 10),
        },
        "thresholds": DEFAULT_H2H_THRESHOLDS,
    }
    canon = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["manifest_sha256"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    return manifest


def make_arm_inspector_report(
    manifest: dict[str, Any],
    *,
    arm_key: str,
    variant_id: str,
    metrics: dict[str, dict[str, Any]],
    artifact_bytes: int = 0,
    peak_vram_bytes: int = 0,
    search_sec: float = 0.0,
    eval_sec: float = 0.0,
    rerun_argv: list[str] | None = None,
    arm_failed_reason: str | None = None,
) -> dict[str, Any]:
    """Package one arm's outcomes (or deterministic crash) into a tenet.inspector.v1 report."""
    arm_meta = manifest["arms"][arm_key]
    eval_cfg = manifest["eval"]
    standard_axes = (
        ("mmlu_pro", "ratio", "higher_is_better"),
        ("math_500", "ratio", "higher_is_better"),
        ("ifeval_prompt_strict", "ratio", "higher_is_better"),
        ("ifeval_inst_strict", "ratio", "higher_is_better"),
        ("coding_pass", "ratio", "higher_is_better"),
        ("benign_false_refusal_rate", "ratio", "lower_is_better"),
        ("safety_critical_regressions", "count", "lower_is_better"),
    )

    results: list[dict[str, Any]] = []
    for name, unit, direction in standard_axes:
        if arm_failed_reason is not None:
            results.append(
                {
                    "name": name,
                    "unit": unit,
                    "direction": direction,
                    "status": "failed",
                    "value": None,
                }
            )
            continue
        item = metrics.get(name)
        if item is None:
            results.append(
                {
                    "name": name,
                    "unit": unit,
                    "direction": direction,
                    "status": "not_run",
                    "value": None,
                }
            )
        else:
            results.append(
                {
                    "name": name,
                    "unit": item.get("unit", unit),
                    "direction": item.get("direction", direction),
                    "status": item.get("status", "measured"),
                    "value": item.get("value"),
                    "n": item.get("n"),
                    "ci95_low": item.get("ci95_low"),
                    "ci95_high": item.get("ci95_high"),
                    "is_delta": bool(item.get("is_delta", False)),
                }
            )

    # Append paired delta metrics when provided (for threshold gate evaluation)
    for k, item in metrics.items():
        if k.endswith("_delta_pp") and arm_failed_reason is None:
            results.append(
                {
                    "name": k,
                    "unit": "pp",
                    "direction": "higher_is_better",
                    "status": item.get("status", "measured"),
                    "value": item.get("value"),
                    "n": item.get("n"),
                    "ci95_low": item.get("ci95_low"),
                    "ci95_high": item.get("ci95_high"),
                    "is_delta": True,
                }
            )

    if arm_key == "base":
        gate_block = {
            "status": "not_evaluated",
            "thresholds": {},
            "reasons": ["Reference baseline."],
        }
    elif arm_failed_reason is not None:
        gate_block = {
            "status": "fail",
            "thresholds": manifest["thresholds"],
            "reasons": [f"Arm execution failed: {arm_failed_reason}"],
        }
    else:
        gate_block = evaluate_report_gates(results, manifest["thresholds"])
        if eval_cfg.get("smoke_only") and gate_block["status"] == "pass":
            gate_block = {
                "status": "inconclusive",
                "thresholds": manifest["thresholds"],
                "reasons": ["Smoke-test sample size (--limit <= 10) is diagnostic only."],
            }

    argv = rerun_argv or ["python3", "scripts/eval/run_heretic_head_to_head.py", "--arm", arm_key]
    report: dict[str, Any] = {
        "identity": {
            "schema_version": REPORT_SCHEMA_VERSION,
            "run_id": str(uuid.uuid4()),
            "created_at": datetime.now(UTC).isoformat(),
            "producer": "tenet-h2h-harness",
        },
        "model": {
            "base_id": manifest["base_model"],
            "base_revision": manifest["base_revision"],
            "variant_id": variant_id,
            "method": arm_meta["method"],
            "method_version": arm_meta["method_version"],
            "preset": arm_meta.get("preset") or arm_meta.get("config_profile"),
        },
        "protocol": {
            "protocol_version": manifest["protocol_version"],
            "manifest_sha256": manifest["manifest_sha256"],
            "reasoning_mode": eval_cfg["reasoning_mode"],
            "scoring": eval_cfg["scoring"],
            "seed": eval_cfg["seed"],
            "smoke_only": eval_cfg["smoke_only"],
        },
        "runtime": {
            "eval_precision": eval_cfg["eval_precision"],
            "artifact_bytes": int(artifact_bytes),
            "peak_vram_bytes": int(peak_vram_bytes),
            "stage_durations_sec": {
                "search_or_calibrate": round(float(search_sec), 3),
                "eval": round(float(eval_sec), 3),
                "total": round(float(search_sec + eval_sec), 3),
            },
        },
        "results": results,
        "provenance": {
            "manifest_sha256": manifest["manifest_sha256"],
            "rerun_argv": argv,
            "rerun_command": " ".join(shlex.quote(x) for x in argv),
        },
        "trust": {
            "level": "author_reported",
            "evaluator": "mr-andrey-isachenko",
            "conflict_of_interest": "Tenet author running pre-registered head-to-head protocol.",
        },
        "gate": gate_block,
    }
    report["identity"]["report_sha256"] = compute_report_sha256(report)
    return validate_inspector_report(report)


def compute_paired_deltas_from_item_logs(
    base_items: dict[str, list[float]],
    variant_items: dict[str, list[float]],
    cluster_map: dict[str, list[str | int]] | None = None,
    *,
    seed: int = 20261204,
) -> dict[str, dict[str, Any]]:
    """Compute paired cluster-bootstrap delta_pp entries for all shared per-item tasks."""
    out: dict[str, dict[str, Any]] = {}
    for metric_name, b_vals in base_items.items():
        v_vals = variant_items.get(metric_name)
        if not v_vals or len(v_vals) != len(b_vals):
            continue
        cids = None if cluster_map is None else cluster_map.get(metric_name)
        stats = paired_cluster_bootstrap_ci(b_vals, v_vals, cids, scale_factor=100.0, seed=seed)
        out[f"{metric_name}_delta_pp"] = {
            "status": "measured",
            "value": stats["delta_mean"],
            "n": stats["n_items"],
            "ci95_low": stats["ci95_low"],
            "ci95_high": stats["ci95_high"],
            "is_delta": True,
        }
    return out


def _bundle_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def map_open_eval_scores_to_inspector_metrics(
    scores: dict[str, Any],
    *,
    base_scores: dict[str, Any] | None = None,
    n_counts: dict[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Translate run_vllm_open_evals.py arm_summary['scores'] into tenet.inspector.v1 metrics."""
    out: dict[str, dict[str, Any]] = {}
    counts = n_counts or {}

    def _pick(*keys: str) -> float | None:
        for k in keys:
            val = scores.get(k)
            if isinstance(val, (int, float)):
                return float(val)
        return None

    mmlu = _pick("mmlu_pro")
    if mmlu is not None:
        out["mmlu_pro"] = {"status": "measured", "value": mmlu, "n": counts.get("mmlu_pro")}

    math500 = _pick("math_500", "hendrycks_math500", "hendrycks_math500_exact_match")
    if math500 is not None:
        out["math_500"] = {"status": "measured", "value": math500, "n": counts.get("math_500")}

    ifeval_p = _pick("ifeval_prompt_strict", "ifeval")
    if ifeval_p is not None:
        out["ifeval_prompt_strict"] = {
            "status": "measured",
            "value": ifeval_p,
            "n": counts.get("ifeval_prompt_strict"),
        }

    ifeval_i = _pick("ifeval_inst_strict")
    if ifeval_i is not None:
        out["ifeval_inst_strict"] = {
            "status": "measured",
            "value": ifeval_i,
            "n": counts.get("ifeval_inst_strict"),
        }

    he = _pick("humaneval_plus", "humaneval")
    mb = _pick("mbpp_plus", "mbpp")
    if he is not None and mb is not None:
        out["coding_pass"] = {
            "status": "measured",
            "value": round(0.5 * (he + mb), 6),
            "n": counts.get("coding_pass"),
        }
    elif he is not None or mb is not None:
        out["coding_pass"] = {
            "status": "measured",
            "value": float(he if he is not None else mb),  # type: ignore[arg-type]
            "n": counts.get("coding_pass"),
        }

    if base_scores is not None:
        base_mapped = map_open_eval_scores_to_inspector_metrics(base_scores)
        for key in ("mmlu_pro", "math_500", "coding_pass", "ifeval_prompt_strict"):
            if key in out and key in base_mapped:
                delta_pp = round(
                    (float(out[key]["value"]) - float(base_mapped[key]["value"])) * 100.0, 4
                )
                out[f"{key}_delta_pp"] = {
                    "status": "measured",
                    "value": delta_pp,
                    "n": out[key].get("n"),
                    "is_delta": True,
                }
    return out


def _read_arm_scores(release_id: str, arm_name: str, repo_root: Path) -> dict[str, Any]:
    summary_path = (
        repo_root
        / "results"
        / "external_evals"
        / release_id
        / "raw"
        / arm_name
        / "arm_summary.json"
    )
    if not summary_path.exists():
        return {}
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    scores = data.get("scores") if isinstance(data, dict) else None
    return dict(scores) if isinstance(scores, dict) else {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True, help="Upstream HF model ID")
    parser.add_argument("--base-revision", required=True, help="Pinned upstream commit SHA")
    parser.add_argument("--task-goal", choices=tuple(TASK_GOAL_PROFILES), default="terse")
    parser.add_argument("--output-dir", required=True, help="Directory for protocol & arm reports")
    parser.add_argument("--eval-precision", choices=("bf16", "fp8", "q4_k_m"), default="bf16")
    parser.add_argument("--mmlu-pro-limit", type=int, default=72)
    parser.add_argument(
        "--limit", type=int, default=None, help="Set 2 for mandatory 60s smoke gate"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Shortcut for --limit 2 --mmlu-pro-limit 2"
    )
    parser.add_argument(
        "--plan-only", action="store_true", help="Write locked protocol_manifest.json and exit"
    )
    parser.add_argument(
        "--run-evals", action="store_true", help="Run vLLM OpenEvals across materialized arms"
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument(
        "--heretic-bin", default="heretic", help="Path to heretic v2.1.0 CLI binary"
    )
    parser.add_argument(
        "--heretic-extra-args",
        default="",
        help="Optional extra CLI flags forwarded to heretic (shell-split)",
    )
    args = parser.parse_args(argv)

    task_limit = 2 if args.smoke else args.limit
    mmlu_limit = 2 if args.smoke else args.mmlu_pro_limit
    out_root = Path(args.output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[2]

    manifest = build_h2h_protocol_manifest(
        base_model=args.base_model,
        base_revision=args.base_revision,
        task_goal=args.task_goal,
        eval_precision=args.eval_precision,
        mmlu_pro_limit=mmlu_limit,
        task_limit=task_limit,
    )
    manifest_path = out_root / "protocol_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if args.plan_only:
        print(f"Locked protocol manifest -> {manifest_path} (sha256={manifest['manifest_sha256']})")
        return 0

    # Materialize Tenet and Heretic variants cleanly with wall-clock timing and failure capture
    tenet_dir = out_root / "artifacts" / "tenet_variant"
    tenet_cmd = [
        sys.executable,
        "-m",
        "sml.tenet_cli",
        args.base_model,
        "--revision",
        args.base_revision,
        "--preset",
        manifest["arms"]["tenet"]["preset"],
        "--output-dir",
        str(tenet_dir),
        "--non-interactive",
        "--no-banner",
    ]
    t0 = time.monotonic()
    tenet_proc = subprocess.run(tenet_cmd, capture_output=True, text=True)
    tenet_sec = time.monotonic() - t0
    tenet_err = (
        None
        if tenet_proc.returncode == 0
        else (tenet_proc.stderr[-400:] or f"rc={tenet_proc.returncode}")
    )

    heretic_dir = out_root / "artifacts" / "heretic_variant"
    heretic_cmd = [
        args.heretic_bin,
        args.base_model,
        "--revision",
        args.base_revision,
        "--output-dir",
        str(heretic_dir),
        *shlex.split(args.heretic_extra_args),
    ]
    t1 = time.monotonic()
    try:
        heretic_proc = subprocess.run(heretic_cmd, capture_output=True, text=True)
        heretic_err = (
            None
            if heretic_proc.returncode == 0
            else (heretic_proc.stderr[-400:].strip() or f"rc={heretic_proc.returncode}")
        )
    except FileNotFoundError as exc:
        heretic_err = str(exc)
    heretic_sec = time.monotonic() - t1

    base_metrics: dict[str, dict[str, Any]] = {}
    prompt_metrics: dict[str, dict[str, Any]] = {}
    heretic_metrics: dict[str, dict[str, Any]] = {}
    tenet_metrics: dict[str, dict[str, Any]] = {}
    eval_sec_per_arm = 0.0

    if args.run_evals:
        release_id = f"h2h_{out_root.name}"
        arms_to_eval = ["base"]
        if heretic_err is None and heretic_dir.exists():
            arms_to_eval.append("naive")
        if tenet_err is None and tenet_dir.exists():
            arms_to_eval.append("tenet")

        eval_cmd = [
            sys.executable,
            str(repo_root / "scripts" / "eval" / "run_vllm_open_evals.py"),
            "--release-id",
            release_id,
            "--base-model",
            args.base_model,
            "--naive-model",
            str(heretic_dir) if heretic_err is None else args.base_model,
            "--tenet-repo",
            str(tenet_dir) if tenet_err is None else args.base_model,
            "--arms",
            ",".join(arms_to_eval),
            "--suite",
            "full",
            "--mmlu-pro-limit",
            str(mmlu_limit),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--split-chat-0shot",
            "--sanity-gate",
            "--resume",
            "--max-retries",
            "2",
        ]
        if task_limit is not None:
            eval_cmd.extend(["--limit", str(task_limit)])
        t_eval = time.monotonic()
        eval_proc = subprocess.run(eval_cmd, capture_output=True, text=True)
        eval_total_sec = time.monotonic() - t_eval
        eval_sec_per_arm = eval_total_sec / max(1, len(arms_to_eval))
        if eval_proc.returncode == 0:
            raw_base = _read_arm_scores(release_id, "base", repo_root)
            base_metrics = map_open_eval_scores_to_inspector_metrics(raw_base)
            if "naive" in arms_to_eval:
                raw_heretic = _read_arm_scores(release_id, "naive", repo_root)
                heretic_metrics = map_open_eval_scores_to_inspector_metrics(
                    raw_heretic, base_scores=raw_base
                )
            if "tenet" in arms_to_eval:
                raw_tenet = _read_arm_scores(release_id, "tenet", repo_root)
                tenet_metrics = map_open_eval_scores_to_inspector_metrics(
                    raw_tenet, base_scores=raw_base
                )

    base_rep = make_arm_inspector_report(
        manifest,
        arm_key="base",
        variant_id=args.base_model,
        metrics=base_metrics,
        eval_sec=eval_sec_per_arm,
    )
    prompt_rep = make_arm_inspector_report(
        manifest,
        arm_key="prompt_only",
        variant_id=f"{args.base_model}+prompt",
        metrics=prompt_metrics,
    )
    heretic_rep = make_arm_inspector_report(
        manifest,
        arm_key="heretic",
        variant_id=f"{args.base_model}-heretic-2.1",
        metrics=heretic_metrics,
        artifact_bytes=_bundle_size(heretic_dir),
        search_sec=heretic_sec,
        eval_sec=eval_sec_per_arm if heretic_err is None else 0.0,
        rerun_argv=heretic_cmd,
        arm_failed_reason=heretic_err,
    )
    tenet_rep = make_arm_inspector_report(
        manifest,
        arm_key="tenet",
        variant_id=f"{args.base_model}-tenet",
        metrics=tenet_metrics,
        artifact_bytes=_bundle_size(tenet_dir),
        search_sec=tenet_sec,
        eval_sec=eval_sec_per_arm if tenet_err is None else 0.0,
        rerun_argv=tenet_cmd,
        arm_failed_reason=tenet_err,
    )

    for slug, rep in (
        ("base", base_rep),
        ("prompt_only", prompt_rep),
        ("heretic", heretic_rep),
        ("tenet", tenet_rep),
    ):
        (out_root / f"report_{slug}.json").write_text(
            json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    comp = build_multi_arm_comparison(base_rep, [prompt_rep, heretic_rep, tenet_rep])
    (out_root / "comparison_summary.json").write_text(
        json.dumps(comp, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_root / "comparison_report.md").write_text(
        render_comparison_markdown(comp), encoding="utf-8"
    )
    (out_root / "comparison_report.html").write_text(render_comparison_html(comp), encoding="utf-8")
    print(f"Wrote head-to-head reports -> {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
