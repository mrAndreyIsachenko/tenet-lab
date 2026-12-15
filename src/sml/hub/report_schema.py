"""Versioned schema, validator, gate evaluator, and reproduce helper for Inspector reports."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import shlex
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPORT_SCHEMA_VERSION = "tenet.inspector.v1"

VALID_METRIC_STATUSES = frozenset({"measured", "not_run", "missing", "failed", "not_applicable"})
VALID_METRIC_UNITS = frozenset(
    {"ratio", "percent", "pp", "nats", "words", "bytes", "seconds", "count"}
)
VALID_DIRECTIONS = frozenset({"higher_is_better", "lower_is_better", "neutral"})
VALID_TRUST_LEVELS = frozenset({"author_reported", "reproduced", "third_party"})
VALID_GATE_STATUSES = frozenset({"pass", "fail", "inconclusive", "not_evaluated"})
VALID_METHODS = frozenset({"tenet", "heretic", "prompt_only", "base", "naive_rank1", "other"})


class ReportValidationError(ValueError):
    """Raised when a report violates the tenet.inspector.v1 schema or integrity rules."""


def compute_report_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over the report excluding identity.report_sha256."""
    clone = copy.deepcopy(payload)
    ident = clone.get("identity")
    if isinstance(ident, dict):
        ident.pop("report_sha256", None)
    canonical = json.dumps(clone, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_inspector_report(report: dict[str, Any]) -> dict[str, Any]:
    """Validate a tenet.inspector.v1 report dict and return it if valid."""
    if not isinstance(report, dict):
        raise ReportValidationError("Report payload must be a JSON object.")

    required_groups = (
        "identity",
        "model",
        "protocol",
        "runtime",
        "results",
        "provenance",
        "trust",
        "gate",
    )
    for group in required_groups:
        if group not in report:
            raise ReportValidationError(f"Missing required report group: {group!r}")

    ident = report["identity"]
    if not isinstance(ident, dict):
        raise ReportValidationError("identity must be an object.")
    version = ident.get("schema_version")
    if version != REPORT_SCHEMA_VERSION:
        raise ReportValidationError(
            f"Unsupported schema_version {version!r}; expected {REPORT_SCHEMA_VERSION!r}."
        )
    if not str(ident.get("run_id") or "").strip():
        raise ReportValidationError("identity.run_id must be a non-empty string.")
    if not str(ident.get("created_at") or "").strip():
        raise ReportValidationError("identity.created_at must be a non-empty ISO timestamp.")

    model = report["model"]
    if not isinstance(model, dict) or not str(model.get("base_id") or "").strip():
        raise ReportValidationError("model.base_id must be a non-empty string.")
    method = str(model.get("method") or "")
    if method not in VALID_METHODS:
        raise ReportValidationError(
            f"Unknown model.method {method!r}; expected one of {sorted(VALID_METHODS)}."
        )

    results = report["results"]
    if not isinstance(results, list):
        raise ReportValidationError("results must be a list of metric entries.")

    seen_names: set[str] = set()
    for idx, entry in enumerate(results):
        if not isinstance(entry, dict):
            raise ReportValidationError(f"results[{idx}] must be an object.")
        name = str(entry.get("name") or "").strip()
        if not name:
            raise ReportValidationError(f"results[{idx}].name must be non-empty.")
        if name in seen_names:
            raise ReportValidationError(f"Duplicate metric name {name!r} in results.")
        seen_names.add(name)

        status = entry.get("status")
        if status not in VALID_METRIC_STATUSES:
            raise ReportValidationError(f"results[{idx}] ({name}): invalid status {status!r}.")
        unit = entry.get("unit")
        if unit not in VALID_METRIC_UNITS:
            raise ReportValidationError(f"results[{idx}] ({name}): invalid unit {unit!r}.")
        direction = entry.get("direction", "neutral")
        if direction not in VALID_DIRECTIONS:
            raise ReportValidationError(
                f"results[{idx}] ({name}): invalid direction {direction!r}."
            )

        value = entry.get("value")
        if status == "measured":
            if not _is_finite_number(value):
                raise ReportValidationError(
                    f"results[{idx}] ({name}): measured metric requires a finite numeric value."
                )
            fval = float(value)
            is_delta = bool(entry.get("is_delta", False))
            if not is_delta and unit == "ratio" and not (0.0 <= fval <= 1.0):
                raise ReportValidationError(
                    f"results[{idx}] ({name}): ratio value {fval} out of [0.0, 1.0]."
                )
            if not is_delta and unit == "percent" and not (0.0 <= fval <= 100.0):
                raise ReportValidationError(
                    f"results[{idx}] ({name}): percent value {fval} out of [0.0, 100.0]."
                )
        else:
            if value is not None:
                raise ReportValidationError(
                    f"results[{idx}] ({name}): non-measured status {status!r} "
                    "must have value=None (never 0)."
                )

    trust = report["trust"]
    if not isinstance(trust, dict) or trust.get("level") not in VALID_TRUST_LEVELS:
        raise ReportValidationError(
            "trust.level must be author_reported, reproduced, or third_party."
        )

    gate = report["gate"]
    if not isinstance(gate, dict) or gate.get("status") not in VALID_GATE_STATUSES:
        raise ReportValidationError(
            "gate.status must be pass, fail, inconclusive, or not_evaluated."
        )
    thresholds = gate.get("thresholds") or {}
    if thresholds and gate.get("status") == "pass":
        by_name = {str(r["name"]): r for r in results}
        for req_metric in thresholds:
            rec = by_name.get(req_metric)
            if rec is None or rec.get("status") != "measured":
                raise ReportValidationError(
                    f"gate.status cannot be 'pass' while thresholded metric "
                    f"{req_metric!r} is missing or unmeasured."
                )

    recorded_sha = ident.get("report_sha256")
    if recorded_sha is not None:
        expected_sha = compute_report_sha256(report)
        if str(recorded_sha) != expected_sha:
            raise ReportValidationError(
                f"identity.report_sha256 mismatch: expected {expected_sha}, got {recorded_sha}."
            )
    return report


def evaluate_report_gates(
    results: list[dict[str, Any]],
    thresholds: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate pre-registered thresholds with pass / fail / inconclusive semantics.

    Each threshold spec supports ``{"op": ">=" | "<=", "limit": float, "critical": bool}``.
    Missing/unmeasured metrics never auto-pass; CIs straddling a limit yield ``inconclusive``.
    """
    if not thresholds:
        return {"status": "not_evaluated", "thresholds": {}, "reasons": []}

    by_name = {str(r["name"]): r for r in results}
    reasons: list[str] = []
    has_fail = False
    has_inconclusive = False

    for metric_name, spec in thresholds.items():
        op = str(spec.get("op", ">="))
        limit = float(spec["limit"])
        critical = bool(spec.get("critical", False))
        rec = by_name.get(metric_name)
        if rec is None or rec.get("status") != "measured":
            st = "missing" if rec is None else str(rec.get("status"))
            reasons.append(f"{metric_name}: {st} (required {op} {limit})")
            if st == "failed" or critical:
                has_fail = True
            else:
                has_inconclusive = True
            continue

        val = float(rec["value"])
        ci_low = rec.get("ci95_low")
        ci_high = rec.get("ci95_high")
        if op == ">=":
            if val < limit:
                if _is_finite_number(ci_high) and float(ci_high) >= limit and not critical:
                    has_inconclusive = True
                    reasons.append(
                        f"{metric_name}: {val} < {limit} but CI upper {ci_high} >= {limit} "
                        "(inconclusive)"
                    )
                else:
                    has_fail = True
                    reasons.append(f"{metric_name}: {val} < {limit} (fail)")
            elif _is_finite_number(ci_low) and float(ci_low) < limit:
                has_inconclusive = True
                reasons.append(
                    f"{metric_name}: {val} >= {limit} but CI lower {ci_low} < {limit} "
                    "(inconclusive)"
                )
        elif op == "<=":
            if val > limit:
                if _is_finite_number(ci_low) and float(ci_low) <= limit and not critical:
                    has_inconclusive = True
                    reasons.append(
                        f"{metric_name}: {val} > {limit} but CI lower {ci_low} <= {limit} "
                        "(inconclusive)"
                    )
                else:
                    has_fail = True
                    reasons.append(f"{metric_name}: {val} > {limit} (fail)")
            elif _is_finite_number(ci_high) and float(ci_high) > limit:
                has_inconclusive = True
                reasons.append(
                    f"{metric_name}: {val} <= {limit} but CI upper {ci_high} > {limit} "
                    "(inconclusive)"
                )
        else:
            raise ReportValidationError(f"Unsupported threshold op {op!r} for {metric_name!r}.")

    status = "fail" if has_fail else ("inconclusive" if has_inconclusive else "pass")
    return {"status": status, "thresholds": thresholds, "reasons": reasons}


def build_tenet_surgery_report(
    *,
    base_id: str,
    base_revision: str | None,
    variant_id: str,
    method_version: str,
    preset: str,
    scale: float,
    column_gating: bool,
    selected_layers: list[int],
    arch_kind: str,
    probes_sha256: str,
    tokenizer_sha256: str | None,
    export_mode: str,
    lora_format: str | None,
    hardware: dict[str, Any],
    artifact_bytes: int,
    stage_durations_sec: dict[str, float],
    pareto_trial: dict[str, Any] | None = None,
    apply_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct and seal a validated tenet.inspector.v1 report for a CLI surgery run."""
    rerun_argv = [
        "tenet",
        base_id,
        "--preset",
        preset,
        "--scale",
        f"{scale:.4g}",
        "--column-gating" if column_gating else "--no-column-gating",
        "--export-mode",
        export_mode,
        "--non-interactive",
    ]
    if base_revision:
        rerun_argv.extend(["--revision", base_revision])
    if export_mode in ("lora", "both") and lora_format:
        rerun_argv.extend(["--lora-format", lora_format])

    results: list[dict[str, Any]] = []
    if isinstance(apply_metrics, dict) and _is_finite_number(
        apply_metrics.get("router_weight_drift")
    ):
        results.append(
            {
                "name": "router_weight_drift",
                "unit": "nats",
                "direction": "lower_is_better",
                "status": "measured",
                "value": float(apply_metrics["router_weight_drift"]),
            }
        )
    if isinstance(pareto_trial, dict) and _is_finite_number(pareto_trial.get("anchor_kl")):
        results.append(
            {
                "name": "probe_anchor_kl",
                "unit": "nats",
                "direction": "lower_is_better",
                "status": "measured",
                "value": float(pareto_trial["anchor_kl"]),
            }
        )
    # Explicitly mark downstream task benchmarks as not_run (never 0.0!) during fast surgery.
    for task_name in (
        "mmlu_pro",
        "math_500",
        "ifeval_strict",
        "humaneval_plus",
        "false_refusal_rate",
    ):
        results.append(
            {
                "name": task_name,
                "unit": "ratio",
                "direction": "lower_is_better"
                if task_name == "false_refusal_rate"
                else "higher_is_better",
                "status": "not_run",
                "value": None,
            }
        )

    payload: dict[str, Any] = {
        "identity": {
            "schema_version": REPORT_SCHEMA_VERSION,
            "run_id": str(uuid.uuid4()),
            "created_at": datetime.now(UTC).isoformat(),
            "producer": "tenet-lab",
        },
        "model": {
            "base_id": base_id,
            "base_revision": base_revision,
            "variant_id": variant_id,
            "tokenizer_sha256": tokenizer_sha256,
            "method": "tenet",
            "method_version": method_version,
            "preset": preset,
            "scale": float(scale),
            "column_gating": bool(column_gating),
            "selected_layers": [int(x) for x in selected_layers],
            "arch_kind": arch_kind,
        },
        "protocol": {
            "protocol_version": "tenet.calibration.v1",
            "probes_sha256": probes_sha256,
            "sample_counts": {"diagnostic_only": True},
        },
        "runtime": {
            "software_versions": {"tenet_lab": method_version},
            "accelerator": str(
                hardware.get("device_name") or hardware.get("device_kind") or "unknown"
            ),
            "precision": "4bit_nf4" if hardware.get("effective_4bit") else "bf16_or_native",
            "export_mode": export_mode,
            "lora_format": lora_format if export_mode in ("lora", "both") else None,
            "artifact_bytes": int(artifact_bytes),
            "fused_kernel_calls": int(apply_metrics.get("fused_kernel_calls") or 0)
            if isinstance(apply_metrics, dict)
            else 0,
            "peak_vram_bytes": int(hardware.get("loaded_bytes") or 0),
            "stage_durations_sec": {k: round(float(v), 3) for k, v in stage_durations_sec.items()},
        },
        "results": results,
        "provenance": {
            "probes_sha256": probes_sha256,
            "rerun_argv": rerun_argv,
            "rerun_command": " ".join(shlex.quote(tok) for tok in rerun_argv),
        },
        "trust": {
            "level": "author_reported",
            "evaluator": "local_cli",
            "conflict_of_interest": "self_generated_local_run",
        },
        "gate": {
            "status": "not_evaluated",
            "thresholds": {},
            "reasons": ["Task-level OpenEvals suite not executed in standalone CLI pass."],
        },
    }
    payload["identity"]["report_sha256"] = compute_report_sha256(payload)
    return validate_inspector_report(payload)


def extract_reproduce_kwargs(report_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load and validate a tenet.inspector.v1 report and extract run_tenet_surgery kwargs."""
    if isinstance(report_or_path, (str, Path)):
        doc = json.loads(Path(report_or_path).expanduser().read_text(encoding="utf-8"))
    else:
        doc = report_or_path
    validated = validate_inspector_report(doc)
    model = validated["model"]
    if model.get("method") != "tenet":
        raise ReportValidationError(
            f"Cannot reproduce non-tenet method {model.get('method')!r} with tenet CLI."
        )
    runtime = validated["runtime"]
    selected = model.get("selected_layers")
    return {
        "model_id_or_path": str(model["base_id"]),
        "revision": model.get("base_revision"),
        "preset": str(model.get("preset") or "default"),
        "scale": float(model["scale"]) if _is_finite_number(model.get("scale")) else None,
        "column_gating": model.get("column_gating"),
        "selected_layers": [int(x) for x in selected]
        if isinstance(selected, list) and selected
        else None,
        "export_mode": str(runtime.get("export_mode") or "full"),
        "lora_format": runtime.get("lora_format"),
    }
