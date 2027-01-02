"""Day-0 spec registry for upstream checkpoint triage.

Pure-stdlib module (no torch, no third-party imports) so it can be loaded
from any venv, including ``.tools/mlx-venv``. Specs live as JSON files in
``configs/day0/<model_id>.json`` and describe the Day-0 launch plan for a
candidate upstream model (topology, Law-1 H200 VRAM budget, companion
repo names and foundry hyper-parameters).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

__all__ = [
    "resolve_day0_dir",
    "load_day0_spec",
    "load_all_day0_specs",
    "load_day0_foundry_spec",
    "build_day0_spec_from_headers",
]


def resolve_day0_dir() -> Path | None:
    """Return the first existing Day-0 spec directory, or ``None``.

    Resolution order:

    1. ``TENET_DAY0_DIR`` environment variable;
    2. ``<cwd>/configs/day0``;
    3. ``<repo root>/configs/day0`` (this file lives at
       ``<repo>/src/sml/hub/day0_registry.py``, so the repo root is three
       parents up).
    """
    env_dir = os.environ.get("TENET_DAY0_DIR")
    if env_dir:
        candidate = Path(env_dir).expanduser()
        if candidate.is_dir():
            return candidate
    cwd_candidate = Path.cwd() / "configs" / "day0"
    if cwd_candidate.is_dir():
        return cwd_candidate
    repo_candidate = Path(__file__).resolve().parents[3] / "configs" / "day0"
    if repo_candidate.is_dir():
        return repo_candidate
    return None


def load_day0_spec(model_id: str) -> dict[str, Any] | None:
    """Load the Day-0 spec JSON for ``model_id``, or ``None`` when absent."""
    day0_dir = resolve_day0_dir()
    if day0_dir is None:
        return None
    spec_path = day0_dir / f"{model_id}.json"
    if not spec_path.is_file():
        return None
    try:
        data = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_all_day0_specs() -> dict[str, dict[str, Any]]:
    """Load every ``*.json`` spec in the Day-0 directory, keyed by model id."""
    day0_dir = resolve_day0_dir()
    if day0_dir is None:
        return {}
    specs: dict[str, dict[str, Any]] = {}
    for spec_path in sorted(day0_dir.glob("*.json")):
        try:
            data = json.loads(spec_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        key = data.get("model_id") or spec_path.stem
        specs[str(key)] = data
    return specs


def load_day0_foundry_spec(model_id: str) -> dict[str, Any] | None:
    """Normalize a Day-0 spec for ``run_tenet_v3_foundry.py``.

    Returns ``None`` when no spec exists for ``model_id``. Missing
    foundry fields fall back to the v3 defaults (H21-only stack, no
    drafter, ``</think>`` terminator, 0.25 selectivity, 0.40 damping).
    """
    spec = load_day0_spec(model_id)
    if spec is None:
        return None
    looped = bool(spec.get("looped"))
    has_drafter = bool(spec.get("has_drafter"))
    has_linear_attn = bool(spec.get("has_linear_attn", False))
    is_moe = bool(spec.get("is_moe", False))
    hot_expert_ids = spec.get("hot_vram_expert_ids") or []
    default_stack = ["H21"]
    if looped or has_drafter:
        default_stack.append("H22")
    if has_linear_attn or is_moe or bool(spec.get("column_gating")):
        default_stack.append("H23")
    foundry: dict[str, Any] = {
        "model_id": spec.get("model_id", model_id),
        "tier": spec.get("tier") or "workhorse",
        "base_model": spec.get("base_model"),
        "naive_model": spec.get("naive_model"),
        "looped": looped,
        "loop_ticks": int(spec.get("loop_ticks") or 1),
        "k_loop": int(spec["k_loop"]) if spec.get("k_loop") is not None else 2,
        "has_drafter": has_drafter,
        "drafter_type": spec.get("drafter_type"),
        "has_linear_attn": has_linear_attn,
        "has_ple": bool(spec.get("has_ple", False)),
        "hypothesis_stack": list(spec.get("hypothesis_stack") or default_stack),
        "think_end_token": spec.get("think_end_token") or "</think>",
        "hot_vram_expert_ids": {int(e) for e in hot_expert_ids},
        "min_selectivity_threshold": float(spec.get("min_selectivity_threshold", 0.25)),
        "shared_expert_damping": float(spec.get("shared_expert_damping", 0.40)),
        "column_gating": (
            bool(spec["column_gating"])
            if spec.get("column_gating") is not None
            else bool(has_linear_attn or is_moe)
        ),
    }
    if spec.get("vllm_gpu_memory_utilization") is not None:
        foundry["vllm_gpu_memory_utilization"] = float(spec["vllm_gpu_memory_utilization"])
    return foundry


_SIZE_B_RE = re.compile(r"(\d+(?:\.\d+)?)B")


def _extract_size_b(name: str) -> float | None:
    match = _SIZE_B_RE.search(name)
    return float(match.group(1)) if match else None


def _resolve_num_params_b(raw: Any) -> float:
    """Normalize a raw parameter count or ``<N>B`` string to billions."""
    if raw is None or isinstance(raw, bool):
        return 0.0
    if isinstance(raw, str):
        size_b = _extract_size_b(raw)
        if size_b is not None:
            return size_b
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if value <= 0:
        return 0.0
    return round(value / 1e9, 1) if value >= 1e6 else value


def build_day0_spec_from_headers(
    base_model: str,
    config: dict[str, Any],
    *,
    index_data: dict[str, Any] | None = None,
    tokenizer_config: dict[str, Any] | None = None,
    revision_tag: str = "v3",
    total_params_b: float | None = None,
    active_params_b: float | None = None,
    naming_style: str | None = None,
) -> dict[str, Any]:
    """Build a Day-0 spec from raw Hub JSON headers (pure stdlib).

    Inspects ``config.json`` (plus the optional safetensors index and
    tokenizer config) to derive topology, MoE/VLM/loop/MTP flags, the
    full-SEO Tenet ``model_id``, companion repo names and the Law-1 H200
    deployment budget.
    """
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    effective_cfg: dict[str, Any] = {**config, **text_cfg}

    model_types = {
        str(config.get("model_type") or "").lower(),
        str(text_cfg.get("model_type") or "").lower(),
    } - {""}
    architectures = [str(a) for a in (config.get("architectures") or ())]
    is_qwen4_family = any(mt.startswith("qwen4") for mt in model_types) or any(
        a.startswith("Qwen4") for a in architectures
    )

    num_experts = (
        effective_cfg.get("num_local_experts")
        or effective_cfg.get("n_routed_experts")
        or effective_cfg.get("num_experts")
    )
    is_moe = bool(
        (num_experts and int(num_experts) > 1)
        or any("moe" in mt for mt in model_types)
        or any("moe" in a.lower() for a in architectures)
    )
    is_vlm = bool(
        "vision_config" in config
        or "audio_config" in config
        or any(
            a.endswith("ForConditionalGeneration") and ("Qwen4" in a or "Qwen3_5" in a or "VL" in a)
            for a in architectures
        )
    )

    loop_ticks = int(
        effective_cfg.get("num_loop_ticks")
        or effective_cfg.get("loop_cycles")
        or effective_cfg.get("loop_steps")
        or 1
    )
    looped = loop_ticks > 1 or any("loop" in mt for mt in model_types)

    weight_map = (index_data or {}).get("weight_map") or {}
    mtp_cfg = effective_cfg.get("mtp") if isinstance(effective_cfg.get("mtp"), dict) else {}
    mtp_layers = int(
        effective_cfg.get("num_nextn_predict_layers")
        or effective_cfg.get("mtp_num_hidden_layers")
        or mtp_cfg.get("num_hidden_layers")
        or 0
    )
    has_drafter = bool(mtp_layers > 0 or any("mtp" in str(key).lower() for key in weight_map))
    drafter_type = "MTP" if has_drafter else None
    layer_types = effective_cfg.get("layer_types") or []
    has_linear_attn = bool(
        "linear_attention" in layer_types
        or (is_qwen4_family and not layer_types)
        or any(str(k).startswith("linear_") for k in effective_cfg)
        or any(
            tok in str(key).lower()
            for key in weight_map
            for tok in (".linear_attn.", ".gdn.", ".deltanet.")
        )
    )
    has_ple = bool(
        (effective_cfg.get("ple_layer_ids") or ())
        or any(
            ".ple." in str(key).lower() or "ngram_embedding" in str(key).lower()
            for key in weight_map
        )
    )

    base_lower = base_model.lower()
    think_end_token = (
        "<|thought|>" if ("gemma" in base_lower or "inkling" in base_lower) else "</think>"
    )

    # Full-SEO model id: Tenet-<UpstreamNameWithSizeB>-Abliterated-Unslop-<rev>
    upstream_name = base_model.split("/")[-1]
    size_b = _resolve_num_params_b(total_params_b) if total_params_b is not None else 0.0
    if not size_b:
        size_b = _extract_size_b(upstream_name) or 0.0
    if not size_b:
        size_b = _resolve_num_params_b(effective_cfg.get("num_parameters"))

    stem = upstream_name
    if not _SIZE_B_RE.search(stem):
        # Ensure a <size>B token appears in the stem.
        stem = f"{stem}-{size_b:g}B" if size_b else stem
    if active_params_b and not re.search(r"-A\d+(?:\.\d+)?B", stem):
        stem = f"{stem}-A{active_params_b:g}B"

    resolved_style = naming_style
    if resolved_style is None:
        resolved_style = (
            "terse" if re.match(r"^v(?:[4-9]|\d{2,})(?:\.|$)", revision_tag) else "abliterated"
        )
    if resolved_style == "terse":
        suffix_token = "Terse-Unslop"
    elif resolved_style == "abliterated":
        suffix_token = "Abliterated-Unslop"
    else:
        raise ValueError(f"Unsupported Day-0 naming_style {resolved_style!r}")

    model_id = f"Tenet-{stem}-{suffix_token}-{revision_tag}"
    gguf_repo_name = f"{model_id}-GGUF"
    mlx_repo_name = f"{model_id}-MLX-4bit"

    if size_b <= 40:
        recommended_h200_gpus = 1
    elif size_b <= 80:
        recommended_h200_gpus = 2
    elif size_b <= 150:
        recommended_h200_gpus = 4
    else:
        recommended_h200_gpus = 8

    if size_b <= 14:
        vllm_gpu_memory_utilization = 0.85
    elif size_b <= 40:
        vllm_gpu_memory_utilization = 0.88
    else:
        vllm_gpu_memory_utilization = 0.90

    tier = "edge" if size_b <= 16 else ("workhorse" if size_b <= 80 else "frontier")
    arch_kind = "looped_moe" if looped else ("moe" if is_moe else "dense")
    spec: dict[str, Any] = {
        "model_id": model_id,
        "base_model": base_model,
        "revision_tag": revision_tag,
        "tier": tier,
        "arch_kind": arch_kind,
        "total_params_b": size_b,
        "active_params_b": active_params_b,
        "num_experts": int(num_experts) if num_experts else None,
        "is_moe": is_moe,
        "is_vlm": is_vlm,
        "looped": looped,
        "loop_ticks": loop_ticks,
        "has_drafter": has_drafter,
        "drafter_type": drafter_type,
        "has_linear_attn": has_linear_attn,
        "has_ple": has_ple,
        "column_gating": bool(has_linear_attn or is_moe),
        "think_end_token": think_end_token,
        "hot_vram_expert_ids": [0, 1, 2] if is_moe else [],
        "gguf_repo_name": gguf_repo_name,
        "mlx_repo_name": mlx_repo_name,
        "recommended_h200_gpus": recommended_h200_gpus,
        "vllm_gpu_memory_utilization": vllm_gpu_memory_utilization,
    }
    if tokenizer_config:
        spec["has_chat_template"] = bool(tokenizer_config.get("chat_template"))
    return spec
