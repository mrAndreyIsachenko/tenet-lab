"""Pure-stdlib CKA-GGUF & Strata-MLX quantization planner, manifest & predicate engine.

Provides the shared implementation behind ``tenet quant`` and
``tenet print-gguf-args`` with zero top-level ``torch``/``numpy`` imports so
lightweight ``mlx-venv`` and CLI environments start instantaneously.
"""

from __future__ import annotations

import json
import math
import re
import shlex
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "FROZEN_MLX_PATH_TOKENS",
    "GGUF_BPW_BY_QUANT",
    "GGUF_PROTECTED_PARAM_FRACTION",
    "GGUF_PROTECTED_TENSORS",
    "MLX_MANIFEST_SCHEMA",
    "QUANT_RANK",
    "QuantPlan",
    "build_mlx_quant_manifest",
    "build_quant_plan",
    "build_strata_quant_predicate",
    "build_tensor_type_args",
    "execute_quant_plan",
    "parse_strata_config",
    "predicate_from_mlx_manifest",
    "resolve_quant_bundle",
]

MLX_MANIFEST_SCHEMA = "tenet.strata.mlx_quant_predicate/v1"

GGUF_BPW_BY_QUANT: dict[str, float] = {
    "Q8_0": 8.50,
    "Q6_K": 6.56,
    "Q5_K_M": 5.70,
    "Q4_K_M": 4.85,
    "IQ4_XS": 4.25,
    "IQ3_M": 3.44,
    "Q2_K": 2.63,
    "IQ2_XS": 2.40,
}

QUANT_RANK: dict[str, int] = {
    "Q2_K": 1,
    "IQ2_XS": 1,
    "IQ3_M": 2,
    "IQ4_XS": 3,
    "Q4_K_M": 4,
    "Q5_K_M": 5,
    "Q6_K": 6,
    "Q8_0": 7,
    "F16": 8,
    "BF16": 9,
}

GGUF_PROTECTED_TENSORS: tuple[str, ...] = ("attn_output", "ffn_down")
GGUF_PROTECTED_PARAM_FRACTION: float = 0.28

FROZEN_MLX_PATH_TOKENS: tuple[str, ...] = (
    "vision_tower",
    "vision_model",
    "visual",
    "embed_vision",
    "multi_modal_projector",
    "mm_projector",
    "img_projector",
    "vl_connector",
    "patch_merge_mlp",
    "audio_tower",
    "audio_model",
    "embed_audio",
    "aligner",
    "loop_gate",
    "a_log",
    "dt_bias",
    "conv1d",
    "engram",
    ".hc.",
    ".ple.",
    "ple_embedding",
    "ngram_embedding",
    "ple_conv1d",
    "ple_norm",
    "ple_key",
    "ple_value",
)

_ROUTER_PATH_SUFFIXES: tuple[str, ...] = (".gate", ".router", ".shared_expert_gate")
_HIGH_PRECISION_TOKENS: tuple[str, ...] = (
    "shared_expert",
    "shared_experts",
    "lm_head",
    "embed_tokens",
    "mtp",
)
_COLD_EXPERT_TOKENS: tuple[str, ...] = ("switch_mlp", "switch_glu", "experts")
_LAYER_RE = re.compile(r"layers\.(\d+)\.")
_STRATA_HOT_LAYER_RE = re.compile(r"layer_(\d+)\.")


def _normalize_layer_indices(layers: Any, num_hidden_layers: int = 0) -> list[int]:
    indices: set[int] = set()
    for idx in layers or []:
        if isinstance(idx, bool) or not isinstance(idx, int):
            continue
        indices.add(idx)
    if num_hidden_layers > 0:
        indices = {idx for idx in indices if 0 <= idx < num_hidden_layers}
    return sorted(indices)


def _as_int_set(value: Any) -> set[int]:
    result: set[int] = set()
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            if isinstance(item, bool):
                continue
            try:
                result.add(int(item))
            except (TypeError, ValueError):
                continue
    return result


def _weight_tail_dim(module: Any) -> int | None:
    weight = getattr(module, "weight", None)
    shape = getattr(weight, "shape", None)
    if shape is None:
        return None
    try:
        return int(shape[-1])
    except (IndexError, TypeError, ValueError):
        return None


def _layer_index(path: str) -> int | None:
    match = _LAYER_RE.search(path)
    return int(match.group(1)) if match else None


def build_tensor_type_args(
    cka_recipe: dict[str, Any],
    target_quant: str,
    *,
    is_moe: bool = False,
    loop_safe: bool = False,
) -> list[str]:
    """Build ``--tensor-type`` CLI flags from a CKA recipe for a target quant."""
    target_quant_upper = target_quant.upper()
    if target_quant_upper not in QUANT_RANK:
        raise ValueError(f"Unsupported target_quant: {target_quant!r}")
    target_rank = QUANT_RANK[target_quant_upper]

    assignments = cka_recipe.get("layer_assignments")
    if not isinstance(assignments, list) or not assignments:
        num_hidden_layers = int(cka_recipe.get("num_hidden_layers") or 0)
        q8_set = set(
            _normalize_layer_indices(cka_recipe.get("q8_0_layers", []), num_hidden_layers)
        ) | set(_normalize_layer_indices(cka_recipe.get("boundary_layers", []), num_hidden_layers))
        q6_set = (
            set(_normalize_layer_indices(cka_recipe.get("q6_k_layers", []), num_hidden_layers))
            - q8_set
        )
        protected = cka_recipe.get("protected_tensors", {}).get("llama_cpp") or list(
            GGUF_PROTECTED_TENSORS
        )
        assignments = [
            {
                "layer": layer,
                "quant": "Q8_0" if layer in q8_set else "Q6_K",
                "tensors": list(protected),
            }
            for layer in sorted(q8_set | q6_set)
        ]

    args: list[str] = []
    for assignment in assignments:
        if not isinstance(assignment, dict):
            continue
        quant = assignment.get("quant")
        if QUANT_RANK.get(str(quant).upper(), 0) <= target_rank:
            continue
        try:
            layer = int(assignment.get("layer"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        for tensor in assignment.get("tensors") or []:
            if is_moe and tensor == "ffn_down":
                pattern = rf"blk\.{layer}\.ffn_down(_exps|_shexp)?\.weight={quant}"
            else:
                pattern = rf"blk\.{layer}\.{tensor}\.weight={quant}"
            args.extend(["--tensor-type", pattern])

    if is_moe:
        args.extend(["--tensor-type", "ffn_gate_inp\\.weight=F16"])
        if target_rank < QUANT_RANK["Q8_0"]:
            args.extend(
                [
                    "--tensor-type",
                    "ffn_down_shexp\\.weight=Q8_0",
                    "--tensor-type",
                    "shared_expert.*=Q8_0",
                ]
            )
    if bool(cka_recipe.get("has_ple")) and target_rank < QUANT_RANK["Q8_0"]:
        args.extend(["--tensor-type", "blk\\.[0-9]+\\.ple_.*=Q8_0"])
    if target_rank < QUANT_RANK["Q8_0"]:
        existing_hc = {arg for arg in args if not arg.startswith("--")}
        if bool(cka_recipe.get("has_linear_attn")):
            pattern = r"ssm_beta_alpha\.weight=Q8_0"
            if pattern not in existing_hc:
                args.extend(["--tensor-type", pattern])
                existing_hc.add(pattern)
        if bool(cka_recipe.get("has_hyper_connections")):
            pattern = (
                r"(blk\.[0-9]+\.hc_(attn|ffn)_(up|down_inject)|output_hc_(up|down))\.weight=Q8_0"
            )
            if pattern not in existing_hc:
                args.extend(["--tensor-type", pattern])
                existing_hc.add(pattern)
    if (loop_safe or bool(cka_recipe.get("is_looped"))) and target_rank < QUANT_RANK["Q8_0"]:
        existing = {arg for arg in args if not arg.startswith("--")}
        loop_patterns = [
            r"ssm_alpha\.weight=Q8_0",
            r"ssm_beta\.weight=Q8_0",
            r"loop_.*\.weight=Q8_0",
            r"state_update\.weight=Q8_0",
        ]
        if target_rank <= QUANT_RANK["Q4_K_M"] and (
            loop_safe or bool(cka_recipe.get("has_gdp_linear"))
        ):
            loop_patterns.extend(
                [
                    r"attn_v\.weight=Q5_K",
                    r"attn_gate\.weight=Q5_K",
                    r"ssm_out\.weight=Q5_K",
                ]
            )
        for pattern in loop_patterns:
            if pattern not in existing:
                args.extend(["--tensor-type", pattern])
                existing.add(pattern)
    return args


def parse_strata_config(raw: dict[str, Any] | Path | str | None) -> dict[str, Any]:
    """Normalize Schemas A/B/C of ``strata.toml`` (or JSON dict) into a flat dict."""
    if raw is None:
        return {}
    if isinstance(raw, (Path, str)):
        path = Path(raw).expanduser()
        if not path.is_file():
            return {}
        text = path.read_text(encoding="utf-8")
        data = json.loads(text) if path.suffix.lower() == ".json" else tomllib.loads(text)
    elif isinstance(raw, dict):
        data = dict(raw)
    else:
        return {}

    edited: set[int] = set(_as_int_set(data.get("edited_layers")))
    strata_sec = data.get("strata") if isinstance(data.get("strata"), dict) else {}
    edited |= _as_int_set(strata_sec.get("edited_layers"))
    tiers_sec = data.get("tiers") if isinstance(data.get("tiers"), dict) else {}
    vram_hot = tiers_sec.get("vram_hot") if isinstance(tiers_sec.get("vram_hot"), dict) else {}
    for entry in vram_hot.get("experts") or vram_hot.get("tensors") or ():
        m = _STRATA_HOT_LAYER_RE.search(str(entry))
        if m:
            edited.add(int(m.group(1)))

    router_bits = data.get("router_bits", strata_sec.get("router_bits"))
    model_sec = data.get("model") if isinstance(data.get("model"), dict) else {}
    is_moe = bool(
        data.get("is_moe")
        or strata_sec.get("is_moe")
        or model_sec.get("arch_kind") in ("moe", "looped_moe")
        or bool(vram_hot)
    )
    return {
        "edited_layers": sorted(edited),
        "router_bits": router_bits,
        "is_moe": is_moe,
        "model_id": str(
            model_sec.get("model_id") or strata_sec.get("model_id") or data.get("model_id") or ""
        ),
    }


def build_mlx_quant_manifest(
    cka_recipe: dict[str, Any] | None = None,
    strata_config: dict[str, Any] | None = None,
    *,
    default_bits: int = 4,
    group_size: int = 64,
    is_moe: bool = False,
    is_vlm: bool = False,
) -> dict[str, Any]:
    """Emit a declarative JSON-serializable Strata-MLX ``quant_predicate`` manifest."""
    cka = cka_recipe if isinstance(cka_recipe, dict) else {}
    strata = parse_strata_config(strata_config) if strata_config else {}
    q8_layers = sorted(
        _as_int_set(cka.get("q8_0_layers")) | _as_int_set(cka.get("boundary_layers"))
    )
    q6_layers = sorted(
        (
            _as_int_set(cka.get("q6_k_layers"))
            | _as_int_set(cka.get("selected_layers"))
            | _as_int_set(strata.get("edited_layers"))
        )
        - set(q8_layers)
    )
    eff_moe = bool(is_moe or cka.get("is_moe") or strata.get("is_moe"))
    router_bits = strata.get("router_bits")
    bits_int = int(default_bits)
    grp_int = int(group_size)

    # Emit ordered glob rules directly consumable by ``mlx_lm.convert --quant-predicate``.
    rules: list[dict[str, Any]] = [
        {"pattern": f"*{tok}*", "quantize": False} for tok in FROZEN_MLX_PATH_TOKENS
    ]
    router_rule_spec: dict[str, Any] = (
        {"bits": 8, "group_size": grp_int} if router_bits == 8 else {"quantize": False}
    )
    for sfx in _ROUTER_PATH_SUFFIXES:
        rules.append({"pattern": f"*{sfx}", **router_rule_spec})
    rules.append({"pattern": "*ffn_gate_inp*", **router_rule_spec})

    q6_or_selected = sorted(set(q6_layers) | _as_int_set(cka.get("selected_layers")))
    for l_idx in q8_layers:
        surg_stems = ["o_proj", "out_proj", "shared_expert", "mtp"]
        if not eff_moe:
            surg_stems.append("down_proj")
        for stem in surg_stems:
            rules.append({"pattern": f"*layers.{l_idx}.*{stem}*", "bits": 8, "group_size": grp_int})
        for cold_tok in _COLD_EXPERT_TOKENS:
            cold_bits = 6 if l_idx in q6_or_selected else bits_int
            rules.append(
                {
                    "pattern": f"*layers.{l_idx}.*{cold_tok}*",
                    "bits": cold_bits,
                    "group_size": grp_int,
                }
            )

    for l_idx in q6_or_selected:
        rules.append({"pattern": f"*layers.{l_idx}.*", "bits": 6, "group_size": grp_int})
    for hp_tok in _HIGH_PRECISION_TOKENS:
        rules.append({"pattern": f"*{hp_tok}*", "bits": 6, "group_size": grp_int})

    return {
        "schema": MLX_MANIFEST_SCHEMA,
        "mode": "affine",
        "bits": bits_int,
        "default_bits": bits_int,
        "group_size": grp_int,
        "is_moe": eff_moe,
        "is_vlm": bool(is_vlm),
        "has_ple": bool(cka.get("has_ple", False)),
        "router_bits": router_bits,
        "q8_layers": q8_layers,
        "q6_layers": q6_layers,
        "rules": rules,
        "frozen_path_tokens": list(FROZEN_MLX_PATH_TOKENS),
        "router_path_suffixes": list(_ROUTER_PATH_SUFFIXES),
        "high_precision_tokens": list(_HIGH_PRECISION_TOKENS),
        "cold_expert_tokens": list(_COLD_EXPERT_TOKENS),
    }


def build_strata_quant_predicate(
    cka_recipe: dict[str, Any] | None = None,
    strata_config: dict[str, Any] | None = None,
    *,
    default_bits: int = 4,
    group_size: int = 64,
    is_moe: bool = False,
):
    """Build the Strata tier-aware ``mlx_lm`` / ``mlx_vlm`` ``quant_predicate`` callable."""
    cka = cka_recipe if isinstance(cka_recipe, dict) else {}
    norm_strata = parse_strata_config(strata_config) if strata_config else {}

    q8_layers = _as_int_set(cka.get("q8_0_layers"))
    q6_layers = (
        _as_int_set(cka.get("q6_k_layers"))
        | _as_int_set(cka.get("selected_layers"))
        | _as_int_set(norm_strata.get("edited_layers"))
    )
    router_bits = (
        strata_config.get("router_bits")
        if isinstance(strata_config, dict) and "router_bits" in strata_config
        else norm_strata.get("router_bits")
    )
    eff_moe = bool(is_moe or cka.get("is_moe") or norm_strata.get("is_moe"))

    def predicate(
        path: str,
        module: Any,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> bool | dict[str, Any]:
        if not hasattr(module, "to_quantized"):
            return False

        lowered = str(path).lower()
        tail = _weight_tail_dim(module)

        def quant_config(bits: int) -> bool | dict[str, Any]:
            if tail is not None and group_size > 0 and tail % group_size != 0:
                return False
            return {"group_size": group_size, "bits": bits, "mode": "affine"}

        if any(token in lowered for token in FROZEN_MLX_PATH_TOKENS):
            return False

        is_router = lowered.endswith(_ROUTER_PATH_SUFFIXES) or "ffn_gate_inp" in lowered
        if is_router:
            return quant_config(8) if router_bits == 8 else False

        layer = _layer_index(lowered)

        if layer is not None and layer in q8_layers:
            is_cold_expert = any(token in lowered for token in _COLD_EXPERT_TOKENS)
            is_surgical = (
                "o_proj" in lowered
                or "out_proj" in lowered
                or "shared_expert" in lowered
                or "mtp" in lowered
                or ("down_proj" in lowered and not eff_moe)
            )
            if is_surgical and not is_cold_expert:
                return quant_config(8)

        if (layer is not None and layer in q6_layers) or any(
            token in lowered for token in _HIGH_PRECISION_TOKENS
        ):
            return quant_config(6)

        return quant_config(default_bits)

    return predicate


def predicate_from_mlx_manifest(manifest: dict[str, Any] | Path | str):
    """Reconstruct an ``mlx_lm`` ``quant_predicate`` callable from a JSON manifest."""
    if isinstance(manifest, (Path, str)):
        data = json.loads(Path(manifest).expanduser().read_text(encoding="utf-8"))
    else:
        data = dict(manifest)
    cka = {
        "q8_0_layers": list(data.get("q8_layers") or []),
        "q6_k_layers": list(data.get("q6_layers") or []),
        "has_ple": bool(data.get("has_ple", False)),
    }
    strata = {"router_bits": data.get("router_bits")}
    return build_strata_quant_predicate(
        cka,
        strata,
        default_bits=int(data.get("default_bits", 4)),
        group_size=int(data.get("group_size", 64)),
        is_moe=bool(data.get("is_moe", False)),
    )


def _synthesize_cka_from_hf_config(
    raw_cfg: dict[str, Any], strata: dict[str, Any]
) -> dict[str, Any]:
    text_cfg = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else {}
    eff = {**raw_cfg, **text_cfg}
    n_layers = int(eff.get("num_hidden_layers") or 0)
    selected = list(strata.get("edited_layers") or [])
    if not selected and n_layers > 0:
        lo = max(1, n_layers // 4)
        hi = max(lo + 1, (3 * n_layers) // 4)
        selected = list(range(lo, min(n_layers, hi)))
    boundary = sorted({0, n_layers - 1}) if n_layers > 0 else []
    n_top = int(math.ceil(len(selected) * 0.5)) if selected else 0
    q8_layers = sorted(set(selected[:n_top]) | set(boundary))
    q6_layers = sorted(set(selected) - set(q8_layers))
    layer_types = eff.get("layer_types") or []
    has_linear = bool(
        "linear_attention" in layer_types or any(str(k).startswith("linear_") for k in eff)
    )
    has_ple = bool(eff.get("ple_layer_ids") or ())
    num_loops = int(eff.get("n_recurrent_loops") or eff.get("num_loops") or 1)
    n_rec = int(eff.get("n_recurrent_layers") or eff.get("recurrent_layer_count") or 0)
    num_experts = int(
        eff.get("num_experts") or eff.get("n_routed_experts") or eff.get("num_local_experts") or 0
    )
    is_moe = bool(num_experts > 1 or strata.get("is_moe"))
    has_hc = bool(
        eff.get("hc_num_streams")
        or eff.get("hyper_connection")
        or any(str(k).startswith("hc_") for k in eff)
        or str(eff.get("model_type") or "").startswith("qwen4")
    )
    protected = ("attn_output", "ssm_out", "ffn_down") if has_linear else GGUF_PROTECTED_TENSORS
    assignments = []
    for layer in range(n_layers):
        if layer in q8_layers:
            assignments.append({"layer": layer, "quant": "Q8_0", "tensors": list(protected)})
        elif layer in q6_layers:
            assignments.append({"layer": layer, "quant": "Q6_K", "tensors": list(protected)})
    recipe: dict[str, Any] = {
        "default_quant": "Q4_K_M",
        "num_hidden_layers": n_layers,
        "selected_layers": selected,
        "boundary_layers": boundary,
        "q8_0_layers": q8_layers,
        "q6_k_layers": q6_layers,
        "layer_assignments": assignments,
        "protected_tensors": {"llama_cpp": list(protected)},
        "is_moe": is_moe,
    }
    if has_ple:
        recipe["has_ple"] = True
    if has_linear:
        recipe["has_linear_attn"] = True
    if has_hc:
        recipe["has_hyper_connections"] = True
    if num_loops > 1 or n_rec > 0:
        recipe["is_looped"] = True
        recipe["has_gdp_linear"] = bool(has_linear)
    return recipe


_GGUF_PRECISION_SUFFIX_RE = re.compile(
    r"-(?:BF16|F16|F32|FP16|FP32|(?:UD-)?I?Q\d_[A-Z0-9_]+|MXFP4_MOE)$",
    re.IGNORECASE,
)


def _clean_gguf_stem(filename: str) -> str:
    stem = Path(filename).name
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    cleaned = _GGUF_PRECISION_SUFFIX_RE.sub("", stem)
    return cleaned or stem or "model"


def _raw_cfg_from_gguf_inspect(report: dict[str, Any]) -> dict[str, Any]:
    arch = str(report.get("architecture") or "").lower()
    n_layers = int(report.get("block_count") or 0)
    is_moe = bool(report.get("is_moe", False))
    has_ple = bool(report.get("has_engram_ple", False))
    ssm_count = int(((report.get("roles") or {}).get("ssm_linear") or {}).get("tensor_count") or 0)
    is_looped = arch.startswith("dory") or any(
        isinstance(f, dict) and f.get("code") == "looped_gates_sub_q8"
        for f in (report.get("findings") or ())
    )
    has_linear = (
        ssm_count > 0
        or is_looped
        or arch
        in {
            "dory2",
            "qwen3next",
            "qwen3_5",
            "qwen3_5_moe",
            "qwen4",
            "mamba",
            "falcon_h1",
            "jamba",
        }
    )
    cfg: dict[str, Any] = {
        "model_type": arch,
        "num_hidden_layers": n_layers,
    }
    if has_linear:
        cfg["layer_types"] = ["linear_attention"]
    if is_looped:
        cfg["n_recurrent_loops"] = 2
    if is_moe:
        cfg["num_experts"] = 8
    if has_ple:
        cfg["ple_layer_ids"] = [0]
    return cfg


def resolve_quant_bundle(path_or_recipe: Path | str) -> dict[str, Any]:
    """Resolve quant bundle from a checkpoint dir, recipe, `.gguf`, or `hf://` URI."""
    raw_str = str(path_or_recipe).strip()
    is_remote_uri = raw_str.startswith(("hf://", "https://", "http://"))
    target = Path(raw_str).expanduser() if not is_remote_uri else Path(raw_str)
    is_hf_slug = (
        not is_remote_uri
        and not target.exists()
        and re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/.*)?$", raw_str) is not None
    )

    ckpt_dir: Path | None = None
    cka_recipe: dict[str, Any] = {}
    strata_cfg: dict[str, Any] = {}
    raw_cfg: dict[str, Any] = {}
    source_gguf: Path | None = None
    resolved_gguf_name: str | None = None

    if is_remote_uri or is_hf_slug:
        from sml.inspect_cli import inspect_gguf_target

        report = inspect_gguf_target(raw_str)
        raw_cfg = _raw_cfg_from_gguf_inspect(report)
        resolved_gguf_name = str(report.get("resolved_file") or Path(raw_str).name)
    elif not target.exists():
        raise FileNotFoundError(f"Quantization target not found: {target}")
    elif target.is_file():
        ckpt_dir = target.parent
        suffix_low = target.suffix.lower()
        if suffix_low == ".gguf":
            from sml.inspect_cli import inspect_gguf_target

            source_gguf = target
            resolved_gguf_name = target.name
            report = inspect_gguf_target(target)
            raw_cfg = _raw_cfg_from_gguf_inspect(report)
            sib_strata = ckpt_dir / "strata.toml"
            if sib_strata.is_file():
                strata_cfg = parse_strata_config(sib_strata)
            sib_cka = ckpt_dir / "cka_quant_recipe.json"
            if sib_cka.is_file():
                cka_recipe = json.loads(sib_cka.read_text(encoding="utf-8"))
        elif suffix_low == ".toml":
            strata_cfg = parse_strata_config(target)
            sib_cka = ckpt_dir / "cka_quant_recipe.json"
            if sib_cka.is_file():
                cka_recipe = json.loads(sib_cka.read_text(encoding="utf-8"))
        elif suffix_low == ".json":
            loaded = json.loads(target.read_text(encoding="utf-8"))
            if "q8_0_layers" in loaded or "layer_assignments" in loaded:
                cka_recipe = loaded
            else:
                raw_cfg = loaded
            sib_strata = ckpt_dir / "strata.toml"
            if sib_strata.is_file():
                strata_cfg = parse_strata_config(sib_strata)
        else:
            raise ValueError(f"Unsupported recipe file extension: {target}")
    else:
        ckpt_dir = target
        cka_path = ckpt_dir / "cka_quant_recipe.json"
        strata_path = ckpt_dir / "strata.toml"
        cfg_path = ckpt_dir / "config.json"
        if strata_path.is_file():
            strata_cfg = parse_strata_config(strata_path)
        if cka_path.is_file():
            cka_recipe = json.loads(cka_path.read_text(encoding="utf-8"))
        if cfg_path.is_file():
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    if not raw_cfg and ckpt_dir is not None and (ckpt_dir / "config.json").is_file():
        raw_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))

    if not cka_recipe:
        if raw_cfg or strata_cfg:
            cka_recipe = _synthesize_cka_from_hf_config(raw_cfg, strata_cfg)
        else:
            raise FileNotFoundError(
                f"No cka_quant_recipe.json, strata.toml, or config.json found in {target}"
            )

    archs = [str(a) for a in (raw_cfg.get("architectures") or ())]
    is_vlm = bool(
        "vision_config" in raw_cfg
        or "audio_config" in raw_cfg
        or any(a.endswith("ForConditionalGeneration") for a in archs)
    )
    text_cfg = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else {}
    eff = {**raw_cfg, **text_cfg}
    num_experts = int(
        eff.get("num_experts") or eff.get("n_routed_experts") or eff.get("num_local_experts") or 0
    )
    is_moe = bool(
        cka_recipe.get("is_moe")
        or strata_cfg.get("is_moe")
        or num_experts > 1
        or any("moe" in a.lower() for a in archs)
    )
    if bool(eff.get("ple_layer_ids") or ()) and not cka_recipe.get("has_ple"):
        cka_recipe = {**cka_recipe, "has_ple": True}

    return {
        "ckpt_dir": ckpt_dir,
        "cka_recipe": cka_recipe,
        "strata_config": strata_cfg,
        "is_moe": is_moe,
        "is_vlm": is_vlm,
        "source_gguf": source_gguf,
        "resolved_gguf_name": resolved_gguf_name,
    }


@dataclass(frozen=True)
class QuantPlan:
    """Resolved execution plan for ``tenet quant`` (`gguf` or `mlx`)."""

    backend: str
    ckpt_dir: Path | None
    output_path: Path
    target_quant: str
    bits: int
    group_size: int
    is_moe: bool
    is_vlm: bool
    has_ple: bool
    tensor_type_args: list[str]
    argv: list[str]
    shell_command: str
    mlx_manifest: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "ckpt_dir": str(self.ckpt_dir) if self.ckpt_dir is not None else None,
            "output_path": str(self.output_path),
            "target_quant": self.target_quant,
            "bits": self.bits,
            "group_size": self.group_size,
            "is_moe": self.is_moe,
            "is_vlm": self.is_vlm,
            "has_ple": self.has_ple,
            "tensor_type_args": list(self.tensor_type_args),
            "argv": list(self.argv),
            "shell_command": self.shell_command,
            "mlx_manifest": self.mlx_manifest,
        }


def build_quant_plan(
    path_or_recipe: Path | str,
    *,
    backend: str = "gguf",
    target_quant: str = "Q4_K_M",
    bits: int = 4,
    group_size: int = 64,
    input_gguf: Path | str | None = None,
    output_path: Path | str | None = None,
    imatrix_path: Path | str | None = None,
    moe_override: bool | None = None,
    vlm_override: bool | None = None,
    quantize_bin: str = "llama-quantize",
    loop_safe: bool = False,
) -> QuantPlan:
    """Build a deterministic ``gguf`` or ``mlx`` quantization plan."""
    bundle = resolve_quant_bundle(path_or_recipe)
    ckpt_dir: Path | None = bundle["ckpt_dir"]
    cka_recipe: dict[str, Any] = bundle["cka_recipe"]
    strata_cfg: dict[str, Any] = bundle["strata_config"]
    is_moe = bool(moe_override) if moe_override is not None else bool(bundle["is_moe"])
    is_vlm = bool(vlm_override) if vlm_override is not None else bool(bundle["is_vlm"])
    has_ple = bool(cka_recipe.get("has_ple", False))
    source_gguf: Path | None = bundle.get("source_gguf")
    resolved_gguf_name: str | None = bundle.get("resolved_gguf_name")
    if source_gguf is not None:
        stem = _clean_gguf_stem(source_gguf.name)
    elif resolved_gguf_name:
        stem = _clean_gguf_stem(resolved_gguf_name)
    else:
        stem = ckpt_dir.name if ckpt_dir is not None else "model"

    if backend == "gguf":
        quant_upper = target_quant.upper()
        t_args = build_tensor_type_args(cka_recipe, quant_upper, is_moe=is_moe, loop_safe=loop_safe)
        if input_gguf is not None:
            resolved_in = Path(input_gguf).expanduser()
        elif source_gguf is not None:
            resolved_in = source_gguf
        elif resolved_gguf_name:
            resolved_in = Path(resolved_gguf_name)
        else:
            resolved_in = (ckpt_dir or Path(".")) / f"{stem}-F16.gguf"
        resolved_out = (
            Path(output_path).expanduser()
            if output_path is not None
            else (ckpt_dir or Path(".")) / f"{stem}-{quant_upper}.gguf"
        )
        argv = [quantize_bin]
        if imatrix_path is not None:
            argv.extend(["--imatrix", str(Path(imatrix_path).expanduser())])
        argv.extend(t_args)
        argv.extend([str(resolved_in), str(resolved_out), quant_upper])
        return QuantPlan(
            backend="gguf",
            ckpt_dir=ckpt_dir,
            output_path=resolved_out,
            target_quant=quant_upper,
            bits=bits,
            group_size=group_size,
            is_moe=is_moe,
            is_vlm=is_vlm,
            has_ple=has_ple,
            tensor_type_args=t_args,
            argv=argv,
            shell_command=shlex.join(argv),
            mlx_manifest=None,
        )

    if backend == "mlx":
        if ckpt_dir is None:
            raise ValueError("MLX quantization requires a checkpoint directory")
        resolved_out = (
            Path(output_path).expanduser()
            if output_path is not None
            else ckpt_dir.parent / f"{stem}-MLX-{bits}bit"
        )
        manifest = build_mlx_quant_manifest(
            cka_recipe,
            strata_cfg,
            default_bits=bits,
            group_size=group_size,
            is_moe=is_moe,
            is_vlm=is_vlm,
        )
        argv = [
            "tenet",
            "quant",
            str(ckpt_dir),
            "--backend",
            "mlx",
            "--bits",
            str(bits),
            "--group-size",
            str(group_size),
            "--output",
            str(resolved_out),
            "--execute",
        ]
        if is_moe:
            argv.append("--moe")
        if is_vlm:
            argv.append("--vlm")
        return QuantPlan(
            backend="mlx",
            ckpt_dir=ckpt_dir,
            output_path=resolved_out,
            target_quant=f"MLX-{bits}BIT",
            bits=bits,
            group_size=group_size,
            is_moe=is_moe,
            is_vlm=is_vlm,
            has_ple=has_ple,
            tensor_type_args=[],
            argv=argv,
            shell_command=shlex.join(argv),
            mlx_manifest=manifest,
        )

    raise ValueError(f"Unsupported backend: {backend!r} (expected 'gguf' or 'mlx')")


def execute_quant_plan(plan: QuantPlan) -> None:
    """Execute a resolved ``QuantPlan`` (`llama-quantize` or `mlx_lm`/`mlx_vlm`)."""
    if plan.backend == "gguf":
        in_path = Path(plan.argv[-3])
        if not in_path.is_file():
            raise FileNotFoundError(
                f"Input GGUF file not found: {in_path} (pass --input-gguf <file.gguf>)"
            )
        plan.output_path.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(plan.argv, capture_output=True, text=True)
        if proc.returncode != 0:
            combined = f"{proc.stdout or ''}\n{proc.stderr or ''}".strip()
            if "unknown model architecture" in combined.lower():
                arch_line = next(
                    (
                        ln.strip()
                        for ln in combined.splitlines()
                        if "unknown model architecture" in ln.lower()
                    ),
                    combined.splitlines()[-1] if combined else "unknown model architecture",
                )
                raise RuntimeError(
                    f"{plan.argv[0]} does not support this GGUF architecture ({arch_line}); "
                    "pass --quantize-bin <path-to-architecture-fork/llama-quantize>."
                )
            if proc.stdout:
                print(proc.stdout, end="")
            if proc.stderr:
                import sys

                print(proc.stderr, end="", file=sys.stderr)
            raise subprocess.CalledProcessError(
                proc.returncode, plan.argv, output=proc.stdout, stderr=proc.stderr
            )
        return

    if plan.backend == "mlx":
        if plan.ckpt_dir is None or plan.mlx_manifest is None:
            raise ValueError("Invalid MLX QuantPlan: missing ckpt_dir or mlx_manifest")
        predicate = predicate_from_mlx_manifest(plan.mlx_manifest)
        if plan.is_vlm:
            try:
                from mlx_vlm.convert import convert as convert_vlm
            except ImportError as exc:
                raise RuntimeError(
                    "mlx-vlm is required to quantize VLM checkpoints (`pip install mlx-vlm`)."
                ) from exc
            convert_vlm(
                str(plan.ckpt_dir),
                str(plan.output_path),
                quantize=True,
                q_bits=plan.bits,
                q_group_size=plan.group_size,
                quant_predicate=predicate,
            )
        else:
            try:
                from mlx_lm import convert as convert_lm
            except ImportError as exc:
                raise RuntimeError(
                    "mlx-lm is required to quantize MLX checkpoints (`pip install mlx-lm`)."
                ) from exc
            convert_lm(
                str(plan.ckpt_dir),
                str(plan.output_path),
                quantize=True,
                q_bits=plan.bits,
                q_group_size=plan.group_size,
                quant_predicate=predicate,
            )
        return

    raise ValueError(f"Unsupported backend: {plan.backend!r}")
