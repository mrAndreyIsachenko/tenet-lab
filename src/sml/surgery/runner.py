"""Tenet subspace-surgery pipeline driver (inspect -> calibrate -> apply -> bundle)."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open

from sml.hub.model_card import generate_community_tenet_model_card
from sml.hub.release import build_cka_quant_recipe
from sml.hub.strata_bundle import build_strata_tier_profile, render_strata_toml
from sml.hub.validator import resolve_text_config, strip_layer_prefix
from sml.presets import load_preset
from sml.surgery.looped import (
    is_drafter_weight_key,
    synchronize_speculative_drafter_streaming,
)
from sml.surgery.subspace import (
    LancetRecipe,
    UnsupportedForwardArchError,
    apply_lancet_recipe_streaming,
    apply_moe_lancet_recipe_streaming,
    calibrate_streaming_moe_basis_from_activations,
    save_lancet_recipe,
)

EX_CONFIG = 78

_EXPERT_ID_RE = re.compile(r"\.experts\.(\d+)\.(?:down_proj|w2)\.weight$")
_PACKED_EXPERT_RE = re.compile(r"experts\.(?:down_proj(?:\.weight)?|w2_weight)$")
_EXPERT_CFG_KEYS = (
    "num_local_experts",
    "num_experts",
    "n_routed_experts",
    "num_routed_experts",
)
_HIDDEN_SIZE_PROBES = (
    "self_attn.o_proj.weight",
    "attn.wo_ud.weight",
    "mlp.down_proj.weight",
    "linear_attn.out_proj.weight",
    "self_attn.linear_attn.out_proj.weight",
    "gdn.out_proj.weight",
    "mlp.shared_expert.down_proj.weight",
)
_VLM_MARKERS = (
    "vision_tower",
    "vision_model",
    "visual",
    "multi_modal_projector",
    "audio_tower",
    "audio_model",
)


class TenetConfigError(RuntimeError):
    """Configuration / environment problem that must abort before heavy work."""

    exit_code = EX_CONFIG


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _layer_index(key: str) -> int | None:
    try:
        idx, _rest = strip_layer_prefix(key)
    except (ValueError, TypeError):
        return None
    if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
        return None
    return idx


def _scan_shard_keys(model_dir: Path) -> dict[str, str]:
    """Map tensor key -> shard filename without loading full weights."""
    key_to_shard: dict[str, str] = {}
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = _read_json(index_path)
        weight_map = index.get("weight_map", index)
        for key, shard in weight_map.items():
            key_to_shard[str(key)] = str(shard)
        return key_to_shard
    for shard_path in sorted(model_dir.glob("*.safetensors")):
        if shard_path.name in {"lancet_basis.safetensors", "column_moments.safetensors"}:
            continue
        with safe_open(shard_path, framework="pt") as handle:
            for key in list(handle.keys()):
                key_to_shard[str(key)] = shard_path.name
    return key_to_shard


def _infer_num_experts(text_cfg: dict[str, Any], key_to_shard: dict[str, str]) -> int | None:
    for cfg_key in _EXPERT_CFG_KEYS:
        value = text_cfg.get(cfg_key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value > 0:
            return value
    layer0_ids: set[int] = set()
    for key in key_to_shard:
        if _layer_index(key) != 0:
            continue
        match = _EXPERT_ID_RE.search(key)
        if match:
            layer0_ids.add(int(match.group(1)))
    if layer0_ids:
        return len(layer0_ids)
    return None  # 3D packed experts are resolved by the caller via safe_open


def inspect_checkpoint_topology(model_dir: Path | str) -> dict[str, Any]:
    """Inspect a checkpoint's config + shard headers without loading full weights."""
    root = Path(model_dir).expanduser()
    raw_cfg_path = root / "config.json"
    raw_cfg = _read_json(raw_cfg_path) if raw_cfg_path.is_file() else {}
    text_cfg = dict(resolve_text_config(raw_cfg))

    key_to_shard = _scan_shard_keys(root)

    num_hidden_layers = text_cfg.get("num_hidden_layers")
    if isinstance(num_hidden_layers, bool) or not isinstance(num_hidden_layers, int):
        layer_idxs = [idx for idx in (_layer_index(k) for k in key_to_shard) if idx is not None]
        num_hidden_layers = (max(layer_idxs) + 1) if layer_idxs else None

    hidden_size = text_cfg.get("hidden_size")
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int):
        hidden_size = None
        for key in key_to_shard:
            if not key.endswith(_HIDDEN_SIZE_PROBES):
                continue
            with safe_open(root / key_to_shard[key], framework="pt") as handle:
                shape = handle.get_slice(key).get_shape()
            if shape and len(shape) == 2 and shape[0] > 0:
                hidden_size = int(shape[0])
                break

    num_experts = _infer_num_experts(text_cfg, key_to_shard)
    if num_experts is None:
        for key in key_to_shard:
            if not _PACKED_EXPERT_RE.search(key):
                continue
            with safe_open(root / key_to_shard[key], framework="pt") as handle:
                shape = handle.get_slice(key).get_shape()
            if shape and len(shape) == 3:
                num_experts = int(shape[0])
                break

    num_loop_ticks = text_cfg.get("num_loop_ticks") or raw_cfg.get("num_loop_ticks")
    architectures = [str(a) for a in (raw_cfg.get("architectures") or [])]

    arch_kind = "dense"
    if num_experts:
        archs_lower = [a.lower() for a in architectures]
        looped = (num_loop_ticks or 1) > 1 or any("loop" in a for a in archs_lower)
        arch_kind = "looped_moe" if looped else "moe"

    is_vlm = bool(
        "vision_config" in raw_cfg
        or "audio_config" in raw_cfg
        or any(marker in key.lower() for key in key_to_shard for marker in _VLM_MARKERS)
    )

    has_mtp = (root / "mtp.safetensors").is_file() or any(
        is_drafter_weight_key(key, num_hidden_layers=num_hidden_layers or None)
        for key in key_to_shard
    )

    has_linear_attn = bool(
        "linear_attention" in (text_cfg.get("layer_types") or ())
        or any(str(k).startswith("linear_") for k in text_cfg)
        or any(
            token in key
            for key in key_to_shard
            for token in (".linear_attn.", ".gdn.", ".deltanet.")
        )
    )

    return {
        "num_hidden_layers": num_hidden_layers,
        "hidden_size": hidden_size,
        "num_experts": num_experts,
        "num_loop_ticks": num_loop_ticks,
        "architectures": architectures,
        "arch_kind": arch_kind,
        "is_vlm": is_vlm,
        "has_mtp": has_mtp,
        "has_linear_attn": has_linear_attn,
        "key_to_shard": key_to_shard,
    }


def _resolve_source(model_id_or_path: str | Path) -> tuple[Path, str]:
    src_path = Path(model_id_or_path).expanduser()
    if src_path.is_dir():
        src_dir = src_path
        raw_cfg = _read_json(src_dir / "config.json")
        name_or_path = str(raw_cfg.get("_name_or_path") or "")
        if name_or_path and not Path(name_or_path).expanduser().is_dir():
            base_model = name_or_path
        else:
            base_model = src_dir.name
        return src_dir, base_model
    base_model = str(model_id_or_path)
    src_dir = Path(
        snapshot_download(
            repo_id=base_model,
            ignore_patterns=["*.gguf", "*.bin", "*.pth", "*.h5", "*.msgpack", "original/*"],
        )
    )
    return src_dir, base_model


def _release_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mps = getattr(torch, "mps", None)
    if mps is not None and hasattr(mps, "is_available") and mps.is_available():
        mps.empty_cache()


def _probes_sha256(anchor_texts: list[str], target_pairs: list[tuple[str, str]]) -> str:
    payload = json.dumps(
        {
            "anchors": sorted(anchor_texts),
            "targets": sorted([list(pair) for pair in target_pairs]),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _expert_id_sort_key(expert_id: str) -> tuple[int, int | str]:
    if expert_id.isdigit():
        return (0, int(expert_id))
    return (1, expert_id)


def _choose_target_layers(
    selected_layers: Sequence[int] | None, num_hidden_layers: int | None
) -> list[int]:
    if selected_layers is not None:
        return [int(idx) for idx in selected_layers]
    n = int(num_hidden_layers or 0)
    if n <= 3:
        return list(range(n))
    return list(range(max(1, n // 4), max(2, (3 * n + 3) // 4)))


def run_tenet_surgery(
    model_id_or_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    preset: str | None = "default",
    config_path: str | Path | None = None,
    scale: float | None = None,
    selected_layers: Sequence[int] | None = None,
    load_in_4bit: bool = False,
    trust_remote_code: bool = False,
    push_to_hub: str | None = None,
    public: bool = False,
    max_prompts_per_group: int = 24,
    quant_snap: bool = False,
    column_gating: bool | None = None,
) -> dict[str, Any]:
    """Run the full Tenet surgery pipeline and bundle launchable artifacts."""
    if load_in_4bit:
        cuda_ok = bool(torch.cuda.is_available())
        bnb_ok = importlib.util.find_spec("bitsandbytes") is not None
        if not (cuda_ok and bnb_ok):
            raise TenetConfigError("Install tenet-lab[bnb] on Linux CUDA to use --load-in-4bit.")

    src_dir, base_model = _resolve_source(model_id_or_path)

    if output_dir is not None:
        output_path = Path(output_dir).expanduser()
    else:
        output_path = Path.cwd() / f"{base_model.split('/')[-1]}-Tenet"
    output_path.mkdir(parents=True, exist_ok=True)
    resolved_model_id = push_to_hub or output_path.name

    preset_cfg = load_preset(
        None if config_path else preset,
        config_path=config_path,
        max_prompts_per_group=max_prompts_per_group,
    )
    effective_scale = float(scale) if scale is not None else float(preset_cfg["scale"])
    effective_column_gating = (
        bool(preset_cfg.get("column_gating", False))
        if column_gating is None
        else bool(column_gating)
    )

    topology = inspect_checkpoint_topology(src_dir)
    num_hidden_layers = topology["num_hidden_layers"]
    is_moe = topology["arch_kind"] in ("moe", "looped_moe")
    target_layers = _choose_target_layers(selected_layers, num_hidden_layers)

    import inspect

    _calib_params = inspect.signature(calibrate_streaming_moe_basis_from_activations).parameters
    _calib_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in _calib_params.values())
    calib_kwargs: dict[str, Any] = {}
    if _calib_var_kw or "min_selectivity_threshold" in _calib_params:
        calib_kwargs["min_selectivity_threshold"] = float(preset_cfg["min_selectivity_threshold"])
    if _calib_var_kw or "collect_column_moments" in _calib_params:
        calib_kwargs["collect_column_moments"] = effective_column_gating
    try:
        layer_bases_raw, expert_profiles, calib_meta = (
            calibrate_streaming_moe_basis_from_activations(
                str(src_dir),
                target_layers,
                num_experts=topology["num_experts"],
                looped=(topology["arch_kind"] == "looped_moe"),
                loop_ticks=int(topology["num_loop_ticks"] or 3),
                pool_mode=preset_cfg["pool_mode"],
                allow_weight_svd_fallback=False,
                max_prompts_per_group=max_prompts_per_group,
                trust_remote_code=trust_remote_code,
                load_in_4bit=load_in_4bit,
                anchor_texts=list(preset_cfg["anchor_texts"]),
                target_pairs=list(preset_cfg["target_pairs"]),
                **calib_kwargs,
            )
        )
    except (UnsupportedForwardArchError, ValueError, OSError, ImportError, RuntimeError) as exc:
        cause = str(exc.__cause__ or "")
        if "trust_remote_code" in str(exc) or "trust_remote_code" in cause:
            raise TenetConfigError(
                f"Model requires custom remote code; re-run with --trust-remote-code: {exc}"
            ) from exc
        raise

    _release_vram()

    d_model = int(topology["hidden_size"] or 0)
    basis_per_layer: dict[int, torch.Tensor] = {}
    for idx, basis in dict(layer_bases_raw).items():
        row = torch.as_tensor(basis, dtype=torch.float32).detach().cpu()
        if row.dim() == 1:
            row = row.unsqueeze(0)
        row = row / row.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
        basis_per_layer[int(idx)] = row.contiguous()
    final_selected = sorted(basis_per_layer)

    recipe = LancetRecipe(
        model_id=resolved_model_id,
        base_model=base_model,
        extraction_mode="streaming_activation",
        d_model=d_model,
        num_layers=int(num_hidden_layers or (max(final_selected) + 1 if final_selected else 0)),
        scale=effective_scale,
        top_k_layers=len(final_selected),
        selected_layers=final_selected,
        layer_weights={idx: 1.0 for idx in final_selected},
        basis_per_layer=basis_per_layer,
        probes_sha256=_probes_sha256(
            list(preset_cfg["anchor_texts"]), list(preset_cfg["target_pairs"])
        ),
    )

    column_moments = (
        (calib_meta or {}).get("column_moments") if isinstance(calib_meta, dict) else None
    )
    signed_target_dirs = (
        (calib_meta or {}).get("signed_target_dirs") if isinstance(calib_meta, dict) else None
    )

    cg_kwargs: dict[str, Any] = (
        {
            "column_gating": True,
            "column_moments": column_moments,
            "signed_target_dirs": signed_target_dirs,
        }
        if effective_column_gating
        else {}
    )

    if is_moe:
        apply_result = apply_moe_lancet_recipe_streaming(
            src_dir,
            output_path,
            basis_per_layer,
            expert_profiles,
            scale=effective_scale,
            min_selectivity_threshold=float(preset_cfg["min_selectivity_threshold"]),
            shared_expert_damping=float(preset_cfg["shared_expert_damping"]),
            quant_snap=quant_snap,
            **cg_kwargs,
        )
    else:
        apply_result = apply_lancet_recipe_streaming(
            src_dir,
            output_path,
            recipe,
            quant_snap=quant_snap,
            **cg_kwargs,
        )

    if topology["has_mtp"]:
        synchronize_speculative_drafter_streaming(
            output_path,
            basis_per_layer,
            output_dir=output_path,
            scale=effective_scale,
            num_hidden_layers=num_hidden_layers,
        )

    save_lancet_recipe(recipe, output_path)

    if is_moe:
        flat_profiles: dict[str, dict[str, float]] = {}
        cka_scores: dict[str, float] = {}
        for idx, prof in sorted(dict(expert_profiles).items(), key=lambda kv: int(kv[0])):
            meta = dict(prof or {})
            f_target = dict(meta.get("f_target") or meta.get("target_freqs") or {})
            f_anchor = dict(meta.get("f_anchor") or meta.get("anchor_freqs") or {})
            sel_weights = meta.get("selective_weights")
            if isinstance(sel_weights, torch.Tensor):
                sel_list = [float(v) for v in sel_weights.detach().cpu().reshape(-1).tolist()]
            elif isinstance(sel_weights, (list, tuple)):
                sel_list = [float(v) for v in sel_weights]
            else:
                sel_dict = dict(meta.get("selectivity") or {})
                n_fb = int(meta.get("num_experts") or len(sel_dict) or 0)
                sel_list = [float(sel_dict.get(str(e), sel_dict.get(e, 0.0))) for e in range(n_fb)]
            n_exp = int(meta.get("num_experts") or len(sel_list))
            for e in range(n_exp):
                key = f"layer_{int(idx)}.expert_{e}"
                act = float(f_target.get(str(e), f_target.get(e, 0.0))) + float(
                    f_anchor.get(str(e), f_anchor.get(e, 0.0))
                )
                flat_profiles[key] = {"activity": act}
                cka_scores[key] = sel_list[e] if e < len(sel_list) else 0.0
        output_stem = output_path.name
        tier_profile = build_strata_tier_profile(flat_profiles, cka_scores)
        toml_text = render_strata_toml(
            output_stem,
            base_model,
            tier_profile,
            gguf_filename=f"{output_stem}-Q4_K_M.gguf",
        )
        (output_path / "strata.toml").write_text(toml_text, encoding="utf-8")

    quant_recipe = build_cka_quant_recipe(
        final_selected,
        int(num_hidden_layers or 0),
        is_moe=is_moe,
        has_linear_attn=bool(topology.get("has_linear_attn", False)),
    )
    quant_recipe_path = output_path / "cka_quant_recipe.json"
    quant_recipe_path.write_text(
        json.dumps(quant_recipe, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    moe_flag = " --moe" if is_moe else ""
    output_stem = output_path.name
    quantize_script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'TARGET_QUANT="${1:-Q4_K_M}"\n'
        f'INPUT_GGUF="${{2:-$SCRIPT_DIR/{output_stem}-F16.gguf}}"\n'
        f'OUTPUT_GGUF="${{3:-$SCRIPT_DIR/{output_stem}-${{TARGET_QUANT}}.gguf}}"\n'
        "GGUF_ARGS=()\n"
        "while IFS= read -r arg; do\n"
        '  [ -n "$arg" ] && GGUF_ARGS+=("$arg")\n'
        "done < <(python3 -m sml.tenet_cli print-gguf-args"
        ' --recipe "$SCRIPT_DIR/cka_quant_recipe.json" --target-quant "$TARGET_QUANT"'
        + moe_flag
        + ")\n"
        'exec llama-quantize "${GGUF_ARGS[@]}" "$INPUT_GGUF" "$OUTPUT_GGUF" "$TARGET_QUANT"\n'
    )
    script_path = output_path / "quantize_tenet.sh"
    script_path.write_text(quantize_script, encoding="utf-8")
    script_path.chmod(0o755)

    serializable_calib_meta: dict[str, Any] = {}
    if isinstance(calib_meta, dict):
        serializable_calib_meta = {
            k: v for k, v in calib_meta.items() if k not in ("column_moments", "signed_target_dirs")
        }
        if isinstance(signed_target_dirs, dict):
            serializable_calib_meta["signed_target_dir_layers"] = len(signed_target_dirs)
        if isinstance(column_moments, dict):
            serializable_calib_meta["column_moments_layers"] = len(column_moments)

    readme_text = generate_community_tenet_model_card(
        resolved_model_id,
        base_model,
        metrics=apply_result if isinstance(apply_result, dict) else None,
        preset=str(preset_cfg.get("name") or "default"),
        recipe_metadata={
            "scale": effective_scale,
            "selected_layers": final_selected,
            "arch_kind": topology["arch_kind"],
            "probes_sha256": recipe.probes_sha256,
            "calibration": serializable_calib_meta,
        },
        is_moe=is_moe,
        has_mtp=bool(topology["has_mtp"]),
        is_vlm=bool(topology["is_vlm"]),
    )
    (output_path / "README.md").write_text(readme_text, encoding="utf-8")

    if push_to_hub:
        api = HfApi()
        api.create_repo(repo_id=push_to_hub, repo_type="model", private=not public, exist_ok=True)
        api.upload_folder(repo_id=push_to_hub, folder_path=str(output_path), repo_type="model")

    return {
        "output_dir": str(output_path),
        "model_id": resolved_model_id,
        "base_model": base_model,
        "selected_layers": final_selected,
        "arch_kind": topology["arch_kind"],
        "is_moe": is_moe,
        "has_mtp": bool(topology["has_mtp"]),
        "is_vlm": bool(topology["is_vlm"]),
        "scale": effective_scale,
        "probes_sha256": recipe.probes_sha256,
        "calibration": serializable_calib_meta,
    }


__all__ = ["EX_CONFIG", "TenetConfigError", "inspect_checkpoint_topology", "run_tenet_surgery"]
