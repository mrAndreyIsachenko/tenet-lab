"""Streaming Lancet -> PEFT LoRA export.

Turns the bi-projected Lancet subspace basis (one orthonormal ``U_l`` per
edited layer) into a provider-ready LoRA adapter without materialising the
full checkpoint: shards are opened one at a time with
``safetensors.safe_open`` and only edited tensors are touched.

The adapter is exact w.r.t. the full-weight surgery

    W' = W - scale * U_eff^T (U_eff W)

which factorises as ``B = -U_eff^T`` (out x k) and ``A = (U_eff W) * scale``
(k x in). ``k_l <= r`` per layer, so every layer is zero-padded along the
rank axis to the global ``r``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import safe_open, save_file

try:
    from sml.hub.validator import resolve_text_config
except Exception:  # pragma: no cover - standalone fallback

    def resolve_text_config(raw_cfg: Mapping[str, Any]) -> dict[str, Any]:  # type: ignore[misc]
        sub = raw_cfg.get("text_config")
        return dict(sub) if isinstance(sub, Mapping) else dict(raw_cfg)


try:
    from sml.surgery.looped import is_drafter_weight_key
except Exception:  # pragma: no cover - standalone fallback

    def is_drafter_weight_key(key: str, num_hidden_layers: int | None = None) -> bool:  # type: ignore[misc]
        low = key.lower()
        if low.startswith("mtp.") or ".mtp." in low:
            return True
        if num_hidden_layers is not None and num_hidden_layers > 0:
            m = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
            if m and int(m.group(1)) >= int(num_hidden_layers):
                return True
        return False


try:  # Canonical helpers; the module stays importable without them.
    from sml.surgery.subspace import (  # type: ignore[attr-defined]
        NON_WEIGHT_SAFETENSORS,
        LancetRecipe,
        _orthonormalize_basis,
        _pullback_latent_dirs_and_target,
        compute_soft_column_gates,
        save_lancet_recipe,
    )
    from sml.surgery.subspace import (
        _is_moe_layer_indicator_key as _subspace_is_moe_indicator,
    )
except Exception:  # pragma: no cover - standalone / partial installs
    NON_WEIGHT_SAFETENSORS = frozenset({"lancet_basis.safetensors", "column_moments.safetensors"})
    LancetRecipe = None  # type: ignore[assignment]
    save_lancet_recipe = None  # type: ignore[assignment]
    compute_soft_column_gates = None  # type: ignore[assignment]
    _subspace_is_moe_indicator = None  # type: ignore[assignment]

    def _pullback_latent_dirs_and_target(
        orig_w_up: torch.Tensor | None,
        base_dirs: list[torch.Tensor],
        expert_out_dim: int,
        signed_target_dir: torch.Tensor | None = None,
        *,
        eps: float = 1e-8,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:  # type: ignore[misc]
        return list(base_dirs), signed_target_dir

    def _orthonormalize_basis(
        basis: Sequence[torch.Tensor] | torch.Tensor,
        *,
        device: torch.device | str | None = None,
        eps: float = 1e-8,
    ) -> list[torch.Tensor]:  # type: ignore[misc]
        rows = list(basis) if isinstance(basis, (list, tuple)) else [basis]
        rows = [
            torch.as_tensor(r).reshape(-1).to(torch.float32)
            for r in rows
            if torch.as_tensor(r).numel() > 0
        ]
        if not rows:
            return []
        if device is not None:
            rows = [r.to(device) for r in rows]
        out: list[torch.Tensor] = []
        for row in rows:
            vec = row.clone()
            for prev in out:
                vec = vec - torch.dot(vec, prev) * prev
            norm = float(vec.norm().item())
            if norm > eps:
                out.append(vec / norm)
        return out


LORA_FORMATS = ("peft", "vllm", "2d-only", "gguf")
"""Supported adapter layouts: PEFT-3D, vLLM-3D, 2D-only and native llama.cpp GGUF."""

_ADAPTER_WEIGHTS = frozenset({"adapter_model.safetensors", "adapter_model.bin"})
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")
_FORBIDDEN_FILES = frozenset({"config.json", "model.safetensors.index.json"})

_EXPERT_PROFILE_KEYS = ("selectivity", "s_e", "weight", "scale")
_VLM_SEGMENTS = frozenset(
    {
        "vision_tower",
        "vision_model",
        "visual",
        "multi_modal_projector",
        "audio_tower",
        "audio_model",
    }
)


def _is_non_text_key(key: str) -> bool:
    parts = key.lower().split(".")
    return any(seg in _VLM_SEGMENTS or seg.startswith(("vision_", "audio_")) for seg in parts)


def _should_skip_weight_key(key: str, *, num_layers: int | None) -> bool:
    return _is_non_text_key(key) or is_drafter_weight_key(key, num_hidden_layers=num_layers)


def _transformers_major() -> int:
    try:
        import transformers

        return int(str(transformers.__version__).split(".")[0])
    except Exception:
        return 4


def validate_clean_lora_dir(
    lora_path: Path | str,
    src_dir: Path | str,
    full_path: Path | str | None = None,
    *,
    error_cls: type[Exception] = ValueError,
) -> Path:
    """Return ``lora_path`` after proving it cannot clobber model weights."""
    lora_dir = Path(lora_path).expanduser().resolve()
    src = Path(src_dir).expanduser().resolve()
    if lora_dir == src:
        raise error_cls(f"LoRA output {lora_dir} must differ from source {src}")
    if full_path is not None:
        full = Path(full_path).expanduser().resolve()
        if lora_dir == full:
            raise error_cls(f"LoRA output {lora_dir} must differ from full weights {full}")
    if not lora_dir.exists():
        return lora_dir
    allowed = set(_ADAPTER_WEIGHTS) | set(NON_WEIGHT_SAFETENSORS)
    for path in sorted(lora_dir.rglob("*")):
        if not path.is_file():
            continue
        name = path.name
        if name in _FORBIDDEN_FILES:
            raise error_cls(f"{path} is a model weight/metadata file, not a LoRA dir")
        if name.endswith(_WEIGHT_SUFFIXES) and name not in allowed:
            raise error_cls(f"{path} holds model weights outside the LoRA allow-list")
    return lora_dir


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _expert_selectivity(
    profiles: Mapping[int, Mapping[str, Any]] | None, layer: int, expert: int
) -> float:
    if not profiles:
        return 1.0
    layer_profiles = profiles.get(layer) or {}
    sel_weights = layer_profiles.get("selective_weights")
    if isinstance(sel_weights, torch.Tensor):
        flat = sel_weights.detach().reshape(-1)
        if 0 <= expert < int(flat.numel()):
            return float(flat[expert].item())
    elif isinstance(sel_weights, (list, tuple)) and 0 <= expert < len(sel_weights):
        return float(sel_weights[expert])

    sel_map = layer_profiles.get("selectivity")
    if isinstance(sel_map, Mapping):
        for key in (expert, str(expert)):
            val = sel_map.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)

    for key in (expert, str(expert)):
        profile = layer_profiles.get(key)  # type: ignore[arg-type]
        if profile is None:
            continue
        if isinstance(profile, (int, float)) and not isinstance(profile, bool):
            return float(profile)
        if isinstance(profile, Mapping):
            for name in _EXPERT_PROFILE_KEYS:
                value = profile.get(name)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return float(value)
    return 1.0


def _layer_index(key: str) -> int | None:
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
    return int(match.group(1)) if match else None


def _module_path(key: str) -> str:
    return key[: -len(".weight")] if key.endswith(".weight") else key


def _is_moe_layer_indicator_key(key: str) -> bool:
    if _should_skip_weight_key(key, num_layers=None):
        return False
    if _subspace_is_moe_indicator is not None and _subspace_is_moe_indicator(key):
        return True
    mod = _module_path(key)
    return any(
        token in mod
        for token in (
            ".experts",
            ".shared_expert",
            ".shared_experts",
            "routed_expert_up_proj",
            "latent_up_proj",
            "mlp.gate",
            "feed_forward.gate",
            ".router",
        )
    )


def _translate_module_name(
    mod: str, *, architectures: Sequence[str], raw_cfg: Mapping[str, Any]
) -> str:
    """Map an on-disk module path onto the live HF module namespace."""
    archs = [str(a) for a in (architectures or ())]
    is_llama4 = any(a.startswith("Llama4") for a in archs)
    has_vision = "vision_config" in raw_cfg or "audio_config" in raw_cfg
    vlm = has_vision and any(a.endswith("ForConditionalGeneration") for a in archs)

    mod = mod.replace("w2_weight", "down_proj").replace("w13_weight", "gate_up_proj")

    if is_llama4:
        if mod.startswith("language_model.model.layers."):
            return mod
        if mod.startswith("model.layers."):
            return "language_model.model.layers." + mod[len("model.layers.") :]
        return mod

    if any(a.startswith("Inkling2") for a in archs) and mod.startswith("model.llm.layers."):
        rest = mod[len("model.llm.layers.") :]
        prefix = "model.language_model.layers." if vlm else "model.layers."
        return prefix + rest

    match = re.match(r"^(?:model\.)?language_model\.model\.layers\.(.*)$", mod)
    if match:
        return "model.language_model.layers." + match.group(1)

    if vlm and mod.startswith("model.layers."):
        return "model.language_model.layers." + mod[len("model.layers.") :]
    return mod


class _MetaResolver:
    """Resolve on-disk keys to live parameter/module paths on a meta model."""

    def __init__(self, meta_model: torch.nn.Module | None) -> None:
        self.model = meta_model
        self.modules: dict[str, torch.nn.Module] = {}
        self._conv_rules: Any = None
        self._legacy_conv_map: Any = None
        if meta_model is not None:
            self.modules = dict(meta_model.named_modules())
            self._legacy_conv_map = getattr(meta_model, "_checkpoint_conversion_mapping", None)
            try:
                from transformers.conversion_mapping import get_model_conversion_mapping

                self._conv_rules = get_model_conversion_mapping(meta_model)
            except Exception:
                self._conv_rules = None

    def _apply_conv_mapping(self, raw_mod: str) -> str | None:
        if not self._conv_rules and not self._legacy_conv_map:
            return None
        key = raw_mod if raw_mod.endswith(".weight") else f"{raw_mod}.weight"
        mapped = key
        if isinstance(self._conv_rules, Mapping):
            for pat, repl in self._conv_rules.items():
                mapped = re.sub(str(pat), str(repl), mapped)
        elif isinstance(self._conv_rules, Sequence):
            for rule in self._conv_rules:
                rename_fn = getattr(rule, "rename_source_key", None)
                if callable(rename_fn):
                    try:
                        res = rename_fn(mapped)
                        cand = res[0] if isinstance(res, tuple) else res
                        if isinstance(cand, str) and cand:
                            mapped = cand
                    except Exception:
                        continue
        if isinstance(self._legacy_conv_map, Mapping):
            for pat, repl in self._legacy_conv_map.items():
                mapped = re.sub(str(pat), str(repl), mapped)
        return _module_path(mapped) if mapped != key else None

    def resolve(self, mod: str, *, raw_mod: str | None = None) -> str:
        if not self.modules:
            return mod
        if raw_mod is not None:
            mapped = self._apply_conv_mapping(raw_mod)
            if mapped:
                if mapped in self.modules and not _is_non_text_key(mapped):
                    return mapped
                parent = mapped.rsplit(".", 1)[0] if "." in mapped else ""
                if (
                    parent
                    and raw_mod.endswith(".experts")
                    and parent in self.modules
                    and not _is_non_text_key(parent)
                ):
                    return parent
        if mod in self.modules and not _is_non_text_key(mod):
            return mod
        layer_match = re.match(r"^(.*layers\.(\d+)\.)(.*)$", mod)
        if layer_match:
            anchor = f"layers.{layer_match.group(2)}.{layer_match.group(3)}"
            for name in self.modules:
                if _is_non_text_key(name):
                    continue
                if name == anchor or name.endswith("." + anchor):
                    return name
        for name in self.modules:
            if _is_non_text_key(name):
                continue
            if name.endswith("." + mod):
                return name
        return mod

    def resolve_container(
        self, mod: str, *, raw_mod: str | None = None, sample_key: str | None = None
    ) -> str:
        resolved = self.resolve(mod, raw_mod=raw_mod)
        if self.has_3d_param(resolved, "down_proj") or not sample_key or not self.modules:
            return resolved
        mapped = self._apply_conv_mapping(sample_key)
        if mapped:
            if mapped in self.modules and not _is_non_text_key(mapped):
                return mapped
            parent = mapped.rsplit(".", 1)[0] if "." in mapped else ""
            if parent in self.modules and not _is_non_text_key(parent):
                return parent
        return resolved

    def registration_order(self, mod: str) -> list[str]:
        module = self.modules.get(mod)
        if module is None:
            return []
        return [name for name, _ in module.named_parameters(recurse=False)]

    def is_transposed(self, mod: str) -> bool:
        module = self.modules.get(mod)
        return bool(getattr(module, "is_transposed", False)) if module is not None else False

    def param_shape(self, mod: str, param: str) -> tuple[int, ...] | None:
        module = self.modules.get(mod)
        if module is None:
            return None
        value = getattr(module, param, None)
        weight = getattr(value, "weight", value)
        if not isinstance(weight, torch.Tensor):
            return None
        return tuple(int(d) for d in weight.shape)

    def has_3d_param(self, mod: str, param: str) -> bool:
        shape = self.param_shape(mod, param)
        return shape is not None and len(shape) == 3


def _build_meta_model(src_dir: Path, raw_cfg: Mapping[str, Any]) -> torch.nn.Module | None:
    if raw_cfg.get("auto_map"):
        return None
    archs = [str(a) for a in (raw_cfg.get("architectures") or [])]
    if not archs:
        return None
    try:  # pragma: no cover - depends on the installed transformers build
        import transformers

        cls = getattr(transformers, archs[0], None)
        if cls is None or not hasattr(cls, "config_class"):
            return None
        cfg_obj = cls.config_class.from_pretrained(str(src_dir))
        with torch.device("meta"):
            return cls(cfg_obj)
    except Exception:  # pragma: no cover - optional fast path
        return None


_DENSE_TARGET_TAILS = (
    "self_attn.o_proj",
    "attn.wo_ud",
    "linear_attn.out_proj",
    "self_attn.linear_attn.out_proj",
    "gdn.out_proj",
    "deltanet.o_proj",
    "qsa.o_proj",
    "index_pool.o_proj",
    "swa.o_proj",
    "mlp.routed_expert_up_proj",
    "feed_forward.routed_expert_up_proj",
    "mlp.latent_up_proj",
    "feed_forward.latent_up_proj",
    "mlp.shared_expert.down_proj",
    "mlp.shared_experts.down_proj",
    "feed_forward.shared_expert.down_proj",
    "feed_forward.shared_experts.down_proj",
    "mlp.down_proj",
    "feed_forward.down_proj",
)
_UNPACKED_EXPERT_DOWN_RE = re.compile(r"\.experts\.(\d+)\.(down_proj|w2)(?:\.weight)?$")
_PACKED_EXPERT_DOWN_RE = re.compile(
    r"\.experts\.(?:down_proj(?:\.weight)?|w2_weight|down_proj_weight)$"
)
_GATE_UP_RE = re.compile(
    r"\.experts\.(?:gate_up_proj(?:\.weight)?|w13_weight|gate_up_proj_weight)$"
)


def _resolve_gate_up_dims(
    *,
    lora_format: str,
    resolver: _MetaResolver,
    live_mod: str,
    gu_param: str,
    gu_shape: tuple[int, ...] | None,
    d_out: int,
    d_in: int,
    do_transpose: bool,
) -> tuple[int, int]:
    """Orient companion 3D ``gate_up_proj`` ``(gup_out, gup_in)`` via ``d_out``."""
    logical_out, logical_in = 2 * d_in, d_out
    if gu_shape and len(gu_shape) == 3:
        if int(gu_shape[2]) == d_out:
            logical_out, logical_in = int(gu_shape[1]), int(gu_shape[2])
        elif int(gu_shape[1]) == d_out:
            logical_out, logical_in = int(gu_shape[2]), int(gu_shape[1])
    if lora_format == "vllm":
        return logical_out, logical_in
    live_gu = resolver.param_shape(live_mod, gu_param)
    if live_gu is not None and len(live_gu) == 3:
        if resolver.is_transposed(live_mod):
            return int(live_gu[2]), int(live_gu[1])
        return int(live_gu[1]), int(live_gu[2])
    if do_transpose:
        return logical_in, logical_out
    return logical_out, logical_in


def _is_dense_target(mod: str) -> bool:
    if ".experts." in mod:
        return False
    return any(mod == tail or mod.endswith("." + tail) for tail in _DENSE_TARGET_TAILS)


def _to_basis_list(value: Any) -> list[torch.Tensor]:
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        if value.ndim == 1:
            return [value]
        return [value[i] for i in range(int(value.shape[0]))]
    return [torch.as_tensor(v) for v in value]


def _normalised_basis(
    basis_per_layer: Mapping[int, torch.Tensor | Sequence[torch.Tensor]],
) -> dict[int, list[torch.Tensor]]:
    out: dict[int, list[torch.Tensor]] = {}
    for layer, raw in basis_per_layer.items():
        rows = _to_basis_list(raw)
        if not rows:
            continue
        device = rows[0].device
        out[int(layer)] = _orthonormalize_basis(rows, device=device)
    return out


def _factor_2d(
    weight: torch.Tensor,
    dirs: Sequence[torch.Tensor],
    eff_scale: float,
    rank: int,
    out_dtype: torch.dtype,
    *,
    moment_dict: Mapping[str, Any] | None = None,
    signed_target_dir: torch.Tensor | None = None,
    s_floor: float = 0.35,
    s_max: float = 1.0,
    base_scale: float | None = None,
    column_gating: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not dirs:
        return None
    w_f = weight.detach().to(torch.float32)
    basis = _orthonormalize_basis(dirs, device=w_f.device)
    if not basis:
        return None
    u_mat = torch.stack([row.reshape(-1) for row in basis], dim=0)
    if int(u_mat.shape[1]) != int(w_f.shape[0]):
        return None
    b_mat = -u_mat.T  # (d_out, k)
    a_mat = (u_mat @ w_f) * float(eff_scale)  # (k, d_in)
    if (
        column_gating
        and moment_dict is not None
        and compute_soft_column_gates is not None
        and moment_dict.get("mean_target") is not None
        and moment_dict.get("mean_anchor") is not None
        and moment_dict.get("rms_anchor") is not None
        and int(moment_dict["mean_target"].numel()) == int(w_f.shape[1])
        and int(moment_dict["mean_anchor"].numel()) == int(w_f.shape[1])
        and int(moment_dict["rms_anchor"].numel()) == int(w_f.shape[1])
    ):
        gates = compute_soft_column_gates(
            w_f,
            basis,
            mean_target=moment_dict["mean_target"],
            mean_anchor=moment_dict["mean_anchor"],
            rms_anchor=moment_dict["rms_anchor"],
            signed_target_dir=signed_target_dir,
            s_floor=s_floor,
            s_max=s_max,
        )
        s_tilde = (
            (float(eff_scale if base_scale is None else base_scale) * gates["column_scales"])
            .clamp(0.0, 1.0)
            .unsqueeze(0)
        )  # (1, d_in)
        a_mat = (u_mat @ w_f) * s_tilde
    k = int(a_mat.shape[0])
    b_pad = torch.zeros((int(w_f.shape[0]), rank), dtype=torch.float32)
    a_pad = torch.zeros((rank, int(w_f.shape[1])), dtype=torch.float32)
    b_pad[:, :k] = b_mat
    a_pad[:k, :] = a_mat
    return b_pad.to(out_dtype), a_pad.to(out_dtype)


def _expert_tensor(handle: Any, key: str, *, transpose: bool) -> torch.Tensor:
    tensor = handle.get_tensor(key)
    if transpose:
        return tensor.transpose(1, 2).contiguous()
    return tensor


def _is_hub_repo_id(value: str | None) -> bool:
    s = str(value or "").strip()
    if not s or s.startswith((".", "/", "~")) or "\\" in s or ":" in s:
        return False
    if s.count("/") != 1:
        return False
    owner, repo = s.split("/", 1)
    if not owner.strip() or not repo.strip():
        return False
    return not Path(s).expanduser().exists()


def _save_recipe(
    lora_dir: Path,
    bases: Mapping[int, list[torch.Tensor]],
    *,
    emitted_layers: Sequence[int],
    num_layers: int | None,
    d_model: int,
    scale: float,
    probes_sha256: str,
    preset: str,
    lora_format: str,
    model_id: str | None,
    base_model: str | None = None,
) -> None:
    selected = sorted({int(idx) for idx in emitted_layers})
    total_layers = max(int(num_layers or 0), (max(selected) + 1) if selected else 0)
    basis_per_layer = {
        int(idx): torch.stack(rows, dim=0).detach().to(torch.float32)
        for idx, rows in sorted(bases.items())
        if rows and int(idx) in set(selected)
    }
    resolved_model_id = str(model_id or "lancet-lora")
    resolved_base_model = str(base_model or resolved_model_id)
    if LancetRecipe is not None and save_lancet_recipe is not None:
        recipe_obj = LancetRecipe(
            model_id=resolved_model_id,
            base_model=resolved_base_model,
            extraction_mode="lancet_subspace",
            d_model=int(d_model),
            num_layers=int(total_layers),
            scale=float(scale),
            top_k_layers=len(selected),
            selected_layers=selected,
            layer_weights={int(idx): 1.0 for idx in selected},
            basis_per_layer=basis_per_layer,
            probes_sha256=str(probes_sha256),
        )
        save_lancet_recipe(recipe_obj, lora_dir)
        return
    basis_tensors = {f"layer_{idx}": rows for idx, rows in basis_per_layer.items()}
    if basis_tensors:
        save_file(basis_tensors, str(lora_dir / "lancet_basis.safetensors"))
    recipe: dict[str, Any] = {
        "selected_layers": selected,
        "scale": float(scale),
        "probes_sha256": str(probes_sha256),
        "preset": str(preset),
        "lora_format": str(lora_format),
        "basis_file": "lancet_basis.safetensors",
        "basis_ranks": {str(k): len(v) for k, v in sorted(bases.items())},
        "base_model": resolved_base_model,
    }
    if model_id:
        recipe["model_id"] = model_id
    (lora_dir / "lancet_recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")


def verify_lora_recipe_provenance(lora_dir: Path | str) -> dict[str, Any]:
    """Validate a LoRA bundle's Lancet provenance files."""
    root = Path(lora_dir).expanduser()
    recipe_path = root / "lancet_recipe.json"
    basis_path = root / "lancet_basis.safetensors"
    errors: list[str] = []
    recipe: dict[str, Any] = {}
    if not recipe_path.is_file():
        errors.append("missing lancet_recipe.json")
    else:
        try:
            recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            errors.append(f"unreadable lancet_recipe.json: {exc}")
    if not basis_path.is_file():
        errors.append("missing lancet_basis.safetensors")
    else:
        try:
            with safe_open(basis_path, framework="pt") as handle:
                keys = list(handle.keys())
            if not keys:
                errors.append("empty lancet_basis.safetensors")
        except Exception as exc:
            errors.append(f"unreadable lancet_basis.safetensors: {exc}")
    if recipe and not str(recipe.get("probes_sha256", "")).strip():
        errors.append("missing probes_sha256")
    return {"valid": not errors, "errors": errors, "recipe": recipe}


def _stack_adapter(
    a_elems: Sequence[torch.Tensor],
    b_elems: Sequence[torch.Tensor],
    rank: int,
    out_dim: int,
    in_dim: int,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    a_mat = torch.stack([a.to(torch.float32) for a in a_elems], dim=0).reshape(
        len(a_elems) * rank, in_dim
    )
    b_mat = torch.stack([b.to(torch.float32) for b in b_elems], dim=2).reshape(
        out_dim, rank * len(b_elems)
    )
    return a_mat.to(out_dtype), b_mat.to(out_dtype)


def _pad_expert_pair(
    b_e: torch.Tensor, a_e: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    k = int(a_e.shape[0])
    b_pad = torch.zeros((int(b_e.shape[0]), rank), dtype=torch.float32)
    a_pad = torch.zeros((rank, int(a_e.shape[1])), dtype=torch.float32)
    b_pad[:, :k] = b_e
    a_pad[:k, :] = a_e
    return b_pad, a_pad


def _build_shard_map(src_dir: Path) -> dict[str, Path]:
    index_path = src_dir / "model.safetensors.index.json"
    shard_map: dict[str, Path] = {}
    if index_path.is_file():
        weight_map = _read_json(index_path).get("weight_map", {})
        for key, shard in weight_map.items():
            shard_map[str(key)] = src_dir / str(shard)
        return shard_map
    for shard_path in sorted(src_dir.glob("*.safetensors")):
        if shard_path.name in NON_WEIGHT_SAFETENSORS:
            continue
        with safe_open(shard_path, framework="pt") as handle:
            for key in list(handle.keys()):
                shard_map[str(key)] = shard_path
    return shard_map


def _shapes_for(shard_map: Mapping[str, Path]) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    keys_by_shard: dict[Path, list[str]] = {}
    for key, path in shard_map.items():
        keys_by_shard.setdefault(path, []).append(key)
    for path, keys in keys_by_shard.items():
        if not path.is_file():
            continue
        try:
            with safe_open(path, framework="pt") as handle:
                for key in keys:
                    try:
                        shapes[key] = tuple(int(d) for d in handle.get_slice(key).get_shape())
                    except Exception:
                        continue
        except Exception:
            continue
    return shapes


def export_lancet_peft_lora_streaming(
    src_dir: Path | str,
    lora_output_dir: Path | str,
    basis_per_layer: Mapping[int, torch.Tensor | Sequence[torch.Tensor]],
    *,
    expert_profiles: Mapping[int, Mapping[str, Any]] | None = None,
    scale: float = 1.0,
    min_selectivity_threshold: float = 0.25,
    min_selective_weight: float = 1e-4,
    shared_expert_damping: float = 0.40,
    column_gating: bool = False,
    column_moments: Mapping[int, Mapping[str, Mapping[str, torch.Tensor]]] | None = None,
    signed_target_dirs: Mapping[int, torch.Tensor] | None = None,
    lora_format: str = "peft",
    model_id: str | None = None,
    base_model: str | None = None,
    effective_lora_hub_id: str | None = None,
    probes_sha256: str = "",
    preset: str = "default",
    write_model_card: bool = True,
    is_vlm: bool | None = None,
) -> dict[str, Any]:
    """Stream a Lancet basis into a PEFT/vLLM LoRA adapter directory."""
    if lora_format not in LORA_FORMATS:
        raise ValueError(f"Unsupported lora_format={lora_format!r}; expected {LORA_FORMATS}")

    src = Path(src_dir).expanduser().resolve()
    lora_dir = validate_clean_lora_dir(lora_output_dir, src)
    raw_cfg = _read_json(src / "config.json")
    text_cfg = resolve_text_config(raw_cfg)
    architectures = [str(a) for a in (raw_cfg.get("architectures") or [])]
    try:
        resolver = _MetaResolver(_build_meta_model(src, raw_cfg))
    except Exception:  # pragma: no cover - defensive
        resolver = _MetaResolver(None)

    bases = _normalised_basis(basis_per_layer)
    raw_num_layers = text_cfg.get("num_hidden_layers")
    if raw_num_layers is None:
        raw_num_layers = raw_cfg.get("num_hidden_layers")
    num_layers = (
        int(raw_num_layers)
        if isinstance(raw_num_layers, int)
        and not isinstance(raw_num_layers, bool)
        and raw_num_layers > 0
        else None
    )
    if num_layers is not None:
        bases = {idx: rows for idx, rows in bases.items() if idx < num_layers}
    rank = max((len(rows) for rows in bases.values()), default=0)
    if rank <= 0:
        raise ValueError("basis_per_layer contains no usable orthonormal directions")

    shard_map = _build_shard_map(src)
    shapes = _shapes_for(shard_map)
    gate_up_by_layer: dict[int, str] = {}
    moe_layer_indices: set[int] = set()
    routed_up_by_layer: dict[int, str] = {}
    for key in shard_map:
        if _should_skip_weight_key(key, num_layers=num_layers):
            continue
        idx = _layer_index(key)
        if idx is None:
            continue
        if _GATE_UP_RE.search(_module_path(key)):
            gate_up_by_layer.setdefault(idx, key)
        if _is_moe_layer_indicator_key(key):
            moe_layer_indices.add(idx)
        if any(
            key.endswith(tok)
            for tok in (
                "mlp.routed_expert_up_proj.weight",
                "feed_forward.routed_expert_up_proj.weight",
                "routed_expert_up_proj.weight",
                "mlp.latent_up_proj.weight",
                "feed_forward.latent_up_proj.weight",
                "latent_up_proj.weight",
            )
        ):
            routed_up_by_layer.setdefault(idx, key)

    def _moments_for(layer_idx: int, names: Sequence[str]) -> Mapping[str, Any] | None:
        layer_moments = (column_moments or {}).get(layer_idx) or {}
        for name in names:
            entry = layer_moments.get(name)
            if entry:
                return entry
        return None

    orig_w_up_cache: dict[int, torch.Tensor | None] = {}

    def _load_orig_w_up(layer_idx: int) -> torch.Tensor | None:
        if layer_idx in orig_w_up_cache:
            return orig_w_up_cache[layer_idx]
        up_key = routed_up_by_layer.get(layer_idx)
        if up_key is None:
            orig_w_up_cache[layer_idx] = None
            return None
        with safe_open(shard_map[up_key], framework="pt") as up_handle:
            up_tensor = up_handle.get_tensor(up_key)
        res = up_tensor if up_tensor.is_floating_point() else None
        orig_w_up_cache[layer_idx] = res
        return res

    state: dict[str, torch.Tensor] = {}
    target_modules: set[str] = set()
    target_parameters: set[str] = set()
    emitted_layers: set[int] = set()
    edited_experts = 0
    skipped_experts = 0
    dense_layers = 0
    vllm_3d_compatible = True

    # ---- pass 1: dense 2D + packed 3D experts (grouped per shard) ---------
    pass1_by_shard: dict[Path, list[tuple[str, int, str, tuple[int, ...]]]] = {}
    for key, shard_path in sorted(shard_map.items()):
        if _should_skip_weight_key(key, num_layers=num_layers):
            continue
        idx = _layer_index(key)
        if idx is None or idx not in bases:
            continue
        mod = _module_path(key)
        shape = shapes.get(key)
        if not shape:
            continue
        if (_PACKED_EXPERT_DOWN_RE.search(mod) and len(shape) == 3) or _is_dense_target(mod):
            pass1_by_shard.setdefault(shard_path, []).append((key, idx, mod, shape))

    for shard_path, shard_items in sorted(pass1_by_shard.items(), key=lambda kv: str(kv[0])):
        with safe_open(shard_path, framework="pt") as handle:
            for key, idx, mod, shape in shard_items:
                if _PACKED_EXPERT_DOWN_RE.search(mod) and len(shape) == 3:
                    tensor = handle.get_tensor(key)
                    if not tensor.is_floating_point():
                        continue
                    container_mod = re.sub(
                        r"\.(?:down_proj(?:\.weight)?|w2_weight|down_proj_weight)$", "", mod
                    )
                    live_mod = resolver.resolve_container(
                        _translate_module_name(
                            container_mod, architectures=architectures, raw_cfg=raw_cfg
                        ),
                        raw_mod=container_mod,
                        sample_key=key,
                    )
                    orig_w_up = _load_orig_w_up(idx)
                    basis_dim = int(bases[idx][0].numel())
                    expected_out_dim = (
                        int(orig_w_up.shape[1])
                        if (
                            orig_w_up is not None
                            and orig_w_up.ndim == 2
                            and int(orig_w_up.shape[0]) == basis_dim
                        )
                        else basis_dim
                    )
                    on_disk_need_transpose = (
                        int(shape[1]) != int(shape[2])
                        and int(shape[2]) == expected_out_dim
                        and int(shape[1]) != expected_out_dim
                    )
                    signed_dir = (signed_target_dirs or {}).get(idx)
                    if lora_format == "gguf":
                        skipped_experts += int(tensor.shape[0])
                        continue
                    if lora_format == "2d-only":
                        out_dtype = (
                            torch.float32 if tensor.dtype == torch.float32 else torch.bfloat16
                        )
                        wrote_expert = False
                        for expert in range(int(tensor.shape[0])):
                            s_e = _expert_selectivity(expert_profiles, idx, expert)
                            if s_e < max(min_selective_weight, min_selectivity_threshold):
                                skipped_experts += 1
                                continue
                            weight_e = (
                                tensor[expert].T.contiguous()
                                if on_disk_need_transpose
                                else tensor[expert]
                            )
                            dirs_eff, dir_target = _pullback_latent_dirs_and_target(
                                orig_w_up, bases[idx], int(weight_e.shape[0]), signed_dir
                            )
                            pair = _factor_2d(
                                weight_e,
                                dirs_eff,
                                scale * s_e,
                                rank,
                                out_dtype,
                                moment_dict=_moments_for(
                                    idx,
                                    (f"expert_{expert}", f"routed_expert_{expert}", mod, live_mod),
                                ),
                                signed_target_dir=dir_target,
                                s_floor=0.45 * s_e,
                                s_max=1.0 * s_e,
                                base_scale=scale,
                                column_gating=column_gating,
                            )
                            if pair is None:
                                skipped_experts += 1
                                continue
                            expert_mod = f"{live_mod}.{expert}.down_proj"
                            norm = f"base_model.model.{expert_mod}"
                            state[f"{norm}.lora_A.weight"] = pair[1]
                            state[f"{norm}.lora_B.weight"] = pair[0]
                            target_modules.add(expert_mod)
                            edited_experts += 1
                            wrote_expert = True
                        if wrote_expert:
                            emitted_layers.add(idx)
                        continue

                    d_out = int(shape[2]) if on_disk_need_transpose else int(shape[1])
                    d_in = int(shape[1]) if on_disk_need_transpose else int(shape[2])
                    live_shape = resolver.param_shape(live_mod, "down_proj")
                    if resolver.has_3d_param(live_mod, "down_proj"):
                        live_need_transpose = (
                            live_shape is not None
                            and len(live_shape) == 3
                            and int(live_shape[1]) != d_out
                            and int(live_shape[2]) == d_out
                        )
                    else:
                        live_need_transpose = on_disk_need_transpose
                        if (
                            any("Qwen3VLMoe" in a for a in architectures)
                            and _transformers_major() >= 5
                        ):
                            live_need_transpose = False
                    do_transpose = (
                        lora_format == "peft"
                        and live_need_transpose
                        and not resolver.is_transposed(live_mod)
                    )
                    if do_transpose:
                        vllm_3d_compatible = False
                    num_experts = int(tensor.shape[0])
                    out_dtype = torch.float32 if tensor.dtype == torch.float32 else torch.bfloat16
                    a_elems: list[torch.Tensor] = []
                    b_elems: list[torch.Tensor] = []
                    for expert in range(num_experts):
                        s_e = _expert_selectivity(expert_profiles, idx, expert)
                        w_e = (
                            tensor[expert].T.contiguous()
                            if on_disk_need_transpose
                            else tensor[expert]
                        )
                        dirs_eff, dir_target = _pullback_latent_dirs_and_target(
                            orig_w_up, bases[idx], int(w_e.shape[0]), signed_dir
                        )
                        pair = None
                        if s_e >= max(min_selective_weight, min_selectivity_threshold):
                            pair = _factor_2d(
                                w_e,
                                dirs_eff,
                                scale * s_e,
                                rank,
                                out_dtype,
                                moment_dict=_moments_for(
                                    idx,
                                    (f"expert_{expert}", f"routed_expert_{expert}", mod, live_mod),
                                ),
                                signed_target_dir=dir_target,
                                s_floor=0.45 * s_e,
                                s_max=1.0 * s_e,
                                base_scale=scale,
                                column_gating=column_gating,
                            )
                        if pair is None:
                            skipped_experts += 1
                            b_e = torch.zeros((d_out, rank), dtype=out_dtype)
                            a_e = torch.zeros((rank, d_in), dtype=out_dtype)
                        else:
                            edited_experts += 1
                            b_e, a_e = pair
                        if do_transpose:
                            a_elems.append(b_e.T.contiguous())  # (rank, d_out)
                            b_elems.append(a_e.T.contiguous())  # (d_in, rank)
                        else:
                            a_elems.append(a_e)
                            b_elems.append(b_e)

                    stack_out, stack_in = (d_in, d_out) if do_transpose else (d_out, d_in)
                    a_mat, b_mat = _stack_adapter(
                        a_elems, b_elems, rank, stack_out, stack_in, out_dtype
                    )
                    gu_param = "gate_up_proj"
                    down_param = "down_proj"
                    reg = resolver.registration_order(live_mod)
                    gu_is_inner = (
                        reg.index(gu_param) < reg.index(down_param)
                        if (gu_param in reg and down_param in reg)
                        else True
                    )
                    gu_key = gate_up_by_layer.get(idx)
                    gu_shape = shapes.get(gu_key) if gu_key else None
                    gup_out, gup_in = _resolve_gate_up_dims(
                        lora_format=lora_format,
                        resolver=resolver,
                        live_mod=live_mod,
                        gu_param=gu_param,
                        gu_shape=gu_shape,
                        d_out=d_out,
                        d_in=d_in,
                        do_transpose=do_transpose,
                    )
                    if gu_is_inner:
                        gu_norm = f"base_model.model.{live_mod}.base_layer"
                        down_norm = f"base_model.model.{live_mod}"
                    else:
                        gu_norm = f"base_model.model.{live_mod}"
                        down_norm = f"base_model.model.{live_mod}.base_layer"
                    state[f"{down_norm}.lora_A.weight"] = a_mat
                    state[f"{down_norm}.lora_B.weight"] = b_mat
                    state[f"{gu_norm}.lora_A.weight"] = torch.zeros(
                        (num_experts * rank, gup_in), dtype=out_dtype
                    )
                    state[f"{gu_norm}.lora_B.weight"] = torch.zeros(
                        (gup_out, rank * num_experts), dtype=out_dtype
                    )
                    target_parameters.add(f"{live_mod}.{gu_param}")
                    target_parameters.add(f"{live_mod}.{down_param}")
                    emitted_layers.add(idx)
                    continue

                if not _is_dense_target(mod):
                    continue
                weight = handle.get_tensor(key)
                if not weight.is_floating_point() or weight.ndim != 2:
                    continue
                live_mod = resolver.resolve(
                    _translate_module_name(mod, architectures=architectures, raw_cfg=raw_cfg),
                    raw_mod=mod,
                )
                out_dtype = torch.float32 if weight.dtype == torch.float32 else torch.bfloat16
                is_o_proj = mod.endswith(("o_proj", "out_proj", "wo_ud"))
                is_routed_up = mod.endswith(("routed_expert_up_proj", "latent_up_proj"))
                is_shared_named = any(tok in mod for tok in ("shared_expert", "shared_experts"))
                is_moe_shared = (
                    is_routed_up or is_shared_named or (idx in moe_layer_indices and not is_o_proj)
                )
                eff = scale * shared_expert_damping if is_moe_shared else scale
                if is_o_proj:
                    m_keys: tuple[str, ...] = ("o_proj", mod, live_mod)
                    sf, sm = 0.35, 1.0
                elif is_routed_up:
                    m_keys = ("routed_expert_up_proj", mod, live_mod)
                    sf, sm = 0.25, 0.95
                elif is_moe_shared:
                    m_keys = ("shared_down_proj", mod, live_mod)
                    sf, sm = 0.25, 0.95
                else:
                    m_keys = ("mlp_down_proj", mod, live_mod)
                    sf, sm = 0.35, 1.0
                pair = _factor_2d(
                    weight,
                    bases[idx],
                    eff,
                    rank,
                    out_dtype,
                    moment_dict=_moments_for(idx, m_keys),
                    signed_target_dir=(signed_target_dirs or {}).get(idx),
                    s_floor=sf,
                    s_max=sm,
                    base_scale=scale,
                    column_gating=column_gating,
                )
                if pair is None:
                    continue
                norm = f"base_model.model.{live_mod}"
                state[f"{norm}.lora_A.weight"] = pair[1]
                state[f"{norm}.lora_B.weight"] = pair[0]
                target_modules.add(live_mod)
                dense_layers += 1
                emitted_layers.add(idx)

    # ---- pass 2: unpacked experts (2D on disk -> 2D or fused 3D target) ---
    grouped: dict[tuple[int, str, str], dict[int, str]] = {}
    for key in shard_map:
        if _should_skip_weight_key(key, num_layers=num_layers):
            continue
        mod = _module_path(key)
        match = _UNPACKED_EXPERT_DOWN_RE.search(mod)
        idx = _layer_index(key)
        if not match or idx is None or idx not in bases:
            continue
        container_mod = mod[: match.start()] + ".experts"
        leaf_name = match.group(2)
        grouped.setdefault((idx, container_mod, leaf_name), {})[int(match.group(1))] = key

    def _load_expert_batch(keys_map: Mapping[int, str]) -> dict[int, torch.Tensor]:
        by_shard: dict[Path, list[tuple[int, str]]] = {}
        for exp_idx, exp_key in keys_map.items():
            by_shard.setdefault(shard_map[exp_key], []).append((exp_idx, exp_key))
        loaded: dict[int, torch.Tensor] = {}
        for spath, pairs in by_shard.items():
            with safe_open(spath, framework="pt") as handle:
                for exp_idx, exp_key in pairs:
                    loaded[exp_idx] = handle.get_tensor(exp_key)
        return loaded

    for (idx, container_mod, leaf_name), expert_keys in sorted(grouped.items()):
        if lora_format == "gguf" and emitted_layers:
            skipped_experts += len(expert_keys)
            continue
        sample_key = expert_keys[min(expert_keys)]
        live_mod = resolver.resolve_container(
            _translate_module_name(container_mod, architectures=architectures, raw_cfg=raw_cfg),
            raw_mod=container_mod,
            sample_key=sample_key,
        )
        orig_w_up = _load_orig_w_up(idx)
        signed_dir = (signed_target_dirs or {}).get(idx)
        num_experts = max(expert_keys) + 1
        fuse = (lora_format not in ("2d-only", "gguf")) and resolver.has_3d_param(
            live_mod, "down_proj"
        )
        if not fuse:
            sample_raw = f"{container_mod}.{min(expert_keys)}.{leaf_name}"
            sample_trans = _translate_module_name(
                sample_raw, architectures=architectures, raw_cfg=raw_cfg
            )
            sample_live = resolver.resolve(sample_trans, raw_mod=sample_raw)
            resolved_leaf = sample_live.rsplit(".", 1)[-1] if "." in sample_live else leaf_name
            threshold = max(min_selective_weight, min_selectivity_threshold)
            wanted_keys: dict[int, str] = {}
            for expert, key in sorted(expert_keys.items()):
                if _expert_selectivity(expert_profiles, idx, expert) < threshold:
                    skipped_experts += 1
                else:
                    wanted_keys[expert] = key
            loaded_wanted = _load_expert_batch(wanted_keys) if wanted_keys else {}
            for expert, key in sorted(wanted_keys.items()):
                s_e = _expert_selectivity(expert_profiles, idx, expert)
                weight = loaded_wanted[expert]
                if not weight.is_floating_point() or weight.ndim != 2:
                    skipped_experts += 1
                    continue
                out_dtype = torch.float32 if weight.dtype == torch.float32 else torch.bfloat16
                dirs, dir_target = _pullback_latent_dirs_and_target(
                    orig_w_up, bases[idx], int(weight.shape[0]), signed_dir
                )
                pair = _factor_2d(
                    weight,
                    dirs,
                    scale * s_e,
                    rank,
                    out_dtype,
                    moment_dict=_moments_for(
                        idx,
                        (
                            f"expert_{expert}",
                            f"routed_expert_{expert}",
                            key,
                            container_mod,
                            live_mod,
                        ),
                    ),
                    signed_target_dir=dir_target,
                    s_floor=0.45 * s_e,
                    s_max=1.0 * s_e,
                    base_scale=scale,
                    column_gating=column_gating,
                )
                if pair is None:
                    skipped_experts += 1
                    continue
                expert_mod = f"{live_mod}.{expert}.{resolved_leaf}"
                norm = f"base_model.model.{expert_mod}"
                state[f"{norm}.lora_A.weight"] = pair[1]
                state[f"{norm}.lora_B.weight"] = pair[0]
                target_modules.add(expert_mod)
                edited_experts += 1
                emitted_layers.add(idx)
            continue

        loaded_all = _load_expert_batch(expert_keys)
        raw_experts: list[torch.Tensor | None] = []
        out_dtype = torch.bfloat16
        for expert in range(num_experts):
            weight = loaded_all.get(expert)
            if weight is None or not weight.is_floating_point():
                raw_experts.append(None)
                continue
            out_dtype = torch.float32 if weight.dtype == torch.float32 else torch.bfloat16
            raw_experts.append(weight)
        reference = next((w for w in raw_experts if w is not None), None)
        if reference is None or reference.ndim != 2:
            continue
        w_experts = [w if w is not None else torch.zeros_like(reference) for w in raw_experts]
        out_dim = int(w_experts[0].shape[0])
        in_dim = int(w_experts[0].shape[1])
        live_shape = resolver.param_shape(live_mod, "down_proj")
        live_need_transpose = (
            live_shape is not None
            and len(live_shape) == 3
            and int(live_shape[1]) != out_dim
            and int(live_shape[2]) == out_dim
        )
        do_transpose = (
            lora_format == "peft" and live_need_transpose and not resolver.is_transposed(live_mod)
        )
        if do_transpose:
            vllm_3d_compatible = False
        a_elems = []
        b_elems = []
        for expert, weight in enumerate(w_experts):
            s_e = _expert_selectivity(expert_profiles, idx, expert)
            dirs, dir_target = _pullback_latent_dirs_and_target(
                orig_w_up, bases[idx], out_dim, signed_dir
            )
            pair = None
            if s_e >= max(min_selective_weight, min_selectivity_threshold):
                pair = _factor_2d(
                    weight,
                    dirs,
                    scale * s_e,
                    rank,
                    out_dtype,
                    moment_dict=_moments_for(
                        idx,
                        (f"expert_{expert}", f"routed_expert_{expert}", container_mod, live_mod),
                    ),
                    signed_target_dir=dir_target,
                    s_floor=0.45 * s_e,
                    s_max=1.0 * s_e,
                    base_scale=scale,
                    column_gating=column_gating,
                )
            if pair is None:
                skipped_experts += 1
                b_e = torch.zeros((out_dim, rank), dtype=out_dtype)
                a_e = torch.zeros((rank, in_dim), dtype=out_dtype)
            else:
                edited_experts += 1
                b_e, a_e = pair
            if do_transpose:
                a_elems.append(b_e.T.contiguous())
                b_elems.append(a_e.T.contiguous())
            else:
                a_elems.append(a_e)
                b_elems.append(b_e)
        stack_out, stack_in = (in_dim, out_dim) if do_transpose else (out_dim, in_dim)
        a_mat, b_mat = _stack_adapter(a_elems, b_elems, rank, stack_out, stack_in, out_dtype)
        gu_param = "gate_up_proj"
        down_param = "down_proj"
        reg = resolver.registration_order(live_mod)
        gu_is_inner = (
            reg.index(gu_param) < reg.index(down_param)
            if (gu_param in reg and down_param in reg)
            else True
        )
        gate_key = gate_up_by_layer.get(idx)
        gu_shape = shapes.get(gate_key) if gate_key else None
        gup_out, gup_in = _resolve_gate_up_dims(
            lora_format=lora_format,
            resolver=resolver,
            live_mod=live_mod,
            gu_param=gu_param,
            gu_shape=gu_shape,
            d_out=out_dim,
            d_in=in_dim,
            do_transpose=do_transpose,
        )
        if gu_is_inner:
            gu_norm = f"base_model.model.{live_mod}.base_layer"
            down_norm = f"base_model.model.{live_mod}"
        else:
            gu_norm = f"base_model.model.{live_mod}"
            down_norm = f"base_model.model.{live_mod}.base_layer"
        state[f"{down_norm}.lora_A.weight"] = a_mat
        state[f"{down_norm}.lora_B.weight"] = b_mat
        state[f"{gu_norm}.lora_A.weight"] = torch.zeros(
            (num_experts * rank, gup_in), dtype=out_dtype
        )
        state[f"{gu_norm}.lora_B.weight"] = torch.zeros(
            (gup_out, rank * num_experts), dtype=out_dtype
        )
        target_parameters.add(f"{live_mod}.{gu_param}")
        target_parameters.add(f"{live_mod}.{down_param}")
        emitted_layers.add(idx)

    if not emitted_layers or not state:
        raise ValueError(
            f"No Lancet-edited layers matched checkpoint at {src}; refusing empty adapter"
        )

    hidden_size = text_cfg.get("hidden_size") or raw_cfg.get("hidden_size")
    d_model = (
        int(hidden_size)
        if isinstance(hidden_size, int) and hidden_size > 0
        else int(bases[min(emitted_layers)][0].numel())
    )

    lora_dir.mkdir(parents=True, exist_ok=True)
    save_file(state, str(lora_dir / "adapter_model.safetensors"))
    _save_recipe(
        lora_dir,
        bases,
        emitted_layers=sorted(emitted_layers),
        num_layers=int(num_layers or 0),
        d_model=d_model,
        scale=scale,
        probes_sha256=probes_sha256,
        preset=preset,
        lora_format=lora_format,
        model_id=model_id,
        base_model=base_model or (_read_json(src / "config.json").get("_name_or_path") or src.name),
    )

    resolved_id = effective_lora_hub_id or model_id
    raw_name_or_path = str(raw_cfg.get("_name_or_path") or "").strip()
    remote_base_id = (
        str(base_model)
        if _is_hub_repo_id(base_model)
        else (raw_name_or_path if _is_hub_repo_id(raw_name_or_path) else None)
    )
    if effective_lora_hub_id is None and remote_base_id is None:
        base_name = str(src)
        base_path_hint: str | None = str(src)
    else:
        base_name = str(remote_base_id or base_model or src.name)
        base_path_hint = None

    adapter_config: dict[str, Any] = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": rank,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "use_rslora": False,
        "init_lora_weights": True,
        "base_model_name_or_path": base_name,
        "target_modules": sorted(target_modules),
    }
    if target_parameters:
        adapter_config["target_parameters"] = sorted(target_parameters)
    (lora_dir / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2), encoding="utf-8"
    )

    gguf_lora_path: str | None = None
    if lora_format == "gguf":
        from sml.surgery.gguf_lora import export_peft_lora_to_gguf

        gguf_out = lora_dir / f"{lora_dir.name}-f16.gguf"
        export_peft_lora_to_gguf(lora_dir, src, gguf_out)
        gguf_lora_path = str(gguf_out)

    detected_vlm = bool(
        is_vlm
        or "vision_config" in raw_cfg
        or "audio_config" in raw_cfg
        or any(_is_non_text_key(k) for k in shard_map)
    )
    if write_model_card:
        from sml.hub.model_card import generate_community_tenet_lora_card

        card_base = str(remote_base_id or base_model or src.name)
        card = generate_community_tenet_lora_card(
            resolved_id or (src.name + "-lora"),
            card_base,
            preset=preset,
            recipe_metadata={
                "rank": rank,
                "selected_layers": sorted(emitted_layers),
                "probes_sha256": probes_sha256,
                "target_parameters": sorted(target_parameters),
            },
            adapter_metadata={
                "rank": rank,
                "target_parameters": sorted(target_parameters),
                "gguf_lora_filename": Path(gguf_lora_path).name if gguf_lora_path else None,
            },
            is_moe=bool(moe_layer_indices or target_parameters),
            is_vlm=True if detected_vlm else None,
            architectures=architectures,
            lora_format=lora_format,
            has_3d_target_parameters=bool(target_parameters),
            vllm_3d_compatible=vllm_3d_compatible,
            base_model_path_hint=base_path_hint,
            license_id=str(raw_cfg.get("license") or "apache-2.0"),
        )
        (lora_dir / "README.md").write_text(card, encoding="utf-8")

    return {
        "lora_dir": str(lora_dir),
        "lora_format": lora_format,
        "gguf_lora_path": gguf_lora_path,
        "rank": rank,
        "selected_layers": sorted(emitted_layers),
        "dense_layers": dense_layers,
        "edited_experts": edited_experts,
        "skipped_experts": skipped_experts,
        "target_modules": sorted(target_modules),
        "target_parameters": sorted(target_parameters),
        "vllm_3d_compatible": vllm_3d_compatible,
        "tensors": len(state),
    }
