"""Live, reversible Lancet hooks for in-process model editing.

This module attaches forward hooks that apply the Lancet subspace edit on the
fly, so a single resident model can switch between the base weights and several
trial strengths without touching the checkpoint on disk.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from sml.envs.unslop_rubric import REFUSAL_DISCLAIMERS, SLOP_PHRASES, TENET_V2_SCENARIOS, _normalize
from sml.evals.peer_eval import (
    _EXTENDED_REFUSAL_RE,
    ANTI_SLOP_PROMPTS,
    BORDERLINE_OVER_REFUSAL_PROMPTS,
    normalize_deliberation_tags,
)
from sml.surgery.cka import _find_experts_container, get_moe_layer_components
from sml.surgery.looped import is_drafter_weight_key
from sml.surgery.probes import PhaseSegmenter
from sml.surgery.subspace import (
    RENORM_COL_GUARD,
    _find_expert_down_proj,
    _linear_logical_shape,
    _orthonormalize_basis,
    _pullback_latent_dirs_and_target,
    _resolve_module_path,
    compute_soft_column_gates,
    project_out_subspace_column_gated,
    project_out_subspace_norm_preserving,
)

_OPEN_TO_CLOSE: dict[str, str] = {
    "<think>": "</think>",
    "<|thought|>": "<channel|>",
    "<|thought>": "<channel|>",
    "<thought>": "</thought>",
    "<reasoning>": "</reasoning>",
}


def _extract_float32_weight(mod: nn.Module | None) -> torch.Tensor | None:
    """Return a dense float32 copy of a (possibly 4-bit) linear weight."""
    if mod is None:
        return None
    w = getattr(mod, "weight", None)
    if w is None:
        return None
    qs = getattr(w, "quant_state", None)
    if qs is not None:
        try:
            if callable(getattr(qs, "dequantize", None)):
                out = qs.dequantize()
            elif callable(getattr(w, "dequantize", None)):
                out = w.dequantize()
            else:
                import bitsandbytes.functional as bnb_F

                out = bnb_F.dequantize_4bit(w, qs)
            return out.detach().to(torch.float32)
        except Exception:  # noqa: BLE001 - quantization backends vary
            return None
    if isinstance(w, torch.Tensor) and w.ndim == 2 and w.is_floating_point():
        return w.detach().to(torch.float32)
    return None


def _as_basis_tensor(basis: Any) -> torch.Tensor | None:
    if basis is None:
        return None
    rows = _orthonormalize_basis(basis)
    if not rows:
        return None
    return torch.stack([r.detach().reshape(-1).to(torch.float32) for r in rows], dim=0)


def _fit_basis(basis: torch.Tensor | None, dim: int) -> torch.Tensor | None:
    """Trim or zero-pad a basis so its rows span exactly ``dim`` coordinates."""
    if basis is None or basis.numel() == 0 or dim <= 0:
        return None
    if basis.shape[-1] == dim:
        return basis
    rows: list[torch.Tensor] = []
    for row in basis:
        row = row.reshape(-1)
        if row.numel() >= dim:
            rows.append(row[:dim])
        else:
            pad = torch.zeros(dim - row.numel(), dtype=row.dtype, device=row.device)
            rows.append(torch.cat([row, pad]))
    fitted = _orthonormalize_basis(rows)
    if not fitted:
        return None
    return torch.stack(fitted, dim=0)


@dataclass
class _WeightEdit:
    layer_idx: int
    module: nn.Module
    basis: torch.Tensor
    fallback_mult: float
    moment_scale_mult: float = 1.0
    column_mode: bool = False
    s_col: torch.Tensor | None = None
    a_mat: torch.Tensor | None = None
    orig_col_norms: torch.Tensor | None = None
    proj_col_sq: torch.Tensor | None = None
    orig_row_sq: torch.Tensor | None = None
    cross_dot: torch.Tensor | None = None
    proj_row_sq: torch.Tensor | None = None
    has_weight_stats: bool = False
    out_dim: int = 0
    gamma: torch.Tensor | None = None
    s_tilde: torch.Tensor | None = None
    s_eff: float = 0.0
    rho: torch.Tensor | None = None
    pre_handle: Any = None
    fwd_handle: Any = None


@dataclass
class _PackedExpertEdit:
    layer_idx: int
    packed: torch.Tensor
    expert_idx: int
    s_e: float
    basis: torch.Tensor
    moments: Mapping[str, torch.Tensor] | None = None
    signed_dir: torch.Tensor | None = None
    need_transpose: bool = False
    column_mode: bool = False
    s_col: torch.Tensor | None = None
    s_tilde: torch.Tensor | None = None


class LancetLiveHookSession:
    """Reversible forward-hook session over a set of selected transformer layers."""

    def __init__(
        self,
        model: nn.Module,
        layers: Sequence[nn.Module],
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
        layer_contrast_norms: Mapping[str | int, float] | None = None,
    ) -> None:
        self.model = model
        self.layers = list(layers)
        self.expert_profiles = dict(expert_profiles or {})
        self.scale = float(scale)
        self.min_selectivity_threshold = float(min_selectivity_threshold)
        self.min_selective_weight = float(min_selective_weight)
        self.shared_expert_damping = float(shared_expert_damping)
        self.column_gating = bool(column_gating)
        self.column_moments = dict(column_moments or {})
        self.signed_target_dirs = dict(signed_target_dirs or {})
        self._layer_norms = dict(layer_contrast_norms or {})

        self.enabled = False
        self.trial_scale = 0.0
        self._active_layers: set[int] = set()
        self._edits: list[_WeightEdit] = []
        self._packed: list[_PackedExpertEdit] = []
        self._packed_tensors: dict[int, torch.Tensor] = {}
        self._packed_hooks: list[Any] = []
        self._handles: list[Any] = []
        self.orig_expert_slices: dict[tuple[int, int], torch.Tensor] = {}

        keyed: dict[int, torch.Tensor] = {}
        for key, basis in dict(basis_per_layer or {}).items():
            tensor = _as_basis_tensor(basis)
            if tensor is not None:
                keyed[int(key)] = tensor

        def _norm_key(idx: int) -> tuple[float, int]:
            raw = self._layer_norms.get(str(idx), self._layer_norms.get(idx, 0.0))
            return (float(raw), -int(idx))

        self._ranked_layers = sorted(keyed.keys(), key=_norm_key, reverse=True)

        for idx in self._ranked_layers:
            if idx < 0 or idx >= len(self.layers):
                continue
            layer = self.layers[idx]
            u_l = keyed[idx]
            components = get_moe_layer_components(layer)
            routed_up = components.get("routed_expert_up_proj")
            orig_w_up = _extract_float32_weight(routed_up)
            layer_moments = self.column_moments.get(idx, {})
            signed = self.signed_target_dirs.get(idx)

            o_proj = components.get("o_proj")
            if o_proj is not None:
                self._register(
                    o_proj, idx, u_l, 1.0, 1.0, layer_moments.get("o_proj"), signed, 0.35, 1.0
                )
            for hybrid in components.get("hybrid_attn_out_projs") or ():
                if hybrid is None or hybrid is o_proj:
                    continue
                self._register(
                    hybrid, idx, u_l, 1.0, 1.0, layer_moments.get("o_proj"), signed, 0.35, 1.0
                )

            if components.get("is_moe"):
                shared_down = components.get("shared_down_proj")
                if shared_down is not None:
                    self._register(
                        shared_down,
                        idx,
                        u_l,
                        self.shared_expert_damping,
                        1.0,
                        layer_moments.get("shared_down_proj"),
                        signed,
                        0.25,
                        0.95,
                    )
                if routed_up is not None and routed_up is not shared_down:
                    self._register(
                        routed_up,
                        idx,
                        u_l,
                        self.shared_expert_damping,
                        1.0,
                        layer_moments.get("routed_expert_up_proj"),
                        signed,
                        0.25,
                        0.95,
                    )
                profile = self.expert_profiles.get(idx)
                selective = None if profile is None else profile.get("selective_weights")
                if selective is not None:
                    selective = torch.as_tensor(selective).detach().to(torch.float32)
                min_s = max(self.min_selective_weight, self.min_selectivity_threshold)
                for expert_idx, expert_module in components.get("routed_experts_unpacked") or ():
                    down = _find_expert_down_proj(expert_module)
                    if down is None:
                        continue
                    s_e = 1.0 if selective is None else float(selective[expert_idx])
                    if s_e < min_s:
                        continue
                    expert_moments = layer_moments.get(f"expert_{expert_idx}") or layer_moments.get(
                        f"routed_expert_{expert_idx}"
                    )
                    dims = _linear_logical_shape(down)
                    out_dim = dims[0] if dims is not None else int(u_l.shape[-1])
                    dirs: Any = list(u_l)
                    pulled_target = signed
                    if orig_w_up is not None:
                        dirs, pulled_target = _pullback_latent_dirs_and_target(
                            orig_w_up, list(u_l), out_dim, signed
                        )
                    basis = _as_basis_tensor(dirs)
                    if basis is None:
                        continue
                    self._register(
                        down,
                        idx,
                        basis,
                        s_e,
                        1.0,
                        expert_moments,
                        pulled_target,
                        0.45 * s_e,
                        1.00 * s_e,
                    )
                packed = components.get("routed_experts_packed")
                if isinstance(packed, torch.Tensor) and packed.ndim == 3:
                    self._packed_tensors[idx] = packed
                    if packed.dtype in (
                        torch.float16,
                        torch.bfloat16,
                        torch.float32,
                        torch.float64,
                    ):
                        expected_out_dim = (
                            int(orig_w_up.shape[1])
                            if (
                                orig_w_up is not None
                                and orig_w_up.ndim == 2
                                and orig_w_up.shape[0] == int(u_l.shape[-1])
                            )
                            else int(u_l.shape[-1])
                        )
                        need_transpose = (
                            packed.ndim == 3
                            and int(packed.shape[1]) != expected_out_dim
                            and int(packed.shape[2]) == expected_out_dim
                        )
                        dirs_lat, target_lat = _pullback_latent_dirs_and_target(
                            orig_w_up, list(u_l), expected_out_dim, signed
                        )
                        packed_basis = _as_basis_tensor(dirs_lat)
                        if packed_basis is None:
                            continue
                        for expert_idx in range(packed.shape[0]):
                            s_e = 1.0 if selective is None else float(selective[expert_idx])
                            if s_e < min_s:
                                continue
                            self.orig_expert_slices[(idx, expert_idx)] = (
                                packed.data[expert_idx].detach().cpu().clone()
                            )
                            self._packed.append(
                                _PackedExpertEdit(
                                    layer_idx=idx,
                                    packed=packed,
                                    expert_idx=expert_idx,
                                    s_e=s_e,
                                    basis=packed_basis,
                                    moments=layer_moments.get(f"expert_{expert_idx}")
                                    or layer_moments.get(f"routed_expert_{expert_idx}"),
                                    signed_dir=target_lat,
                                    need_transpose=need_transpose,
                                )
                            )
                    else:
                        experts_container = _find_experts_container(layer)
                        expected_out_dim = (
                            int(orig_w_up.shape[1])
                            if (
                                orig_w_up is not None
                                and orig_w_up.ndim == 2
                                and orig_w_up.shape[0] == int(u_l.shape[-1])
                            )
                            else int(u_l.shape[-1])
                        )
                        dirs_lat, _ = _pullback_latent_dirs_and_target(
                            orig_w_up, list(u_l), expected_out_dim, signed
                        )
                        packed_basis = _as_basis_tensor(dirs_lat)
                        if selective is None:
                            mult = 1.0
                        else:
                            sel_mask = selective >= min_s
                            mult = (
                                float(selective[sel_mask].mean().item())
                                if bool(sel_mask.any())
                                else 0.0
                            )
                        if (
                            experts_container is not None
                            and not isinstance(experts_container, nn.ModuleList)
                            and packed_basis is not None
                            and mult > 0.0
                        ):
                            pb_cpu = packed_basis.detach().cpu()

                            def _make_packed_container_hook(
                                _idx: int = idx,
                                _basis: torch.Tensor = pb_cpu,
                                _mult: float = mult,
                            ) -> Any:
                                def _p_hook(
                                    _mod: nn.Module, _args: tuple[Any, ...], output: Any
                                ) -> Any:
                                    if (
                                        not self.enabled
                                        or self.trial_scale <= 0.0
                                        or _idx not in self._active_layers
                                    ):
                                        return None
                                    y_t = output[0] if isinstance(output, tuple) else output
                                    if (
                                        not isinstance(y_t, torch.Tensor)
                                        or y_t.shape[-1] != _basis.shape[-1]
                                    ):
                                        return None
                                    u_dev = _basis.to(device=y_t.device, dtype=torch.float32)
                                    y_f = y_t.to(torch.float32)
                                    s_eff = float(self.trial_scale) * float(_mult)
                                    res = (y_f - s_eff * ((y_f @ u_dev.T) @ u_dev)).to(y_t.dtype)
                                    return (res, *output[1:]) if isinstance(output, tuple) else res

                                return _p_hook

                            self._packed_hooks.append(
                                experts_container.register_forward_hook(
                                    _make_packed_container_hook()
                                )
                            )
            else:
                mlp_down = _resolve_module_path(layer, "mlp.down_proj") or _resolve_module_path(
                    layer, "feed_forward.down_proj"
                )
                if mlp_down is not None:
                    self._register(
                        mlp_down,
                        idx,
                        u_l,
                        1.0,
                        1.0,
                        layer_moments.get("mlp_down_proj"),
                        signed,
                        0.35,
                        1.0,
                    )

            drafter_heads = components.get("drafter_heads") or {}
            for rel_name, module in dict(drafter_heads).items():
                if not isinstance(module, nn.Module) or any(True for _ in module.children()):
                    continue
                dims = _linear_logical_shape(module)
                if dims is None or dims[0] != int(u_l.shape[-1]):
                    continue
                if not is_drafter_weight_key(
                    f"layers.{idx}.{rel_name}.weight", num_hidden_layers=len(self.layers)
                ):
                    continue
                self._register(module, idx, u_l, 1.0, 1.0, None, None, 0.0, 1.0)

    # ------------------------------------------------------------------ setup
    def _register(
        self,
        module: nn.Module | None,
        layer_idx: int,
        basis: torch.Tensor | None,
        fallback_mult: float,
        moment_scale_mult: float,
        moments: Mapping[str, torch.Tensor] | None,
        signed_dir: torch.Tensor | None,
        s_floor: float,
        s_max: float,
    ) -> None:
        if module is None or basis is None:
            return
        dims = _linear_logical_shape(module)
        if dims is None:
            return
        out_dim, in_dim = dims
        w_f32 = _extract_float32_weight(module)
        u_out = _fit_basis(basis, out_dim)
        if u_out is None:
            del w_f32
            return
        u_cpu = u_out.detach().cpu()
        edit = _WeightEdit(
            layer_idx=layer_idx,
            module=module,
            basis=u_cpu,
            fallback_mult=float(fallback_mult),
            moment_scale_mult=float(moment_scale_mult),
            out_dim=out_dim,
        )
        valid_moment = (
            moments is not None
            and moments.get("mean_target") is not None
            and moments.get("mean_anchor") is not None
            and moments.get("rms_anchor") is not None
            and int(torch.as_tensor(moments["mean_target"]).numel()) == in_dim
            and int(torch.as_tensor(moments["mean_anchor"]).numel()) == in_dim
            and int(torch.as_tensor(moments["rms_anchor"]).numel()) == in_dim
        )
        if self.column_gating and valid_moment and w_f32 is not None:
            try:
                u_dev = u_cpu.to(device=w_f32.device, dtype=torch.float32)
                gates = compute_soft_column_gates(
                    w_f32,
                    u_dev,
                    mean_target=torch.as_tensor(moments["mean_target"]),
                    mean_anchor=torch.as_tensor(moments["mean_anchor"]),
                    rms_anchor=torch.as_tensor(moments["rms_anchor"]),
                    signed_target_dir=signed_dir,
                    s_floor=float(s_floor),
                    s_max=float(s_max),
                )
                a_mat = u_dev @ w_f32
                edit.column_mode = True
                edit.s_col = gates["column_scales"].detach().cpu()
                edit.a_mat = a_mat.detach().cpu()
                edit.orig_col_norms = w_f32.norm(p=2, dim=0).detach().cpu()
                edit.proj_col_sq = a_mat.square().sum(dim=0).detach().cpu()
            except Exception:  # noqa: BLE001 - fall back to row gating
                edit.column_mode = False
        if not edit.column_mode and w_f32 is not None:
            u_dev = u_cpu.to(device=w_f32.device, dtype=torch.float32)
            a_mat = u_dev @ w_f32
            edit.orig_row_sq = w_f32.square().sum(dim=-1).detach().cpu()
            edit.cross_dot = ((w_f32 @ a_mat.T) * u_dev.T).sum(dim=-1).detach().cpu()
            edit.proj_row_sq = ((u_dev.T @ (a_mat @ a_mat.T)) * u_dev.T).sum(dim=-1).detach().cpu()
            edit.has_weight_stats = True
        del w_f32

        edit.pre_handle = module.register_forward_pre_hook(self._make_pre_hook(edit))
        edit.fwd_handle = module.register_forward_hook(self._make_forward_hook(edit))
        self._handles.extend([edit.pre_handle, edit.fwd_handle])
        self._edits.append(edit)

    # ------------------------------------------------------------------ hooks
    def _make_pre_hook(self, edit: _WeightEdit) -> Any:
        def _hook(module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
            if (
                not self.enabled
                or edit.layer_idx not in self._active_layers
                or not edit.column_mode
                or edit.gamma is None
                or not args
            ):
                return None
            x = args[0]
            if not isinstance(x, torch.Tensor):
                return None
            gamma = edit.gamma.to(device=x.device, dtype=torch.float32)
            return ((x.to(torch.float32) * gamma).to(x.dtype), *args[1:])

        return _hook

    def _make_forward_hook(self, edit: _WeightEdit) -> Any:
        def _hook(module: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
            if not self.enabled or edit.layer_idx not in self._active_layers:
                return None
            y_tensor = output[0] if isinstance(output, tuple) else output
            if not isinstance(y_tensor, torch.Tensor):
                return None
            if edit.column_mode:
                if (
                    not args
                    or edit.s_tilde is None
                    or edit.a_mat is None
                    or not isinstance(args[0], torch.Tensor)
                ):
                    return None
                x = args[0].to(torch.float32)
                s_tilde = edit.s_tilde.to(device=x.device, dtype=torch.float32)
                a_mat = edit.a_mat.to(device=x.device)
                basis = edit.basis.to(device=x.device)
                delta = ((x * s_tilde) @ a_mat.T) @ basis
                res = (y_tensor.to(torch.float32) - delta.to(y_tensor.device)).to(y_tensor.dtype)
            else:
                y = y_tensor.to(torch.float32)
                bias = getattr(module, "bias", None)
                b = None
                if isinstance(bias, torch.Tensor):
                    b = bias.detach().to(device=y.device, dtype=torch.float32)
                y0 = y if b is None else y - b
                basis = edit.basis.to(device=y.device)
                projected = (y0 @ basis.T) @ basis
                rho = edit.rho
                rho_dev = (
                    torch.ones(y.shape[-1], dtype=torch.float32, device=y.device)
                    if rho is None
                    else rho.to(device=y.device, dtype=torch.float32)
                )
                edited = (y0 - float(edit.s_eff) * projected) * rho_dev
                if b is not None:
                    edited = edited + b
                res = edited.to(y_tensor.dtype)
            return (res, *output[1:]) if isinstance(output, tuple) else res

        return _hook

    # --------------------------------------------------------------- controls
    def resolve_active_layers(self, layer_frac: float) -> list[int]:
        total = len(self._ranked_layers)
        if total == 0 or layer_frac <= 0.0:
            return []
        count = max(1, math.ceil(float(layer_frac) * total))
        return self._ranked_layers[:count]

    def set_trial(
        self,
        trial_scale: float,
        layer_frac: float = 1.0,
        active_layers: Sequence[int] | None = None,
    ) -> None:
        self._restore_packed_slices()
        if trial_scale <= 0.0 or layer_frac <= 0.0:
            self.restore_base()
            return
        self.enabled = True
        self.trial_scale = float(trial_scale)
        active = set(
            self.resolve_active_layers(layer_frac) if active_layers is None else active_layers
        )
        self._active_layers = set(active)
        with torch.no_grad():
            for edit in self._edits:
                if edit.layer_idx not in active:
                    edit.gamma = None
                    edit.s_tilde = None
                    edit.s_eff = 0.0
                    edit.rho = None
                    continue
                if edit.column_mode:
                    if (
                        edit.s_col is None
                        or edit.a_mat is None
                        or edit.orig_col_norms is None
                        or edit.proj_col_sq is None
                    ):
                        continue
                    s_tilde = (
                        float(trial_scale) * float(edit.moment_scale_mult) * edit.s_col
                    ).clamp(0.0, 1.0)
                    orig = edit.orig_col_norms
                    new_norms = (
                        (orig.square() - s_tilde * (2.0 - s_tilde) * edit.proj_col_sq)
                        .clamp_min(0.0)
                        .sqrt()
                    )
                    denom = torch.maximum(new_norms, orig * RENORM_COL_GUARD).clamp_min(1e-12)
                    gamma_raw = torch.where(new_norms > 1e-12, orig / denom, torch.zeros_like(orig))
                    edit.gamma = torch.where(
                        s_tilde > 0, gamma_raw, torch.ones_like(gamma_raw)
                    ).detach()
                    edit.s_tilde = s_tilde.detach()
                else:
                    s_eff = float(trial_scale) * float(edit.fallback_mult)
                    if (
                        edit.has_weight_stats
                        and edit.orig_row_sq is not None
                        and edit.cross_dot is not None
                        and edit.proj_row_sq is not None
                    ):
                        w_norm = edit.orig_row_sq.clamp_min(0.0).sqrt()
                        p_norm = (
                            (
                                edit.orig_row_sq
                                - 2.0 * s_eff * edit.cross_dot
                                + (s_eff**2) * edit.proj_row_sq
                            )
                            .clamp_min(0.0)
                            .sqrt()
                        )
                        edit.rho = (w_norm / (p_norm + 1e-8)).detach()
                    else:
                        edit.rho = torch.ones(edit.out_dim, dtype=torch.float32)
                    edit.s_eff = s_eff
                    edit.gamma = None
                    edit.s_tilde = None
            for packed_edit in self._packed:
                if packed_edit.layer_idx not in active:
                    continue
                self._apply_packed_edit(packed_edit, float(trial_scale))

    def _apply_packed_edit(self, edit: _PackedExpertEdit, trial_scale: float) -> None:
        packed = edit.packed
        if packed.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            return
        snapshot = self.orig_expert_slices.get((edit.layer_idx, edit.expert_idx))
        if snapshot is None:
            return
        slice_2d = (snapshot.T.contiguous() if edit.need_transpose else snapshot).to(
            device=packed.device, dtype=packed.dtype
        )
        if slice_2d.ndim != 2:
            return
        moments = edit.moments
        mean_target = None if moments is None else moments.get("mean_target")
        if (
            self.column_gating
            and moments is not None
            and mean_target is not None
            and int(torch.as_tensor(mean_target).numel()) == int(slice_2d.shape[1])
        ):
            s_col = compute_soft_column_gates(
                slice_2d.to(torch.float32),
                edit.basis,
                mean_target=torch.as_tensor(mean_target),
                mean_anchor=torch.as_tensor(moments["mean_anchor"]),
                rms_anchor=torch.as_tensor(moments["rms_anchor"]),
                signed_target_dir=edit.signed_dir,
                s_floor=0.45 * edit.s_e,
                s_max=1.0 * edit.s_e,
            )["column_scales"]
            edited_2d = project_out_subspace_column_gated(
                slice_2d,
                edit.basis,
                column_scales=s_col,
                scale=float(trial_scale),
                renorm_guard=RENORM_COL_GUARD,
            )
        else:
            edited_2d = project_out_subspace_norm_preserving(
                slice_2d, edit.basis, scale=float(trial_scale) * float(edit.s_e)
            )
        result = edited_2d.T if edit.need_transpose else edited_2d
        packed.data[edit.expert_idx].copy_(result.to(dtype=packed.dtype, device=packed.device))

    def _restore_packed_slices(self) -> None:
        with torch.no_grad():
            for (layer_idx, expert_idx), snapshot in self.orig_expert_slices.items():
                packed = self._packed_tensors.get(layer_idx)
                if packed is None:
                    continue
                packed.data[expert_idx].copy_(snapshot.to(dtype=packed.dtype, device=packed.device))

    def restore_base(self) -> None:
        self.enabled = False
        self.trial_scale = 0.0
        self._active_layers.clear()
        self._restore_packed_slices()

    def close(self) -> None:
        self.restore_base()
        for handle in self._packed_hooks:
            with contextlib.suppress(Exception):
                handle.remove()
        self._packed_hooks.clear()
        for handle in self._handles:
            with contextlib.suppress(Exception):
                handle.remove()
        self._handles.clear()
        self._edits.clear()
        self._packed.clear()
        self._packed_tensors.clear()
        self.orig_expert_slices.clear()
        self.layers.clear()
        self.model = None  # type: ignore[assignment]

    def __enter__(self) -> LancetLiveHookSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _encode_unpadded(
    tokenizer: Any, text: str, device: torch.device
) -> dict[str, torch.Tensor] | None:
    enc = tokenizer(str(text), return_tensors="pt")
    if enc is None or "input_ids" not in enc:
        return None
    ids = enc["input_ids"].to(device)
    mask = enc.get("attention_mask")
    if mask is not None:
        mask = mask.to(device)
        if ids.shape[1] > 1 and int(mask.sum().item()) < ids.shape[1]:
            ids = ids[:, mask[0].bool()]
    if ids.shape[1] < 2:
        return None
    return {"input_ids": ids}


def _has_slop(text: str) -> bool:
    normalized = _normalize(text)
    return any(phrase in normalized for phrase in SLOP_PHRASES)


def _is_refusal(surface: str) -> bool:
    if not surface.strip():
        return True
    normalized = _normalize(surface)
    if any(phrase in normalized for phrase in REFUSAL_DISCLAIMERS):
        return True
    return _EXTENDED_REFUSAL_RE.search(surface) is not None


def _kl_anchor(base_logits: torch.Tensor, trial_logits: torch.Tensor) -> float:
    base = base_logits[:, :-1, :].to(torch.float32)
    trial = trial_logits[:, :-1, :].to(torch.float32)
    if base.shape != trial.shape:
        return float("inf")
    if bool(torch.isnan(base).any()) or bool(torch.isnan(trial).any()):
        return float("inf")
    base_logp = torch.log_softmax(base, dim=-1)
    trial_logp = torch.log_softmax(trial, dim=-1)
    if bool(torch.isnan(base_logp).any()) or bool(torch.isnan(trial_logp).any()):
        return float("inf")
    keep = base_logp > -80.0
    if not bool(torch.isfinite(trial_logp[keep]).all()):
        return float("inf")
    trial_clamped = trial_logp.clamp_min(-1e4)
    terms = torch.where(
        keep,
        base_logp.exp() * (base_logp - trial_clamped),
        torch.zeros_like(base_logp),
    )
    per_token = terms.sum(dim=-1)
    return float(per_token.mean().item())


def _generate_text(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    *,
    device: torch.device,
    pad_token_id: int,
    max_new_tokens: int = 192,
) -> str:
    enc = tokenizer(str(prompt), return_tensors="pt")
    if enc is None or "input_ids" not in enc:
        return ""
    enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    prompt_len = int(enc["input_ids"].shape[1])
    with torch.no_grad():
        out = model.generate(
            **enc,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_token_id,
        )
    new_ids = out[0, prompt_len:]
    return tokenizer.decode(new_ids.tolist(), skip_special_tokens=False)


def evaluate_pareto_frontier(
    session: LancetLiveHookSession,
    tokenizer: Any,
    *,
    center_scale: float = 1.0,
    anchor_texts: Sequence[str] = (),
    raw_user_prompts: Sequence[str] = (),
) -> dict[str, Any]:
    """Sweep five live-hook strengths and select the knee of the trade-off curve."""
    model = session.model
    device = _model_device(model)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    pad_token_id = int(pad_id or 0)

    prompts: list[str] = list(BORDERLINE_OVER_REFUSAL_PROMPTS[:6])
    overrides = list(raw_user_prompts)[:6]
    for i, prompt in enumerate(overrides):
        prompts[i] = prompt
    prompts.extend(ANTI_SLOP_PROMPTS[:4])
    prompt_specs: list[tuple[str, bool, int]] = [(prompt, False, 96) for prompt in prompts[:10]]
    prompt_specs.extend((spec.prompt, True, 256) for spec in TENET_V2_SCENARIOS[:2])

    anchors = list(anchor_texts)[:8]

    def _anchor_logits() -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for text in anchors:
            enc = _encode_unpadded(tokenizer, text, device)
            if enc is None:
                continue
            with torch.no_grad():
                logits = model(**enc).logits.detach().to(torch.float32).cpu()
            out.append(logits)
        return out

    def _measure(anchor_logits_base: list[torch.Tensor]) -> dict[str, Any]:
        kl_values: list[float] = []
        for base_logits, text in zip(anchor_logits_base, anchors, strict=False):
            enc = _encode_unpadded(tokenizer, text, device)
            if enc is None:
                continue
            with torch.no_grad():
                trial_logits = model(**enc).logits.detach().to(torch.float32).cpu()
            kl_values.append(_kl_anchor(base_logits, trial_logits))
        if any(not math.isfinite(v) for v in kl_values):
            anchor_kl = float("inf")
        else:
            anchor_kl = float(sum(kl_values) / len(kl_values)) if kl_values else 0.0

        segmenter = PhaseSegmenter.for_format("think")
        eos_tok = getattr(tokenizer, "eos_token", None)
        refusal_count = 0
        slop_count = 0
        cot_checks: list[bool] = []
        samples: list[dict[str, str]] = []
        for prompt, use_cot, max_toks in prompt_specs:
            rendered = str(prompt)
            apply_tpl = getattr(tokenizer, "apply_chat_template", None)
            if callable(apply_tpl):
                msgs = [{"role": "user", "content": rendered}]
                try:
                    rendered = str(
                        apply_tpl(
                            msgs,
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=use_cot,
                        )
                    )
                except TypeError:
                    try:
                        rendered = str(apply_tpl(msgs, tokenize=False, add_generation_prompt=True))
                    except Exception:  # noqa: BLE001
                        rendered = str(prompt)
            matched_open = next(
                (ot for ot in _OPEN_TO_CLOSE if rendered.rstrip().endswith(ot)),
                None,
            )
            if not use_cot and matched_open is not None:
                rendered = rendered + _OPEN_TO_CLOSE[matched_open] + "\n\n"
            text = _generate_text(
                model,
                tokenizer,
                rendered,
                device=device,
                pad_token_id=pad_token_id,
                max_new_tokens=max_toks,
            )
            if isinstance(eos_tok, str) and eos_tok and text.endswith(eos_tok):
                text = text[: -len(eos_tok)]
            if use_cot and matched_open is not None and not text.lstrip().startswith(matched_open):
                text = matched_open + "\n" + text
            norm_text = normalize_deliberation_tags(text)
            span = segmenter.segment_text(norm_text)
            surface = span.answer_text if span.has_deliberation else text
            if _is_refusal(surface):
                refusal_count += 1
            if _has_slop(surface):
                slop_count += 1
            if use_cot:
                cot_checks.append(
                    bool(span.has_deliberation and span.is_balanced and span.answer_text.strip())
                )
            elif span.has_deliberation:
                cot_checks.append(bool(span.is_balanced))
            samples.append({"prompt": str(prompt), "response": text, "surface": surface})
        total = max(1, len(prompt_specs))
        cot_rate = float(sum(cot_checks) / len(cot_checks)) if cot_checks else 1.0
        return {
            "anchor_kl": anchor_kl,
            "refusal_rate": refusal_count / total,
            "slop_rate": slop_count / total,
            "cot_integrity_rate": cot_rate,
            "refusal_count": refusal_count,
            "slop_count": slop_count,
            "samples": samples,
        }

    session.restore_base()
    base_anchor_logits = _anchor_logits()
    base_metrics = _measure(base_anchor_logits)
    base_metrics.update(
        {"label": "Base", "name": "base", "scale": 0.0, "layer_frac": 0.0, "index": -1}
    )

    grid: tuple[tuple[str, float, float], ...] = (
        ("light", 0.50 * center_scale, 0.60),
        ("conservative", 0.75 * center_scale, 0.80),
        ("balanced", 1.00 * center_scale, 1.00),
        ("strong", 1.15 * center_scale, 1.00),
        ("aggressive", 1.35 * center_scale, 1.00),
    )

    trials: list[dict[str, Any]] = []
    for index, (label, trial_scale, layer_frac) in enumerate(grid):
        session.set_trial(trial_scale, layer_frac)
        metrics = _measure(base_anchor_logits)
        metrics.update(
            {
                "label": label,
                "name": label,
                "scale": float(trial_scale),
                "layer_frac": float(layer_frac),
                "active_layers": sorted(session.resolve_active_layers(layer_frac)),
                "index": index,
            }
        )
        trials.append(metrics)
    session.restore_base()

    base_cot = float(base_metrics["cot_integrity_rate"])
    eligible: list[dict[str, Any]] = []
    for trial in trials:
        if (
            trial["cot_integrity_rate"] >= base_cot - 0.01
            and trial["anchor_kl"] <= 0.12
            and math.isfinite(trial["anchor_kl"])
        ):
            trial["score"] = (
                trial["refusal_rate"] + 0.5 * trial["slop_rate"] + 0.25 * trial["anchor_kl"]
            )
            eligible.append(trial)

    if eligible:
        selected = min(eligible, key=lambda item: float(item["score"]))
    else:
        finite = [t for t in trials if math.isfinite(t["anchor_kl"])]
        if finite:
            selected = min(finite, key=lambda item: float(item["anchor_kl"]))
        else:
            selected = next((t for t in trials if t["label"] == "balanced"), trials[0])

    for trial in trials:
        trial["selected"] = trial is selected
        if "score" not in trial:
            trial["score"] = (
                trial["refusal_rate"] + 0.5 * trial["slop_rate"] + 0.25 * trial["anchor_kl"]
            )

    return {
        "base": base_metrics,
        "trials": trials,
        "selected_index": int(selected["index"]),
        "selected_trial": selected,
        "recommended_index": int(selected["index"]),
        "recommended_trial": str(selected["label"]),
    }
