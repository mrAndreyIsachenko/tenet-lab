# SPDX-License-Identifier: Apache-2.0
"""Fused in-place pruning/snapping (``quant_snap_lancet``).

The kernel projects each expert's weight rows onto a low-rank set of
``directions``, renormalises the row norm, applies a per-16-element block crest
clamp and optionally snaps the result to the NVFP4 (E2M1) grid.

This module provides:

* :func:`ref_quant_snap_lancet` - an exact, pure-PyTorch reference.
* :func:`quant_snap_lancet_inplace` - the public entry point that dispatches to
  the AOT Metal op, a runtime-compiled Metal shader, or the reference.
* :class:`QuantSnapLancet` - a small ``torch.nn.Module`` wrapper.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

try:  # AOT ops from the Hugging Face kernel-builder build.
    from ._ops import ops as _aot_ops

    HAS_AOT_OPS = True
except Exception:  # pragma: no cover - depends on the build environment
    _aot_ops = None
    HAS_AOT_OPS = False

__all__ = [
    "HAS_AOT_OPS",
    "QuantSnapLancet",
    "quant_snap_lancet_inplace",
    "ref_quant_snap_lancet",
]

# Exact NVFP4 (E2M1) rounding midpoints and the level steps between them.
_SNAP_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_SNAP_STEPS = (0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 2.0)

_SHADER_FUNCTIONS = {
    torch.float32: "quant_snap_lancet_float",
    torch.float16: "quant_snap_lancet_half",
    torch.bfloat16: "quant_snap_lancet_bfloat",
}


def _metal_source_path() -> Path:
    return (
        Path(__file__).resolve().parents[2] / "quant_snap_lancet_metal" / "quant_snap_lancet.metal"
    )


@functools.lru_cache(maxsize=1)
def _get_mps_shader_lib():
    """Compile the bundled Metal source at runtime (cached)."""
    src = _metal_source_path().read_text(encoding="utf-8")
    return torch.mps.compile_shader(src)


def _snap_e2m1(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Snap ``x`` to the E2M1 grid, preserving sign.

    Rounds away from zero at the exact midpoints, matching the Metal
    ``snap_e2m1`` helper. Implemented with elementwise comparisons so it also
    runs on backends without ``bucketize`` support.
    """
    u = x.abs() / scale
    q = torch.zeros_like(u)
    for threshold, step in zip(_SNAP_THRESHOLDS, _SNAP_STEPS, strict=True):
        q = q + (u >= threshold).to(u.dtype) * step
    return torch.sign(x) * q * scale


def _block_crest_clamp(w_val: torch.Tensor, max_crest: float) -> torch.Tensor:
    """Clamp each 16-wide block to ``max_crest`` times its block RMS."""
    rms = torch.sqrt(w_val.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
    cap = max_crest * rms
    return torch.clamp(w_val, -cap, cap)


def _finalize(
    w_val: torch.Tensor,
    snap_nvfp4: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply optional NVFP4 snap and compute the per-row crest factor."""
    if snap_nvfp4:
        absmax = w_val.abs().amax(dim=-1, keepdim=True)
        scale = torch.clamp(absmax / 6.0, min=1e-6, max=448.0)
        w_val = _snap_e2m1(w_val, scale)

    post_rms = torch.sqrt(w_val.pow(2).mean(dim=-1) + 1e-8)
    post_max = w_val.abs().amax(dim=-1)
    crest = (post_max / (post_rms + 1e-8)).amax(dim=-1)
    return w_val, crest


def ref_quant_snap_lancet(
    weights: torch.Tensor,
    directions: torch.Tensor,
    expert_scales: torch.Tensor,
    *,
    max_crest: float = 3.20,
    snap_nvfp4: bool = True,
    eager_unmasked: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference implementation.

    With ``eager_unmasked=True`` the full 3-D projection across all ``E``
    experts is materialised (models a naive batched baseline). Otherwise only
    the active experts (``expert_scales > 0``) are gathered with fancy
    indexing.

    Returns the mutated ``weights`` and the per-row crest factors.
    """
    if weights.ndim != 3:
        raise ValueError("weights must have shape (E, R, C)")
    E, R, C = weights.shape
    if C % 16 != 0:
        raise ValueError("weights last dimension C must be divisible by 16")

    dtype = weights.dtype
    device = weights.device
    directions_f = directions.to(torch.float32)
    scales_f = expert_scales.to(torch.float32).reshape(-1)
    nb = C // 16

    if eager_unmasked:
        w_fp32 = weights.to(torch.float32)
        dots = torch.einsum("erc,kc->erk", w_fp32, directions_f)
        proj = torch.einsum("erk,kc->erc", dots, directions_f)
        alpha = scales_f.clamp(min=0.0).view(E, 1, 1)
        active_mask = alpha > 0.0

        w_p = w_fp32 - alpha * proj
        orig_sq = w_fp32.pow(2).sum(dim=-1, keepdim=True)
        proj_sq = w_p.pow(2).sum(dim=-1, keepdim=True)
        eta = torch.where(
            active_mask & (orig_sq > 0),
            torch.sqrt(orig_sq / torch.clamp(proj_sq, min=1e-16)),
            torch.ones_like(orig_sq),
        )
        w_val = (w_p * eta).reshape(E, R, nb, 16)
        w_val = _block_crest_clamp(w_val, max_crest)
        w_val, crest = _finalize(w_val, snap_nvfp4)

        w_val = w_val.reshape(E, R, C)
        keep = active_mask.reshape(E, 1, 1)
        out = torch.where(keep, w_val.to(dtype), weights)
        crest_out = torch.where(
            active_mask.reshape(E, 1),
            crest,
            torch.zeros_like(crest),
        ).to(torch.float32)
        weights.copy_(out)
        return weights, crest_out

    crest_out = torch.zeros((E, R), device=device, dtype=torch.float32)
    active = torch.nonzero(expert_scales > 0.0, as_tuple=False).flatten()
    if active.numel() == 0:
        return weights, crest_out

    w_sub = weights[active].to(torch.float32)
    orig_sq = w_sub.pow(2).sum(dim=-1, keepdim=True)
    dots = torch.matmul(w_sub, directions_f.t())
    w_p = w_sub - scales_f[active].view(-1, 1, 1) * torch.matmul(dots, directions_f)
    proj_sq = w_p.pow(2).sum(dim=-1, keepdim=True)
    eta = torch.where(
        orig_sq > 0,
        torch.sqrt(orig_sq / torch.clamp(proj_sq, min=1e-16)),
        torch.ones_like(orig_sq),
    )
    w_val = w_p * eta

    w_val = w_val.reshape(-1, R, nb, 16)
    w_val = _block_crest_clamp(w_val, max_crest)
    w_val, crest = _finalize(w_val, snap_nvfp4)

    weights[active] = w_val.reshape(-1, R, C).to(dtype)
    crest_out[active] = crest.to(torch.float32)
    return weights, crest_out


def _validate(
    weights: torch.Tensor,
    directions: torch.Tensor,
    expert_scales: torch.Tensor,
    crest_out: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    if weights.ndim != 3:
        raise ValueError("weights must have shape (E, R, C)")
    if directions.ndim != 2:
        raise ValueError("directions must have shape (K, C)")
    if expert_scales.ndim != 1:
        raise ValueError("expert_scales must have shape (E,)")

    E, R, C = weights.shape
    K = directions.shape[0]
    if C % 16 != 0:
        raise ValueError("weights last dimension C must be divisible by 16")
    if not 1 <= K <= 8:
        raise ValueError("directions rank K must be in [1, 8]")
    if directions.shape[1] != C:
        raise ValueError("directions must have shape (K, C) matching weights")
    if expert_scales.shape[0] != E:
        raise ValueError("expert_scales must have shape (E,)")
    if crest_out is not None and tuple(crest_out.shape) != (E, R):
        raise ValueError("crest_out must have shape (E, R)")

    for name, tensor in (
        ("weights", weights),
        ("directions", directions),
        ("expert_scales", expert_scales),
    ):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    return E, R, C, K


def _run_runtime_metal(
    weights: torch.Tensor,
    directions: torch.Tensor,
    expert_scales: torch.Tensor,
    crest_out: torch.Tensor,
    E: int,
    R: int,
    C: int,
    K: int,
    max_crest: float,
    snap_nvfp4: bool,
) -> None:
    fn_name = _SHADER_FUNCTIONS.get(weights.dtype)
    if fn_name is None:
        raise ValueError("unsupported dtype for runtime Metal dispatch")
    lib = _get_mps_shader_lib()
    kernel = getattr(lib, fn_name)
    kernel(
        weights,
        directions,
        expert_scales,
        crest_out,
        int(R),
        int(C),
        int(K),
        float(max_crest),
        int(bool(snap_nvfp4)),
        threads=(int(E * R * 256), 1, 1),
        group_size=(256, 1, 1),
    )


def quant_snap_lancet_inplace(
    weights: torch.Tensor,
    directions: torch.Tensor,
    expert_scales: torch.Tensor,
    crest_out: torch.Tensor | None = None,
    *,
    max_crest: float = 3.20,
    snap_nvfp4: bool = True,
) -> torch.Tensor:
    """Prune/snap ``weights`` in place and return the crest-factor tensor."""
    E, R, C, K = _validate(weights, directions, expert_scales, crest_out)
    if crest_out is None:
        crest_out = torch.empty((E, R), device=weights.device, dtype=torch.float32)

    device_type = weights.device.type

    if HAS_AOT_OPS and device_type in {"cuda", "mps"}:
        _aot_ops.quant_snap_lancet_inplace(
            weights,
            directions,
            expert_scales,
            crest_out,
            float(max_crest),
            int(bool(snap_nvfp4)),
        )
        return crest_out

    if device_type == "mps" and hasattr(torch.mps, "compile_shader"):
        work = weights.clone()
        work_crest = torch.empty_like(crest_out)
        try:
            _run_runtime_metal(
                work,
                directions,
                expert_scales,
                work_crest,
                E,
                R,
                C,
                K,
                max_crest,
                snap_nvfp4,
            )
            weights.copy_(work)
            crest_out.copy_(work_crest)
            return crest_out
        except Exception:
            # Shader unavailable or signature mismatch: use the reference.
            pass

    _, crest_ref = ref_quant_snap_lancet(
        weights,
        directions,
        expert_scales,
        max_crest=max_crest,
        snap_nvfp4=snap_nvfp4,
    )
    crest_out.copy_(crest_ref)
    return crest_out


class QuantSnapLancet(torch.nn.Module):
    """``torch.nn.Module`` wrapper around :func:`quant_snap_lancet_inplace`."""

    def __init__(self, max_crest: float = 3.20, snap_nvfp4: bool = True) -> None:
        super().__init__()
        self.max_crest = float(max_crest)
        self.snap_nvfp4 = bool(snap_nvfp4)

    def forward(
        self,
        weights: torch.Tensor,
        directions: torch.Tensor,
        expert_scales: torch.Tensor,
    ) -> torch.Tensor:
        return quant_snap_lancet_inplace(
            weights,
            directions,
            expert_scales,
            max_crest=self.max_crest,
            snap_nvfp4=self.snap_nvfp4,
        )
