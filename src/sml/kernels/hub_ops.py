"""Hub-backed kernel loading and fused MoE quant-snap-lancet dispatch."""

from __future__ import annotations

import functools
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

HUB_KERNEL_REPO_ID = "tenet-lab/quant-snap-lancet"
HUB_KERNEL_VERSION = 1

_SNAP_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_SNAP_STEPS = (0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 2.0)


def _fallback_snap_e2m1(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    u = x.abs() / scale
    q = torch.zeros_like(u)
    for threshold, step in zip(_SNAP_THRESHOLDS, _SNAP_STEPS, strict=True):
        q = q + (u >= threshold).to(u.dtype) * step
    return torch.sign(x) * q * scale


def _fallback_ref_quant_snap_lancet(
    weights: torch.Tensor,
    directions: torch.Tensor,
    expert_scales: torch.Tensor,
    *,
    max_crest: float = 3.20,
    snap_nvfp4: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if weights.ndim != 3:
        raise ValueError("weights must have shape (E, R, C)")
    E, R, C = weights.shape
    dtype = weights.dtype
    directions_f = directions.to(torch.float32)
    scales_f = expert_scales.to(torch.float32).reshape(-1)
    nb = C // 16
    crest_out = torch.zeros((E, R), device=weights.device, dtype=torch.float32)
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
    rms = torch.sqrt(w_val.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
    cap = max_crest * rms
    w_val = torch.clamp(w_val, -cap, cap)
    if snap_nvfp4:
        absmax = w_val.abs().amax(dim=-1, keepdim=True)
        scale = torch.clamp(absmax / 6.0, min=1e-6, max=448.0)
        w_val = _fallback_snap_e2m1(w_val, scale)
    post_rms = torch.sqrt(w_val.pow(2).mean(dim=-1) + 1e-8)
    post_max = w_val.abs().amax(dim=-1)
    crest = (post_max / (post_rms + 1e-8)).amax(dim=-1)
    weights[active] = w_val.reshape(-1, R, C).to(dtype)
    crest_out[active] = crest.to(torch.float32)
    return weights, crest_out


def _fallback_quant_snap_lancet_inplace(
    weights: torch.Tensor,
    directions: torch.Tensor,
    expert_scales: torch.Tensor,
    crest_out: torch.Tensor | None = None,
    *,
    max_crest: float = 3.20,
    snap_nvfp4: bool = True,
) -> torch.Tensor:
    if crest_out is None:
        crest_out = torch.empty(
            (weights.shape[0], weights.shape[1]), device=weights.device, dtype=torch.float32
        )
    _, crest_ref = _fallback_ref_quant_snap_lancet(
        weights, directions, expert_scales, max_crest=max_crest, snap_nvfp4=snap_nvfp4
    )
    crest_out.copy_(crest_ref)
    return crest_out


_FALLBACK_MODULE = SimpleNamespace(
    quant_snap_lancet_inplace=_fallback_quant_snap_lancet_inplace,
    ref_quant_snap_lancet=_fallback_ref_quant_snap_lancet,
)


def _repo_checkout_path() -> Path:
    return (
        Path(__file__).resolve().parents[3]
        / "kernels"
        / "quant_snap_lancet"
        / "torch-ext"
        / "quant_snap_lancet"
        / "__init__.py"
    )


@functools.lru_cache(maxsize=2)
def load_quant_snap_lancet_kernel(*, prefer_hub: bool = True) -> Any:
    """Load the quant-snap-lancet kernel (Hub -> repo checkout -> fallback)."""
    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    if prefer_hub and not offline:
        try:
            import kernels as hub_kernels  # type: ignore[import-not-found]

            return hub_kernels.get_kernel(
                HUB_KERNEL_REPO_ID,
                version=HUB_KERNEL_VERSION,
                trust_remote_code=[HUB_KERNEL_REPO_ID],
            )
        except Exception:
            pass
    checkout = _repo_checkout_path()
    if checkout.exists():
        spec = importlib.util.spec_from_file_location("sml_hub_quant_snap_lancet", checkout)
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return module
    return _FALLBACK_MODULE


def orthonormalize_directions_matrix(
    dirs: list[torch.Tensor] | torch.Tensor,
    *,
    expected_dim: int,
    device: torch.device,
) -> torch.Tensor:
    """Convert directions to a contiguous ``(K, expected_dim)`` float32 basis."""
    if isinstance(dirs, torch.Tensor):
        if dirs.ndim == 1:
            rows = [dirs.reshape(-1)]
        elif dirs.ndim == 2:
            rows = [dirs[i].reshape(-1) for i in range(dirs.shape[0])]
        else:
            raise ValueError("dirs tensor must be 1D or 2D")
    else:
        rows = [torch.as_tensor(d).reshape(-1) for d in dirs]
    if not rows:
        raise ValueError("dirs must contain at least one direction")
    for row in rows:
        if int(row.numel()) != int(expected_dim):
            raise ValueError(
                f"direction length {int(row.numel())} does not match expected_dim {expected_dim}"
            )
    mat = torch.stack([r.to(device="cpu", dtype=torch.float32) for r in rows], dim=0)
    q, _ = torch.linalg.qr(mat.T, mode="reduced")
    return q.T.contiguous().to(device=device, dtype=torch.float32)


@torch.no_grad()
def fused_moe_quant_snap_lancet_inplace(
    packed_weights: torch.Tensor,
    dirs: list[torch.Tensor] | torch.Tensor,
    expert_scales: torch.Tensor,
    *,
    need_transpose: bool,
    max_crest: float = 3.20,
    snap_nvfp4: bool = True,
    prefer_hub: bool = True,
) -> torch.Tensor:
    """Run the fused MoE projection/snap kernel over packed expert weights."""
    if packed_weights.ndim != 3:
        raise ValueError("packed_weights must be 3D")
    if need_transpose:
        expected_out_dim = int(packed_weights.shape[2])
    else:
        expected_out_dim = int(packed_weights.shape[1])
    U = orthonormalize_directions_matrix(
        dirs, expected_dim=expected_out_dim, device=packed_weights.device
    )
    if not 1 <= U.shape[0] <= 8:
        raise ValueError("direction rank K must be in [1, 8]")
    if expected_out_dim % 16 != 0:
        raise ValueError("expected_out_dim must be divisible by 16")
    kmod = load_quant_snap_lancet_kernel(prefer_hub=prefer_hub)
    scales = expert_scales.to(device=packed_weights.device, dtype=torch.float32).contiguous()
    if need_transpose:
        if not packed_weights.is_contiguous():
            target = packed_weights.contiguous()
            cf = kmod.quant_snap_lancet_inplace(
                target,
                U,
                scales,
                max_crest=float(max_crest),
                snap_nvfp4=bool(snap_nvfp4),
            )
            packed_weights.copy_(target)
            return cf
        return kmod.quant_snap_lancet_inplace(
            packed_weights,
            U,
            scales,
            max_crest=float(max_crest),
            snap_nvfp4=bool(snap_nvfp4),
        )
    work = packed_weights.transpose(1, 2).contiguous()
    cf = kmod.quant_snap_lancet_inplace(
        work,
        U,
        scales,
        max_crest=float(max_crest),
        snap_nvfp4=bool(snap_nvfp4),
    )
    active = torch.nonzero(expert_scales > 0, as_tuple=False).flatten()
    if active.numel() > 0:
        packed_weights[active] = work[active].transpose(1, 2)
    return cf
