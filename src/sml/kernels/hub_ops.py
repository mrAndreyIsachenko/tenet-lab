"""Hub-backed kernel loading and fused MoE quant-snap-lancet dispatch."""

from __future__ import annotations

import functools
import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

HUB_KERNEL_REPO_ID = "tenet-lab/quant-snap-lancet"
HUB_KERNEL_VERSION = 1
HUB_KERNEL_REVISION = "91c9d03f4c952eac5893920dce71df311ac9c42a"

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


def _remote_kernels_allowed() -> bool:
    """Return whether remote Hub kernel code may be fetched and executed."""
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        return False
    return os.environ.get("TENET_TRUST_REMOTE_KERNELS", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )


@functools.lru_cache(maxsize=2)
def _load_quant_snap_cached(allow_hub: bool) -> Any:
    if allow_hub:
        try:
            import kernels as hub_kernels  # type: ignore[import-not-found]

            return hub_kernels.get_kernel(
                HUB_KERNEL_REPO_ID,
                revision=HUB_KERNEL_REVISION,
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


def load_quant_snap_lancet_kernel(*, prefer_hub: bool = True) -> Any:
    """Load the quant-snap-lancet kernel (Hub -> repo checkout -> fallback)."""
    allow_hub = bool(prefer_hub) and _remote_kernels_allowed()
    return _load_quant_snap_cached(allow_hub)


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


# ---------------------------------------------------------------------------
# Compact MoE (hub kernel: tenet-lab/compact-moe)
# ---------------------------------------------------------------------------
COMPACT_MOE_REPO_ID = "tenet-lab/compact-moe"
COMPACT_MOE_VERSION = 1
COMPACT_MOE_REVISION = "7bc9f86d92a60c6822acb2510900bb42f3c38720"


def _fallback_act(x: torch.Tensor, act_kind: str) -> torch.Tensor:
    kind = str(act_kind).lower()
    if kind in ("gelu", "gelu_pytorch_tanh", "gelu_new"):
        return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))
    if kind in ("gelu_exact", "gelu_true"):
        return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))
    if kind == "relu":
        return torch.relu(x)
    return x * torch.sigmoid(x)


def _fallback_ref_compact_moe_forward(
    hidden_states: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    act_kind: str = "silu",
    is_transposed: bool = False,
) -> torch.Tensor:
    """Plain ``torch`` grouped-MoE forward used when no fused kernel is available."""
    orig_shape = hidden_states.shape
    hidden = hidden_states.reshape(-1, orig_shape[-1])
    device = gate_up_proj.device
    num_experts = int(gate_up_proj.shape[0])
    x = hidden.to(device=device, dtype=torch.float32)
    tokens, hidden_dim = x.shape
    top_k = int(top_k_index.shape[-1])
    inter_dim = gate_up_proj.shape[2] // 2 if is_transposed else gate_up_proj.shape[1] // 2

    expert_ids = top_k_index.reshape(-1).to(torch.int64)
    weights = top_k_weights.reshape(-1).to(device=device, dtype=torch.float32)
    owner = torch.arange(tokens, device=device).repeat_interleave(top_k)
    valid = (expert_ids >= 0) & (expert_ids < num_experts)
    out = torch.zeros((tokens, hidden_dim), dtype=torch.float32, device=device)

    if bool(valid.any()):
        for expert in torch.unique(expert_ids[valid]).tolist():
            sel = valid & (expert_ids == expert)
            rows = owner[sel]
            x_rows = x[rows]
            gate_up = gate_up_proj[expert].to(device=device, dtype=torch.float32)
            down = down_proj[expert].to(device=device, dtype=torch.float32)
            if is_transposed:
                gate = x_rows @ gate_up[:, :inter_dim]
                up = x_rows @ gate_up[:, inter_dim:]
                proj = (_fallback_act(gate, act_kind) * up) @ down
            else:
                gate = x_rows @ gate_up[:inter_dim].transpose(0, 1)
                up = x_rows @ gate_up[inter_dim:].transpose(0, 1)
                proj = (_fallback_act(gate, act_kind) * up) @ down.transpose(0, 1)
            out.index_add_(0, rows, proj * weights[sel].unsqueeze(1))

    return out.reshape(orig_shape).to(device=hidden_states.device, dtype=hidden_states.dtype)


def _fallback_compact_moe_experts_forward(
    experts_module: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    return _fallback_ref_compact_moe_forward(
        hidden_states,
        experts_module.gate_up_proj,
        experts_module.down_proj,
        top_k_index,
        top_k_weights,
        act_kind=getattr(experts_module, "act_kind", "silu"),
        is_transposed=bool(getattr(experts_module, "is_transposed", False)),
    )


_FALLBACK_COMPACT_MOE_MODULE = SimpleNamespace(
    compact_moe_forward=_fallback_ref_compact_moe_forward,
    compact_moe_experts_forward=_fallback_compact_moe_experts_forward,
    ref_compact_moe_forward=_fallback_ref_compact_moe_forward,
)


def _compact_moe_checkout_path() -> Path:
    return (
        Path(__file__).resolve().parents[3]
        / "kernels"
        / "compact_moe"
        / "torch-ext"
        / "compact_moe"
        / "__init__.py"
    )


@functools.lru_cache(maxsize=2)
def _load_compact_moe_cached(allow_hub: bool) -> Any:
    if allow_hub:
        try:
            import kernels as hub_kernels  # type: ignore[import-not-found]

            return hub_kernels.get_kernel(
                COMPACT_MOE_REPO_ID,
                revision=COMPACT_MOE_REVISION,
                trust_remote_code=[COMPACT_MOE_REPO_ID],
            )
        except Exception:
            pass
    checkout = _compact_moe_checkout_path()
    if checkout.exists():
        try:
            spec = importlib.util.spec_from_file_location("sml_hub_compact_moe", checkout)
            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
                return module
        except Exception:
            pass
    return _FALLBACK_COMPACT_MOE_MODULE


def load_compact_moe_kernel(*, prefer_hub: bool = True) -> Any:
    """Load the compact MoE kernel (Hub -> repo checkout -> pure-torch fallback)."""
    allow_hub = bool(prefer_hub) and _remote_kernels_allowed()
    return _load_compact_moe_cached(allow_hub)


def compact_moe_forward(
    hidden_states: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    act_kind: str = "silu",
    is_transposed: bool = False,
    prefer_hub: bool = True,
) -> torch.Tensor:
    """Run the fused compact grouped-MoE forward over packed expert weights."""
    kmod = load_compact_moe_kernel(prefer_hub=prefer_hub)
    return kmod.compact_moe_forward(
        hidden_states,
        gate_up_proj,
        down_proj,
        top_k_index,
        top_k_weights,
        act_kind=act_kind,
        is_transposed=bool(is_transposed),
    )


def _patch_config_backend(config: Any, backend_name: str) -> bool:
    if config is None:
        return False
    try:
        config._experts_implementation = backend_name
        return True
    except Exception:
        return False


def kernelize_compact_moe(
    model: torch.nn.Module,
    *,
    prefer_hub: bool = True,
    backend_name: str = "tenet_compact_moe",
) -> dict[str, Any]:
    """Route a ``transformers`` MoE model's experts through the compact MoE kernel."""
    kmod = load_compact_moe_kernel(prefer_hub=prefer_hub)
    experts_forward = kmod.compact_moe_experts_forward

    configured = 0
    try:
        from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS  # type: ignore

        try:
            ALL_EXPERTS_FUNCTIONS.register(backend_name, experts_forward)
        except Exception:
            ALL_EXPERTS_FUNCTIONS[backend_name] = experts_forward
        configured += 1
    except Exception:
        pass

    root_config = getattr(model, "config", None)
    if _patch_config_backend(root_config, backend_name):
        configured += 1
    for attr in ("text_config", "language_config"):
        nested = getattr(root_config, attr, None)
        if nested is not None and _patch_config_backend(nested, backend_name):
            configured += 1

    patched_modules = 0
    expert_counts: set[int] = set()
    for _, module in model.named_modules():
        gate_up = getattr(module, "gate_up_proj", None)
        down = getattr(module, "down_proj", None)
        if not (isinstance(gate_up, torch.Tensor) and isinstance(down, torch.Tensor)):
            continue
        if gate_up.ndim != 3:
            continue
        expert_counts.add(int(gate_up.shape[0]))
        _patch_config_backend(getattr(module, "config", None), backend_name)
        if getattr(module, "is_transposed", None) is None:
            module.forward = types.MethodType(experts_forward, module)  # type: ignore[method-assign]
            patched_modules += 1

    return {
        "patched_modules": patched_modules,
        "expert_counts": sorted(expert_counts),
        "backend": backend_name,
        "configs": configured,
    }
