# SPDX-License-Identifier: Apache-2.0
"""Fused Gather-GEMV grouped-MoE kernels.

Two-stage decode pipeline (one SIMD-group per output column):

1. ``moe_gate_up_act_*`` -- gather the routed expert gate/up rows, dot them with
   the token row, apply the activation on the gate branch and store
   ``act(gate) * up`` as fp32.
2. ``moe_down_reduce_*`` -- walk the ``K`` routed experts of every token, dot
   the fp32 intermediate row with the down-projection row and accumulate with
   the fp32 router weight.

Backends: AOT Metal (``kernel-builder`` ``cpp-metal``), runtime-compiled Metal
(``torch.mps.compile_shader``), Triton on CUDA, ``torch._grouped_mm`` for
prefill, and a pure ``torch`` reference implementation.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

try:  # AOT ops produced by kernel-builder (cpp-metal).
    from ._ops import ops as _aot_ops

    HAS_AOT_OPS = True
except ImportError:  # pragma: no cover - depends on the build
    _aot_ops = None
    HAS_AOT_OPS = False

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - depends on the build
    triton = None
    tl = None
    HAS_TRITON = False


ACT_MAP = {
    "silu": 0,
    "swish": 0,
    "gelu_pytorch_tanh": 1,
    "gelu_tanh": 1,
    "gelu_fast": 1,
    "gelu_new": 1,
    "gelu": 2,
    "gelu_erf": 2,
}

_TANH_ACT_NAMES = {"newgeluactivation", "gelutanh", "pytorchgelutanh"}

_DTYPE_TO_SUFFIX = {
    torch.float32: "float",
    torch.float16: "half",
    torch.bfloat16: "bfloat",
}


# ---------------------------------------------------------------------------
# Activation helpers
# ---------------------------------------------------------------------------
def _apply_act(g: torch.Tensor, act_kind: str) -> torch.Tensor:
    """Apply the activation on the gate branch in fp32."""
    kind = act_kind.lower()
    if kind in ("gelu_tanh", "gelu_pytorch_tanh", "gelu_fast", "gelu_new"):
        inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
        return 0.5 * g * (1.0 + torch.tanh(inner))
    if kind in ("gelu", "gelu_erf"):
        return 0.5 * g * (1.0 + torch.erf(g * 0.7071067811865476))
    return F.silu(g)


def _act_name(act_fn: Any) -> str:
    if act_fn is None:
        return ""
    if isinstance(act_fn, str):
        return act_fn.lower()
    if not isinstance(act_fn, torch.nn.Module) and callable(act_fn):
        return str(getattr(act_fn, "__name__", "")).lower()
    return type(act_fn).__name__.lower()


def infer_act_kind(act_fn: Any) -> str:
    """Best-effort mapping of a ``transformers`` activation to an ``ACT_MAP`` key."""
    name = _act_name(act_fn)
    if "tanh" in name or name in _TANH_ACT_NAMES:
        return "gelu_tanh"
    if getattr(act_fn, "approximate", "") == "tanh":
        return "gelu_tanh"
    if "gelu" in name:
        return "gelu_erf"
    return "silu"


# ---------------------------------------------------------------------------
# Runtime Metal shader compilation (fallback when no AOT Metallib is present)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _get_mps_shader_lib() -> Any:
    src_path = Path(__file__).resolve().parents[2] / "compact_moe_metal" / "compact_moe.metal"
    return torch.mps.compile_shader(src_path.read_text())


def _mps_runtime_launch(
    lib: Any,
    kernel_name: str,
    buffers: list[torch.Tensor],
    consts: list[int],
    threads: tuple[int, int, int],
    group_size: tuple[int, int, int],
) -> None:
    kernel = getattr(lib, kernel_name)
    kernel(*buffers, *(int(v) for v in consts), threads=threads, group_size=group_size)


# ---------------------------------------------------------------------------
# Optional Triton CUDA kernels
# ---------------------------------------------------------------------------
if HAS_TRITON:

    @triton.jit
    def _triton_gate_up_act_kernel(
        x_ptr,
        gate_up_ptr,
        idx_ptr,
        inter_ptr,
        H: tl.constexpr,
        INTER: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        ACT_KIND: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        slot = tl.program_id(0)
        pid_i = tl.program_id(1)
        e = tl.load(idx_ptr + slot)
        if e < 0 or e >= E:
            tl.store(
                inter_ptr + slot * INTER + pid_i * BLOCK_I + tl.arange(0, BLOCK_I),
                0.0,
            )
            return
        t = slot // K
        offs_h = tl.arange(0, BLOCK_H)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = (offs_h[None, :] < H) & (offs_i[:, None] < INTER)
        xv = tl.load(x_ptr + t * H + offs_h[None, :], mask=offs_h[None, :] < H, other=0.0)
        base = gate_up_ptr + e.to(tl.int64) * 2 * INTER * H
        g = tl.load(base + offs_i[:, None] * H + offs_h[None, :], mask=mask, other=0.0)
        u = tl.load(base + (INTER + offs_i[:, None]) * H + offs_h[None, :], mask=mask, other=0.0)
        g_acc = tl.sum(g.to(tl.float32) * xv.to(tl.float32), axis=1)
        u_acc = tl.sum(u.to(tl.float32) * xv.to(tl.float32), axis=1)
        if ACT_KIND == 1:
            inner = 0.7978845608028654 * (g_acc + 0.044715 * g_acc * g_acc * g_acc)
            act = 0.5 * g_acc * (1.0 + tl.math.tanh(inner))
        elif ACT_KIND == 2:
            act = 0.5 * g_acc * (1.0 + tl.math.erf(g_acc * 0.7071067811865476))
        else:
            act = g_acc / (1.0 + tl.exp(-g_acc))
        tl.store(inter_ptr + slot * INTER + offs_i, act * u_acc, mask=offs_i < INTER)

    @triton.jit
    def _triton_down_reduce_kernel(
        inter_ptr,
        down_ptr,
        idx_ptr,
        w_ptr,
        out_ptr,
        H: tl.constexpr,
        INTER: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        t = tl.program_id(0)
        off_h = tl.program_id(1)
        offs_h = off_h * 1 + tl.arange(0, 1)
        offs_i = tl.arange(0, BLOCK_I)
        acc = tl.zeros((1,), dtype=tl.float32)
        for k in range(K):
            slot = t * K + k
            e = tl.load(idx_ptr + slot)
            if e < 0 or e >= E:
                continue
            rw = tl.load(w_ptr + slot).to(tl.float32)
            iv = tl.load(inter_ptr + slot * INTER + offs_i, mask=offs_i < INTER, other=0.0)
            dv = tl.load(
                down_ptr + e.to(tl.int64) * H * INTER + offs_h[:, None] * INTER + offs_i[None, :],
                mask=(offs_i[None, :] < INTER) & (offs_h[:, None] < H),
                other=0.0,
            )
            acc += rw * tl.sum(iv[None, :] * dv.to(tl.float32), axis=1)
        tl.store(out_ptr + t * H + offs_h, acc, mask=offs_h < H)


# ---------------------------------------------------------------------------
# Reference implementation
# ---------------------------------------------------------------------------
def ref_compact_moe_forward(
    hidden_states: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    act_kind: str = "silu",
    is_transposed: bool = False,
) -> torch.Tensor:
    """Plain ``torch`` grouped-MoE forward, used as the numerical reference."""
    orig_shape = hidden_states.shape
    hidden = hidden_states.reshape(-1, orig_shape[-1])
    device = gate_up_proj.device
    num_experts = gate_up_proj.shape[0]
    x = hidden.to(device=device).float()
    tokens, hidden_dim = x.shape
    top_k = top_k_index.shape[-1]

    inter_dim = gate_up_proj.shape[2] // 2 if is_transposed else gate_up_proj.shape[1] // 2

    expert_ids = top_k_index.reshape(-1).to(torch.int64)
    weights = top_k_weights.reshape(-1).to(device=device).float()
    owner = torch.arange(tokens, device=device).repeat_interleave(top_k)
    valid = (expert_ids >= 0) & (expert_ids < num_experts)
    out = torch.zeros((tokens, hidden_dim), dtype=torch.float32, device=device)

    if bool(valid.any()):
        for expert in torch.unique(expert_ids[valid]).tolist():
            sel = valid & (expert_ids == expert)
            rows = owner[sel]
            x_rows = x[rows]
            gate_up = gate_up_proj[expert].to(device=device).float()
            if is_transposed:
                gate = x_rows @ gate_up[:, :inter_dim]
                up = x_rows @ gate_up[:, inter_dim:]
                fused = _apply_act(gate, act_kind) * up
                proj = fused @ down_proj[expert].to(device=device).float()
            else:
                gate = x_rows @ gate_up[:inter_dim].transpose(0, 1)
                up = x_rows @ gate_up[inter_dim:].transpose(0, 1)
                fused = _apply_act(gate, act_kind) * up
                proj = fused @ down_proj[expert].to(device=device).float().transpose(0, 1)
            out.index_add_(0, rows, proj * weights[sel].unsqueeze(1))

    return out.reshape(orig_shape).to(device=hidden_states.device, dtype=hidden_states.dtype)


# ---------------------------------------------------------------------------
# Decode fast path (two fused Gather-GEMV kernels, zero weight copies)
# ---------------------------------------------------------------------------
def _decode_mps(
    hidden: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    top_k_index: torch.Tensor,
    weights: torch.Tensor,
    act_value: int,
    inter_dim: int,
) -> torch.Tensor:
    tokens, hidden_dim = hidden.shape
    top_k = top_k_index.shape[-1]
    out = torch.empty((tokens, hidden_dim), dtype=hidden.dtype, device=hidden.device)

    if HAS_AOT_OPS and hasattr(_aot_ops, "compact_moe_decode_inplace"):
        _aot_ops.compact_moe_decode_inplace(
            out,
            hidden,
            gate_up,
            down,
            top_k_index,
            weights,
            act_value,
        )
        return out

    lib = _get_mps_shader_lib()
    suffix = _DTYPE_TO_SUFFIX[hidden.dtype]
    inter = torch.empty((tokens * top_k, inter_dim), dtype=torch.float32, device=hidden.device)
    _mps_runtime_launch(
        lib,
        f"moe_gate_up_act_{suffix}",
        [hidden, gate_up, top_k_index, inter],
        [hidden_dim, inter_dim, top_k, gate_up.shape[0], act_value],
        threads=(((inter_dim + 7) // 8) * 256, tokens * top_k, 1),
        group_size=(256, 1, 1),
    )
    _mps_runtime_launch(
        lib,
        f"moe_down_reduce_{suffix}",
        [inter, down, top_k_index, weights, out],
        [hidden_dim, inter_dim, top_k, gate_up.shape[0]],
        threads=(((hidden_dim + 7) // 8) * 256, tokens, 1),
        group_size=(256, 1, 1),
    )
    return out


def _decode_cuda(
    hidden: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    top_k_index: torch.Tensor,
    weights: torch.Tensor,
    act_value: int,
    inter_dim: int,
) -> torch.Tensor:
    tokens, hidden_dim = hidden.shape
    top_k = top_k_index.shape[-1]
    out = torch.empty((tokens, hidden_dim), dtype=hidden.dtype, device=hidden.device)
    inter = torch.empty((tokens * top_k, inter_dim), dtype=torch.float32, device=hidden.device)
    idx = top_k_index.to(torch.int32).contiguous()

    block_h = 1 << (hidden_dim - 1).bit_length()
    block_i = min(64, 1 << (inter_dim - 1).bit_length())
    _triton_gate_up_act_kernel[(tokens * top_k, triton.cdiv(inter_dim, block_i))](
        hidden,
        gate_up,
        idx,
        inter,
        hidden_dim,
        inter_dim,
        top_k,
        gate_up.shape[0],
        act_value,
        block_h,
        block_i,
    )
    _triton_down_reduce_kernel[(tokens, hidden_dim)](
        inter,
        down,
        idx,
        weights,
        out,
        hidden_dim,
        inter_dim,
        top_k,
        gate_up.shape[0],
        min(1024, 1 << (inter_dim - 1).bit_length()),
    )
    return out


# ---------------------------------------------------------------------------
# Prefill fast path (`torch._grouped_mm`, pure-GPU token sort)
# ---------------------------------------------------------------------------
def _prefill_grouped_mm(
    hidden: torch.Tensor,
    gate_up_mm: torch.Tensor,
    down_mm: torch.Tensor,
    top_k_index: torch.Tensor,
    weights: torch.Tensor,
    act_kind: str,
    inter_dim: int,
) -> torch.Tensor:
    tokens, hidden_dim = hidden.shape
    top_k = top_k_index.shape[-1]
    num_experts = gate_up_mm.shape[0]

    expert_ids = top_k_index.reshape(-1)
    valid = (expert_ids >= 0) & (expert_ids < num_experts)
    ids_sorted, perm = torch.sort(expert_ids)

    counts = torch.histc(
        ids_sorted.clamp(0, num_experts - 1).float(),
        bins=num_experts,
        min=0,
        max=num_experts - 1,
    )
    offs = counts.to(torch.int32).cumsum(0).to(torch.int32)

    x_sorted = hidden[perm // top_k]
    gate_up_out = torch._grouped_mm(x_sorted, gate_up_mm, offs=offs)
    gate = gate_up_out[:, :inter_dim].float()
    up = gate_up_out[:, inter_dim:].float()
    fused = (_apply_act(gate, act_kind) * up).to(hidden.dtype)
    down_out = torch._grouped_mm(fused, down_mm, offs=offs)

    contrib = down_out.float() * weights.reshape(-1)[perm].unsqueeze(1)
    contrib = contrib * valid[perm].unsqueeze(1).to(contrib.dtype)
    out = torch.zeros((tokens, hidden_dim), dtype=contrib.dtype, device=hidden.device)
    out.index_add_(0, perm // top_k, contrib)
    return out.to(hidden.dtype)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def compact_moe_forward(
    hidden_states: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    act_kind: str = "silu",
    is_transposed: bool = False,
    decode_max_slots: int = 96,
) -> torch.Tensor:
    """Grouped-MoE forward with fused decode kernels and a grouped_mm prefill path."""
    orig_shape = hidden_states.shape
    hidden = hidden_states.reshape(-1, orig_shape[-1]).contiguous()
    device = hidden_states.device

    if hidden.shape[0] == 0 or top_k_index.numel() == 0:
        return torch.zeros_like(hidden).reshape(orig_shape)

    inter_dim = gate_up_proj.shape[2] // 2 if is_transposed else gate_up_proj.shape[1] // 2
    tokens, hidden_dim = hidden.shape
    top_k = top_k_index.shape[-1]
    num_slots = tokens * top_k

    act_value = ACT_MAP.get(act_kind.lower(), 0)
    weights = top_k_weights.reshape(-1).to(torch.float32).contiguous()
    idx = top_k_index.reshape(-1).to(torch.int32).contiguous().view(tokens, top_k)

    if num_slots <= decode_max_slots:
        if is_transposed:
            gate_up = gate_up_proj.transpose(1, 2).contiguous()
            down = down_proj.transpose(1, 2).contiguous()
        else:
            gate_up = gate_up_proj.contiguous()
            down = down_proj.contiguous()
        out = None
        if device.type == "mps" and hidden.dtype in _DTYPE_TO_SUFFIX:
            try:
                out = _decode_mps(hidden, gate_up, down, idx, weights, act_value, inter_dim)
            except Exception:  # pragma: no cover - backend/driver specific
                out = None
        elif device.type == "cuda" and hidden.dtype in _DTYPE_TO_SUFFIX:
            try:
                if HAS_AOT_OPS and hasattr(_aot_ops, "compact_moe_decode_inplace"):
                    out = torch.empty((tokens, hidden_dim), dtype=hidden.dtype, device=device)
                    _aot_ops.compact_moe_decode_inplace(
                        out, hidden, gate_up, down, idx, weights, act_value
                    )
                elif HAS_TRITON:
                    out = _decode_cuda(hidden, gate_up, down, idx, weights, act_value, inter_dim)
            except Exception:  # pragma: no cover - backend/driver specific
                out = None
        if out is not None:
            return out.reshape(orig_shape)

    if (
        num_slots > decode_max_slots
        and hasattr(torch, "_grouped_mm")
        and device.type in ("mps", "cuda")
        and hidden.dtype == torch.bfloat16
        and weights.device == device
    ):
        try:
            gu_mm = gate_up_proj if is_transposed else gate_up_proj.transpose(1, 2)
            dn_mm = down_proj if is_transposed else down_proj.transpose(1, 2)
            out = _prefill_grouped_mm(hidden, gu_mm, dn_mm, idx, weights, act_kind, inter_dim)
            return out.reshape(orig_shape)
        except Exception:  # pragma: no cover - backend/driver specific
            pass

    return ref_compact_moe_forward(
        hidden_states,
        gate_up_proj,
        down_proj,
        top_k_index,
        top_k_weights,
        act_kind=act_kind,
        is_transposed=is_transposed,
    )


def compact_moe_experts_forward(
    experts_module: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Drop-in ``transformers`` ``ALL_EXPERTS_FUNCTIONS`` handler."""
    return compact_moe_forward(
        hidden_states,
        experts_module.gate_up_proj,
        experts_module.down_proj,
        top_k_index,
        top_k_weights,
        act_kind=infer_act_kind(getattr(experts_module, "act_fn", None)),
        is_transposed=bool(getattr(experts_module, "is_transposed", False)),
    )


class CompactMoEExperts(torch.nn.Module):
    """Thin wrapper exposing the fused grouped-MoE forward as a module."""

    has_backward = False
    can_torch_compile = False

    def __init__(
        self,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        act_kind: str = "silu",
        is_transposed: bool = False,
    ) -> None:
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self.act_kind = act_kind
        self.is_transposed = is_transposed

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        return compact_moe_forward(
            hidden_states,
            self.gate_up_proj,
            self.down_proj,
            top_k_index,
            top_k_weights,
            act_kind=self.act_kind,
            is_transposed=self.is_transposed,
        )


__all__ = [
    "HAS_AOT_OPS",
    "ACT_MAP",
    "CompactMoEExperts",
    "compact_moe_forward",
    "compact_moe_experts_forward",
    "infer_act_kind",
    "ref_compact_moe_forward",
]
