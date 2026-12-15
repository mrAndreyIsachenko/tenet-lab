"""Custom GPU kernels (@triton.jit) and hardware-aware dispatchers for SML."""

from sml.kernels.hub_ops import (
    HUB_KERNEL_REPO_ID,
    HUB_KERNEL_VERSION,
    fused_moe_quant_snap_lancet_inplace,
    load_quant_snap_lancet_kernel,
    orthonormalize_directions_matrix,
)
from sml.kernels.triton_ops import (
    HAS_TRITON,
    KernelBackend,
    TritonRMSNormFunction,
    TritonSwiGLUFunction,
    compute_rmsnorm_hbm_bytes,
    compute_swiglu_hbm_bytes,
    fused_rmsnorm,
    fused_swiglu,
    is_triton_available,
    ref_rmsnorm,
    ref_swiglu,
    simulate_tiled_rmsnorm_fwd_bwd,
    simulate_tiled_swiglu_fwd_bwd,
)

__all__ = [
    "HAS_TRITON",
    "KernelBackend",
    "TritonRMSNormFunction",
    "TritonSwiGLUFunction",
    "HUB_KERNEL_REPO_ID",
    "HUB_KERNEL_VERSION",
    "fused_moe_quant_snap_lancet_inplace",
    "load_quant_snap_lancet_kernel",
    "orthonormalize_directions_matrix",
    "compute_rmsnorm_hbm_bytes",
    "compute_swiglu_hbm_bytes",
    "fused_rmsnorm",
    "fused_swiglu",
    "is_triton_available",
    "ref_rmsnorm",
    "ref_swiglu",
    "simulate_tiled_rmsnorm_fwd_bwd",
    "simulate_tiled_swiglu_fwd_bwd",
]
