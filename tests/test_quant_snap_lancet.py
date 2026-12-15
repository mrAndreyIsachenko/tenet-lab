"""Offline + hardware tests for the ``quant_snap_lancet`` kernel package."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIR = REPO_ROOT / "kernels" / "quant_snap_lancet"
TORCH_EXT = KERNEL_DIR / "torch-ext"

if str(TORCH_EXT) not in sys.path:
    sys.path.insert(0, str(TORCH_EXT))

import quant_snap_lancet as qsl  # noqa: E402

E, R, C, K = 12, 32, 128, 3
ACTIVE_EXPERTS = (2, 7)
DTYPES = (torch.float32, torch.float16, torch.bfloat16)
E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _directions() -> torch.Tensor:
    """A deterministic orthonormal rank-``K`` subspace of ``R**C``."""
    gen = torch.Generator().manual_seed(11)
    raw = torch.randn(K, C, generator=gen, dtype=torch.float64)
    basis, _ = torch.linalg.qr(raw.t())
    return basis.t().contiguous().to(torch.float32)


def _expert_scales() -> torch.Tensor:
    scales = torch.zeros(E, dtype=torch.float32)
    scales[ACTIVE_EXPERTS[0]] = 0.75
    scales[ACTIVE_EXPERTS[1]] = 0.5
    return scales


def _weights(dtype: torch.dtype) -> torch.Tensor:
    """Smooth, block-normalised rows with a bounded crest factor."""
    t = torch.arange(C, dtype=torch.float32)
    phases = torch.linspace(0.0, 0.35, E * R).reshape(E, R, 1)
    base = (
        torch.sin(0.31 * t + phases)
        + 0.6 * torch.cos(0.17 * t - phases)
        + 0.3 * torch.sin(0.07 * t + 2.0 * phases)
    )
    blocks = base.reshape(E, R, C // 16, 16)
    blocks = blocks / blocks.pow(2).mean(dim=-1, keepdim=True).sqrt()
    return blocks.reshape(E, R, C).to(dtype).contiguous()


def _mps_usable() -> bool:
    """True only when a real Metal device can be touched in this process."""
    if not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        return False
    try:
        torch.ones(1, device="mps")
    except Exception:
        return False
    return True


def test_kernel_repo_layout() -> None:
    expected = (
        KERNEL_DIR / "flake.nix",
        KERNEL_DIR / "torch-ext" / "torch_binding.h",
        KERNEL_DIR / "torch-ext" / "torch_binding.cpp",
        KERNEL_DIR / "quant_snap_lancet_cuda" / "quant_snap_lancet.cu",
        KERNEL_DIR / "quant_snap_lancet_metal" / "quant_snap_lancet.mm",
        KERNEL_DIR / "quant_snap_lancet_metal" / "quant_snap_lancet.metal",
    )
    for path in expected:
        assert path.is_file(), f"missing kernel-builder file: {path}"


def test_build_toml_metadata() -> None:
    build = (KERNEL_DIR / "build.toml").read_text(encoding="utf-8")
    assert re.search(r"^\s*edition\s*=\s*6\s*$", build, re.M)
    assert re.search(r'^\s*repo-id\s*=\s*"tenet-lab/quant-snap-lancet"\s*$', build, re.M)
    assert re.search(r'^\s*"?cuda"?\s*,?\s*$', build, re.M)
    assert re.search(r'^\s*"?metal"?\s*,?\s*$', build, re.M)
    assert re.search(r'license\s*=\s*"Apache-2\.0"', build)


@pytest.mark.parametrize("dtype", DTYPES)
def test_reference_eager_matches_masked(dtype: torch.dtype) -> None:
    directions = _directions()
    scales = _expert_scales()
    eager = _weights(dtype)
    masked = eager.clone()

    eager_out, eager_crest = qsl.ref_quant_snap_lancet(
        eager, directions, scales, snap_nvfp4=False, eager_unmasked=True
    )
    masked_out, masked_crest = qsl.ref_quant_snap_lancet(
        masked, directions, scales, snap_nvfp4=False, eager_unmasked=False
    )

    atol = 1e-5 if dtype is torch.float32 else 2e-2
    assert torch.allclose(eager_out, masked_out, atol=atol, rtol=0.0)
    assert torch.allclose(eager_crest, masked_crest, atol=atol, rtol=0.0)


@pytest.mark.parametrize("snap", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_unselected_experts_are_bit_exact(dtype: torch.dtype, snap: bool) -> None:
    directions = _directions()
    scales = _expert_scales()
    weights = _weights(dtype)
    before = weights.clone()

    _, crest = qsl.ref_quant_snap_lancet(
        weights, directions, scales, snap_nvfp4=snap, eager_unmasked=False
    )

    for expert in range(E):
        if float(scales[expert]) != 0.0:
            continue
        assert torch.equal(weights[expert], before[expert])
        assert torch.equal(crest[expert], torch.zeros(R, dtype=crest.dtype))


def test_post_clamp_block_crest_bound() -> None:
    weights = _weights(torch.float32)
    _, crest = qsl.ref_quant_snap_lancet(weights, _directions(), _expert_scales(), snap_nvfp4=False)
    for expert in ACTIVE_EXPERTS:
        assert crest[expert].max().item() <= 3.20 + 0.05
        assert crest[expert].min().item() > 0.0


def test_snap_uses_valid_e2m1_levels() -> None:
    directions = _directions()
    scales = _expert_scales()
    pre = _weights(torch.float32)
    post = pre.clone()

    qsl.ref_quant_snap_lancet(pre, directions, scales, snap_nvfp4=False)
    qsl.ref_quant_snap_lancet(post, directions, scales, snap_nvfp4=True)

    block_scale = torch.clamp(
        pre.reshape(E, R, -1, 16).abs().amax(dim=-1, keepdim=True) / 6.0,
        1e-6,
        448.0,
    )
    active = [e for e in range(E) if float(scales[e]) > 0.0]
    levels = E2M1_LEVELS.to(post.dtype)
    for expert in active:
        ratios = (post[expert].abs().reshape(R, -1, 16) / block_scale[expert]).reshape(-1, 16)
        distance = (ratios.unsqueeze(-1) - levels).abs().amin(dim=-1)
        assert distance.max().item() < 1e-5, f"invalid E2M1 level for expert {expert}"


@pytest.mark.skipif(not _mps_usable(), reason="Metal device unavailable")
@pytest.mark.parametrize("snap", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_metal_hardware_parity(dtype: torch.dtype, snap: bool) -> None:
    directions = _directions().to("mps")
    scales = _expert_scales().to("mps")
    reference = _weights(dtype).to("mps")
    candidate = reference.clone()
    before = candidate.clone()

    ref_out, ref_crest = qsl.ref_quant_snap_lancet(reference, directions, scales, snap_nvfp4=snap)
    crest = qsl.quant_snap_lancet_inplace(candidate, directions, scales, snap_nvfp4=snap)

    atol = 1e-4 if dtype is torch.float32 else 2e-2
    assert torch.allclose(candidate, ref_out, atol=atol, rtol=0.0)
    assert torch.allclose(crest, ref_crest, atol=atol, rtol=0.0)
    for expert in range(E):
        if float(scales[expert].item()) == 0.0:
            assert torch.equal(candidate[expert], before[expert])


def test_module_wrapper() -> None:
    module = qsl.QuantSnapLancet(max_crest=3.20, snap_nvfp4=False)
    weights = _weights(torch.float32)
    before = weights.clone()
    scales = _expert_scales()

    crest = module(weights, _directions(), scales)

    assert isinstance(module, torch.nn.Module)
    assert crest.shape == (E, R)
    for expert in range(E):
        if float(scales[expert]) == 0.0:
            assert torch.equal(weights[expert], before[expert])


@pytest.mark.parametrize(
    ("packed_shape", "need_transpose"),
    [((8, 48, 64), True), ((8, 64, 48), False)],
)
def test_fused_dispatch_local_kernel_masks_unselected_experts(
    packed_shape: tuple[int, int, int], need_transpose: bool
) -> None:
    """The Hub/local fast path must leave zero-scale experts bit-exact."""
    from sml.kernels import fused_moe_quant_snap_lancet_inplace

    torch.manual_seed(1234)
    packed = torch.randn(*packed_shape, dtype=torch.float32)
    before = packed.clone()
    dirs = [torch.randn(64), torch.randn(64)]
    scales = torch.zeros(packed_shape[0], dtype=torch.float32)
    active = (1, 3, 6)
    for expert in active:
        scales[expert] = 0.5 + 0.1 * expert

    crest = fused_moe_quant_snap_lancet_inplace(
        packed,
        dirs,
        scales,
        need_transpose=need_transpose,
        snap_nvfp4=True,
        prefer_hub=False,
    )

    assert crest.shape == (packed_shape[0], 48)
    for expert in range(packed_shape[0]):
        drift = (packed[expert] - before[expert]).abs().max().item()
        if expert in active:
            assert drift > 0.0, f"active expert {expert} was not updated"
        else:
            assert drift == 0.0, f"unselected expert {expert} drifted by {drift}"
            assert torch.equal(packed[expert], before[expert])


def test_apply_moe_lancet_surgery_fused_kernel_end_to_end() -> None:
    """``use_fused_kernel=True`` edits exactly the selective experts in place."""
    import torch.nn as nn

    from sml.surgery.subspace import apply_moe_lancet_surgery

    class _Experts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down_proj = nn.Parameter(torch.randn(6, 48, 32))

    class _MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(32, 6, bias=False)
            self.experts = _Experts()

    class _Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.o_proj = nn.Linear(32, 32, bias=False)

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _Attn()
            self.mlp = _MLP()

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Layer()])

    torch.manual_seed(4321)
    model = _Model()
    layer = model.model.layers[0]
    packed = layer.mlp.experts.down_proj
    before = packed.detach().clone()
    expert_profiles = {
        0: {"selective_weights": torch.tensor([0.0, 0.9, 0.1, 0.8, 0.0, 0.0], dtype=torch.float32)}
    }

    summary = apply_moe_lancet_surgery(
        model,
        {0: [torch.randn(32), torch.randn(32)]},
        expert_profiles,
        min_selectivity_threshold=0.25,
        quant_snap=True,
        use_fused_kernel=True,
        prefer_hub_kernel=False,
    )

    assert summary["fused_kernel_calls"] == 1
    assert summary["edited_routed_experts"] == 2
    assert summary["skipped_routed_experts"] == 4
    assert summary["router_weight_drift"] == 0.0

    edited = (1, 3)
    untouched = (0, 2, 4, 5)
    for expert in untouched:
        drift = (packed[expert] - before[expert]).abs().max().item()
        assert drift == 0.0, f"skipped expert {expert} drifted by {drift}"
        assert torch.equal(packed[expert], before[expert])
    for expert in edited:
        assert not torch.equal(packed[expert], before[expert])
        assert (packed[expert] - before[expert]).abs().max().item() > 0.0
