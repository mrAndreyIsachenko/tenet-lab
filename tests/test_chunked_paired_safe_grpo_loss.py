"""Tests for chunked paired-SAFE GRPO loss kernels and estimation guards."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from sml.adaptation.grpo import compute_chunked_paired_safe_grpo_loss
from sml.kernels.chunked_grpo_loss import (
    estimate_paired_safe_grpo_hbm_bytes,
    fused_chunked_logprob_entropy,
    fused_chunked_paired_safe_grpo_loss,
    ref_paired_safe_grpo_loss,
    simulate_tiled_chunked_logprob_entropy_fwd_bwd,
)
from sml.kernels.triton_ops import is_triton_available

_KEYS = (
    "loss",
    "policy_obj",
    "kl_div",
    "entropy_term",
    "mean_entropy",
    "safe_mean_entropy",
    "vuln_mean_entropy",
    "token_logprobs",
    "token_entropies",
)


def _close(a, b, atol=1e-5):
    torch.testing.assert_close(a, b, atol=atol, rtol=atol)


def _make_inputs(dtype=torch.float32, with_bias=True, device="cpu", seed=0):
    gen = torch.Generator().manual_seed(seed)
    b, t, d, v = 3, 29, 32, 257
    h = (torch.randn(b, t, d, generator=gen) * 0.2).to(device=device, dtype=dtype)
    w = (torch.randn(v, d, generator=gen) * 0.2).to(device=device, dtype=dtype)
    bias = None
    if with_bias:
        bias = (torch.randn(v, generator=gen) * 0.1).to(device=device, dtype=dtype)
    targets = torch.randint(0, v, (b, t), generator=gen)
    targets[:, ::7] = -100
    mask = (torch.rand(b, t, generator=gen) > 0.25).float()
    old = torch.empty(b, t).uniform_(-5.0, -2.0, generator=gen)
    ref = torch.empty(b, t).uniform_(-5.0, -2.0, generator=gen)
    vuln = torch.rand(b, t, generator=gen) > 0.5
    adv = torch.randn(b, generator=gen)
    return {
        "h": h,
        "w": w,
        "bias": bias,
        "targets": targets.to(device),
        "mask": mask.to(device),
        "old": old.to(device),
        "ref": ref.to(device),
        "vuln": vuln.to(device),
        "adv": adv.to(device),
    }


def _run_paired(fn: Any, data: dict[str, Any], *, backend: str, **overrides: Any):
    h = data["h"].clone().requires_grad_(True)
    w = data["w"].clone().requires_grad_(True)
    bias = data["bias"]
    if bias is not None:
        bias = bias.clone().requires_grad_(True)
    kwargs = {
        "lm_head_bias": bias,
        "action_mask": data["mask"],
        "old_logprobs": data["old"],
        "ref_logprobs": data["ref"],
        "advantages": data["adv"],
        "is_vulnerable": data["vuln"],
        "chunk_tokens": 11,
        "block_v": 64,
        "backend": backend,
        **overrides,
    }
    out = fn(h, w, data["targets"], **kwargs)
    out["loss"].backward()
    out["token_logprobs"] *= (data["targets"] != -100) & (data["mask"] > 0)
    out["token_entropies"] *= (data["targets"] != -100) & (data["mask"] > 0)
    return out, (h.grad, w.grad, None if bias is None else bias.grad)


def _assert_parity(got, got_grads, expected, exp_grads, atol):
    for key in _KEYS:
        _close(got[key], expected[key], atol)
    for got_grad, exp_grad in zip(got_grads, exp_grads, strict=True):
        if exp_grad is None:
            assert got_grad is None
        else:
            assert got_grad is not None
            _close(got_grad, exp_grad, atol)


@pytest.mark.parametrize(
    ("dtype", "with_bias", "atol"),
    [
        (torch.float32, True, 1e-5),
        (torch.float32, False, 1e-5),
        (torch.bfloat16, True, 3e-2),
        (torch.bfloat16, False, 3e-2),
    ],
)
def test_forward_backward_parity_odd_tiles(dtype, with_bias, atol):
    data = _make_inputs(dtype=dtype, with_bias=with_bias, seed=11)
    got, got_grads = _run_paired(fused_chunked_paired_safe_grpo_loss, data, backend="torch")
    expected, exp_grads = _run_paired(ref_paired_safe_grpo_loss, data, backend="torch")
    _assert_parity(got, got_grads, expected, exp_grads, atol)


def test_online_tile_simulator_exactness():
    gen = torch.Generator().manual_seed(7)
    h0 = torch.randn(2, 11, 16, generator=gen) * 0.2
    w0 = torch.randn(73, 16, generator=gen) * 0.2
    b0 = torch.randn(73, generator=gen) * 0.1
    targets = torch.randint(0, 73, (2, 11), generator=gen)
    targets[0, 0] = -100
    mask = (torch.rand(2, 11, generator=gen) > 0.2).float()
    g_lp = torch.randn(2, 11, generator=gen)
    g_ent = torch.randn(2, 11, generator=gen)
    h, w, bias = [x.clone().requires_grad_(True) for x in (h0, w0, b0)]
    lp, ent = fused_chunked_logprob_entropy(
        h,
        w,
        targets,
        lm_head_bias=bias,
        action_mask=mask,
        chunk_tokens=7,
        block_v=16,
        backend="torch",
    )
    (lp * g_lp + ent * g_ent).sum().backward()
    s_lp, s_ent, d_h, d_w, d_b = simulate_tiled_chunked_logprob_entropy_fwd_bwd(
        h0,
        w0,
        targets,
        g_lp,
        g_ent,
        lm_head_bias=b0,
        action_mask=mask,
        chunk_tokens=7,
        block_v=16,
    )
    for a, b in ((s_lp, lp), (s_ent, ent), (d_h, h.grad), (d_w, w.grad), (d_b, bias.grad)):
        _close(a, b, 1e-5)


@pytest.mark.parametrize("shift", [900.0, -900.0])
def test_extreme_logit_shift_is_finite_and_invariant(shift):
    data = _make_inputs(seed=19)
    base, _ = _run_paired(fused_chunked_paired_safe_grpo_loss, data, backend="torch")
    out, grads = _run_paired(
        fused_chunked_paired_safe_grpo_loss,
        {**data, "bias": data["bias"] + shift},
        backend="torch",
    )
    for key in ("token_logprobs", "token_entropies"):
        assert torch.isfinite(out[key]).all()
        _close(out[key], base[key], 1e-3)
    for grad in grads:
        assert grad is not None and torch.isfinite(grad).all()


def test_asymmetric_safe_fp_weight_and_entropy_calibration():
    h = torch.tensor([[[1.0, 0.0]]])
    targets = torch.zeros((1, 1), dtype=torch.long)
    safe = torch.zeros((1, 1), dtype=torch.bool)
    vuln = torch.ones((1, 1), dtype=torch.bool)
    w_zero, w_low = torch.zeros(2, 2), torch.tensor([[5.0, 0.0], [-5.0, 0.0]])
    base_kw = dict(beta_kl=0.0, vuln_entropy_coef=0.0, safe_entropy_penalty=0.0, backend="torch")
    base = compute_chunked_paired_safe_grpo_loss(
        h, w_zero, targets, is_vulnerable=safe, safe_fp_weight=1.0, **base_kw
    )
    scaled = compute_chunked_paired_safe_grpo_loss(
        h, w_zero, targets, is_vulnerable=safe, safe_fp_weight=2.0, **base_kw
    )
    _close(scaled["policy_obj"], base["policy_obj"] * 2.0)
    _close(scaled["loss"], base["loss"] * 2.0)
    ent_kw = dict(beta_kl=0.0, advantages=torch.zeros(1), safe_fp_weight=1.0, backend="torch")
    high_safe = compute_chunked_paired_safe_grpo_loss(
        h,
        w_zero,
        targets,
        is_vulnerable=safe,
        vuln_entropy_coef=0.0,
        safe_entropy_penalty=1.0,
        **ent_kw,
    )
    low_safe = compute_chunked_paired_safe_grpo_loss(
        h,
        w_low,
        targets,
        is_vulnerable=safe,
        vuln_entropy_coef=0.0,
        safe_entropy_penalty=1.0,
        **ent_kw,
    )
    assert high_safe["mean_entropy"] > low_safe["mean_entropy"]
    assert high_safe["loss"] > low_safe["loss"]
    high_vuln = compute_chunked_paired_safe_grpo_loss(
        h,
        w_zero,
        targets,
        is_vulnerable=vuln,
        vuln_entropy_coef=1.0,
        safe_entropy_penalty=0.0,
        **ent_kw,
    )
    low_vuln = compute_chunked_paired_safe_grpo_loss(
        h,
        w_low,
        targets,
        is_vulnerable=vuln,
        vuln_entropy_coef=1.0,
        safe_entropy_penalty=0.0,
        **ent_kw,
    )
    assert high_vuln["mean_entropy"] > low_vuln["mean_entropy"]
    assert high_vuln["loss"] < low_vuln["loss"]


def test_clipped_grpo_ratio_matches_reference_gradients():
    data = _make_inputs(seed=23)
    with torch.no_grad():
        lp, _ = fused_chunked_logprob_entropy(
            data["h"],
            data["w"],
            data["targets"],
            lm_head_bias=data["bias"],
            action_mask=data["mask"],
            chunk_tokens=11,
            block_v=64,
            backend="torch",
        )
    data = {
        **data,
        "old": lp.detach() - 3.0,
        "vuln": torch.zeros_like(data["vuln"]),
        "adv": torch.ones_like(data["adv"]),
    }
    overrides = dict(beta_kl=0.0, vuln_entropy_coef=0.0, safe_entropy_penalty=0.0)
    got, got_grads = _run_paired(
        compute_chunked_paired_safe_grpo_loss, data, backend="torch", **overrides
    )
    expected, exp_grads = _run_paired(ref_paired_safe_grpo_loss, data, backend="torch", **overrides)
    _assert_parity(got, got_grads, expected, exp_grads, 1e-5)
    for grad in got_grads:
        assert grad is not None and grad.abs().max().item() < 1e-6


def test_long_context_hbm_budget():
    b64 = estimate_paired_safe_grpo_hbm_bytes(65536, 152064, 1024, 2)
    assert b64["materialized_fp32_gb"] > 70.0
    assert b64["chunked_peak_logit_gb"] < 0.5
    assert b64["reduction_ratio"] > 200.0
    b32 = estimate_paired_safe_grpo_hbm_bytes(32768, 152064, 1024, 2)
    assert b32["materialized_fp32_gb"] > 35.0
    assert b32["chunked_peak_logit_gb"] < 0.5
    assert b32["reduction_ratio"] > 100.0


@pytest.mark.parametrize(
    "fn", [fused_chunked_paired_safe_grpo_loss, compute_chunked_paired_safe_grpo_loss]
)
def test_triton_backend_guard(fn):
    if is_triton_available():
        pytest.skip("Triton available; CPU-only guard applies when unavailable")
    h, w = torch.randn(1, 1, 4), torch.randn(8, 4)
    with pytest.raises(RuntimeError):
        fn(h, w, torch.zeros((1, 1), dtype=torch.long), backend="triton")


@pytest.mark.skipif(not is_triton_available(), reason="CUDA Triton required")
def test_triton_backend_cuda_parity():
    data = _make_inputs(device="cuda", seed=29)
    got, got_grads = _run_paired(fused_chunked_paired_safe_grpo_loss, data, backend="triton")
    expected, exp_grads = _run_paired(ref_paired_safe_grpo_loss, data, backend="triton")
    _assert_parity(got, got_grads, expected, exp_grads, 1e-4)
