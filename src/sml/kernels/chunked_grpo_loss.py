"""Triton-fused chunked paired-SAFE / GRPO loss without materializing ``[N, V]`` logits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from sml.kernels.triton_ops import HAS_TRITON, KernelBackend, is_triton_available, tl, triton


@dataclass(frozen=True)
class PairedSafeGRPOConfig:
    clip_eps: float = 0.2
    beta_kl: float = 0.04
    safe_fp_weight: float = 1.5
    vuln_entropy_coef: float = 0.005
    safe_entropy_penalty: float = 0.01
    chunk_tokens: int = 1024
    block_v: int = 1024
    ignore_index: int = -100


if HAS_TRITON:

    @triton.jit
    def _chunked_logprob_entropy_fwd_kernel(
        Z_ptr,
        Target_ptr,
        Mask_ptr,
        LSE_ptr,
        LogProb_ptr,
        Entropy_ptr,
        stride_z_row,
        V,
        BLOCK_V: tl.constexpr,
    ):
        r = tl.program_id(0)
        act = tl.load(Mask_ptr + r).to(tl.float32)
        zero = act * 0.0
        m_acc = zero - float("inf")
        d_acc = zero
        s_acc = zero
        for start_v in range(0, V, BLOCK_V):
            cols = start_v + tl.arange(0, BLOCK_V)
            col_mask = cols < V
            z = tl.load(Z_ptr + r * stride_z_row + cols, mask=col_mask, other=0.0).to(tl.float32)
            m_tile = tl.max(tl.where(col_mask, z, -float("inf")), axis=0)
            z_sh = tl.where(col_mask, z - m_tile, 0.0)
            exp_z = tl.where(col_mask, tl.exp(z_sh), 0.0)
            d_tile = tl.sum(exp_z, axis=0)
            s_tile = tl.sum(exp_z * z_sh, axis=0)
            m_new = tl.maximum(m_acc, m_tile)
            delta_prev = tl.where(d_acc > 0.0, m_acc - m_new, 0.0)
            delta_tile = tl.where(d_tile > 0.0, m_tile - m_new, 0.0)
            a_prev = tl.where(d_acc > 0.0, tl.exp(delta_prev), 0.0)
            a_tile = tl.where(d_tile > 0.0, tl.exp(delta_tile), 0.0)
            s_acc = a_prev * (s_acc + d_acc * delta_prev) + a_tile * (s_tile + d_tile * delta_tile)
            d_acc = a_prev * d_acc + a_tile * d_tile
            m_acc = m_new
        d_safe = tl.maximum(d_acc, 1e-20)
        log_d = tl.log(d_safe)
        lse = m_acc + log_d
        ent = log_d - s_acc / d_safe
        y = tl.load(Target_ptr + r)
        y_safe = tl.where((y >= 0) & (y < V), y, 0)
        z_y = tl.load(Z_ptr + r * stride_z_row + y_safe).to(tl.float32)
        tl.store(LSE_ptr + r, lse)
        tl.store(LogProb_ptr + r, tl.where(act > 0.0, z_y - lse, 0.0))
        tl.store(Entropy_ptr + r, tl.where(act > 0.0, ent, 0.0))

    @triton.jit
    def _chunked_logprob_entropy_bwd_kernel(
        Z_ptr,
        Target_ptr,
        Mask_ptr,
        LSE_ptr,
        Entropy_ptr,
        GLP_ptr,
        GEnt_ptr,
        stride_z_row,
        V,
        BLOCK_V: tl.constexpr,
    ):
        r = tl.program_id(0)
        v_block = tl.program_id(1) * BLOCK_V
        cols = v_block + tl.arange(0, BLOCK_V)
        col_mask = cols < V
        z = tl.load(Z_ptr + r * stride_z_row + cols, mask=col_mask, other=0.0).to(tl.float32)
        lse = tl.load(LSE_ptr + r).to(tl.float32)
        ent = tl.load(Entropy_ptr + r).to(tl.float32)
        g_lp = tl.load(GLP_ptr + r).to(tl.float32)
        g_ent = tl.load(GEnt_ptr + r).to(tl.float32)
        act = tl.load(Mask_ptr + r).to(tl.float32)
        y = tl.load(Target_ptr + r)
        log_p = z - lse
        p = tl.exp(log_p)
        ind = tl.where(cols == y, 1.0, 0.0)
        dz = act * (g_lp * (ind - p) - g_ent * p * (log_p + ent))
        dz = tl.where(act > 0.0, dz, 0.0)
        tl.store(
            Z_ptr + r * stride_z_row + cols,
            dz.to(Z_ptr.dtype.element_ty),
            mask=col_mask,
        )


class ChunkedLogprobEntropyFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets_1d: torch.Tensor,
        active_mask_1d: torch.Tensor,
        chunk_tokens: int,
        block_v: int,
        use_triton: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n, _ = hidden_2d.shape
        v = weight.shape[0]
        device = hidden_2d.device
        lse = torch.zeros(n, device=device, dtype=torch.float32)
        logprobs = torch.zeros_like(lse)
        entropies = torch.zeros_like(lse)
        for start in range(0, n, chunk_tokens):
            end = min(start + chunk_tokens, n)
            c = end - start
            z_chunk = F.linear(hidden_2d[start:end], weight, bias)
            if use_triton:
                _chunked_logprob_entropy_fwd_kernel[(c,)](
                    z_chunk,
                    targets_1d[start:end],
                    active_mask_1d[start:end],
                    lse[start:end],
                    logprobs[start:end],
                    entropies[start:end],
                    z_chunk.stride(0),
                    v,
                    BLOCK_V=block_v,
                )
            else:
                zf = z_chunk.float()
                lc = torch.logsumexp(zf, dim=-1)
                pc = torch.softmax(zf, dim=-1)
                ec = lc - (pc * zf).sum(dim=-1)
                y = targets_1d[start:end]
                ys = torch.where((y >= 0) & (y < v), y, torch.zeros_like(y))
                lp_c = zf.gather(1, ys.unsqueeze(1)).squeeze(1) - lc
                act = active_mask_1d[start:end] > 0
                lse[start:end] = lc
                logprobs[start:end] = torch.where(act, lp_c, torch.zeros_like(lp_c))
                entropies[start:end] = torch.where(act, ec, torch.zeros_like(ec))
        bias_saved = bias if bias is not None else torch.empty(0, device=device)
        ctx.save_for_backward(
            hidden_2d, weight, bias_saved, targets_1d, active_mask_1d, lse, entropies
        )
        ctx.has_bias = bias is not None
        ctx.chunk_tokens = chunk_tokens
        ctx.block_v = block_v
        ctx.use_triton = use_triton
        return logprobs, entropies

    @staticmethod
    def backward(
        ctx: Any,
        grad_logprobs: torch.Tensor | None,
        grad_entropies: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        hidden_2d, weight, bias, targets, active, lse, ent = ctx.saved_tensors
        n, d = hidden_2d.shape
        v = weight.shape[0]
        device = hidden_2d.device
        g_lp_all = (
            torch.zeros(n, device=device, dtype=torch.float32)
            if grad_logprobs is None
            else grad_logprobs.float().contiguous()
        )
        g_ent_all = (
            torch.zeros(n, device=device, dtype=torch.float32)
            if grad_entropies is None
            else grad_entropies.float().contiguous()
        )
        has_bias = bool(ctx.has_bias)
        d_hidden = torch.empty_like(hidden_2d)
        d_weight = torch.zeros(v, d, device=device, dtype=torch.float32)
        d_bias = torch.zeros(v, device=device, dtype=torch.float32) if has_bias else None
        for start in range(0, n, ctx.chunk_tokens):
            end = min(start + ctx.chunk_tokens, n)
            c = end - start
            h_chunk = hidden_2d[start:end]
            z_chunk = F.linear(h_chunk, weight, bias if has_bias else None)
            g_lp = g_lp_all[start:end]
            g_ent = g_ent_all[start:end]
            if ctx.use_triton:
                _chunked_logprob_entropy_bwd_kernel[(c, triton.cdiv(v, ctx.block_v))](
                    z_chunk,
                    targets[start:end],
                    active[start:end],
                    lse[start:end],
                    ent[start:end],
                    g_lp,
                    g_ent,
                    z_chunk.stride(0),
                    v,
                    BLOCK_V=ctx.block_v,
                )
                dz_c = z_chunk
            else:
                zf = z_chunk.float()
                y = targets[start:end]
                ys = torch.where((y >= 0) & (y < v), y, torch.zeros_like(y))
                lp = zf - lse[start:end].unsqueeze(-1)
                p = torch.exp(lp)
                ind = torch.zeros_like(zf)
                ind.scatter_(1, ys.unsqueeze(1), 1.0)
                act = active[start:end].unsqueeze(-1)
                dzf = act * (
                    g_lp.unsqueeze(-1) * (ind - p)
                    - g_ent.unsqueeze(-1) * p * (lp + ent[start:end].unsqueeze(-1))
                )
                dzf = torch.where(act > 0, dzf, torch.zeros_like(dzf))
                dz_c = dzf.to(h_chunk.dtype)
            d_hidden[start:end] = torch.matmul(dz_c, weight).to(h_chunk.dtype)
            d_weight.add_(torch.matmul(dz_c.t(), h_chunk).float())
            if d_bias is not None:
                d_bias.add_(dz_c.float().sum(dim=0))
        return (
            d_hidden,
            d_weight.to(weight.dtype),
            d_bias.to(bias.dtype) if d_bias is not None else None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_chunked_logprob_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    action_mask: torch.Tensor | None = None,
    chunk_tokens: int = 1024,
    block_v: int = 1024,
    ignore_index: int = -100,
    backend: KernelBackend = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    target_shape = target_ids.shape
    hidden_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    device = hidden_2d.device
    targets = target_ids.reshape(-1).to(device=device)
    active = (targets != ignore_index).float()
    if action_mask is not None:
        active = active * (action_mask.reshape(-1).to(device=device) > 0).float()
    if backend == "triton":
        if not is_triton_available(device):
            raise RuntimeError("triton backend requested but Triton/CUDA is unavailable")
        use_triton = True
    else:
        use_triton = backend == "auto" and is_triton_available(device)
    logprobs, entropies = ChunkedLogprobEntropyFunction.apply(
        hidden_2d,
        lm_head_weight,
        lm_head_bias,
        targets,
        active,
        chunk_tokens,
        block_v,
        use_triton,
    )
    return logprobs.reshape(target_shape), entropies.reshape(target_shape)


def simulate_tiled_chunked_logprob_entropy_fwd_bwd(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    g_logprobs: torch.Tensor,
    g_entropies: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    action_mask: torch.Tensor | None = None,
    chunk_tokens: int = 64,
    block_v: int = 128,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    shape = hidden_states.shape
    h = hidden_states.reshape(-1, shape[-1]).float()
    n, _ = h.shape
    w = lm_head_weight.float()
    v = w.shape[0]
    b = lm_head_bias.float() if lm_head_bias is not None else None
    device = h.device
    y = target_ids.reshape(-1).to(device=device)
    act = (y != ignore_index).float()
    if action_mask is not None:
        act = act * (action_mask.reshape(-1).to(device=device) > 0).float()
    glp = g_logprobs.reshape(-1).to(device=device, dtype=torch.float32)
    gent = g_entropies.reshape(-1).to(device=device, dtype=torch.float32)
    lp = torch.zeros(n, device=device, dtype=torch.float32)
    ent = torch.zeros(n, device=device, dtype=torch.float32)
    d_hidden = torch.zeros_like(h)
    d_weight = torch.zeros_like(w)
    d_bias = torch.zeros(v, device=device, dtype=torch.float32) if b is not None else None
    for start in range(0, n, chunk_tokens):
        end = min(start + chunk_tokens, n)
        c = end - start
        hc = h[start:end]
        yc = y[start:end]
        ac = act[start:end]
        ys = torch.where((yc >= 0) & (yc < v), yc, torch.zeros_like(yc))
        m_acc = torch.full((c,), float("-inf"), device=device, dtype=torch.float32)
        d_acc = torch.zeros(c, device=device, dtype=torch.float32)
        s_acc = torch.zeros_like(d_acc)
        for v0 in range(0, v, block_v):
            v1 = min(v0 + block_v, v)
            z = hc @ w[v0:v1].t()
            if b is not None:
                z = z + b[v0:v1]
            m_tile = z.max(dim=1).values
            z_sh = z - m_tile.unsqueeze(1)
            exp_z = torch.exp(z_sh)
            d_tile = exp_z.sum(dim=1)
            s_tile = (exp_z * z_sh).sum(dim=1)
            m_new = torch.maximum(m_acc, m_tile)
            delta_prev = torch.where(d_acc > 0, m_acc - m_new, torch.zeros_like(m_new))
            delta_tile = torch.where(d_tile > 0, m_tile - m_new, torch.zeros_like(m_new))
            a_prev = torch.where(d_acc > 0, torch.exp(delta_prev), torch.zeros_like(m_new))
            a_tile = torch.where(d_tile > 0, torch.exp(delta_tile), torch.zeros_like(m_new))
            s_acc = a_prev * (s_acc + d_acc * delta_prev) + a_tile * (s_tile + d_tile * delta_tile)
            d_acc = a_prev * d_acc + a_tile * d_tile
            m_acc = m_new
        d_safe = torch.clamp(d_acc, min=1e-20)
        log_d = torch.log(d_safe)
        lse = m_acc + log_d
        e = log_d - s_acc / d_safe
        zy = (hc * w[ys]).sum(dim=1)
        if b is not None:
            zy = zy + b[ys]
        lpc = torch.where(ac > 0, zy - lse, torch.zeros_like(lse))
        ec = torch.where(ac > 0, e, torch.zeros_like(e))
        lp[start:end] = lpc
        ent[start:end] = ec
        for v0 in range(0, v, block_v):
            v1 = min(v0 + block_v, v)
            z = hc @ w[v0:v1].t()
            if b is not None:
                z = z + b[v0:v1]
            log_p = z - lse.unsqueeze(1)
            p = torch.exp(log_p)
            cols = torch.arange(v0, v1, device=device)
            ind = (cols.unsqueeze(0) == ys.unsqueeze(1)).float()
            dz = ac.unsqueeze(1) * (
                glp[start:end].unsqueeze(1) * (ind - p)
                - gent[start:end].unsqueeze(1) * p * (log_p + e.unsqueeze(1))
            )
            dz = torch.where(ac.unsqueeze(1) > 0, dz, torch.zeros_like(dz))
            d_hidden[start:end] += dz @ w[v0:v1]
            d_weight[v0:v1] += dz.t() @ hc
            if d_bias is not None:
                d_bias[v0:v1] += dz.sum(dim=0)
    return (
        lp.reshape(target_ids.shape),
        ent.reshape(target_ids.shape),
        d_hidden.reshape(shape),
        d_weight,
        d_bias,
    )


def _paired_safe_loss_from_stats(
    lp: torch.Tensor,
    ent: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    action_mask: torch.Tensor | None,
    old_logprobs: torch.Tensor | None,
    ref_logprobs: torch.Tensor | None,
    advantages: torch.Tensor | None,
    is_vulnerable: torch.Tensor | None,
    clip_eps: float,
    beta_kl: float,
    safe_fp_weight: float,
    vuln_entropy_coef: float,
    safe_entropy_penalty: float,
    ignore_index: int,
) -> dict[str, torch.Tensor]:
    lp = lp.float()
    ent = ent.float()
    device = lp.device
    shape = lp.shape
    tgt = target_ids.to(device=device)
    mask = (tgt != ignore_index).float()
    if action_mask is not None:
        am = action_mask.to(device=device)
        if am.numel() == tgt.numel():
            am = am.reshape(tgt.shape)
        mask = mask * (am > 0).float()
    if is_vulnerable is None:
        vuln = torch.ones(shape, dtype=torch.bool, device=device)
    else:
        vuln = is_vulnerable.to(device=device).bool()
        if vuln.dim() == 1 and len(shape) == 2 and vuln.shape[0] == shape[0]:
            vuln = vuln.unsqueeze(1)
        elif vuln.numel() == lp.numel() and vuln.shape != shape:
            vuln = vuln.reshape(shape)
    if advantages is None:
        adv = torch.ones(shape[0], device=device, dtype=torch.float32)
    else:
        adv = advantages.to(device=device, dtype=torch.float32)
        if adv.dim() == 1 and len(shape) == 2 and adv.shape[0] == shape[0]:
            adv = adv.unsqueeze(1)
        elif adv.numel() == lp.numel() and adv.shape != shape:
            adv = adv.reshape(shape)
    if old_logprobs is None:
        old_lp = lp.detach()
    else:
        old_lp = old_logprobs.to(device=device, dtype=torch.float32)
        if old_lp.shape != shape:
            old_lp = old_lp.reshape(shape)
    ref_lp: torch.Tensor | None = None
    if ref_logprobs is not None:
        ref_lp = ref_logprobs.to(device=device, dtype=torch.float32)
        if ref_lp.shape != shape:
            ref_lp = ref_lp.reshape(shape)
    sw = torch.where(vuln, torch.ones_like(lp), torch.full_like(lp, float(safe_fp_weight)))
    ratio = torch.exp(lp - old_lp)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    policy_obj_tok = torch.minimum(surr1, surr2) * sw
    if ref_lp is not None:
        log_ratio_ref = ref_lp - lp
        kl_tok = (torch.exp(log_ratio_ref) - log_ratio_ref - 1.0) * sw
    else:
        kl_tok = torch.zeros_like(lp)
    entropy_loss_tok = torch.where(
        vuln, -float(vuln_entropy_coef) * ent, float(safe_entropy_penalty) * ent
    )
    denom = mask.sum().clamp(min=1.0)
    mean_policy_obj = (policy_obj_tok * mask).sum() / denom
    mean_kl = (kl_tok * mask).sum() / denom
    mean_entropy_term = (entropy_loss_tok * mask).sum() / denom
    mean_entropy = (ent * mask).sum() / denom
    safe_mask = mask * (~vuln).float()
    vuln_mask = mask * vuln.float()
    safe_mean_entropy = (ent * safe_mask).sum() / safe_mask.sum().clamp(min=1.0)
    vuln_mean_entropy = (ent * vuln_mask).sum() / vuln_mask.sum().clamp(min=1.0)
    mean_ratio = (ratio * mask).sum() / denom
    loss = -mean_policy_obj + beta_kl * mean_kl + mean_entropy_term
    return {
        "loss": loss,
        "policy_obj": mean_policy_obj,
        "kl_div": mean_kl,
        "entropy_term": mean_entropy_term,
        "mean_entropy": mean_entropy,
        "safe_mean_entropy": safe_mean_entropy,
        "vuln_mean_entropy": vuln_mean_entropy,
        "mean_ratio": mean_ratio,
        "token_logprobs": lp,
        "token_entropies": ent,
    }


def fused_chunked_paired_safe_grpo_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    action_mask: torch.Tensor | None = None,
    old_logprobs: torch.Tensor | None = None,
    ref_logprobs: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    is_vulnerable: torch.Tensor | None = None,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
    safe_fp_weight: float = 1.5,
    vuln_entropy_coef: float = 0.005,
    safe_entropy_penalty: float = 0.01,
    chunk_tokens: int = 1024,
    block_v: int = 1024,
    ignore_index: int = -100,
    backend: KernelBackend = "auto",
) -> dict[str, torch.Tensor]:
    lp, ent = fused_chunked_logprob_entropy(
        hidden_states,
        lm_head_weight,
        target_ids,
        lm_head_bias=lm_head_bias,
        action_mask=action_mask,
        chunk_tokens=chunk_tokens,
        block_v=block_v,
        ignore_index=ignore_index,
        backend=backend,
    )
    return _paired_safe_loss_from_stats(
        lp,
        ent,
        target_ids,
        action_mask=action_mask,
        old_logprobs=old_logprobs,
        ref_logprobs=ref_logprobs,
        advantages=advantages,
        is_vulnerable=is_vulnerable,
        clip_eps=clip_eps,
        beta_kl=beta_kl,
        safe_fp_weight=safe_fp_weight,
        vuln_entropy_coef=vuln_entropy_coef,
        safe_entropy_penalty=safe_entropy_penalty,
        ignore_index=ignore_index,
    )


def ref_paired_safe_grpo_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    action_mask: torch.Tensor | None = None,
    old_logprobs: torch.Tensor | None = None,
    ref_logprobs: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    is_vulnerable: torch.Tensor | None = None,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
    safe_fp_weight: float = 1.5,
    vuln_entropy_coef: float = 0.005,
    safe_entropy_penalty: float = 0.01,
    chunk_tokens: int = 1024,
    block_v: int = 1024,
    ignore_index: int = -100,
    backend: KernelBackend = "auto",
) -> dict[str, torch.Tensor]:
    del chunk_tokens, block_v, backend
    h = hidden_states.reshape(-1, hidden_states.shape[-1]).float()
    w = lm_head_weight.float()
    b = lm_head_bias.float() if lm_head_bias is not None else None
    z = F.linear(h, w, b)
    tgt = target_ids.reshape(-1).to(device=z.device)
    lse = torch.logsumexp(z, dim=-1)
    ys = torch.where((tgt >= 0) & (tgt < z.shape[-1]), tgt, torch.zeros_like(tgt))
    lp = z.gather(-1, ys.unsqueeze(-1)).squeeze(-1) - lse
    p = torch.softmax(z, dim=-1)
    ent = lse - (p * z).sum(dim=-1)
    return _paired_safe_loss_from_stats(
        lp.reshape(target_ids.shape),
        ent.reshape(target_ids.shape),
        target_ids,
        action_mask=action_mask,
        old_logprobs=old_logprobs,
        ref_logprobs=ref_logprobs,
        advantages=advantages,
        is_vulnerable=is_vulnerable,
        clip_eps=clip_eps,
        beta_kl=beta_kl,
        safe_fp_weight=safe_fp_weight,
        vuln_entropy_coef=vuln_entropy_coef,
        safe_entropy_penalty=safe_entropy_penalty,
        ignore_index=ignore_index,
    )


def estimate_paired_safe_grpo_hbm_bytes(
    num_tokens: int,
    vocab_size: int = 152_064,
    chunk_tokens: int = 1024,
    logit_bytes_per_elem: int = 2,
) -> dict[str, float | int]:
    materialized = 2 * num_tokens * vocab_size * 4
    chunked = min(num_tokens, chunk_tokens) * vocab_size * logit_bytes_per_elem + 3 * num_tokens * 4
    return {
        "materialized_fp32_bytes": materialized,
        "chunked_peak_logit_bytes": chunked,
        "materialized_fp32_gb": materialized / (1024**3),
        "chunked_peak_logit_gb": chunked / (1024**3),
        "reduction_ratio": materialized / max(chunked, 1),
    }
