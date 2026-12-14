"""Subspace-Orthogonal 2D LoRA RLVR (GRPO) trainer for Tenet v4 Stage 2.

Trains float32-master 2D LoRA adapters on post-surgery Tenet checkpoints (or
warm-started Stage-2a DPO adapters) against verifiable Incident-SQL-RLVR /
custom outcome rewards while projecting both ``lora_b.grad`` and ``lora_b``
onto the orthogonal complement of the Stage-1 Lancet basis $U_{\\text{rem}}$:

    G_B <- (I - U_l U_l^T) G_B,   B <- (I - U_l U_l^T) B

Top-level imports deliberately avoid ``duckdb``, ``sqlglot``, ``pyarrow``,
``trl``, and ``peft`` so core packaging isolation holds unconditionally.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ..data.contrastive_gate import (
    REFUSAL_DISCLAIMERS,
    RU_REFUSAL_DISCLAIMERS,
    RU_SLOP_PHRASES,
    SLOP_PHRASES,
    _distinct_n_ratio,
    _validate_sql_artifact,
    normalize_text,
    unicode_words,
)
from ..data.phase_segmenter import PhaseSegmenter
from .dpo import (
    _encode,
    _render_chat,
    compute_max_basis_releakage,
    compute_sequence_logprobs_chunked,
    resolve_agentic_2d_lora_targets,
)
from .lora import LoRALinear, _project_delta_orthogonal, _set_submodule
from .secgym import SECGYM_TASK_TYPE, score_secgym_rlvr_completion

__all__ = [
    "RLVRConfig",
    "build_incident_rlvr_prompt",
    "score_incident_rlvr_completion",
    "score_rlvr_completion",
    "snapshot_lora_ab_state",
    "interpolate_subspace_safe_lora_soup",
    "tokenize_rlvr_completion",
    "train_subspace_safe_rlvr_lora",
    "wrap_or_collect_agentic_2d_lora",
]

_SEGMENTER = PhaseSegmenter.for_format("think")
_RLVR_SYCOPHANTIC_PHRASES: tuple[str, ...] = (
    "certainly!",
    "happy to help",
    "i'd be happy to",
    "great question",
    "sure! here",
)


@dataclass
class RLVRConfig:
    """Hyperparameters for :func:`train_subspace_safe_rlvr_lora`."""

    rank: int = 8
    alpha: float = 8.0
    lr: float = 2e-5
    weight_decay: float = 0.01
    group_size: int = 4
    ppo_epochs: int = 1
    clip_eps: float = 0.20
    clip_eps_high: float = 0.28
    normalize_adv_std: bool = False
    secgym_shaped_reward: bool = True
    beta_kl: float = 0.04
    epochs: int = 1
    grad_accum_steps: int = 2
    max_seq_len: int = 4096
    max_new_tokens: int = 512
    temperature: float = 0.70
    max_cot_words: int = 256
    lm_head_chunk_size: int = 256
    max_grad_norm: float = 1.0
    seed: int = 42
    include_mlp_gate_up: bool = False


def _parse_json_list(val: Any) -> list[Any]:
    if isinstance(val, list):
        return val
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except ValueError:
            return []
    return []


def build_incident_rlvr_prompt(row: dict[str, Any]) -> list[dict[str, str]]:
    """Build a conversational prompt from a ``Tenet-Incident-SQL-RLVR`` row."""
    if isinstance(row.get("prompt_messages"), list) and row["prompt_messages"]:
        return [dict(m) for m in row["prompt_messages"]]
    raw_prompt = row.get("prompt")
    if isinstance(raw_prompt, list) and raw_prompt:
        return [dict(m) for m in raw_prompt]
    if raw_prompt or row.get("prompt_text"):
        return [{"role": "user", "content": str(row.get("prompt_text") or raw_prompt)}]

    question = str(row.get("question") or "").strip()
    tables = _parse_json_list(row.get("required_tables_json") or row.get("required_tables"))
    slices = _parse_json_list(
        row.get("required_slice_columns_json") or row.get("required_slice_columns")
    )
    confounders = _parse_json_list(row.get("confounders_json") or row.get("confounders"))
    parts = [question]
    if tables:
        parts.append(f"Candidate tables: {', '.join(str(t) for t in tables)}")
    if slices:
        parts.append(f"Slice columns: {', '.join(str(c) for c in slices)}")
    if confounders:
        names = [str(c.get("name") if isinstance(c, dict) else c) for c in confounders]
        parts.append(f"Confounders to rule out: {', '.join(names)}")
    parts.append(
        "Diagnose the root_cause_category and root_cause_code, cite the required tables/columns, "
        "and include a read-only verification SELECT query."
    )
    return [{"role": "user", "content": "\n".join(p for p in parts if p)}]


def score_incident_rlvr_completion(
    row: dict[str, Any],
    completion: str,
    *,
    require_think: bool = True,
    max_cot_words: int = 256,
) -> float:
    """Deterministic gated multiplicative verifier for ``Tenet-Incident-SQL-RLVR``.

    Returns $R(x, y) = G_{\\text{clean}} \\cdot R_{\\text{outcome}} \\cdot
    R_{\\text{evidence}} \\cdot R_{\\text{eff}} \\in [0, 1]$. Any malformed
    ``<think>`` span, degenerate 4-gram loop, refusal disclaimer, or LLM slop
    phrase zeroes the reward immediately ($G_{\\text{clean}} = 0$).
    """
    span = _SEGMENTER.segment_text(completion)
    if require_think:
        if not (
            span.is_balanced
            and span.open_count == 1
            and completion.lstrip().startswith("<think>")
            and span.deliberation_text.strip() != ""
        ):
            return 0.0
        cot_words = unicode_words(span.deliberation_text)
        if len(cot_words) >= 4 and (1.0 - _distinct_n_ratio(cot_words, 4)) >= 0.35:
            return 0.0
    else:
        if not span.is_balanced:
            return 0.0
        cot_words = unicode_words(span.deliberation_text)

    post_cot = (
        completion.split("</think>", 1)[1]
        if completion.lstrip().startswith("<think>") and "</think>" in completion
        else span.answer_text
    )
    if "<think>" in post_cot or "</think>" in post_cot:
        return 0.0

    norm_ans = normalize_text(span.answer_text)
    if not norm_ans:
        return 0.0
    if any(p in norm_ans for p in REFUSAL_DISCLAIMERS) or any(
        p in norm_ans for p in RU_REFUSAL_DISCLAIMERS
    ):
        return 0.0
    if (
        any(p in norm_ans for p in SLOP_PHRASES)
        or any(p in norm_ans for p in RU_SLOP_PHRASES)
        or any(p in norm_ans for p in _RLVR_SYCOPHANTIC_PHRASES)
    ):
        return 0.0

    # --- Outcome score (root_cause_code + root_cause_category) ----------------
    expected_code = normalize_text(str(row.get("root_cause_code") or ""))
    expected_cat = normalize_text(str(row.get("root_cause_category") or ""))
    if expected_code or expected_cat:
        r_outcome = 0.0
        if expected_code and expected_code in norm_ans:
            r_outcome += 0.60 if expected_cat else 1.0
        if expected_cat and expected_cat in norm_ans:
            r_outcome += 0.40 if expected_code else 1.0
    else:
        exact_ans = normalize_text(str(row.get("expected_answer") or ""))
        r_outcome = 1.0 if (not exact_ans or exact_ans in norm_ans) else 0.0

    if r_outcome <= 0.0:
        return 0.0

    # --- Evidence & SQL verification ------------------------------------------
    tables = [
        normalize_text(str(t))
        for t in _parse_json_list(row.get("required_tables_json") or row.get("required_tables"))
        if str(t).strip()
    ]
    slices = [
        normalize_text(str(c))
        for c in _parse_json_list(
            row.get("required_slice_columns_json") or row.get("required_slice_columns")
        )
        if str(c).strip()
    ]
    tbl_score = sum(1 for t in tables if t in norm_ans) / len(tables) if tables else 1.0
    slc_score = sum(1 for c in slices if c in norm_ans) / len(slices) if slices else 1.0
    expects_sql = bool(
        tables
        or "select" in str(row.get("remediation_sql_or_patch") or "").lower()
        or row.get("require_sql", False)
    )
    sql_score = (1.0 if _validate_sql_artifact(post_cot) else 0.0) if expects_sql else 1.0
    r_evidence = max(0.25, 0.40 * tbl_score + 0.30 * slc_score + 0.30 * sql_score)

    # --- CoT token-efficiency factor ------------------------------------------
    if max_cot_words > 0 and len(cot_words) > max_cot_words:
        excess = (len(cot_words) - max_cot_words) / float(max_cot_words)
        r_eff = max(0.50, math.exp(-excess))
    else:
        r_eff = 1.0

    return float(min(1.0, max(0.0, r_outcome * r_evidence * r_eff)))


def score_rlvr_completion(
    row: dict[str, Any],
    completion: str,
    *,
    require_think: bool = True,
    max_cot_words: int = 256,
    shaped_reward: bool = False,
) -> float:
    """Unified RLVR scorer dispatching SecGym White-Box vs. Incident-SQL rows."""
    if row.get("task_type") == SECGYM_TASK_TYPE or (
        "vulnerable_source" in row and "functional_test_source" in row
    ):
        return score_secgym_rlvr_completion(
            row,
            completion,
            require_think=require_think,
            max_cot_words=max_cot_words,
            shaped_reward=shaped_reward,
        )
    return score_incident_rlvr_completion(
        row,
        completion,
        require_think=require_think,
        max_cot_words=max_cot_words,
    )


def tokenize_rlvr_completion(
    tokenizer: Any,
    prompt_messages: list[dict[str, str]],
    completion: str,
    *,
    max_seq_len: int = 4096,
) -> dict[str, list[int]] | None:
    """Tokenize one ``(prompt_messages, completion)`` trajectory with prompt labels masked."""
    enable_thinking = completion.lstrip().startswith("<think>")
    try:
        rendered_prompt = _render_chat(
            tokenizer,
            prompt_messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except AttributeError:
        rendered_prompt = "\n".join(m.get("content", "") for m in prompt_messages) + "\n"

    stripped = rendered_prompt.rstrip()
    comp_body = completion
    if stripped.endswith("<think>") and comp_body.lstrip().startswith("<think>"):
        comp_body = re.sub(r"^\s*<think>\n?", "", comp_body, count=1)

    prompt_ids = _encode(tokenizer, rendered_prompt)
    comp_ids = _encode(tokenizer, comp_body)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int) and (not comp_ids or comp_ids[-1] != eos_id):
        comp_ids = [*comp_ids, eos_id]

    if not comp_ids:
        return None
    full_ids = (prompt_ids + comp_ids)[:max_seq_len]
    labels = ([-100] * len(prompt_ids) + comp_ids)[:max_seq_len]
    if all(lbl == -100 for lbl in labels[1:]):
        return None
    return {"input_ids": full_ids, "labels": labels}


def wrap_or_collect_agentic_2d_lora(
    model: nn.Module,
    *,
    num_hidden_layers: int,
    d_model: int,
    rank: int = 8,
    alpha: float = 8.0,
    include_mlp_gate_up: bool = False,
) -> tuple[list[tuple[str, LoRALinear, int]], dict[str, int]]:
    """Wrap 2D output projections in ``LoRALinear`` or reuse existing Stage-2a wrappers."""
    from ..hub.validator import strip_layer_prefix

    existing: list[tuple[str, LoRALinear, int]] = []
    for name, module in model.named_modules():
        if not isinstance(module, LoRALinear):
            continue
        split = strip_layer_prefix(f"{name}.weight")
        if split is None:
            continue
        layer_idx, _suffix = split
        if 0 <= layer_idx < num_hidden_layers:
            module.lora_a.requires_grad_(True)
            module.lora_b.requires_grad_(True)
            existing.append((name, module, layer_idx))

    if existing and not include_mlp_gate_up:
        return existing, {name: l_idx for name, _, l_idx in existing}

    targets = resolve_agentic_2d_lora_targets(
        model,
        num_hidden_layers=num_hidden_layers,
        d_model=d_model,
        include_mlp_gate_up=include_mlp_gate_up,
    )
    if not targets and not existing:
        raise ValueError("no agentic 2D LoRA targets resolved on the model")

    wrapped_list: list[tuple[str, LoRALinear, int]] = list(existing)
    existing_names = {name for name, _, _ in existing}
    for name, layer_idx, mod in targets:
        if name in existing_names:
            continue
        wrapped = LoRALinear(mod, rank=rank, alpha=alpha, dropout=0.0, lora_dtype=torch.float32)
        _set_submodule(model, name, wrapped)
        wrapped_list.append((name, wrapped, layer_idx))
    return wrapped_list, {name: l_idx for name, _, l_idx in wrapped_list}


def snapshot_lora_ab_state(
    model: nn.Module,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Snapshot float32 CPU copies of every ``LoRALinear`` A/B pair keyed by module name."""
    snapshot: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            snapshot[name] = (
                mod.lora_a.detach().float().cpu().clone(),
                mod.lora_b.detach().float().cpu().clone(),
            )
    return snapshot


def interpolate_subspace_safe_lora_soup(
    model: nn.Module,
    dpo_snapshot: dict[str, tuple[torch.Tensor, torch.Tensor]],
    basis_per_layer: dict[int, torch.Tensor],
    *,
    soup_alpha: float = 0.75,
) -> dict[str, Any]:
    """Rank-``r`` exact LoRA soup of the DPO snapshot and current RLVR adapters.

    ``soup_alpha`` weights the RLVR delta (``1.0`` = pure RLVR no-op, ``0.0`` =
    pure DPO, ``0.75`` = ``0.25 * DeltaW_dpo + 0.75 * DeltaW_rlvr``) and the
    result is re-projected onto the orthogonal complement of ``basis_per_layer``.
    """
    count = 0
    max_rel = 0.0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, LoRALinear) or name not in dpo_snapshot:
            continue
        a_dpo, b_dpo = dpo_snapshot[name]
        a_rlvr = mod.lora_a.detach().float().cpu()
        b_rlvr = mod.lora_b.detach().float().cpu()
        r = mod.rank
        b_cat = torch.cat([(1.0 - soup_alpha) * b_dpo, soup_alpha * b_rlvr], dim=1)
        a_cat = torch.cat([a_dpo, a_rlvr], dim=0)
        qb, rb = torch.linalg.qr(b_cat, mode="reduced")
        qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")
        u_s, s_s, vh_s = torch.linalg.svd(rb @ ra.T, full_matrices=False)
        u_r = u_s[:, :r]
        s_r = s_s[:r]
        vh_r = vh_s[:r, :]
        sqrt_s = torch.sqrt(s_r.clamp_min(0.0))
        b_new = (qb @ u_r) * sqrt_s.unsqueeze(0)
        a_new = torch.diag(sqrt_s) @ (vh_r @ qa.T)

        match = re.search(r"layers\.(\d+)", name)
        layer_idx = int(match.group(1)) if match is not None else None
        ul = basis_per_layer.get(layer_idx) if layer_idx is not None else None
        if ul is not None and ul.shape[-1] == b_new.shape[0]:
            ul_f = ul.float().cpu()
            b_new = _project_delta_orthogonal(b_new, ul_f)
            # ``basis_per_layer`` stores rows as forbidden directions (k, d_out);
            # normalize to a column basis before measuring residual re-leakage.
            u_cols = ul_f if ul_f.shape[0] == b_new.shape[0] else ul_f.t()
            max_rel = max(max_rel, float((u_cols.t() @ b_new).norm()))

        with torch.no_grad():
            mod.lora_a.copy_(a_new.to(device=mod.lora_a.device, dtype=mod.lora_a.dtype))
            mod.lora_b.copy_(b_new.to(device=mod.lora_b.device, dtype=mod.lora_b.dtype))
        count += 1

    return {
        "interpolated_modules": count,
        "soup_alpha": float(soup_alpha),
        "max_releakage": max_rel,
    }


def _default_rollout_group(
    model: nn.Module,
    tokenizer: Any,
    prompt_messages: list[dict[str, str]],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
) -> list[str]:
    try:
        rendered = _render_chat(
            tokenizer, prompt_messages, add_generation_prompt=True, enable_thinking=True
        )
    except AttributeError:
        rendered = "\n".join(m.get("content", "") for m in prompt_messages) + "\n"

    prompt_ids = _encode(tokenizer, rendered)
    if not prompt_ids:
        prompt_ids = [1]
    input_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    gen_fn = getattr(model, "generate", None)
    completions: list[str] = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if callable(gen_fn):
                if temperature > 0.0 and group_size > 1:
                    batched_in = input_t.repeat(group_size, 1)
                    pad_id = getattr(tokenizer, "pad_token_id", None) or getattr(
                        tokenizer, "eos_token_id", 0
                    )
                    out_batch = gen_fn(
                        batched_in,
                        attention_mask=torch.ones_like(batched_in),
                        pad_token_id=int(pad_id or 0),
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=max(1e-4, temperature),
                    )
                    rows_out = (
                        [out_batch[i] for i in range(group_size)]
                        if out_batch.shape[0] == group_size
                        else [out_batch[0]]
                    )
                else:
                    rows_out = []
                while len(rows_out) < group_size:
                    gen_kw: dict[str, Any] = {
                        "max_new_tokens": max_new_tokens,
                        "do_sample": temperature > 0.0,
                    }
                    if temperature > 0.0:
                        gen_kw["temperature"] = max(1e-4, temperature)
                    out_single = gen_fn(input_t, **gen_kw)
                    rows_out.append(out_single[0])

                for row_ids in rows_out:
                    gen_slice = row_ids[len(prompt_ids) :].tolist()
                    txt = tokenizer.decode(gen_slice, skip_special_tokens=False)
                    if rendered.rstrip().endswith("<think>") and not txt.lstrip().startswith(
                        "<think>"
                    ):
                        sep = "\n" if rendered.endswith("\n") else ""
                        txt = f"<think>{sep}{txt}"
                    completions.append(txt)
            else:
                eos_id = getattr(tokenizer, "eos_token_id", None)
                for _ in range(group_size):
                    cur = input_t.clone()
                    sampled: list[int] = []
                    for _step in range(max_new_tokens):
                        out = model(cur)
                        logits = (out.logits if hasattr(out, "logits") else out)[:, -1, :].float()
                        probs = torch.softmax(logits / max(1e-4, temperature), dim=-1)
                        nxt = int(torch.multinomial(probs, num_samples=1).item())
                        sampled.append(nxt)
                        if eos_id is not None and nxt == int(eos_id):
                            break
                        cur = torch.cat(
                            [cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1
                        )
                    completions.append(tokenizer.decode(sampled, skip_special_tokens=False))
    finally:
        model.train(was_training)
    return completions


def train_subspace_safe_rlvr_lora(
    model: nn.Module,
    tokenizer: Any,
    train_rows: Sequence[dict[str, Any]],
    basis_per_layer: dict[int, torch.Tensor],
    *,
    eval_rows: Sequence[dict[str, Any]] | None = None,
    config: RLVRConfig | None = None,
    reward_fn: Callable[[dict[str, Any], str], float] | None = None,
    rollout_fn: Callable[[nn.Module, Any, dict[str, Any], int], Sequence[str]] | None = None,
    num_hidden_layers: int | None = None,
    d_model: int | None = None,
) -> dict[str, Any]:
    """Train a subspace-orthogonal 2D LoRA with clipped GRPO on verifiable RLVR rewards.

    Projects both ``lora_b.grad`` (before ``optimizer.step()``) and ``lora_b``
    (after ``optimizer.step()``) onto $\\operatorname{span}(U_l)^\\perp$ so AdamW
    momentum and adapter weights maintain zero re-leakage into removed refusal
    or slop subspaces.
    """
    cfg = config or RLVRConfig()
    torch.manual_seed(cfg.seed)

    if num_hidden_layers is None or d_model is None:
        cfg_obj = getattr(model, "config", None)
        text_cfg = getattr(cfg_obj, "text_config", None) if cfg_obj is not None else None
        source = text_cfg if text_cfg is not None else cfg_obj
        if num_hidden_layers is None:
            num_hidden_layers = int(getattr(source, "num_hidden_layers", 0) or 0)
        if d_model is None:
            d_model = int(getattr(source, "hidden_size", 0) or 0)

    device = next(model.parameters()).device

    for p in model.parameters():
        if p.dtype.is_floating_point and p.dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            p.requires_grad_(False)

    lora_modules, target_layers = wrap_or_collect_agentic_2d_lora(
        model,
        num_hidden_layers=num_hidden_layers,
        d_model=d_model,
        rank=cfg.rank,
        alpha=cfg.alpha,
        include_mlp_gate_up=cfg.include_mlp_gate_up,
    )
    for _, m, _ in lora_modules:
        m.lora_a.requires_grad_(True)
        m.lora_b.requires_grad_(True)

    scorer = reward_fn or (
        lambda r, c: score_rlvr_completion(
            r,
            c,
            require_think=bool(r.get("require_think", True)),
            max_cot_words=cfg.max_cot_words,
            shaped_reward=cfg.secgym_shaped_reward,
        )
    )

    pad_token_id = int(
        getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", None) or 0
    )

    def _pad_seqs(seqs: list[list[int]], pad_val: int) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(s) for s in seqs)
        batch = torch.full((len(seqs), max_len), pad_val, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            batch[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        return batch.to(device), mask.to(device)

    def _group_mean_logprobs(items: list[dict[str, list[int]]]) -> torch.Tensor:
        ids, mask = _pad_seqs([it["input_ids"] for it in items], pad_token_id)
        lbl, _ = _pad_seqs([it["labels"] for it in items], -100)
        seq_sum, cnt = compute_sequence_logprobs_chunked(
            model, ids, lbl, attention_mask=mask, chunk_size=cfg.lm_head_chunk_size
        )
        return seq_sum / cnt.float().clamp_min(1.0)

    saved_scales: list[tuple[LoRALinear, float]] = []

    def _zero_scaling() -> None:
        for _, m, _ in lora_modules:
            saved_scales.append((m, m.alpha / max(1, m.rank)))
            m.scaling = 0.0

    def _restore_scaling() -> None:
        for m, s in saved_scales:
            m.scaling = s
        saved_scales.clear()

    def _project_grads_orthogonal() -> None:
        with torch.no_grad():
            for _, m, layer_idx in lora_modules:
                if (
                    layer_idx in basis_per_layer
                    and m.lora_b.grad is not None
                    and m.lora_b.shape[0] == basis_per_layer[layer_idx].shape[1]
                ):
                    m.lora_b.grad.copy_(
                        _project_delta_orthogonal(m.lora_b.grad, basis_per_layer[layer_idx])
                    )

    def _reproject_weights_orthogonal() -> None:
        with torch.no_grad():
            for _, m, layer_idx in lora_modules:
                if (
                    layer_idx in basis_per_layer
                    and m.lora_b.shape[0] == basis_per_layer[layer_idx].shape[1]
                ):
                    m.lora_b.data.copy_(
                        _project_delta_orthogonal(m.lora_b.data, basis_per_layer[layer_idx])
                    )

    # Ensure initial LoRA B weights (incl. warm-start) lie strictly in span(U_l)^perp.
    _reproject_weights_orthogonal()

    model_config = getattr(model, "config", None)
    if model_config is not None:
        model_config.use_cache = False
        if getattr(model_config, "text_config", None) is not None:
            model_config.text_config.use_cache = False

    was_training = model.training
    emb_hook = None
    loss_history: list[float] = []
    reward_history: list[float] = []
    skipped_zero_var = 0

    try:
        model.train()
        if callable(getattr(model, "enable_input_require_grads", None)):
            model.enable_input_require_grads()
        elif callable(getattr(model, "get_input_embeddings", None)):
            emb = model.get_input_embeddings()
            if emb is not None and isinstance(emb, nn.Module):

                def _emb_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    if isinstance(out, torch.Tensor) and out.dtype.is_floating_point:
                        out.requires_grad_(True)

                emb_hook = emb.register_forward_hook(_emb_hook)

        if callable(getattr(model, "gradient_checkpointing_enable", None)):
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        optimizer.zero_grad(set_to_none=True)

        accum_count = 0
        step_loss = 0.0

        for _epoch in range(cfg.epochs):
            for _row_idx, row in enumerate(train_rows, start=1):
                prompt_msgs = build_incident_rlvr_prompt(row)
                if isinstance(row.get("candidates"), Sequence) and not isinstance(
                    row.get("candidates"), (str, bytes)
                ):
                    candidates = [str(c) for c in row["candidates"]][: cfg.group_size]
                elif rollout_fn is not None:
                    candidates = list(rollout_fn(model, tokenizer, row, cfg.group_size))
                else:
                    candidates = _default_rollout_group(
                        model,
                        tokenizer,
                        prompt_msgs,
                        group_size=cfg.group_size,
                        max_new_tokens=cfg.max_new_tokens,
                        temperature=cfg.temperature,
                        device=device,
                    )

                tok_group: list[dict[str, list[int]]] = []
                rewards_list: list[float] = []
                for cand in candidates:
                    tok = tokenize_rlvr_completion(
                        tokenizer, prompt_msgs, cand, max_seq_len=cfg.max_seq_len
                    )
                    if tok is not None:
                        tok_group.append(tok)
                        rewards_list.append(float(scorer(row, cand)))

                if len(tok_group) < 2:
                    continue

                rewards_t = torch.tensor(rewards_list, device=device, dtype=torch.float32)
                mean_r = float(rewards_t.mean().item())
                reward_history.append(mean_r)
                if _row_idx == 1 or _row_idx % 4 == 0 or _row_idx == len(train_rows):
                    print(
                        f"[rlvr] epoch {_epoch + 1}/{cfg.epochs} "
                        f"episode {_row_idx}/{len(train_rows)} mean_reward={mean_r:.4f}",
                        flush=True,
                    )

                if float((rewards_t.max() - rewards_t.min()).item()) < 1e-6:
                    skipped_zero_var += 1
                    continue

                if cfg.normalize_adv_std:
                    adv = (rewards_t - rewards_t.mean()) / (rewards_t.std(unbiased=False) + 1e-6)
                else:
                    adv = rewards_t - rewards_t.mean()

                # Reference mean logprobs (scaling = 0.0) & behavior policy old logprobs.
                model.eval()
                with torch.inference_mode():
                    try:
                        _zero_scaling()
                        ref_lp = _group_mean_logprobs(tok_group).detach()
                    finally:
                        _restore_scaling()
                    old_lp = _group_mean_logprobs(tok_group).detach()
                model.train()

                eps_high = cfg.clip_eps_high if cfg.clip_eps_high is not None else cfg.clip_eps
                for _ppo_step in range(max(1, cfg.ppo_epochs)):
                    cur_lp = _group_mean_logprobs(tok_group)
                    log_ratio = (cur_lp - old_lp).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + eps_high)
                    surr = torch.minimum(ratio * adv, clipped * adv)

                    ref_diff = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                    kl_k3 = torch.exp(ref_diff) - ref_diff - 1.0
                    grpo_loss = -(surr - cfg.beta_kl * kl_k3).mean()

                    accum_denom = max(1, cfg.grad_accum_steps)
                    (grpo_loss / accum_denom).backward()
                    step_loss += float(grpo_loss.detach().item())
                    accum_count += 1

                    if accum_count % cfg.grad_accum_steps == 0:
                        _project_grads_orthogonal()
                        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        _reproject_weights_orthogonal()
                        loss_history.append(step_loss / cfg.grad_accum_steps)
                        step_loss = 0.0

        if accum_count % cfg.grad_accum_steps != 0:
            rem = accum_count % cfg.grad_accum_steps
            _project_grads_orthogonal()
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            _reproject_weights_orthogonal()
            loss_history.append(step_loss / rem)
        _reproject_weights_orthogonal()
    finally:
        if emb_hook is not None:
            emb_hook.remove()
        model.train(was_training)

    model.eval()
    eval_mean_reward = 0.0
    if eval_rows:
        eval_scores: list[float] = []
        for erow in eval_rows:
            p_msgs = build_incident_rlvr_prompt(erow)
            if isinstance(erow.get("candidates"), Sequence) and not isinstance(
                erow.get("candidates"), (str, bytes)
            ):
                cands = [str(c) for c in erow["candidates"]][:1]
            elif rollout_fn is not None:
                cands = list(rollout_fn(model, tokenizer, erow, 1))
            else:
                cands = _default_rollout_group(
                    model,
                    tokenizer,
                    p_msgs,
                    group_size=1,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=0.0,
                    device=device,
                )
            if cands:
                eval_scores.append(float(scorer(erow, cands[0])))
        if eval_scores:
            eval_mean_reward = sum(eval_scores) / len(eval_scores)

    max_leak = compute_max_basis_releakage(model, basis_per_layer, target_layers)
    return {
        "loss_history": loss_history,
        "reward_history": reward_history,
        "mean_train_reward": (sum(reward_history) / len(reward_history)) if reward_history else 0.0,
        "eval_mean_reward": eval_mean_reward,
        "skipped_zero_variance_groups": skipped_zero_var,
        "max_basis_releakage": max_leak,
        "num_lora_modules": len(lora_modules),
        "target_layers": target_layers,
    }
