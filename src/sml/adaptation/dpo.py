"""Float32-master, zero-``trl`` subspace-safe 2D LoRA DPO trainer and PEFT bundle utilities.

This module implements a self-contained Direct Preference Optimization
(DPO) trainer for the agentic 2D LoRA targets (``o_proj`` / ``out_proj`` /
``down_proj``-family projections whose ``out_features == d_model``), with:

- Float32 master LoRA parameters on top of a frozen base model;
- Reference logprob caching with ``scaling = 0.0`` instead of a second model;
- Chunked float32 ``lm_head`` projection for memory-efficient sequence
  logprob computation;
- Per-step re-projection of ``lora_b`` onto the orthogonal complement of the
  Lancet basis directions (subspace safety / zero basis re-leakage);
- PEFT-compatible adapter bundle export and Stage-1 + Stage-2 fusion.

Top-level imports deliberately avoid ``duckdb``, ``sqlglot``, ``pyarrow``,
``trl`` and ``peft``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .lora import LoRALinear, _project_delta_orthogonal, _set_submodule

__all__ = [
    "AGENTIC_2D_TARGET_SUFFIXES",
    "AGENTIC_SWIGLU_GATE_UP_SUFFIXES",
    "DPOConfig",
    "compute_max_basis_releakage",
    "compute_sequence_logprobs_chunked",
    "fuse_stage1_and_stage2_peft_bundles",
    "load_lancet_basis_tensors",
    "resolve_agentic_2d_lora_targets",
    "save_agentic_peft_bundle",
    "tokenize_dpo_pair",
    "train_subspace_safe_dpo_lora",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class DPOConfig:
    """Hyperparameters for :func:`train_subspace_safe_dpo_lora`."""

    rank: int = 8
    alpha: float = 8.0
    lr: float = 5e-5
    weight_decay: float = 0.01
    beta: float = 0.10
    nll_weight: float = 0.05
    epochs: int = 1
    batch_size: int = 2
    grad_accum_steps: int = 4
    max_seq_len: int = 4096
    lm_head_chunk_size: int = 256
    max_grad_norm: float = 1.0
    seed: int = 42
    include_mlp_gate_up: bool = False


# ---------------------------------------------------------------------------
# Lancet basis loading
# ---------------------------------------------------------------------------

_LAYER_KEY_RE = re.compile(r"^layer_(\d+)$")


def load_lancet_basis_tensors(
    path_or_dir: str | Path,
    *,
    expected_d_model: int | None = None,
) -> dict[int, torch.Tensor]:
    """Load ``lancet_basis.safetensors`` into ``{layer_idx: float32 tensor}``.

    ``path_or_dir`` may be the file itself or a directory containing it. Keys
    must match ``^layer_(\\d+)$``. Each tensor is moved to CPU in contiguous
    float32 and validated: 2D, at least one row, finite, and (when given)
    ``shape[1] == expected_d_model``.
    """
    path = Path(path_or_dir)
    if path.is_dir():
        path = path / "lancet_basis.safetensors"
    raw = load_file(str(path))
    basis: dict[int, torch.Tensor] = {}
    for key, tensor in raw.items():
        match = _LAYER_KEY_RE.match(key)
        if match is None:
            continue
        t = tensor.to(device="cpu", dtype=torch.float32).contiguous()
        if t.ndim != 2:
            raise ValueError(f"basis tensor {key!r} must be 2D, got ndim={t.ndim}")
        if t.shape[0] < 1:
            raise ValueError(f"basis tensor {key!r} must have at least one row")
        if not bool(torch.isfinite(t).all()):
            raise ValueError(f"basis tensor {key!r} contains non-finite values")
        if expected_d_model is not None and t.shape[1] != expected_d_model:
            raise ValueError(
                f"basis tensor {key!r} has shape[1]={t.shape[1]}, expected {expected_d_model}"
            )
        basis[int(match.group(1))] = t
    return basis


# ---------------------------------------------------------------------------
# Agentic 2D LoRA target resolution
# ---------------------------------------------------------------------------

AGENTIC_2D_TARGET_SUFFIXES: frozenset[str] = frozenset(
    {
        "self_attn.o_proj.weight",
        "self_attn.o_proj.linear.weight",
        "attn.wo_ud.weight",
        "linear_attn.out_proj.weight",
        "self_attn.linear_attn.out_proj.weight",
        "gdn.out_proj.weight",
        "mlp.down_proj.weight",
        "mlp.shared_expert.down_proj.weight",
        "mlp.shared_experts.down_proj.weight",
    }
)

AGENTIC_SWIGLU_GATE_UP_SUFFIXES: frozenset[str] = frozenset(
    {
        "self_attn.o_proj.gate_proj.weight",
        "attn.gate_attn.weight",
        "self_attn.q_proj.linear.weight",
        "self_attn.k_proj.linear.weight",
        "self_attn.v_proj.linear.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_experts.gate_proj.weight",
        "mlp.shared_experts.up_proj.weight",
    }
)

_VLM_MARKERS = (
    "vision_tower",
    "visual",
    "audio_tower",
    "multi_modal_projector",
    "mm_projector",
    "mtp.",
)


def resolve_agentic_2d_lora_targets(
    model: nn.Module,
    *,
    num_hidden_layers: int,
    d_model: int,
    include_mlp_gate_up: bool = False,
) -> list[tuple[str, int, nn.Linear]]:
    """Find the agentic 2D LoRA targets of ``model``.

    Returns ``[(module_name, layer_idx, linear_module), ...]`` for every
    ``nn.Linear`` with ``out_features == d_model`` whose weight key matches one
    of :data:`AGENTIC_2D_TARGET_SUFFIXES` under a known layer prefix and whose
    layer index is inside ``[0, num_hidden_layers)``. When
    ``include_mlp_gate_up`` is set, SwiGLU ``gate_proj`` / ``up_proj`` leaves
    matching :data:`AGENTIC_SWIGLU_GATE_UP_SUFFIXES` are also returned when
    their ``in_features == d_model`` (they map ``d_model -> d_ff``). VLM vision
    / audio / projector / MTP subtrees are skipped.
    """
    from ..hub.validator import strip_layer_prefix

    targets: list[tuple[str, int, nn.Linear]] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(marker in name for marker in _VLM_MARKERS):
            continue
        split = strip_layer_prefix(f"{name}.weight")
        if split is None:
            continue
        layer_idx, suffix = split
        if not (0 <= layer_idx < num_hidden_layers):
            continue
        if module.weight.ndim != 2:
            continue
        if suffix in AGENTIC_2D_TARGET_SUFFIXES:
            if module.out_features != d_model:
                continue
        elif include_mlp_gate_up and suffix in AGENTIC_SWIGLU_GATE_UP_SUFFIXES:
            if module.in_features != d_model:
                continue
        else:
            continue
        targets.append((name, layer_idx, module))
    return targets


# ---------------------------------------------------------------------------
# Pair tokenization
# ---------------------------------------------------------------------------

_THINK_OPEN = "<think>"
_SENTINEL = "__TENET_SENTINEL__"


def _render_chat(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str:
    tmpl = getattr(tokenizer, "chat_template", None)
    eff_thinking = enable_thinking
    if isinstance(tmpl, str) and "<|channel>thought" in tmpl:
        # Gemma-4 uses `<|channel>thought\n<channel|>` when `enable_thinking=False`,
        # matching `llama-server` default `/v1/chat/completions` and allowing a single
        # clean `<think>...</think>` XML block in the assistant body without double CoT.
        eff_thinking = False
    if isinstance(tmpl, str) and "<|content_thinking|>" in tmpl:
        # Inkling-2 natively emits `<|content_thinking|>` CoT turns; requesting
        # `reasoning_effort="none"` keeps a single clean ` thinking...</think>` body.
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                reasoning_effort="none",
            )
        except TypeError:
            pass
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=eff_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def tokenize_dpo_pair(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    max_seq_len: int = 4096,
) -> dict[str, list[int]] | None:
    """Tokenize one chosen/rejected preference pair.

    The shared prompt is encoded exactly once so both branches share
    ``prompt_ids`` ($x_w == x_l$). Returns ``None`` when either branch has no
    supervised (label != ``-100``) tokens after truncation.
    """
    prompt_messages = row.get("prompt_messages")
    if prompt_messages is None:
        raw_prompt = row.get("prompt")
        if isinstance(raw_prompt, list) and raw_prompt:
            prompt_messages = list(raw_prompt)
        else:
            prompt_messages = [
                {"role": "user", "content": str(row.get("prompt_text") or raw_prompt or "")}
            ]
    chosen_raw = row.get("chosen_text") if row.get("chosen_text") is not None else row.get("chosen")
    rejected_raw = (
        row.get("rejected_text") if row.get("rejected_text") is not None else row.get("rejected")
    )
    if chosen_raw is None or rejected_raw is None:
        raise KeyError(
            "DPO row must define ('chosen_text', 'rejected_text') or ('chosen', 'rejected')"
        )
    chosen_text = str(chosen_raw)
    rejected_text = str(rejected_raw)

    if row.get("require_think") is not None:
        require_think = bool(row["require_think"])
    else:
        require_think = chosen_text.lstrip().startswith(_THINK_OPEN)

    has_template = callable(getattr(tokenizer, "apply_chat_template", None))
    if has_template:
        p_str = _render_chat(
            tokenizer, prompt_messages, add_generation_prompt=True, enable_thinking=require_think
        )
    else:  # pragma: no cover - tokenizer without chat template
        p_str = "".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}\n" for m in prompt_messages
        )
        p_str += "Assistant:"

    prompt_ids = _encode(tokenizer, p_str)

    if has_template:
        s_str = _render_chat(
            tokenizer,
            prompt_messages + [{"role": "assistant", "content": _SENTINEL}],
            add_generation_prompt=False,
            enable_thinking=require_think,
        )
        eos_suffix = s_str.split(_SENTINEL, 1)[1] if _SENTINEL in s_str else ""
        if not eos_suffix:
            eos_suffix = getattr(tokenizer, "eos_token", None) or "</s>"
    else:  # pragma: no cover
        eos_suffix = getattr(tokenizer, "eos_token", None) or "</s>"

    def _encode_branch(resp_text: str) -> list[int]:
        if (
            require_think
            and resp_text.lstrip().startswith(_THINK_OPEN)
            and "</think>" not in resp_text
        ):
            # Unclosed <think> runaway: bypass the chat template and omit the
            # eos suffix entirely.
            body = resp_text
            if p_str.rstrip().endswith(_THINK_OPEN):
                stripped = body.lstrip()
                if stripped.startswith(_THINK_OPEN):
                    body = stripped[len(_THINK_OPEN) :]
                    if p_str.endswith(_THINK_OPEN + "\n") and body.startswith("\n"):
                        body = body[1:]
            return _encode(tokenizer, body)
        if has_template:
            try:
                f_str = _render_chat(
                    tokenizer,
                    prompt_messages + [{"role": "assistant", "content": resp_text}],
                    add_generation_prompt=False,
                    enable_thinking=require_think,
                )
            except Exception:  # pragma: no cover - template failure fallback
                f_str = None
            if f_str is not None and f_str.startswith(p_str):
                suffix = f_str[len(p_str) :]
                if p_str.rstrip().endswith(_THINK_OPEN):
                    match = re.match(r"^\s*</think\s*>\s*<think>", suffix)
                    if match:
                        suffix = suffix[match.end() :]
                        if p_str.endswith("\n") and suffix.startswith("\n"):
                            suffix = suffix[1:]
                return _encode(tokenizer, suffix)
        return _encode(tokenizer, resp_text + eos_suffix)

    chosen_ids = _encode_branch(chosen_text)
    rejected_ids = _encode_branch(rejected_text)

    prompt_budget = max_seq_len - 128
    p_ids = prompt_ids
    if len(prompt_ids) > prompt_budget:
        p_ids = prompt_ids[-prompt_budget:]

    chosen_input_ids = (p_ids + chosen_ids)[:max_seq_len]
    chosen_labels = ([-100] * len(p_ids) + chosen_ids)[:max_seq_len]
    rejected_input_ids = (p_ids + rejected_ids)[:max_seq_len]
    rejected_labels = ([-100] * len(p_ids) + rejected_ids)[:max_seq_len]

    if sum(1 for y in chosen_labels[1:] if y != -100) == 0:
        return None
    if sum(1 for y in rejected_labels[1:] if y != -100) == 0:
        return None

    return {
        "chosen_input_ids": chosen_input_ids,
        "chosen_labels": chosen_labels,
        "rejected_input_ids": rejected_input_ids,
        "rejected_labels": rejected_labels,
    }


# ---------------------------------------------------------------------------
# Chunked sequence logprobs
# ---------------------------------------------------------------------------


def compute_sequence_logprobs_chunked(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sequence summed target-token log-probabilities, computed in float32 chunks.

    Returns ``(seq_logp_sum, token_count)``, each of shape ``(B,)``. When the
    model exposes a backbone body plus a callable ``lm_head``, only the hidden
    states are materialized and the vocabulary projection runs in
    ``chunk_size``-wide time slices under non-reentrant checkpointing (when
    gradients are enabled) with a float32 ``log_softmax``.
    """
    shift_labels = labels[:, 1:]
    body = getattr(model, "model", None) or getattr(model, "language_model", None)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        # VLM CausalLM wrappers (e.g. Mistral3 / Gemma) nest the text-model
        # backbone plus its own lm_head under ``language_model``.
        lm_wrapper = getattr(model, "language_model", None)
        inner_head = getattr(lm_wrapper, "lm_head", None)
        if (
            lm_wrapper is not None
            and callable(inner_head)
            and getattr(lm_wrapper, "model", None) is not None
        ):
            body = lm_wrapper.model
            lm_head = inner_head
    use_backbone = body is not None and callable(lm_head)

    def _call_forward(fn: Any, ids: torch.Tensor, mask: torch.Tensor | None) -> Any:
        if mask is None:
            try:
                return fn(ids, use_cache=False)
            except TypeError:
                return fn(ids)
        try:
            return fn(ids, attention_mask=mask, use_cache=False)
        except TypeError:
            try:
                return fn(ids, attention_mask=mask)
            except TypeError:
                return fn(ids)

    seq_sum: torch.Tensor | None = None
    token_count: torch.Tensor | None = None

    def _accumulate(tok_logp: torch.Tensor, valid: torch.Tensor) -> None:
        nonlocal seq_sum, token_count
        part_sum = (tok_logp * valid).sum(dim=-1)
        part_cnt = valid.sum(dim=-1)
        if seq_sum is None:
            seq_sum, token_count = part_sum, part_cnt
        else:
            seq_sum = seq_sum + part_sum
            token_count = token_count + part_cnt

    if use_backbone:
        cfg_obj = getattr(model, "config", None)
        text_cfg = getattr(cfg_obj, "text_config", None) or cfg_obj
        raw_cap = getattr(text_cfg, "final_logit_softcapping", None)
        softcap = float(raw_cap) if isinstance(raw_cap, (int, float)) and raw_cap > 0 else None

        out = _call_forward(body, input_ids, attention_mask)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        shift_hidden = hidden[:, :-1, :]
        total = shift_hidden.shape[1]

        def _chunk_gather_logp(h_c: torch.Tensor, lbl_c: torch.Tensor) -> torch.Tensor:
            lg = lm_head(h_c).float()
            if softcap is not None:
                lg = torch.tanh(lg / softcap) * softcap
            lp = F.log_softmax(lg, dim=-1)
            return lp.gather(-1, lbl_c.clamp_min(0).unsqueeze(-1)).squeeze(-1)

        for start in range(0, total, chunk_size):
            h_chunk = shift_hidden[:, start : start + chunk_size]
            lbl = shift_labels[:, start : start + chunk_size]
            if torch.is_grad_enabled():
                gathered = torch.utils.checkpoint.checkpoint(
                    _chunk_gather_logp, h_chunk, lbl, use_reentrant=False
                )
            else:
                gathered = _chunk_gather_logp(h_chunk, lbl)
            valid = lbl != -100
            _accumulate(gathered, valid)
    else:
        out = _call_forward(model, input_ids, attention_mask)
        logits = out.logits if hasattr(out, "logits") else out
        logits = logits[:, :-1, :]
        total = logits.shape[1]
        for start in range(0, total, chunk_size):
            lg_chunk = logits[:, start : start + chunk_size]
            lbl = shift_labels[:, start : start + chunk_size]
            logp = F.log_softmax(lg_chunk.float(), dim=-1)
            valid = lbl != -100
            gathered = logp.gather(-1, lbl.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            _accumulate(gathered, valid)

    assert seq_sum is not None and token_count is not None
    return seq_sum, token_count


# ---------------------------------------------------------------------------
# Basis re-leakage
# ---------------------------------------------------------------------------


def _orthonormal_columns(matrix: torch.Tensor) -> torch.Tensor:
    """Orthonormalize the columns of ``(d, k)`` ``matrix`` in float32."""
    q, _ = torch.linalg.qr(matrix.float())
    return q


def compute_max_basis_releakage(
    model: nn.Module,
    basis_per_layer: dict[int, torch.Tensor],
    target_layers: dict[str, int],
) -> float:
    """Max Frobenius norm of the forbidden-subspace component of every ``lora_b``.

    For each wrapped :class:`LoRALinear` whose layer index appears in
    ``basis_per_layer``, computes ``||U_l^T @ B_dpo||_F`` where ``U_l`` holds
    the orthonormalized basis directions of that layer. Returns ``0.0`` when
    no wrapped target overlaps the basis.
    """
    max_leak = 0.0
    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, LoRALinear):
                continue
            layer_idx = target_layers.get(name)
            if layer_idx is None or layer_idx not in basis_per_layer:
                continue
            basis = basis_per_layer[layer_idx].to(device=module.lora_b.device, dtype=torch.float32)
            if module.lora_b.shape[0] != basis.shape[1]:
                continue
            u = _orthonormal_columns(basis.t().contiguous())  # (d_out, k)
            leak = float((u.t() @ module.lora_b.float()).norm())
            max_leak = max(max_leak, leak)
    return max_leak


# ---------------------------------------------------------------------------
# Subspace-safe DPO trainer
# ---------------------------------------------------------------------------


def train_subspace_safe_dpo_lora(
    model: nn.Module,
    tokenizer: Any,
    train_rows: Sequence[dict[str, Any]],
    basis_per_layer: dict[int, torch.Tensor],
    *,
    eval_rows: Sequence[dict[str, Any]] | None = None,
    config: DPOConfig | None = None,
    num_hidden_layers: int | None = None,
    d_model: int | None = None,
) -> dict[str, Any]:
    """Train a subspace-safe 2D LoRA via DPO, with per-step re-projection.

    Freezes the base model, wraps the agentic 2D targets in float32
    :class:`LoRALinear` modules, computes reference logprobs with a zeroed
    ``scaling`` instead of a reference model, and runs DPO while projecting
    every ``lora_b`` back onto the orthogonal complement of the Lancet
    basis after each optimizer step.
    """
    cfg = config or DPOConfig()
    torch.manual_seed(cfg.seed)

    # --- Infer model geometry -------------------------------------------------
    if num_hidden_layers is None or d_model is None:
        cfg_obj = getattr(model, "config", None)
        text_cfg = getattr(cfg_obj, "text_config", None) if cfg_obj is not None else None
        source = text_cfg if text_cfg is not None else cfg_obj
        if num_hidden_layers is None:
            num_hidden_layers = int(getattr(source, "num_hidden_layers", 0) or 0)
        if d_model is None:
            d_model = int(getattr(source, "hidden_size", 0) or 0)

    device = next(model.parameters()).device

    # --- Freeze everything upfront ---------------------------------------------
    for p in model.parameters():
        if p.dtype.is_floating_point and p.dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            p.requires_grad_(False)

    # --- Resolve and wrap targets -----------------------------------------------
    targets = resolve_agentic_2d_lora_targets(
        model,
        num_hidden_layers=num_hidden_layers,
        d_model=d_model,
        include_mlp_gate_up=cfg.include_mlp_gate_up,
    )
    if not targets:
        raise ValueError("no agentic 2D LoRA targets resolved on the model")

    lora_modules: list[tuple[str, LoRALinear, int]] = []
    for name, layer_idx, mod in targets:
        wrapped = LoRALinear(
            mod, rank=cfg.rank, alpha=cfg.alpha, dropout=0.0, lora_dtype=torch.float32
        )
        _set_submodule(model, name, wrapped)
        lora_modules.append((name, wrapped, layer_idx))
    target_layers: dict[str, int] = {name: layer_idx for name, layer_idx, _ in targets}

    # --- Tokenize --------------------------------------------------------------
    train_items = [
        t
        for r in train_rows
        if (t := tokenize_dpo_pair(tokenizer, r, max_seq_len=cfg.max_seq_len)) is not None
    ]
    if not train_items:
        raise ValueError("no trainable rows survived tokenization")
    eval_items = []
    if eval_rows:
        eval_items = [
            t
            for r in eval_rows
            if (t := tokenize_dpo_pair(tokenizer, r, max_seq_len=cfg.max_seq_len)) is not None
        ]

    # --- use_cache off before any forward passes --------------------------------
    model_config = getattr(model, "config", None)
    if model_config is not None:
        model_config.use_cache = False
        text_cfg = getattr(model_config, "text_config", None)
        if text_cfg is not None:
            text_cfg.use_cache = False
        lm_module = getattr(model, "language_model", None)
        lm_cfg = getattr(lm_module, "config", None)
        if lm_cfg is not None:
            lm_cfg.use_cache = False

    # --- Padding helper --------------------------------------------------------
    pad_token_id = int(
        getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", None) or 0
    )

    def _pad_seqs(seqs: list[list[int]], pad_val: int) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(s) for s in seqs)
        batch = torch.full((len(seqs), max_len), pad_val, dtype=torch.long)
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            batch[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn_mask[i, : len(s)] = 1
        return batch.to(device), attn_mask.to(device)

    def _batch_pair_logprobs(
        items: list[dict[str, list[int]]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_ids, c_mask = _pad_seqs([it["chosen_input_ids"] for it in items], pad_token_id)
        c_lbl, _ = _pad_seqs([it["chosen_labels"] for it in items], -100)
        r_ids, r_mask = _pad_seqs([it["rejected_input_ids"] for it in items], pad_token_id)
        r_lbl, _ = _pad_seqs([it["rejected_labels"] for it in items], -100)
        cw_sum, cw_cnt = compute_sequence_logprobs_chunked(
            model,
            c_ids,
            c_lbl,
            attention_mask=c_mask,
            chunk_size=cfg.lm_head_chunk_size,
        )
        cl_sum, _ = compute_sequence_logprobs_chunked(
            model,
            r_ids,
            r_lbl,
            attention_mask=r_mask,
            chunk_size=cfg.lm_head_chunk_size,
        )
        return cw_sum, cl_sum, cw_cnt

    # --- Pass 1: reference logprobs with scaling = 0.0 -------------------------
    # (use_cache was disabled above, before this prepass, so neither Pass 1 nor
    # Eval allocates KV / GatedDeltaNet caches.)
    saved_scales: list[tuple[LoRALinear, float]] = []

    def _zero_scaling() -> None:
        for _, m, _ in lora_modules:
            saved_scales.append((m, m.alpha / max(1, m.rank)))
            m.scaling = 0.0

    def _restore_scaling() -> None:
        for m, s in saved_scales:
            m.scaling = s
        saved_scales.clear()

    ref_logprobs: list[tuple[float, float]] = [(0.0, 0.0)] * len(train_items)
    eval_ref: list[tuple[float, float]] = [(0.0, 0.0)] * len(eval_items)
    ref_batch_size = max(1, cfg.batch_size * 4)
    print(
        f"[dpo] Pass 1 reference prepass: {len(train_items)} train + {len(eval_items)} eval "
        f"(ref_batch={ref_batch_size})",
        flush=True,
    )
    try:
        _zero_scaling()
        model.eval()
        with torch.inference_mode():
            sorted_train = sorted(
                range(len(train_items)),
                key=lambda i: max(
                    len(train_items[i]["chosen_input_ids"]),
                    len(train_items[i]["rejected_input_ids"]),
                ),
                reverse=True,
            )
            for b_idx, start in enumerate(range(0, len(sorted_train), ref_batch_size)):
                idxs = sorted_train[start : start + ref_batch_size]
                cw, cl, _ = _batch_pair_logprobs([train_items[i] for i in idxs])
                for pos, orig_idx in enumerate(idxs):
                    ref_logprobs[orig_idx] = (float(cw[pos].item()), float(cl[pos].item()))
                if (b_idx + 1) % 32 == 0 or start + ref_batch_size >= len(sorted_train):
                    done_n = min(start + ref_batch_size, len(sorted_train))
                    print(f"[dpo] Pass 1 train {done_n}/{len(sorted_train)}", flush=True)

            sorted_eval = sorted(
                range(len(eval_items)),
                key=lambda i: max(
                    len(eval_items[i]["chosen_input_ids"]),
                    len(eval_items[i]["rejected_input_ids"]),
                ),
                reverse=True,
            )
            for start in range(0, len(sorted_eval), ref_batch_size):
                idxs = sorted_eval[start : start + ref_batch_size]
                cw, cl, _ = _batch_pair_logprobs([eval_items[i] for i in idxs])
                for pos, orig_idx in enumerate(idxs):
                    eval_ref[orig_idx] = (float(cw[pos].item()), float(cl[pos].item()))
    finally:
        _restore_scaling()

    # --- Pass 2: gradient checkpointing setup ----------------------------------
    # CRITICAL: Hugging Face GradientCheckpointingLayer only checkpoints when
    # ``self.gradient_checkpointing and self.training`` is True; from_pretrained()
    # defaults to eval() mode, which otherwise retains full uncheckpointed GDN
    # chunk states across all layers (~135 GiB OOM at seq_len=4096).
    was_training = model.training
    emb_hook = None
    try:
        model.train()
        if callable(getattr(model, "enable_input_require_grads", None)):
            model.enable_input_require_grads()
        elif callable(getattr(model, "get_input_embeddings", None)):
            emb = model.get_input_embeddings()
            if emb is not None and isinstance(emb, nn.Module):

                def _emb_hook(_module: nn.Module, _inp: Any, out: Any) -> None:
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

        # --- Training loop -----------------------------------------------------
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        optimizer.zero_grad(set_to_none=True)

        def _reproject_all() -> None:
            with torch.no_grad():
                for _, m, layer_idx in lora_modules:
                    if (
                        layer_idx in basis_per_layer
                        and m.lora_b.shape[0] == basis_per_layer[layer_idx].shape[1]
                    ):
                        m.lora_b.data.copy_(
                            _project_delta_orthogonal(m.lora_b.data, basis_per_layer[layer_idx])
                        )

        loss_history: list[float] = []
        step_loss = 0.0
        accum_count = 0

        order = list(range(len(train_items)))
        for _epoch in range(cfg.epochs):
            for batch_start in range(0, len(order), cfg.batch_size):
                batch_idx = order[batch_start : batch_start + cfg.batch_size]
                seq_list = [train_items[i] for i in batch_idx]
                pi_cw, pi_cl, cw_cnt = _batch_pair_logprobs(seq_list)
                ref_cw_t = torch.tensor(
                    [ref_logprobs[i][0] for i in batch_idx], device=device, dtype=torch.float32
                )
                ref_cl_t = torch.tensor(
                    [ref_logprobs[i][1] for i in batch_idx], device=device, dtype=torch.float32
                )
                margins = cfg.beta * ((pi_cw - ref_cw_t) - (pi_cl - ref_cl_t))
                dpo_loss = -F.logsigmoid(margins).mean()
                nll_loss = -(pi_cw / cw_cnt.float().clamp_min(1.0)).mean()
                raw_batch_loss = dpo_loss + cfg.nll_weight * nll_loss

                accum_denom = max(1, cfg.grad_accum_steps)
                loss = raw_batch_loss / accum_denom
                loss.backward()
                step_loss += float(raw_batch_loss.detach().item())
                accum_count += 1

                if accum_count % cfg.grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    _reproject_all()
                    loss_history.append(step_loss / cfg.grad_accum_steps)
                    step_loss = 0.0
                    if len(loss_history) == 1 or len(loss_history) % 20 == 0:
                        print(
                            f"[dpo] epoch {_epoch + 1}/{cfg.epochs} step {len(loss_history)} "
                            f"loss={loss_history[-1]:.4f}",
                            flush=True,
                        )

        if accum_count % cfg.grad_accum_steps != 0:
            rem = accum_count % cfg.grad_accum_steps
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            _reproject_all()
            loss_history.append(step_loss / rem)
        _reproject_all()
    finally:
        if emb_hook is not None:
            emb_hook.remove()
        model.train(was_training)

    # --- Evaluation ------------------------------------------------------------
    model.eval()

    def _reward_accuracy(
        items: list[dict[str, list[int]]], refs: list[tuple[float, float]]
    ) -> float:
        if not items:
            return 0.0
        correct = 0
        sorted_idxs = sorted(
            range(len(items)),
            key=lambda i: max(
                len(items[i]["chosen_input_ids"]),
                len(items[i]["rejected_input_ids"]),
            ),
            reverse=True,
        )
        with torch.inference_mode():
            for start in range(0, len(sorted_idxs), ref_batch_size):
                idxs = sorted_idxs[start : start + ref_batch_size]
                pi_cw, pi_cl, _ = _batch_pair_logprobs([items[i] for i in idxs])
                for pos, orig_idx in enumerate(idxs):
                    ref_cw, ref_cl = refs[orig_idx]
                    margin_c = cfg.beta * (
                        (float(pi_cw[pos].item()) - ref_cw) - (float(pi_cl[pos].item()) - ref_cl)
                    )
                    if margin_c > 0.0:
                        correct += 1
        return correct / len(items)

    train_eval_slice = min(len(train_items), 512)
    train_reward_accuracy = _reward_accuracy(
        train_items[:train_eval_slice], ref_logprobs[:train_eval_slice]
    )
    eval_reward_accuracy = (
        _reward_accuracy(eval_items, eval_ref) if eval_items else train_reward_accuracy
    )

    max_releakage = compute_max_basis_releakage(model, basis_per_layer, target_layers)
    assert max_releakage < 1e-5, f"basis re-leakage too high: {max_releakage}"

    initial_loss = loss_history[0] if loss_history else 0.0
    final_loss = loss_history[-1] if loss_history else 0.0

    return {
        "loss_history": loss_history,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "train_reward_accuracy": train_reward_accuracy,
        "eval_reward_accuracy": eval_reward_accuracy,
        "max_basis_releakage": max_releakage,
        "num_wrapped_modules": len(lora_modules),
        "target_layers": target_layers,
    }


# ---------------------------------------------------------------------------
# PEFT bundle utilities
# ---------------------------------------------------------------------------

_PEFT_PREFIX = "base_model.model."


def _normalize_peft_key(module_name: str) -> str:
    """Normalize a module path into the canonical PEFT key format."""
    name = module_name
    if name.startswith(_PEFT_PREFIX):
        name = name[len(_PEFT_PREFIX) :]
    if name.startswith("layers."):
        # Bare decoder-layer paths sit under the text backbone: add the prefix.
        # But NEVER touch ``language_model.layers.*`` — on VLM architectures the
        # top-level module already owns ``self.language_model.layers.*`` directly,
        # and prepending "model." yields a path absent from named_modules().
        name = "model." + name
    return name


def save_agentic_peft_bundle(
    model: nn.Module,
    out_dir: str | Path,
    *,
    base_model: str,
    rank: int = 8,
    alpha: float = 8.0,
) -> dict[str, Any]:
    """Export every :class:`LoRALinear` in ``model`` as a PEFT-compatible bundle."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    norm_mods: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, LoRALinear):
            continue
        norm_mod = _normalize_peft_key(name)
        a = module.lora_a.detach().to(device="cpu", dtype=torch.float32).contiguous()
        b = module.lora_b.detach().to(device="cpu", dtype=torch.float32).contiguous()
        tensors[f"{_PEFT_PREFIX}{norm_mod}.lora_A.weight"] = a
        tensors[f"{_PEFT_PREFIX}{norm_mod}.lora_B.weight"] = b
        norm_mods.append(norm_mod)

    weights_path = out_path / "adapter_model.safetensors"
    save_file(tensors, str(weights_path))

    alpha_val: int | float = int(alpha) if float(alpha).is_integer() else float(alpha)
    adapter_config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "inference_mode": True,
        "r": int(rank),
        "lora_alpha": alpha_val,
        "lora_dropout": 0.0,
        "bias": "none",
        "use_rslora": False,
        "target_modules": sorted(set(norm_mods)),
    }
    config_path = out_path / "adapter_config.json"
    config_path.write_text(json.dumps(adapter_config, indent=2), encoding="utf-8")

    return {
        "out_dir": str(out_path),
        "adapter_model_path": str(weights_path),
        "adapter_config_path": str(config_path),
        "target_modules": sorted(set(norm_mods)),
        "num_lora_modules": len(norm_mods),
        "rank": int(rank),
        "alpha": alpha_val,
    }


def _load_peft_bundle(
    bundle_dir: str | Path,
) -> tuple[dict[str, Any], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Load an adapter config plus ``{norm_mod: (A, B)}`` float32 pairs."""
    root = Path(bundle_dir)
    cfg = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    raw = load_file(str(root / "adapter_model.safetensors"))

    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for key, tensor in raw.items():
        if ".lora_A.weight" in key:
            norm_mod = _normalize_peft_key(key.split(".lora_A.weight")[0])
            a_map[norm_mod] = tensor.to(torch.float32)
        elif ".lora_B.weight" in key:
            norm_mod = _normalize_peft_key(key.split(".lora_B.weight")[0])
            b_map[norm_mod] = tensor.to(torch.float32)

    pairs = {
        norm_mod: (a_map[norm_mod], b_map[norm_mod]) for norm_mod in a_map if norm_mod in b_map
    }
    return cfg, pairs


def fuse_stage1_and_stage2_peft_bundles(
    stage1_dir: str | Path,
    stage2_dir: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Fuse a Stage-1 (surgery) and Stage-2 (DPO) adapter into one bundle.

    Both adapters are concatenated in rank space: ``A = [A1; A2]`` and
    ``B = [B1, B2]`` so the fused scaling of ``1 / (r1 + r2)`` reproduces the
    sum of both scaled deltas. 3D ``ParamWrapper`` (expert) targets from
    Stage 1 are zero-padded along the rank axis.
    """
    s1_cfg, s1_pairs = _load_peft_bundle(stage1_dir)
    s2_cfg, s2_pairs = _load_peft_bundle(stage2_dir)

    for label, cfg in (("stage1", s1_cfg), ("stage2", s2_cfg)):
        if cfg.get("rank_pattern"):
            raise ValueError(f"{label} adapter uses a non-empty rank_pattern")
        if cfg.get("alpha_pattern"):
            raise ValueError(f"{label} adapter uses a non-empty alpha_pattern")

    r_surg = int(s1_cfg["r"])
    r_dpo = int(s2_cfg["r"])
    r_total = r_surg + r_dpo

    s_surg = float(s1_cfg.get("lora_alpha", r_surg)) / (
        math.sqrt(r_surg) if s1_cfg.get("use_rslora") else r_surg
    )
    s_dpo = float(s2_cfg.get("lora_alpha", r_dpo)) / (
        math.sqrt(r_dpo) if s2_cfg.get("use_rslora") else r_dpo
    )

    s1_scaled = {
        mod: (a.to(torch.float32), b.to(torch.float32) * s_surg) for mod, (a, b) in s1_pairs.items()
    }
    s2_scaled = {
        mod: (a.to(torch.float32), b.to(torch.float32) * s_dpo) for mod, (a, b) in s2_pairs.items()
    }

    param_prefixes: set[str] = set()
    for tp in s1_cfg.get("target_parameters") or []:
        tp_str = _normalize_peft_key(str(tp).removesuffix(".weight"))
        if tp_str:
            param_prefixes.add(tp_str)
            param_prefixes.add(f"{tp_str}.base_layer")
        base_pfx = str(tp).rpartition(".")[0]
        if not base_pfx:
            continue
        norm_base = _normalize_peft_key(base_pfx)
        param_prefixes.add(norm_base)
        param_prefixes.add(f"{norm_base}.base_layer")

    def _is_param_wrapper(norm_mod: str) -> bool:
        return any(norm_mod == pfx or norm_mod.endswith(f".{pfx}") for pfx in param_prefixes)

    fused: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    all_mods = set(s1_scaled) | set(s2_scaled)

    for norm_mod in sorted(all_mods):
        a1, b1 = s1_scaled.get(norm_mod, (None, None))
        a2, b2 = s2_scaled.get(norm_mod, (None, None))

        if a1 is not None and _is_param_wrapper(norm_mod):
            e = a1.shape[0] // r_surg
            assert b1.shape[1] == r_surg * e, (
                f"{norm_mod}: B columns {b1.shape[1]} != r_surg*E {r_surg * e}"
            )
            a = F.pad(a1.reshape(e, r_surg, -1), (0, 0, 0, r_dpo)).reshape(e * r_total, -1)
            b = F.pad(b1.reshape(-1, r_surg, e), (0, 0, 0, r_dpo)).reshape(-1, r_total * e)
            fused[norm_mod] = (a.contiguous(), b.contiguous())
            continue

        if a1 is not None and a2 is not None:
            a = torch.cat([a1, a2], dim=0)
            b = torch.cat([b1, b2], dim=1)
        elif a1 is not None:
            a = F.pad(a1, (0, 0, 0, r_dpo))
            b = F.pad(b1, (0, r_dpo))
        else:
            assert a2 is not None and b2 is not None
            a = F.pad(a2, (0, 0, 0, r_surg))
            b = F.pad(b2, (0, r_surg))

        fused[norm_mod] = (a.contiguous(), b.contiguous())

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    for norm_mod, (a, b) in fused.items():
        tensors[f"{_PEFT_PREFIX}{norm_mod}.lora_A.weight"] = a.to(torch.float32)
        tensors[f"{_PEFT_PREFIX}{norm_mod}.lora_B.weight"] = b.to(torch.float32)

    weights_path = out_path / "adapter_model.safetensors"
    save_file(tensors, str(weights_path))

    target_modules = sorted(
        set(_normalize_peft_key(m) for m in (s1_cfg.get("target_modules") or []))
        | set(_normalize_peft_key(m) for m in (s2_cfg.get("target_modules") or []))
    )

    adapter_config: dict[str, Any] = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": s1_cfg.get("base_model_name_or_path")
        or s2_cfg.get("base_model_name_or_path"),
        "inference_mode": True,
        "r": int(r_total),
        "lora_alpha": int(r_total),
        "lora_dropout": 0.0,
        "bias": "none",
        "use_rslora": False,
        "target_modules": target_modules,
    }
    if s1_cfg.get("target_parameters"):
        adapter_config["target_parameters"] = list(s1_cfg["target_parameters"])

    config_path = out_path / "adapter_config.json"
    config_path.write_text(json.dumps(adapter_config, indent=2), encoding="utf-8")

    return {
        "out_dir": str(out_path),
        "adapter_model_path": str(weights_path),
        "adapter_config_path": str(config_path),
        "rank": int(r_total),
        "stage1_rank": r_surg,
        "stage2_rank": r_dpo,
        "num_fused_modules": len(fused),
        "target_modules": target_modules,
    }
