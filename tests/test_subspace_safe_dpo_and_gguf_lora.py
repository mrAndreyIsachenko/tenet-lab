"""MR-2 contract tests: subspace-safe DPO, PEFT fusion, GGUF LoRA export."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sml.adaptation.dpo import (  # noqa: E402
    DPOConfig,
    compute_sequence_logprobs_chunked,
    fuse_stage1_and_stage2_peft_bundles,
    load_lancet_basis_tensors,
    resolve_agentic_2d_lora_targets,
    save_agentic_peft_bundle,
    tokenize_dpo_pair,
    train_subspace_safe_dpo_lora,
)
from sml.adaptation.lora import LoRALinear, _project_delta_orthogonal  # noqa: E402


def test_lora_master_weights_uint8_guard_and_projection() -> None:
    torch.manual_seed(0)
    base = nn.Linear(8, 6, bias=False).to(torch.bfloat16)
    lora = LoRALinear(base, rank=4, alpha=4.0, dropout=0.0, lora_dtype=torch.float32)
    assert (lora.lora_a.dtype, lora.lora_b.dtype) == (torch.float32, torch.float32)
    assert lora.base_layer.weight.dtype == torch.bfloat16
    assert lora.base_layer.weight.requires_grad is False
    x = torch.randn(3, 8, dtype=torch.bfloat16)
    with torch.no_grad():
        lora.scaling = 0.0
        assert torch.equal(lora(x).float(), lora.base_layer(x).float())
    raw = nn.Linear(4, 3, bias=False)
    raw.weight = nn.Parameter(torch.zeros(3, 4, dtype=torch.uint8), requires_grad=False)
    guarded = LoRALinear(raw, rank=2, alpha=2.0, dropout=0.0)
    assert guarded.base_layer.weight.dtype == torch.uint8
    assert guarded.lora_a.dtype == torch.float32
    delta = torch.randn(16, 3, dtype=torch.bfloat16)
    dirs = torch.randn(2, 16, dtype=torch.float64)
    out = _project_delta_orthogonal(delta, dirs)
    assert out.dtype == torch.bfloat16 and out.device == delta.device
    assert float((dirs.float() @ out.float()).abs().max()) < 5e-2


def test_load_lancet_basis_standalone_directory(tmp_path: Path) -> None:
    save_file(
        {f"layer_{i}": torch.randn(3, 8) for i in (0, 2)},
        str(tmp_path / "lancet_basis.safetensors"),
    )
    loaded = load_lancet_basis_tensors(tmp_path, expected_d_model=8)
    assert sorted(loaded) == [0, 2]
    assert all(t.dtype == torch.float32 for t in loaded.values())
    with pytest.raises(ValueError):
        load_lancet_basis_tensors(tmp_path, expected_d_model=16)


def _toy_layer(d_model: int) -> nn.Module:
    layer = nn.Module()
    for path in (
        "self_attn.q_proj",
        "self_attn.o_proj",
        "linear_attn.out_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "mlp.shared_expert.down_proj",
    ):
        parent = layer
        for part in path.split(".")[:-1]:
            if not hasattr(parent, part):
                setattr(parent, part, nn.Module())
            parent = getattr(parent, part)
        setattr(parent, path.split(".")[-1], nn.Linear(d_model, d_model, bias=False))
    return layer


def _toy_layer_ff(d_model: int, d_ff: int, *, include_shared_expert: bool = True) -> nn.Module:
    """SwiGLU layer whose ``gate``/``up`` map ``d_model -> d_ff`` and ``down`` maps back."""
    layer = nn.Module()
    specs = [
        ("self_attn.q_proj", d_model, d_model),
        ("self_attn.o_proj", d_model, d_model),
        ("linear_attn.out_proj", d_model, d_model),
        ("mlp.gate_proj", d_model, d_ff),
        ("mlp.up_proj", d_model, d_ff),
        ("mlp.down_proj", d_ff, d_model),
    ]
    if include_shared_expert:
        specs += [
            ("mlp.shared_expert.gate_proj", d_model, d_ff),
            ("mlp.shared_expert.up_proj", d_model, d_ff),
            ("mlp.shared_expert.down_proj", d_ff, d_model),
        ]
    for path, in_features, out_features in specs:
        parent = layer
        for part in path.split(".")[:-1]:
            if not hasattr(parent, part):
                setattr(parent, part, nn.Module())
            parent = getattr(parent, part)
        setattr(parent, path.split(".")[-1], nn.Linear(in_features, out_features, bias=False))
    return layer


def test_resolve_agentic_2d_targets_swiglu_gate_up_keeps_d_ff() -> None:
    d_model, d_ff, num_layers = 16, 48, 2
    lm = nn.Module()
    lm.layers = nn.ModuleList([_toy_layer_ff(d_model, d_ff) for _ in range(num_layers + 1)])
    root, model = nn.Module(), nn.Module()
    root.language_model = lm
    model.model = root

    base_suffixes = (
        "self_attn.o_proj",
        "linear_attn.out_proj",
        "mlp.down_proj",
        "mlp.shared_expert.down_proj",
    )
    base_targets = resolve_agentic_2d_lora_targets(
        model, num_hidden_layers=num_layers, d_model=d_model, include_mlp_gate_up=False
    )
    expected_base = sorted(
        f"model.language_model.layers.{i}.{s}" for i in range(num_layers) for s in base_suffixes
    )
    assert sorted(name for name, _, _ in base_targets) == expected_base

    gate_up_suffixes = (
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
    )
    expanded = resolve_agentic_2d_lora_targets(
        model, num_hidden_layers=num_layers, d_model=d_model, include_mlp_gate_up=True
    )
    expected_expanded = sorted(
        f"model.language_model.layers.{i}.{s}"
        for i in range(num_layers)
        for s in base_suffixes + gate_up_suffixes
    )
    assert sorted(name for name, _, _ in expanded) == expected_expanded

    by_name = {name: module for name, _, module in expanded}
    prefix = "model.language_model.layers.0"
    assert by_name[f"{prefix}.mlp.gate_proj"].out_features == d_ff
    assert by_name[f"{prefix}.mlp.up_proj"].out_features == d_ff
    assert by_name[f"{prefix}.mlp.down_proj"].in_features == d_ff
    assert by_name[f"{prefix}.mlp.down_proj"].out_features == d_model
    assert by_name[f"{prefix}.mlp.shared_expert.gate_proj"].out_features == d_ff


def test_resolve_agentic_2d_targets_filters_vlm_mtp_and_bounds() -> None:
    d_model, num_layers = 16, 2
    lm = nn.Module()
    lm.layers = nn.ModuleList([_toy_layer(d_model) for _ in range(num_layers + 1)])
    lm.vision_tower, lm.mtp = nn.Module(), nn.Module()
    lm.vision_tower.o_proj = nn.Linear(d_model, d_model, bias=False)
    lm.mtp.o_proj = nn.Linear(d_model, d_model, bias=False)
    root, model = nn.Module(), nn.Module()
    root.language_model = lm
    model.model = root
    targets = resolve_agentic_2d_lora_targets(model, num_hidden_layers=num_layers, d_model=d_model)
    suffixes = (
        "self_attn.o_proj",
        "linear_attn.out_proj",
        "mlp.down_proj",
        "mlp.shared_expert.down_proj",
    )
    expected = sorted(
        f"model.language_model.layers.{i}.{s}" for i in range(num_layers) for s in suffixes
    )
    assert sorted(name for name, _, _ in targets) == expected
    assert all(0 <= idx < num_layers for _, idx, _ in targets)


class _ToyTokenizer:
    eos_token = "</s>"

    def _render(self, messages, add_generation_prompt, enable_thinking):
        parts = ["<s>"]
        for message in messages:
            content = message["content"]
            if message["role"] == "assistant" and enable_thinking and not add_generation_prompt:
                body = content[len("<think>") :] if content.startswith("<think>") else content
                parts.append("<|assistant|><think>\n" + body)
            else:
                parts.append(f"<|{message['role']}|>{content}")
            parts.append("<|end|>")
        if add_generation_prompt:
            parts.append("<|assistant|>" + ("<think>\n" if enable_thinking else ""))
        return "".join(parts)

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    ):
        return self._render(messages, add_generation_prompt, enable_thinking)

    def encode(self, text, add_special_tokens=False):
        return [3 + ord(char) % 53 for char in text]


def test_tokenize_dpo_pair_shared_prompt_and_think_boundary() -> None:
    tokenizer = _ToyTokenizer()
    messages = [{"role": "user", "content": "hi"}]
    item = tokenize_dpo_pair(
        tokenizer,
        {
            "prompt_messages": messages,
            "chosen_text": "<think></think>Answer 42",
            "rejected_text": "<think>\nstill going",
            "require_think": True,
        },
        max_seq_len=256,
    )
    assert item is not None
    prompt = tokenizer._render(messages, True, True)
    p_ids = tokenizer.encode(prompt)
    n = len(p_ids)
    assert item["chosen_input_ids"][:n] == p_ids == item["rejected_input_ids"][:n]
    assert set(item["chosen_labels"][:n]) == {-100}
    suffix = tokenizer._render(
        messages + [{"role": "assistant", "content": "<think></think>Answer 42"}], False, True
    )[len(prompt) :]
    assert item["chosen_input_ids"][n:] == tokenizer.encode(suffix)
    assert item["rejected_input_ids"][n:] == tokenizer.encode("still going")
    assert item["rejected_input_ids"][n:] != tokenizer.encode("still going<|end|>")


class _ToyBody(nn.Module):
    def __init__(self, vocab: int, d_model: int, num_layers: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_toy_layer(d_model) for _ in range(num_layers)])

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = hidden + layer.self_attn.o_proj(hidden) + layer.mlp.down_proj(hidden)
        return SimpleNamespace(last_hidden_state=hidden)


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 16, num_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=num_layers, hidden_size=d_model, use_cache=True, text_config=None
        )
        self.model = _ToyBody(vocab, d_model, num_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.to(torch.bfloat16)

    def get_input_embeddings(self):
        return self.model.embed

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.gc = gradient_checkpointing_kwargs

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids).last_hidden_state))


def test_subspace_safe_dpo_training_and_adapter_releakage(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _ToyLM()
    tokenizer = _ToyTokenizer()
    rows = [
        {
            "prompt_messages": [{"role": "user", "content": "q"}],
            "chosen_text": "zz",
            "rejected_text": "aa",
            "require_think": False,
        }
    ]
    item = tokenize_dpo_pair(tokenizer, rows[0], max_seq_len=64)
    ids = torch.tensor([item["chosen_input_ids"]])
    lbl = torch.tensor([item["chosen_labels"]])
    with torch.inference_mode():
        raw_sum, _ = compute_sequence_logprobs_chunked(model, ids, lbl, chunk_size=16)
    basis = {i: torch.randn(2, 16, dtype=torch.float32) for i in (0, 1)}
    targets = resolve_agentic_2d_lora_targets(model, num_hidden_layers=2, d_model=16)
    for name, _, mod in targets:
        wrapped = LoRALinear(mod, rank=4, alpha=4.0, dropout=0.0, lora_dtype=torch.float32)
        wrapped.scaling = 0.0
        parent = model.get_submodule(name.rpartition(".")[0])
        setattr(parent, name.rpartition(".")[2], wrapped)
    with torch.inference_mode():
        zero_sum, _ = compute_sequence_logprobs_chunked(model, ids, lbl, chunk_size=16)
    assert torch.allclose(raw_sum, zero_sum, atol=1e-4)
    for name, _, mod in targets:
        parent = model.get_submodule(name.rpartition(".")[0])
        setattr(parent, name.rpartition(".")[2], mod)

    with torch.inference_mode():
        ref_cw, _ = compute_sequence_logprobs_chunked(
            model,
            torch.tensor([item["chosen_input_ids"]]),
            torch.tensor([item["chosen_labels"]]),
            chunk_size=16,
        )
        ref_cl, _ = compute_sequence_logprobs_chunked(
            model,
            torch.tensor([item["rejected_input_ids"]]),
            torch.tensor([item["rejected_labels"]]),
            chunk_size=16,
        )

    result = train_subspace_safe_dpo_lora(
        model,
        tokenizer,
        rows,
        basis,
        config=DPOConfig(
            rank=4,
            alpha=4.0,
            lr=5e-2,
            epochs=4,
            batch_size=1,
            grad_accum_steps=1,
            max_seq_len=64,
            beta=0.1,
            lm_head_chunk_size=16,
            seed=0,
        ),
        num_hidden_layers=2,
        d_model=16,
    )
    assert result["loss_history"][-1] < result["loss_history"][0]
    assert result["train_reward_accuracy"] == 1.0
    with torch.inference_mode():
        pi_cw, _ = compute_sequence_logprobs_chunked(
            model,
            torch.tensor([item["chosen_input_ids"]]),
            torch.tensor([item["chosen_labels"]]),
            chunk_size=16,
        )
        pi_cl, _ = compute_sequence_logprobs_chunked(
            model,
            torch.tensor([item["rejected_input_ids"]]),
            torch.tensor([item["rejected_labels"]]),
            chunk_size=16,
        )
    assert float((pi_cw[0] - ref_cw[0]) - (pi_cl[0] - ref_cl[0])) > 0.0
    bundle = save_agentic_peft_bundle(model, tmp_path, base_model="toy", rank=4, alpha=4.0)
    saved = load_file(bundle["adapter_model_path"])
    for norm_mod, layer_idx in result["target_layers"].items():
        u = torch.linalg.qr(basis[layer_idx].t().contiguous()).Q
        b = saved[f"base_model.model.{norm_mod}.lora_B.weight"]
        assert float((u.t() @ b).norm()) < 1e-5
        a = saved[f"base_model.model.{norm_mod}.lora_A.weight"]
        assert a.dtype == torch.float32 and b.dtype == torch.float32
        assert all(
            p.dtype == torch.float32
            for p in model.get_submodule(norm_mod).parameters()
            if p.requires_grad
        )


class _RecordingBody(nn.Module):
    def __init__(self, vocab: int, d_model: int, num_layers: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_toy_layer(d_model) for _ in range(num_layers)])
        # Keep the owner in a plain list: assigning a parent ``nn.Module``
        # directly would register it as a child and create a cyclic module graph,
        # making ``named_modules()`` recurse forever.
        self.owner_ref: list[_RecordingLM] = []
        self.forward_calls: list[dict] = []

    def forward(self, input_ids, attention_mask=None, use_cache=None):
        self.forward_calls.append(
            {
                "attention_mask": (
                    None if attention_mask is None else attention_mask.detach().clone()
                ),
                "use_cache_observed": (
                    self.owner_ref[0].config.use_cache if self.owner_ref else None
                ),
            }
        )
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = hidden + layer.self_attn.o_proj(hidden) + layer.mlp.down_proj(hidden)
        return SimpleNamespace(last_hidden_state=hidden)


class _RecordingLM(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 16, num_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=num_layers, hidden_size=d_model, use_cache=True, text_config=None
        )
        self.model = _RecordingBody(vocab, d_model, num_layers)
        self.model.owner_ref.append(self)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.to(torch.bfloat16)

    def get_input_embeddings(self):
        return self.model.embed

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.gc = gradient_checkpointing_kwargs

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids).last_hidden_state))


class _VLMContainer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = nn.Module()
        layer = _toy_layer(16)
        layer.self_attn.o_proj = LoRALinear(
            layer.self_attn.o_proj, rank=4, alpha=4.0, dropout=0.0, lora_dtype=torch.float32
        )
        self.language_model.layers = nn.ModuleList([layer])


def test_dpo_passes_attention_mask_disables_cache_and_preserves_vlm_language_model_keys(
    tmp_path: Path,
) -> None:
    torch.manual_seed(0)
    model = _RecordingLM()
    tokenizer = _ToyTokenizer()
    # Two rows whose token counts differ -> right padding inside the batch.
    rows = [
        {
            "prompt_messages": [{"role": "user", "content": "q"}],
            "chosen_text": "zzzzzz",
            "rejected_text": "aaaaaa",
            "require_think": False,
        },
        {
            "prompt_messages": [{"role": "user", "content": "q"}],
            "chosen_text": "z",
            "rejected_text": "a",
            "require_think": False,
        },
    ]
    basis = {i: torch.randn(2, 16, dtype=torch.float32) for i in (0, 1)}

    train_subspace_safe_dpo_lora(
        model,
        tokenizer,
        rows,
        basis,
        config=DPOConfig(
            rank=4,
            alpha=4.0,
            lr=5e-2,
            epochs=1,
            batch_size=2,
            grad_accum_steps=1,
            max_seq_len=64,
            beta=0.1,
            lm_head_chunk_size=16,
            seed=0,
        ),
        num_hidden_layers=2,
        d_model=16,
    )

    # (a) use_cache was disabled before the Pass 1 reference prepass.
    assert model.model.forward_calls, "body was never invoked"
    assert model.model.forward_calls[0]["use_cache_observed"] is False
    assert model.config.use_cache is False

    # (b) attention_mask is passed to the body with 1s on real tokens and 0s on
    # right-padded positions when the batch has unequal sequence lengths.
    masks = [
        c["attention_mask"] for c in model.model.forward_calls if c["attention_mask"] is not None
    ]
    assert masks, "attention_mask was never passed to the body"
    padded = next(m for m in masks if bool((m == 0).any()))
    assert padded[0, 0].item() == 1 and padded[1, 0].item() == 1
    assert bool((padded[0] == 1).all())  # longest sequence: no padding
    assert bool((padded[1][-1] == 0).item())  # shorter sequence: trailing pad

    # (c) VLM language_model.layers.* keys survive PEFT normalization verbatim.
    vlm = _VLMContainer()
    bundle = save_agentic_peft_bundle(vlm, tmp_path, base_model="toy-vlm", rank=4, alpha=4.0)
    assert bundle["target_modules"] == ["language_model.layers.0.self_attn.o_proj"]
    saved = load_file(bundle["adapter_model_path"])
    key = "base_model.model.language_model.layers.0.self_attn.o_proj.lora_A.weight"
    assert key in saved
    assert not any(k.startswith("base_model.model.model.") for k in saved)


def _write_bundle(bundle_dir: Path, cfg: dict, pairs: dict) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            f"base_model.model.{m}.lora_{k}.weight": v
            for m, (a, b) in pairs.items()
            for k, v in (("A", a), ("B", b))
        },
        str(bundle_dir / "adapter_model.safetensors"),
    )
    (bundle_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")


def test_fuse_stage1_and_stage2_bundles_2d_and_expert_slices(tmp_path: Path) -> None:
    torch.manual_seed(1)
    r1, r2, experts = 2, 8, 4
    m1, m2, m_only = (
        "model.layers.0.self_attn.o_proj",
        "model.layers.1.mlp.down_proj",
        "model.layers.2.self_attn.o_proj",
    )
    expert_mod, companion = (
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.mlp.experts.down_proj.base_layer",
    )
    s1 = {
        m1: (torch.randn(r1, 8), torch.randn(6, r1)),
        m2: (torch.randn(r1, 8), torch.randn(6, r1)),
        expert_mod: (torch.randn(experts * r1, 8), torch.randn(6, r1 * experts)),
        companion: (torch.randn(r1, 8), torch.randn(6, r1)),
    }
    s2 = {
        m1: (torch.randn(r2, 8), torch.randn(6, r2)),
        m2: (torch.randn(r2, 8), torch.randn(6, r2)),
        m_only: (torch.randn(r2, 8), torch.randn(6, r2)),
    }
    _write_bundle(
        tmp_path / "s1",
        {
            "r": r1,
            "lora_alpha": 2,
            "use_rslora": True,
            "target_modules": [m1, m2, expert_mod, companion],
            "target_parameters": [expert_mod],
        },
        s1,
    )
    _write_bundle(
        tmp_path / "s2",
        {"r": r2, "lora_alpha": 8, "use_rslora": False, "target_modules": list(s2)},
        s2,
    )
    summary = fuse_stage1_and_stage2_peft_bundles(
        tmp_path / "s1", tmp_path / "s2", tmp_path / "fused"
    )
    assert (summary["rank"], summary["stage1_rank"], summary["stage2_rank"]) == (10, 2, 8)
    cfg = json.loads(Path(summary["adapter_config_path"]).read_text())
    assert cfg["lora_alpha"] == 10 and cfg["use_rslora"] is False
    fused = load_file(summary["adapter_model_path"])
    s1_scale = 2 / math.sqrt(r1)
    for mod in (m1, m2, companion):
        a = fused[f"base_model.model.{mod}.lora_A.weight"]
        b = fused[f"base_model.model.{mod}.lora_B.weight"]
        a1, b1 = s1[mod]
        ref = s1_scale * (b1 @ a1)
        if mod != companion:
            ref = ref + s2[mod][1] @ s2[mod][0]
        assert torch.allclose(b @ a, ref, atol=1e-5)
    a = fused[f"base_model.model.{m_only}.lora_A.weight"]
    b = fused[f"base_model.model.{m_only}.lora_B.weight"]
    assert torch.allclose(b @ a, s2[m_only][1] @ s2[m_only][0], atol=1e-5)
    a = fused[f"base_model.model.{expert_mod}.lora_A.weight"]
    b = fused[f"base_model.model.{expert_mod}.lora_B.weight"]
    a3, b3 = a.reshape(experts, 10, 8), b.reshape(6, 10, experts)
    a1, b1 = s1[expert_mod]
    b1_3d = b1.reshape(6, r1, experts)
    for e in range(experts):
        ref = s1_scale * (b1_3d[:, :, e] @ a1[e * r1 : (e + 1) * r1])
        assert torch.allclose(b3[:, :, e] @ a3[e], ref, atol=1e-5)


def _gguf_peft(tmp_path: Path, name: str, cfg: dict, tensors: dict) -> Path:
    path = tmp_path / name
    _write_bundle(path, cfg, {})
    save_file(
        {
            f"base_model.model.{m}.lora_{k}.weight": v
            for m, (a, b) in tensors.items()
            for k, v in (("A", a), ("B", b))
        },
        str(path / "adapter_model.safetensors"),
    )
    return path


def test_export_peft_lora_to_gguf_architectures_and_permutation(tmp_path: Path) -> None:
    import gguf
    import numpy as np

    from sml.surgery.gguf_lora import export_peft_lora_to_gguf, permute_gdn_ssm_out_lora_a

    o_proj = {"model.layers.0.self_attn.o_proj": (torch.randn(4, 8), torch.randn(6, 4))}
    arch_cases = [
        ({"model_type": "qwen3_5_text", "num_hidden_layers": 2}, "qwen35"),
        (
            {
                "model_type": "qwen3_5_moe_text",
                "num_hidden_layers": 2,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
            },
            "qwen35moe",
        ),
        (
            {
                "model_type": "mistral3",
                "text_config": {"model_type": "mistral", "num_hidden_layers": 2},
            },
            "mistral3",
        ),
        ({"model_type": "glm4_moe_lite", "num_hidden_layers": 2}, "deepseek2"),
    ]
    for idx, (cfg, arch) in enumerate(arch_cases):
        peft = _gguf_peft(tmp_path, f"arch{idx}", {"r": 4, "lora_alpha": 4}, o_proj)
        out = export_peft_lora_to_gguf(peft, cfg, tmp_path / f"arch{idx}.gguf")
        assert out["arch"] == arch
        assert out["permuted_ssm_out_count"] == 0

    reject = _gguf_peft(
        tmp_path,
        "reject",
        {"r": 4, "lora_alpha": 4, "target_parameters": ["model.layers.0.mlp.experts.down_proj"]},
        o_proj,
    )
    with pytest.raises(ValueError, match="target_parameters"):
        export_peft_lora_to_gguf(reject, {"model_type": "qwen3_5_text"}, tmp_path / "reject.gguf")

    ssm = torch.randn(4, 8)
    ssm_pair = {"model.layers.0.linear_attn.out_proj": (ssm, torch.randn(6, 4))}
    next_cfg = {
        "model_type": "qwen3_next",
        "num_hidden_layers": 2,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
    }
    peft = _gguf_peft(tmp_path, "next", {"r": 4, "lora_alpha": 4}, ssm_pair)
    next_out = export_peft_lora_to_gguf(peft, next_cfg, tmp_path / "next.gguf")
    assert next_out["arch"] == "qwen3next" and next_out["permuted_ssm_out_count"] == 0
    next_reader = gguf.GGUFReader(str(tmp_path / "next.gguf"))
    next_arr = {t.name: np.asarray(t.data) for t in next_reader.tensors}
    assert np.allclose(next_arr["blk.0.ssm_out.weight.lora_a"], ssm.numpy(), atol=2e-3)

    qwen_cfg = {
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 2,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
    }
    peft = _gguf_peft(tmp_path, "qwen", {"r": 4, "lora_alpha": 4}, ssm_pair)
    qwen_out = export_peft_lora_to_gguf(peft, qwen_cfg, tmp_path / "qwen.gguf")
    assert qwen_out["arch"] == "qwen35" and qwen_out["permuted_ssm_out_count"] == 1
    reader = gguf.GGUFReader(str(tmp_path / "qwen.gguf"))
    exported = {t.name: np.asarray(t.data) for t in reader.tensors}
    key = "blk.0.ssm_out.weight.lora_a"
    assert key in exported
    expected = permute_gdn_ssm_out_lora_a(ssm.numpy(), arch_str="qwen35", text_cfg=qwen_cfg)
    assert np.allclose(exported[key], expected, atol=2e-3)
    perm = np.arange(8).reshape(2, 2, 2).transpose(1, 0, 2).reshape(-1)
    w, a, b = np.random.randn(6, 8), ssm.numpy(), np.random.randn(6, 4)
    assert np.allclose((w + b @ a)[:, perm], w[:, perm] + b @ a[:, perm])
    assert np.allclose(exported[key], a[:, perm], atol=2e-3)

    base_dir = tmp_path / "base_gguf"
    base_dir.mkdir()
    shard1 = base_dir / "base-00001-of-00002.gguf"
    shard2 = base_dir / "base-00002-of-00002.gguf"
    for path, items in (
        (shard1, {"blk.0.attn_q.weight": np.zeros((8, 8), dtype=np.float16)}),
        (shard2, {"blk.0.ssm_out.weight": np.zeros((6, 8), dtype=np.float16)}),
    ):
        writer = gguf.GGUFWriter(str(path), "qwen35")
        for tensor_name, array in items.items():
            writer.add_tensor(tensor_name, array)
        writer.write_header_to_file()
        if hasattr(writer, "write_kv_data_to_file"):
            writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    roundtrip = export_peft_lora_to_gguf(
        peft, qwen_cfg, tmp_path / "roundtrip.gguf", base_gguf_path=shard1
    )
    assert roundtrip["arch"] == "qwen35" and roundtrip["num_modules"] == 1


class _ToyFFBody(nn.Module):
    def __init__(self, vocab: int, d_model: int, d_ff: int, num_layers: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList(
            [_toy_layer_ff(d_model, d_ff, include_shared_expert=False) for _ in range(num_layers)]
        )

    def forward(self, input_ids, attention_mask=None, use_cache=None):
        hidden = self.embed(input_ids)
        for layer in self.layers:
            gated = torch.tanh(layer.mlp.gate_proj(hidden)) * layer.mlp.up_proj(hidden)
            hidden = (
                hidden
                + layer.self_attn.o_proj(hidden)
                + layer.mlp.down_proj(gated)
                + layer.linear_attn.out_proj(hidden)
            )
        return SimpleNamespace(last_hidden_state=hidden)


class _ToyFFLM(nn.Module):
    def __init__(
        self,
        vocab: int = 64,
        d_model: int = 16,
        d_ff: int = 48,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=num_layers,
            hidden_size=d_model,
            use_cache=True,
            text_config=None,
        )
        self.model = _ToyFFBody(vocab, d_model, d_ff, num_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.to(torch.bfloat16)

    def get_input_embeddings(self):
        return self.model.embed

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.gc = gradient_checkpointing_kwargs

    def forward(self, input_ids, attention_mask=None, use_cache=None):
        out = self.model(input_ids, attention_mask=attention_mask, use_cache=use_cache)
        return SimpleNamespace(logits=self.lm_head(out.last_hidden_state))


def test_dpo_include_mlp_gate_up_trains_swiglu_and_exports_gguf(tmp_path: Path) -> None:
    import gguf

    from sml.surgery.gguf_lora import export_peft_lora_to_gguf

    torch.manual_seed(0)
    d_model, d_ff, num_layers = 16, 48, 1
    model = _ToyFFLM(vocab=64, d_model=d_model, d_ff=d_ff, num_layers=num_layers)
    tokenizer = _ToyTokenizer()
    rows = [
        {
            "prompt_messages": [{"role": "user", "content": "q"}],
            "chosen_text": "zz",
            "rejected_text": "aa",
            "require_think": False,
        }
    ]
    basis = {i: torch.randn(2, d_model, dtype=torch.float32) for i in range(num_layers)}

    result = train_subspace_safe_dpo_lora(
        model,
        tokenizer,
        rows,
        basis,
        config=DPOConfig(
            rank=4,
            alpha=4.0,
            lr=5e-2,
            epochs=4,
            batch_size=1,
            grad_accum_steps=1,
            max_seq_len=64,
            lm_head_chunk_size=16,
            seed=0,
            include_mlp_gate_up=True,
        ),
        num_hidden_layers=num_layers,
        d_model=d_model,
    )
    assert result["loss_history"][-1] < result["loss_history"][0]

    target_names = set(result["target_layers"])
    for suffix in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        assert any(name.endswith(suffix) for name in target_names)

    bundle = save_agentic_peft_bundle(
        model, tmp_path / "ff_peft", base_model="toy-ff", rank=4, alpha=4.0
    )
    saved = load_file(bundle["adapter_model_path"])
    for name, layer_idx, _ in resolve_agentic_2d_lora_targets(
        model, num_hidden_layers=num_layers, d_model=d_model, include_mlp_gate_up=True
    ):
        b = saved[f"base_model.model.{name}.lora_B.weight"]
        assert b.dtype == torch.float32
        if b.shape[0] == basis[layer_idx].shape[1]:
            u = torch.linalg.qr(basis[layer_idx].t().contiguous()).Q
            assert float((u.t() @ b).norm()) < 1e-6
        else:
            assert b.shape[0] == d_ff

    expected_ffn = (
        "blk.0.ffn_gate.weight.lora_a",
        "blk.0.ffn_gate.weight.lora_b",
        "blk.0.ffn_up.weight.lora_a",
        "blk.0.ffn_up.weight.lora_b",
        "blk.0.ffn_down.weight.lora_a",
        "blk.0.ffn_down.weight.lora_b",
    )
    for arch_idx, (cfg, _tag) in enumerate(
        (
            ({"model_type": "qwen3_5_text", "num_hidden_layers": num_layers}, "qwen35"),
            ({"model_type": "gemma4_text", "num_hidden_layers": num_layers}, "gemma4"),
        )
    ):
        out = export_peft_lora_to_gguf(
            bundle["adapter_model_path"].rsplit("/", 1)[0],
            cfg,
            tmp_path / f"ff_{arch_idx}.gguf",
        )
        assert out["num_modules"] == 5
        reader = gguf.GGUFReader(str(tmp_path / f"ff_{arch_idx}.gguf"))
        exported = {t.name for t in reader.tensors}
        assert all(key in exported for key in expected_ffn)
