"""CPU tests for the Gemma-4 14B A4B Compact-v4 pipeline helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from scripts.run_gemma4_14b_compact_v4 import (  # noqa: E402
    distill_gemma4_kl_subspace_safe,
    eval_masked_gemma4_ppl,
    export_calibrated_gemma4_checkpoint,
    profile_gemma4_reap_and_teacher_logits,
    select_keep_indices,
    slice_gemma4_experts_inplace,
    unwrap_gemma4_layers,
)

HIDDEN, INTER, DENSE, N_EXP, TOP_K, VOCAB = 16, 12, 24, 8, 2, 32


class _Router(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(HIDDEN, N_EXP)
        self.per_expert_scale = nn.Parameter(torch.ones(N_EXP))
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.num_experts, self.top_k_experts = N_EXP, TOP_K

    def forward(self, x: torch.Tensor):
        probs = torch.softmax(self.proj(x) * self.scale, dim=-1)
        top_w, top_i = torch.topk(probs, self.top_k_experts, dim=-1)
        return probs, top_w, top_i


class _Experts(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(N_EXP, 2 * INTER, HIDDEN) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(N_EXP, HIDDEN, INTER) * 0.1)
        self.act_fn = nn.GELU()
        self.num_experts, self.top_k_experts = N_EXP, TOP_K


class _MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, DENSE)
        self.up_proj = nn.Linear(HIDDEN, DENSE)
        self.down_proj = nn.Linear(DENSE, HIDDEN)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.router, self.experts, self.mlp = _Router(), _Experts(), _MLP()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _probs, top_w, top_i = self.router(x)
        batch, tokens, hidden = x.shape
        flat_x, top_i = x.reshape(-1, hidden), top_i.reshape(-1, TOP_K)
        top_w = top_w.reshape(-1, TOP_K)
        out = self.mlp(x).reshape(-1, hidden)
        for e in range(self.experts.num_experts):
            pos = (top_i == e).nonzero(as_tuple=False)
            if pos.numel() == 0:
                continue
            rows, cols = pos[:, 0], pos[:, 1]
            gate, up = F.linear(flat_x[rows], self.experts.gate_up_proj[e]).chunk(2, dim=-1)
            mid = F.gelu(gate) * up
            contrib = F.linear(mid, self.experts.down_proj[e]) * top_w[rows, cols, None]
            out = out.index_add(0, rows, contrib)
        return out.reshape(batch, tokens, hidden)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_experts=N_EXP, text_config=SimpleNamespace(num_experts=N_EXP, top_k_experts=TOP_K)
        )
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([_Layer() for _ in range(2)])
        self.embed = nn.Embedding(VOCAB, HIDDEN)
        self.head = nn.Linear(HIDDEN, VOCAB)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        x = self.embed(input_ids)
        for layer in self.language_model.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.head(x))


def _checkpoint(tmp_path: Path, model: _Model) -> Path:
    from safetensors.torch import save_file

    src = tmp_path / "src"
    src.mkdir()
    tensors = {}
    for idx, layer in enumerate(model.language_model.layers):
        prefix = f"model.language_model.layers.{idx}."
        for name in ("weight", "bias"):
            t = getattr(layer.router.proj, name).detach().clone()
            tensors[prefix + f"router.proj.{name}"] = t
        tensors[prefix + "router.per_expert_scale"] = layer.router.per_expert_scale.detach().clone()
        tensors[prefix + "router.scale"] = layer.router.scale.detach().clone()
        for name in ("gate_proj", "up_proj", "down_proj"):
            t = getattr(layer.mlp, name).weight.detach().clone()
            tensors[prefix + f"mlp.{name}.weight"] = t
        tensors[prefix + "experts.gate_up_proj"] = layer.experts.gate_up_proj.detach().clone()
        tensors[prefix + "experts.down_proj"] = layer.experts.down_proj.detach().clone()
    save_file(tensors, str(src / "model.safetensors"))
    config = {"num_experts": N_EXP, "text_config": {"num_experts": N_EXP, "top_k_experts": TOP_K}}
    (src / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (src / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    return src


def test_compact_v4_helpers(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    torch.manual_seed(7)
    model = _Model()
    with torch.no_grad():
        model.language_model.layers[0].experts.down_proj[0].mul_(20.0)
        model.language_model.layers[0].experts.down_proj[7].mul_(0.01)
    src = _checkpoint(tmp_path, model)
    ids = torch.randint(0, VOCAB, (6, 24))
    reap, freq, tea_idx, tea_logp = profile_gemma4_reap_and_teacher_logits(
        model, ids, topk_distill=8, batch_size=2
    )
    assert tea_idx.shape == (6, 23, 8) and tea_logp.shape == tea_idx.shape
    assert set(freq) == set(reap) == {0, 1} and freq[0].shape == (N_EXP,)
    assert reap[0][0] > reap[0][7] * 5.0
    ppl = eval_masked_gemma4_ppl(model, ids, {0: [0, 1, 3, 5], 1: [0, 1, 3, 5]})
    assert ppl > 0.0

    layers = unwrap_gemma4_layers(model)
    keep = {
        idx: select_keep_indices(reap[idx], layers[idx].router.proj.weight.detach(), 4, 0.03)
        for idx in range(2)
    }
    assert all(len(v) == 4 and v == sorted(v) for v in keep.values())
    slice_gemma4_experts_inplace(model, keep, 4)
    assert layers[0].router.proj.out_features == 4
    assert layers[0].experts.gate_up_proj.shape[0] == 4

    basis = {idx: torch.eye(HIDDEN)[:2].clone() for idx in range(2)}
    down_before = {idx: layers[idx].mlp.down_proj.weight.detach().clone() for idx in range(2)}
    distill_gemma4_kl_subspace_safe(
        model, ids, ids, tea_idx, tea_logp, basis, steps=3, batch_size=1, grad_accum=1
    )
    for idx in range(2):
        delta = (layers[idx].mlp.down_proj.weight.detach() - down_before[idx]).float()
        assert (basis[idx].float() @ delta).abs().max().item() < 1e-6

    out = tmp_path / "out"
    report = export_calibrated_gemma4_checkpoint(src, out, model, keep, reap, freq, 4, 0.03)
    saved = load_file(str(out / "model.safetensors"))
    prefix = "model.language_model.layers.0."
    assert saved[prefix + "experts.gate_up_proj"].shape[0] == 4
    assert saved[prefix + "router.per_expert_scale"].shape == (4,)
    assert torch.equal(saved[prefix + "router.scale"], layers[0].router.scale.detach())
    config = json.loads((out / "config.json").read_text())
    assert config["num_experts"] == 4 and config["text_config"]["num_experts"] == 4
    assert report["schema_version"] == "tenet.compact.v2_calibrated_reap_kd"
    assert (out / "compact_report.json").is_file()
