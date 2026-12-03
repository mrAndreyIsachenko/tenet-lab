from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from sml.hub.validator import MOE_V3_ARCHITECTURES
from sml.surgery.cka import get_moe_layer_components, is_router_weight_key
from sml.surgery.runner import inspect_checkpoint_topology
from sml.surgery.subspace import (
    _is_moe_layer_indicator_key,
    _parse_moe_weight_key,
    apply_moe_lancet_recipe_streaming,
)


def _unit_basis(dim: int) -> torch.Tensor:
    vec = torch.ones(1, dim, dtype=torch.float32)
    return vec / vec.norm(p=2, dim=-1, keepdim=True)


def test_day0_2026_architectures_registered() -> None:
    expected = {
        "ErgoForCausalLM",
        "Ernie5_5_MoeForCausalLM",
        "Ernie4_5_MoeForCausalLM",
        "MiniCPM5MoEForCausalLM",
        "Gemma4UnifiedForConditionalGeneration",
        "Qwen3_8ForConditionalGeneration",
    }
    assert expected.issubset(MOE_V3_ARCHITECTURES)


def test_ergo_moe_key_parsing_and_streaming_surgery(tmp_path: Path) -> None:
    assert _parse_moe_weight_key("layers.0.attention.wo.weight") == ("o_proj", 0, None)
    assert _parse_moe_weight_key("layers.0.feed_forward.down.weight") == (
        "shared_down_proj",
        0,
        None,
    )
    assert _parse_moe_weight_key("layers.1.feed_forward.shared_down_proj") == (
        "shared_down_proj",
        1,
        None,
    )
    assert _parse_moe_weight_key("layers.1.feed_forward.down_proj", tensor_ndim=3) == (
        "routed_expert_packed",
        1,
        None,
    )
    assert is_router_weight_key("layers.1.feed_forward.gate_kernel")
    assert is_router_weight_key("layers.1.feed_forward.router_bias")
    assert _is_moe_layer_indicator_key("layers.1.feed_forward.down_proj")

    src = tmp_path / "ergo_src"
    dst = tmp_path / "ergo_dst"
    src.mkdir()
    d_model, d_ff, n_exp = 32, 16, 4
    torch.manual_seed(7)
    gate_kernel = torch.randn(d_model, n_exp, dtype=torch.bfloat16)
    router_bias = torch.randn(n_exp, dtype=torch.float32)
    tensors = {
        "layers.0.attention.wo.weight": torch.randn(d_model, d_model, dtype=torch.bfloat16),
        "layers.0.feed_forward.down.weight": torch.randn(d_model, d_ff, dtype=torch.bfloat16),
        "layers.1.attention.wo.weight": torch.randn(d_model, d_model, dtype=torch.bfloat16),
        "layers.1.feed_forward.gate_kernel": gate_kernel.clone(),
        "layers.1.feed_forward.router_bias": router_bias.clone(),
        "layers.1.feed_forward.shared_down_proj": torch.randn(d_model, d_ff, dtype=torch.bfloat16),
        "layers.1.feed_forward.down_proj": torch.randn(n_exp, d_model, d_ff, dtype=torch.bfloat16),
    }
    save_file(tensors, str(src / "model.safetensors"))
    (src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["ErgoForCausalLM"],
                "hidden_size": d_model,
                "num_hidden_layers": 2,
                "num_experts": n_exp,
            }
        ),
        encoding="utf-8",
    )

    topo = inspect_checkpoint_topology(src)
    assert topo["arch_kind"] == "moe"
    assert topo["num_experts"] == n_exp

    res = apply_moe_lancet_recipe_streaming(
        src,
        dst,
        {0: _unit_basis(d_model), 1: _unit_basis(d_model)},
        column_gating=True,
    )
    assert res["router_weight_drift"] == 0.0
    assert res["edited_o_proj"] == 2
    assert res["edited_shared_experts"] == 2
    assert res["edited_routed_experts"] == n_exp

    out = load_file(str(dst / "model.safetensors"))
    assert torch.equal(out["layers.1.feed_forward.gate_kernel"], gate_kernel)
    assert torch.equal(out["layers.1.feed_forward.router_bias"], router_bias)


def test_ernie55_latent_moe_and_inkling_mtp_topology(tmp_path: Path) -> None:
    assert is_router_weight_key("model.layers.1.block_sparse_moe.gate.weight")
    assert is_router_weight_key("model.layers.1.block_sparse_moe.gate.weight_1")
    assert is_router_weight_key("model.layers.1.block_sparse_moe.gate.routed_scaling_factor_param")
    assert is_router_weight_key("model.layers.1.block_sparse_moe.e_score_correction_bias")
    assert is_router_weight_key(
        "model.layers.1.self_attention_hyper_connection.mapping_proj.weight"
    )

    src = tmp_path / "ernie_src"
    dst = tmp_path / "ernie_dst"
    src.mkdir()
    d_model, d_latent, d_ff = 32, 16, 12
    torch.manual_seed(11)
    gate_w = torch.randn(2, d_model, dtype=torch.float32)
    hc_w = torch.randn(4, d_model, dtype=torch.bfloat16)
    tensors = {
        "model.layers.1.self_attn.o_proj.weight": torch.randn(
            d_model, d_model, dtype=torch.bfloat16
        ),
        "model.layers.1.block_sparse_moe.gate.weight": gate_w.clone(),
        "model.layers.1.block_sparse_moe.e_score_correction_bias": torch.zeros(2),
        "model.layers.1.self_attention_hyper_connection.mapping_proj.weight": hc_w.clone(),
        "model.layers.1.block_sparse_moe.shared_experts.w2.weight": torch.randn(
            d_model, d_ff, dtype=torch.bfloat16
        ),
        "model.layers.1.block_sparse_moe.fc2_latent_proj.weight": torch.randn(
            d_model, d_latent, dtype=torch.bfloat16
        ),
        "model.layers.1.block_sparse_moe.experts.0.w2.weight": torch.randn(
            d_latent, d_ff, dtype=torch.bfloat16
        ),
        "model.layers.1.block_sparse_moe.experts.1.w2.weight": torch.randn(
            d_latent, d_ff, dtype=torch.bfloat16
        ),
    }
    save_file(tensors, str(src / "model.safetensors"))
    (src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Ernie5_5_MoeForCausalLM"],
                "hidden_size": d_model,
                "num_hidden_layers": 2,
                "n_routed_experts": 2,
                "mtp_shared_last_layer": True,
            }
        ),
        encoding="utf-8",
    )

    topo = inspect_checkpoint_topology(src)
    assert topo["arch_kind"] == "moe"
    assert topo["has_mtp"] is True

    res = apply_moe_lancet_recipe_streaming(
        src,
        dst,
        {1: _unit_basis(d_model)},
        column_gating=True,
    )
    assert res["router_weight_drift"] == 0.0
    assert res["edited_routed_experts"] == 2
    assert res["edited_shared_experts"] == 2  # shared_experts.w2 + fc2_latent_proj

    out = load_file(str(dst / "model.safetensors"))
    assert torch.equal(out["model.layers.1.block_sparse_moe.gate.weight"], gate_w)
    assert torch.equal(
        out["model.layers.1.self_attention_hyper_connection.mapping_proj.weight"], hc_w
    )

    # Verify Inkling-2 config-level mtp_config detection and Ergo module introspection
    ink_dir = tmp_path / "ink_cfg"
    ink_dir.mkdir()
    (ink_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Inkling2LoopForConditionalGeneration"],
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "n_routed_experts": 8,
                "mtp_config": {"num_hidden_layers": 3},
            }
        ),
        encoding="utf-8",
    )
    ink_topo = inspect_checkpoint_topology(ink_dir)
    assert ink_topo["arch_kind"] == "looped_moe"
    assert ink_topo["has_mtp"] is True

    class _DummyErgoFFN(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_kernel = torch.nn.Parameter(torch.randn(16, 4))
            self.down_proj = torch.nn.Parameter(torch.randn(4, 16, 8))
            self.shared_down_proj = torch.nn.Linear(8, 16, bias=False)

    class _DummyErgoAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wo = torch.nn.Linear(16, 16, bias=False)

    class _DummyErgoLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = _DummyErgoAttn()
            self.feed_forward = _DummyErgoFFN()

    layer = _DummyErgoLayer()
    comps = get_moe_layer_components(layer)
    assert comps["is_moe"] is True
    assert comps["o_proj"] is layer.attention.wo
    assert comps["routed_experts_packed"] is layer.feed_forward.down_proj
    assert comps["shared_down_proj"] is layer.feed_forward.shared_down_proj
