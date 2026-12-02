"""Tests for the streaming Lancet -> PEFT LoRA export and its model card."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from sml.hub.model_card import generate_community_tenet_lora_card
from sml.hub.validator import verify_recipe_provenance
from sml.surgery import lora_export as _lora_export
from sml.surgery.lora_export import (
    export_lancet_peft_lora_streaming,
    validate_clean_lora_dir,
)

_PROBES = "0123456789abcdef" * 4
_AUTO_MAP = {"auto_map": {"AutoConfig": "configuration_x.XConfig"}}


def _checkpoint(root: Path, shards: dict[str, dict[str, torch.Tensor]], config: dict) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for shard_name, tensors in shards.items():
        payload = {key: value.detach().contiguous() for key, value in tensors.items()}
        save_file(payload, str(root / shard_name))
        weight_map.update({key: shard_name for key in tensors})
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    index_path = root / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    return root


def _one_hot(dim: int, index: int) -> torch.Tensor:
    vector = torch.zeros(dim, dtype=torch.float32)
    vector[index] = 1.0
    return vector


def _basis_matrix(rows) -> torch.Tensor:
    return torch.stack([row.reshape(-1).to(torch.float32) for row in rows], dim=0)


def _expected_projection(weight: torch.Tensor, rows, scale: float) -> torch.Tensor:
    u_mat = _basis_matrix(rows)
    w_f32 = weight.detach().to(torch.float32)
    return w_f32 - float(scale) * (u_mat.T @ (u_mat @ w_f32))


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(
        actual.to(torch.float32), expected.to(torch.float32), atol=1e-5, rtol=0
    )


def test_mixed_rank_dense_parity_and_provenance(tmp_path: Path) -> None:
    dim = 8
    torch.manual_seed(7)
    weights = {
        0: {
            "self_attn.o_proj": torch.randn(dim, dim),
            "mlp.down_proj": torch.randn(dim, dim),
        },
        1: {
            "self_attn.o_proj": torch.randn(dim, dim),
            "mlp.down_proj": torch.randn(dim, dim),
        },
    }
    shards = {
        "model-0.safetensors": {
            f"model.layers.0.{name}.weight": weight for name, weight in weights[0].items()
        },
        "model-1.safetensors": {
            f"model.layers.1.{name}.weight": weight for name, weight in weights[1].items()
        },
    }
    src = _checkpoint(
        tmp_path / "src",
        shards,
        {
            "architectures": ["Qwen3ForCausalLM"],
            "num_hidden_layers": 2,
            **_AUTO_MAP,
        },
    )
    basis = {0: [_one_hot(dim, 0)], 1: [_one_hot(dim, 1), _one_hot(dim, 2)]}
    scale = 0.8
    lora_dir = tmp_path / "lora"
    result = export_lancet_peft_lora_streaming(
        src,
        lora_dir,
        basis,
        scale=scale,
        probes_sha256=_PROBES,
        write_model_card=False,
    )

    assert result["rank"] == 2
    assert result["dense_layers"] == 4
    state = load_file(str(lora_dir / "adapter_model.safetensors"))
    for layer, modules in weights.items():
        for name, weight in modules.items():
            base = f"base_model.model.model.layers.{layer}.{name}"
            a_mat = state[f"{base}.lora_A.weight"]
            b_mat = state[f"{base}.lora_B.weight"]
            _assert_close(weight + b_mat @ a_mat, _expected_projection(weight, basis[layer], scale))

    lancet = load_file(str(lora_dir / "lancet_basis.safetensors"))
    assert tuple(lancet["layer_0"].shape) == (1, dim)
    assert tuple(lancet["layer_1"].shape) == (2, dim)

    adapter_config = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter_config["r"] == 2
    assert adapter_config["lora_alpha"] == 2
    assert adapter_config["init_lora_weights"] is True
    assert verify_recipe_provenance(lora_dir)["valid"] is True


def test_packed_3d_moe_cross_shard_parity(tmp_path: Path) -> None:
    dim, experts = 8, 4
    torch.manual_seed(11)
    down = torch.randn(experts, dim, dim)
    gate_up = torch.randn(experts, 2 * dim, dim)
    src = _checkpoint(
        tmp_path / "src",
        {
            "shard-0.safetensors": {"model.layers.0.experts.gate_up_proj": gate_up},
            "shard-1.safetensors": {"model.layers.0.experts.down_proj.weight": down},
        },
        {
            "architectures": ["Qwen3MoeForCausalLM"],
            "num_hidden_layers": 1,
            **_AUTO_MAP,
        },
    )
    basis = [_one_hot(dim, 0), _one_hot(dim, 1)]
    profiles = {
        0: {
            0: {"selectivity": 1.0},
            1: {"selectivity": 0.0},
            2: {"selectivity": 0.6},
            3: {"selectivity": 0.1},
        }
    }
    rank, scale = 2, 0.7
    lora_dir = tmp_path / "lora"
    result = export_lancet_peft_lora_streaming(
        src,
        lora_dir,
        {0: basis},
        expert_profiles=profiles,
        scale=scale,
        probes_sha256=_PROBES,
        write_model_card=False,
    )

    assert result["lora_format"] == "peft"
    assert result["edited_experts"] == 2
    assert result["skipped_experts"] == 2
    param_norm = "model.layers.0.experts"
    norm = f"base_model.model.{param_norm}"
    assert f"{param_norm}.gate_up_proj" in result["target_parameters"]
    assert f"{param_norm}.down_proj" in result["target_parameters"]

    state = load_file(str(lora_dir / "adapter_model.safetensors"))
    a_mat = state[f"{norm}.lora_A.weight"]
    b_mat = state[f"{norm}.lora_B.weight"]
    assert tuple(a_mat.shape) == (experts * rank, dim)
    assert tuple(b_mat.shape) == (dim, experts * rank)

    a_all = a_mat.reshape(experts, rank, dim)
    b_all = b_mat.reshape(dim, rank, experts)
    delta = torch.einsum("eri,ore->eoi", a_all, b_all)
    u_mat = _basis_matrix(basis)
    for expert in range(experts):
        selectivity = profiles[0][expert]["selectivity"]
        if expert in (1, 3):
            _assert_close(delta[expert], torch.zeros(dim, dim))
        else:
            _assert_close(delta[expert], -scale * selectivity * (u_mat.T @ (u_mat @ down[expert])))

    gate_a = state[f"{norm}.base_layer.lora_A.weight"]
    gate_b = state[f"{norm}.base_layer.lora_B.weight"]
    assert tuple(gate_a.shape) == (experts * rank, dim)
    assert tuple(gate_b.shape) == (2 * dim, rank * experts)
    assert torch.count_nonzero(gate_a) == 0
    assert torch.count_nonzero(gate_b) == 0
    assert verify_recipe_provenance(lora_dir)["valid"] is True


def test_llama4_interleaved_dense_and_transposed_experts(tmp_path: Path) -> None:
    dim, in_dim, experts = 8, 4, 3
    torch.manual_seed(13)
    shared = torch.randn(dim, in_dim)
    dense = torch.randn(dim, in_dim)
    experts_disk = torch.randn(experts, in_dim, dim)  # (E, d_in, d_out) Llama4 layout
    basis = [_one_hot(dim, 0), _one_hot(dim, 2)]
    rank = len(basis)
    u_mat = _basis_matrix(basis)
    logical = [experts_disk[expert].T for expert in range(experts)]

    expected_shared = shared - 0.40 * (u_mat.T @ (u_mat @ shared))
    expected_dense = dense - (u_mat.T @ (u_mat @ dense))

    for fmt in ("peft", "vllm", "2d-only"):
        src = _checkpoint(
            tmp_path / f"src-{fmt}",
            {
                "model.safetensors": {
                    "model.layers.0.feed_forward.shared_expert.down_proj.weight": shared,
                    "model.layers.0.feed_forward.experts.down_proj.weight": experts_disk,
                    "model.layers.1.feed_forward.down_proj.weight": dense,
                }
            },
            {
                "architectures": ["Llama4ForConditionalGeneration"],
                "num_hidden_layers": 2,
                **_AUTO_MAP,
            },
        )
        lora_dir = tmp_path / f"lora-{fmt}"
        result = export_lancet_peft_lora_streaming(
            src,
            lora_dir,
            {0: basis, 1: basis},
            lora_format=fmt,
            probes_sha256=_PROBES,
            write_model_card=False,
        )
        assert result["lora_format"] == fmt
        state = load_file(str(lora_dir / "adapter_model.safetensors"))

        shared_norm = (
            "base_model.model.language_model.model.layers.0.feed_forward.shared_expert.down_proj"
        )
        shared_delta = state[f"{shared_norm}.lora_B.weight"] @ state[f"{shared_norm}.lora_A.weight"]
        _assert_close(shared + shared_delta, expected_shared)

        dense_norm = "base_model.model.language_model.model.layers.1.feed_forward.down_proj"
        dense_delta = state[f"{dense_norm}.lora_B.weight"] @ state[f"{dense_norm}.lora_A.weight"]
        _assert_close(dense + dense_delta, expected_dense)

        exp_norm = "base_model.model.language_model.model.layers.0.feed_forward.experts"
        if fmt == "2d-only":
            for expert in range(experts):
                base = f"{exp_norm}.{expert}.down_proj"
                delta = state[f"{base}.lora_B.weight"] @ state[f"{base}.lora_A.weight"]
                _assert_close(delta, -u_mat.T @ (u_mat @ logical[expert]))
            continue

        a_mat = state[f"{exp_norm}.lora_A.weight"]
        b_mat = state[f"{exp_norm}.lora_B.weight"]
        if fmt == "peft":
            assert result["vllm_3d_compatible"] is False
            a_all = a_mat.reshape(experts, rank, dim)
            b_all = b_mat.reshape(in_dim, rank, experts)
            deltas = torch.einsum("eri,ore->eoi", a_all, b_all)
            for expert in range(experts):
                _assert_close(deltas[expert].T, -u_mat.T @ (u_mat @ logical[expert]))
        else:
            assert result["vllm_3d_compatible"] is True
            a_all = a_mat.reshape(experts, rank, in_dim)
            b_all = b_mat.reshape(dim, rank, experts).permute(2, 0, 1)
            for expert in range(experts):
                _assert_close(b_all[expert] @ a_all[expert], -u_mat.T @ (u_mat @ logical[expert]))


def test_merge_modulelist_2d_to_3d_fusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeFusedExperts(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.empty(3, 8, 8))
            self.down_proj = torch.nn.Parameter(torch.empty(3, 8, 4))

    fake_meta = torch.nn.Module()
    fake_meta._checkpoint_conversion_mapping = {
        r"block_sparse_moe\.experts\.\d+\.w2\.weight": "mlp.experts.down_proj"
    }
    layer0 = torch.nn.Module()
    layer0.mlp = torch.nn.Module()
    layer0.mlp.experts = _FakeFusedExperts()
    fake_meta.model = torch.nn.Module()
    fake_meta.model.layers = torch.nn.ModuleList([layer0])
    monkeypatch.setattr(_lora_export, "_build_meta_model", lambda src, cfg: fake_meta)

    dim, in_dim, experts, rank = 8, 4, 3, 2
    torch.manual_seed(17)
    slices = {expert: torch.randn(dim, in_dim) for expert in range(experts)}
    shard_a = {
        f"model.layers.0.block_sparse_moe.experts.{expert}.w2.weight": weight
        for expert, weight in list(slices.items())[:2]
    }
    shard_b = {
        f"model.layers.0.block_sparse_moe.experts.{expert}.w2.weight": weight
        for expert, weight in list(slices.items())[2:]
    }
    src = _checkpoint(
        tmp_path / "src",
        {"a.safetensors": shard_a, "b.safetensors": shard_b},
        {
            "architectures": ["MixtralForCausalLM"],
            "num_hidden_layers": 1,
        },
    )
    basis = [_one_hot(dim, 1), _one_hot(dim, 3)]
    lora_dir = tmp_path / "lora"
    result = export_lancet_peft_lora_streaming(
        src,
        lora_dir,
        {0: basis},
        probes_sha256=_PROBES,
        write_model_card=False,
    )

    norm = "base_model.model.model.layers.0.mlp.experts"
    assert "model.layers.0.mlp.experts.down_proj" in result["target_parameters"]
    assert "model.layers.0.mlp.experts.gate_up_proj" in result["target_parameters"]
    state = load_file(str(lora_dir / "adapter_model.safetensors"))
    a_mat = state[f"{norm}.lora_A.weight"]
    b_mat = state[f"{norm}.lora_B.weight"]
    assert tuple(a_mat.shape) == (experts * rank, in_dim)
    assert tuple(b_mat.shape) == (dim, rank * experts)

    u_mat = _basis_matrix(basis)
    a_all = a_mat.reshape(experts, rank, in_dim)
    b_all = b_mat.reshape(dim, rank, experts)
    deltas = torch.einsum("eri,ore->eoi", a_all, b_all)
    for expert in range(experts):
        _assert_close(deltas[expert], -u_mat.T @ (u_mat @ slices[expert]))

    gate_a = state[f"{norm}.base_layer.lora_A.weight"]
    gate_b = state[f"{norm}.base_layer.lora_B.weight"]
    assert tuple(gate_a.shape) == (experts * rank, dim)
    assert tuple(gate_b.shape) == (2 * in_dim, rank * experts)
    assert torch.count_nonzero(gate_a) == 0
    assert torch.count_nonzero(gate_b) == 0


def test_validate_clean_lora_dir_guards(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    with pytest.raises(ValueError):
        validate_clean_lora_dir(src, src)

    full = tmp_path / "full"
    full.mkdir()
    with pytest.raises(ValueError):
        validate_clean_lora_dir(full, src, full)

    forbidden = tmp_path / "forbidden"
    forbidden.mkdir()
    (forbidden / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_clean_lora_dir(forbidden, src)

    stray = tmp_path / "stray"
    stray.mkdir()
    save_file({"w": torch.zeros(1)}, str(stray / "model-00001-of-00002.safetensors"))
    with pytest.raises(ValueError):
        validate_clean_lora_dir(stray, src)

    ok = tmp_path / "ok"
    ok.mkdir()
    save_file({"w": torch.zeros(1)}, str(ok / "adapter_model.safetensors"))
    save_file({"w": torch.zeros(1)}, str(ok / "lancet_basis.safetensors"))
    assert validate_clean_lora_dir(ok, src) == ok.resolve()

    class CustomError(Exception):
        pass

    with pytest.raises(CustomError):
        validate_clean_lora_dir(src, src, error_cls=CustomError)


def test_lora_model_card_vlm_llama4_and_base_snippets() -> None:
    card = generate_community_tenet_lora_card(
        "alice/tenet-llama4-lora",
        "meta-llama/Llama-4-Scout",
        is_vlm=True,
        architectures=["Llama4ForConditionalGeneration"],
        base_model_path_hint="/models/llama4",
        is_moe=True,
        preset="v3",
    )
    assert "Llama4ForConditionalGeneration" in card
    assert "PeftModel.from_pretrained" in card
    assert "AutoPeftModelForCausalLM" not in card
    assert "pipeline_tag: image-text-to-text" in card
    assert "--base /models/llama4" in card
    assert "tenet=alice/tenet-llama4-lora" in card
    assert "- moe" in card
    assert "- vision" in card
    assert "import torch" not in card

    vlm = generate_community_tenet_lora_card(
        "alice/tenet-qwen-lora",
        "Qwen/Qwen3-VL-8B",
        is_vlm=True,
        architectures=["Qwen3VLForConditionalGeneration"],
    )
    assert "AutoModelForImageTextToText" in vlm
    assert "Llama4ForConditionalGeneration" not in vlm
    assert "--base Qwen/Qwen3-VL-8B" in vlm

    dense = generate_community_tenet_lora_card(
        "alice/tenet-dense-lora", "Qwen/Qwen3-8B", is_vlm=False
    )
    assert "AutoPeftModelForCausalLM" in dense
    assert "AutoTokenizer" in dense
    assert "--base Qwen/Qwen3-8B" in dense
    assert "base_model_relation: adapter" in dense


def test_real_calibration_selective_weights_and_h23_column_moments(tmp_path: Path) -> None:
    from sml.surgery.subspace import apply_moe_lancet_recipe_streaming

    dim, in_dim, experts = 8, 6, 4
    torch.manual_seed(29)
    o_proj = torch.randn(dim, dim, dtype=torch.float32)
    shared = torch.randn(dim, in_dim, dtype=torch.float32)
    down = torch.randn(experts, dim, in_dim, dtype=torch.float32)
    gate_up = torch.randn(experts, 2 * in_dim, dim, dtype=torch.float32)
    src = _checkpoint(
        tmp_path / "src",
        {
            "model.safetensors": {
                "model.layers.0.self_attn.o_proj.weight": o_proj,
                "model.layers.0.mlp.shared_expert.down_proj.weight": shared,
                "model.layers.0.mlp.experts.gate_up_proj": gate_up,
                "model.layers.0.mlp.experts.down_proj": down,
            }
        },
        {"architectures": ["Qwen3MoeForCausalLM"], "num_hidden_layers": 1, **_AUTO_MAP},
    )
    basis = [_one_hot(dim, 0), _one_hot(dim, 3)]
    profiles = {0: {"selective_weights": torch.tensor([0.9, 0.0, 0.1, 0.8])}}
    moments = {
        0: {
            "o_proj": {
                "mean_target": torch.randn(dim),
                "mean_anchor": torch.randn(dim),
                "rms_anchor": torch.rand(dim) + 0.5,
            },
            "shared_down_proj": {
                "mean_target": torch.randn(in_dim),
                "mean_anchor": torch.randn(in_dim),
                "rms_anchor": torch.rand(in_dim) + 0.5,
            },
            "expert_0": {
                "mean_target": torch.randn(in_dim),
                "mean_anchor": torch.randn(in_dim),
                "rms_anchor": torch.rand(in_dim) + 0.5,
            },
            "expert_3": {
                "mean_target": torch.randn(in_dim),
                "mean_anchor": torch.randn(in_dim),
                "rms_anchor": torch.rand(in_dim) + 0.5,
            },
        }
    }
    signed = {0: torch.randn(dim)}
    full_out = tmp_path / "full"
    apply_moe_lancet_recipe_streaming(
        src,
        full_out,
        {0: basis},
        profiles,
        scale=0.85,
        min_selectivity_threshold=0.25,
        shared_expert_damping=0.40,
        quant_snap=False,
        column_gating=True,
        column_moments=moments,
        signed_target_dirs=signed,
        renorm_guard=1.0,
    )
    lora_dir = tmp_path / "lora"
    res = export_lancet_peft_lora_streaming(
        src,
        lora_dir,
        {0: basis},
        expert_profiles=profiles,
        scale=0.85,
        min_selectivity_threshold=0.25,
        shared_expert_damping=0.40,
        column_gating=True,
        column_moments=moments,
        signed_target_dirs=signed,
        probes_sha256=_PROBES,
        write_model_card=False,
    )
    assert res["edited_experts"] == 2
    assert res["skipped_experts"] == 2
    assert "model.layers.0.mlp.shared_expert.down_proj" in res["target_modules"]

    full_state = load_file(str(full_out / "model.safetensors"))
    lora_state = load_file(str(lora_dir / "adapter_model.safetensors"))
    for key_tail, orig in (
        ("self_attn.o_proj", o_proj),
        ("mlp.shared_expert.down_proj", shared),
    ):
        norm = f"base_model.model.model.layers.0.{key_tail}"
        delta = lora_state[f"{norm}.lora_B.weight"] @ lora_state[f"{norm}.lora_A.weight"]
        _assert_close(orig + delta, full_state[f"model.layers.0.{key_tail}.weight"])

    exp_norm = "base_model.model.model.layers.0.mlp.experts"
    a_all = lora_state[f"{exp_norm}.lora_A.weight"].reshape(experts, 2, in_dim)
    b_all = lora_state[f"{exp_norm}.lora_B.weight"].reshape(dim, 2, experts)
    exp_deltas = torch.einsum("eri,ore->eoi", a_all, b_all)
    _assert_close(down + exp_deltas, full_state["model.layers.0.mlp.experts.down_proj"])


def test_unpacked_moe_paths_w2_preservation_and_vlm_mtp_skip(tmp_path: Path) -> None:
    dim, in_dim = 8, 4
    torch.manual_seed(31)
    w0 = torch.randn(dim, in_dim, dtype=torch.float32)
    w1 = torch.randn(dim, in_dim, dtype=torch.float32)
    src = _checkpoint(
        tmp_path / "src_mixtral",
        {
            "model.safetensors": {
                "model.layers.0.block_sparse_moe.experts.0.w2.weight": w0,
                "model.layers.0.block_sparse_moe.experts.1.w2.weight": w1,
                "vision_tower.layers.0.self_attn.o_proj.weight": torch.randn(dim, dim),
                "mtp.layers.0.self_attn.o_proj.weight": torch.randn(dim, dim),
                "model.layers.1.self_attn.o_proj.weight": torch.randn(dim, dim),
            }
        },
        {
            "architectures": ["MixtralForCausalLM"],
            "text_config": {"num_hidden_layers": 1, "hidden_size": dim},
            **_AUTO_MAP,
        },
    )
    lora_dir = tmp_path / "lora_mixtral"
    res = export_lancet_peft_lora_streaming(
        src,
        lora_dir,
        {0: [_one_hot(dim, 0)], 1: [_one_hot(dim, 1)]},
        probes_sha256=_PROBES,
        write_model_card=False,
    )
    assert res["selected_layers"] == [0]
    assert res["target_modules"] == [
        "model.layers.0.block_sparse_moe.experts.0.w2",
        "model.layers.0.block_sparse_moe.experts.1.w2",
    ]
    state = load_file(str(lora_dir / "adapter_model.safetensors"))
    assert all("vision_tower" not in k and "mtp." not in k for k in state)


def test_fine_grained_moe_vllm_gate_up_dims_and_local_vlm_card(tmp_path: Path) -> None:
    # Qwen3.6-35B-A3B shape regime where 2 * d_in (8) < d_out (16).
    d_out, d_in, experts = 16, 4, 3
    torch.manual_seed(37)
    down = torch.randn(experts, d_out, d_in, dtype=torch.float32)
    gate_up = torch.randn(experts, 2 * d_in, d_out, dtype=torch.float32)
    src = _checkpoint(
        tmp_path / "local_qwen3_vl_moe",
        {
            "model.safetensors": {
                "model.layers.0.mlp.experts.down_proj": down,
                "model.layers.0.mlp.experts.gate_up_proj": gate_up,
            }
        },
        {
            "architectures": ["Qwen3VLMoeForConditionalGeneration"],
            "vision_config": {"hidden_size": 16},
            "text_config": {"num_hidden_layers": 1, "hidden_size": d_out},
            **_AUTO_MAP,
        },
    )
    lora_dir = tmp_path / "lora_vllm"
    res = export_lancet_peft_lora_streaming(
        src,
        lora_dir,
        {0: [_one_hot(d_out, 0), _one_hot(d_out, 2)]},
        lora_format="vllm",
        model_id="local_qwen3_vl_moe-Tenet-LoRA",
        base_model="local_qwen3_vl_moe",
        effective_lora_hub_id=None,
        probes_sha256=_PROBES,
        write_model_card=True,
    )
    assert res["vllm_3d_compatible"] is True
    state = load_file(str(lora_dir / "adapter_model.safetensors"))
    exp_norm = "base_model.model.model.language_model.layers.0.mlp.experts"
    gate_a = state[f"{exp_norm}.base_layer.lora_A.weight"]
    gate_b = state[f"{exp_norm}.base_layer.lora_B.weight"]
    assert tuple(gate_a.shape) == (experts * 2, d_out)
    assert tuple(gate_b.shape) == (2 * d_in, 2 * experts)

    cfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["base_model_name_or_path"] == str(src.resolve())

    readme = (lora_dir / "README.md").read_text(encoding="utf-8")
    assert "base_model_relation: adapter" in readme
    assert "pipeline_tag: image-text-to-text" in readme
    assert "--max-expert-lora-rank 2" in readme
    assert "--lora-2d-only" in readme


def test_lora_rank1_card_stale_name_or_path_and_recipe_base_model(tmp_path: Path) -> None:
    d_out, d_in, experts = 8, 4, 2
    torch.manual_seed(43)
    down = torch.randn(experts, d_out, d_in, dtype=torch.float32)
    gate_up = torch.randn(experts, 2 * d_in, d_out, dtype=torch.float32)
    src = _checkpoint(
        tmp_path / "stale_pod_ckpt",
        {
            "model.safetensors": {
                "model.layers.0.mlp.experts.down_proj": down,
                "model.layers.0.mlp.experts.gate_up_proj": gate_up,
            }
        },
        {
            "architectures": ["Qwen3MoeForCausalLM"],
            "num_hidden_layers": 1,
            "hidden_size": d_out,
            "_name_or_path": "/workspace/remote_pod/models/Qwen3-30B-A3B",
            **_AUTO_MAP,
        },
    )
    lora_dir = tmp_path / "lora_rank1"
    export_lancet_peft_lora_streaming(
        src,
        lora_dir,
        {0: [_one_hot(d_out, 0)]},
        lora_format="peft",
        model_id="stale_pod_ckpt-Tenet-LoRA",
        base_model=None,
        effective_lora_hub_id=None,
        probes_sha256=_PROBES,
        write_model_card=True,
    )
    cfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["r"] == 1
    assert cfg["base_model_name_or_path"] == str(src.resolve())

    readme = (lora_dir / "README.md").read_text(encoding="utf-8")
    assert "--max-lora-rank 1 --max-expert-lora-rank 1" in readme
    assert "--max-lora-rank 2" not in readme

    lora_hub_dir = tmp_path / "lora_hub"
    export_lancet_peft_lora_streaming(
        src,
        lora_hub_dir,
        {0: [_one_hot(d_out, 0)]},
        lora_format="peft",
        model_id="alice/Tenet-Qwen3-LoRA",
        base_model="Qwen/Qwen3-30B-A3B",
        effective_lora_hub_id="alice/Tenet-Qwen3-LoRA",
        probes_sha256=_PROBES,
        write_model_card=False,
    )
    recipe = json.loads((lora_hub_dir / "lancet_recipe.json").read_text(encoding="utf-8"))
    assert recipe["model_id"] == "alice/Tenet-Qwen3-LoRA"
    assert recipe["base_model"] == "Qwen/Qwen3-30B-A3B"
