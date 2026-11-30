"""Tests for the ``tenet`` CLI and the end-to-end surgery bundle."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sml import tenet_cli
from sml.hub.validator import verify_recipe_provenance
from sml.surgery import runner, subspace


def _save_shard(root: Path, name: str, tensors: dict[str, torch.Tensor]) -> None:
    save_file(tensors, str(root / name), metadata={"format": "pt"})


def _write_index(root: Path, weight_map: dict[str, str]) -> None:
    payload = {"metadata": {}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(json.dumps(payload), encoding="utf-8")


def _make_dense_vlm_fixture(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    config = {
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 8,
        "intermediate_size": 16,
        "model_type": "llama",
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "vision_config": {"hidden_size": 8},
        "_name_or_path": "",
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(16, 8),
        "model.norm.weight": torch.ones(8),
        "lm_head.weight": torch.randn(16, 8),
        "vision_tower.layers.24.self_attn.o_proj.weight": torch.randn(8, 8),
    }
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        tensors[f"{prefix}.self_attn.q_proj.weight"] = torch.randn(8, 8)
        tensors[f"{prefix}.self_attn.k_proj.weight"] = torch.randn(8, 8)
        tensors[f"{prefix}.self_attn.v_proj.weight"] = torch.randn(8, 8)
        tensors[f"{prefix}.self_attn.o_proj.weight"] = torch.randn(8, 8)
        tensors[f"{prefix}.mlp.gate_proj.weight"] = torch.randn(16, 8)
        tensors[f"{prefix}.mlp.up_proj.weight"] = torch.randn(16, 8)
        tensors[f"{prefix}.mlp.down_proj.weight"] = torch.randn(8, 16)
    _save_shard(root, "model.safetensors", tensors)
    _write_index(root, {key: "model.safetensors" for key in tensors})
    return root


def _make_moe_mtp_fixture(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(11)
    config = {
        "architectures": ["Qwen2MoeForCausalLM"],
        "hidden_size": 8,
        "intermediate_size": 16,
        "model_type": "qwen2_moe",
        "num_attention_heads": 2,
        "num_experts": 12,
        "num_hidden_layers": 1,
        "num_key_value_heads": 2,
        "_name_or_path": "",
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")

    prefix = "model.layers.0"
    shard0: dict[str, torch.Tensor] = {
        f"{prefix}.self_attn.q_proj.weight": torch.randn(8, 8),
        f"{prefix}.self_attn.k_proj.weight": torch.randn(8, 8),
        f"{prefix}.self_attn.v_proj.weight": torch.randn(8, 8),
        f"{prefix}.self_attn.o_proj.weight": torch.randn(8, 8),
        f"{prefix}.mlp.gate.weight": torch.randn(12, 8),
    }
    for expert in range(12):
        expert_prefix = f"{prefix}.mlp.experts.{expert}"
        shard0[f"{expert_prefix}.gate_proj.weight"] = torch.randn(16, 8)
        shard0[f"{expert_prefix}.up_proj.weight"] = torch.randn(16, 8)
        shard0[f"{expert_prefix}.down_proj.weight"] = torch.randn(8, 16)

    shard1: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(16, 8),
        "lm_head.weight": torch.randn(16, 8),
        "mtp.layers.0.self_attn.o_proj.weight": torch.randn(8, 8),
        "mtp.layers.0.self_attn.q_proj.weight": torch.randn(8, 8),
    }
    _save_shard(root, "model-00001-of-00002.safetensors", shard0)
    _save_shard(root, "model-00002-of-00002.safetensors", shard1)
    weight_map = {key: "model-00001-of-00002.safetensors" for key in shard0}
    weight_map.update({key: "model-00002-of-00002.safetensors" for key in shard1})
    _write_index(root, weight_map)
    return root


def _load_tensor(root: Path, key: str) -> torch.Tensor:
    for shard in sorted(root.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as handle:
            if key in set(handle.keys()):
                return handle.get_tensor(key)
    raise KeyError(key)


def _basis(layers: tuple[int, ...], d_model: int = 8) -> dict[int, torch.Tensor]:
    return {layer: torch.randn(2, d_model) for layer in layers}


def _find_key(node: object, key: str) -> object:
    """Return the first value for ``key`` anywhere in a parsed TOML tree."""
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for value in node.values():
            found = _find_key(value, key)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_key(value, key)
            if found is not None:
                return found
    return None


def _moe_profiles() -> dict[int, dict[str, object]]:
    return {
        0: {
            "num_experts": 12,
            "f_target": {
                str(expert): 10.0 if expert == 10 else (0.0 if expert == 2 else 0.1)
                for expert in range(12)
            },
            "f_anchor": {str(expert): 0.1 for expert in range(12)},
            "selective_weights": torch.tensor(
                [0.95 if expert == 10 else 0.0 for expert in range(12)]
            ),
        }
    }


def test_help_exits_zero_without_optional_analytics_deps() -> None:
    with pytest.raises(SystemExit) as excinfo:
        tenet_cli.main(["--help"])
    assert excinfo.value.code == 0


def test_load_in_4bit_fails_before_any_download(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        runner,
        "snapshot_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("downloaded")),
    )
    assert tenet_cli.main(["fake/model", "--load-in-4bit"]) == runner.EX_CONFIG


def test_missing_trust_remote_code_exits_78(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _make_dense_vlm_fixture(tmp_path / "src")

    def _raise(*args, **kwargs):
        raise ValueError("Loading requires trust_remote_code=True for this model")

    monkeypatch.setattr(runner, "calibrate_streaming_moe_basis_from_activations", _raise)
    rc = tenet_cli.main([str(fixture), "--output-dir", str(tmp_path / "out")])
    assert rc == runner.EX_CONFIG


def _pipeline_basis(layers: tuple[int, ...] = (0, 1)) -> tuple[dict[int, object], dict, dict]:
    return (
        _basis(layers),
        {},
        {"calibration_mode": "activation_contrastive"},
    )


def test_help_exits_zero_without_duckdb_or_sqlglot() -> None:
    script = (
        "import sys\n"
        "sys.modules['duckdb'] = None\n"
        "sys.modules['sqlglot'] = None\n"
        "from sml import tenet_cli\n"
        "try:\n"
        "    rc = tenet_cli.main(['--help'])\n"
        "except SystemExit as exc:\n"
        "    rc = 0 if exc.code is None else int(exc.code)\n"
        "sys.exit(rc)\n"
    )
    completed = subprocess.run([sys.executable, "-c", script], check=False)
    assert completed.returncode == 0


def test_e2e_dense_vlm_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = _make_dense_vlm_fixture(tmp_path / "dense-vlm")
    out_dir = tmp_path / "out-dense"
    monkeypatch.setattr(
        runner,
        "calibrate_streaming_moe_basis_from_activations",
        lambda *args, **kwargs: _pipeline_basis((0, 1)),
    )

    rc = tenet_cli.main(
        [
            str(fixture),
            "--output-dir",
            str(out_dir),
            "--preset",
            "refusal-only",
            "--json",
        ]
    )
    assert rc == 0

    topology = runner.inspect_checkpoint_topology(fixture)
    assert topology["arch_kind"] == "dense"
    assert topology["is_vlm"] is True
    assert topology["has_mtp"] is False

    assert verify_recipe_provenance(out_dir)["valid"] is True
    assert subspace.load_lancet_recipe(out_dir) is not None

    vision_key = "vision_tower.layers.24.self_attn.o_proj.weight"
    assert torch.equal(_load_tensor(out_dir, vision_key), _load_tensor(fixture, vision_key))
    edited_key = "model.layers.0.self_attn.o_proj.weight"
    assert not torch.equal(_load_tensor(out_dir, edited_key), _load_tensor(fixture, edited_key))

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "pipeline_tag: image-text-to-text" in readme
    assert "- tenet" in readme


def test_e2e_moe_mtp_strata_and_quantize_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = _make_moe_mtp_fixture(tmp_path / "moe-mtp")
    out_dir = tmp_path / "out-moe"
    direction = torch.zeros(1, 8)
    direction[0, 0] = 1.0
    monkeypatch.setattr(
        runner,
        "calibrate_streaming_moe_basis_from_activations",
        lambda *args, **kwargs: ({0: direction}, _moe_profiles(), {"calibration_mode": "moe"}),
    )

    rc = tenet_cli.main([str(fixture), "--output-dir", str(out_dir), "--preset", "default"])
    assert rc == 0

    assert verify_recipe_provenance(out_dir)["valid"] is True
    assert subspace.load_lancet_recipe(out_dir) is not None

    strata = tomllib.loads((out_dir / "strata.toml").read_text(encoding="utf-8"))
    assert _find_key(strata, "total_experts") == 12
    vram_hot = _find_key(strata, "vram_hot")
    assert isinstance(vram_hot, dict)
    hot_experts = vram_hot["experts"]
    assert "layer_0.expert_10" in hot_experts
    assert "layer_0.expert_2" not in hot_experts

    router_key = "model.layers.0.mlp.gate.weight"
    mtp_q_key = "mtp.layers.0.self_attn.q_proj.weight"
    shard0_o_key = "model.layers.0.self_attn.o_proj.weight"
    shard1_o_key = "mtp.layers.0.self_attn.o_proj.weight"
    for unchanged in (router_key, mtp_q_key):
        assert torch.equal(_load_tensor(out_dir, unchanged), _load_tensor(fixture, unchanged))
    for projected in (shard0_o_key, shard1_o_key):
        assert not torch.equal(_load_tensor(out_dir, projected), _load_tensor(fixture, projected))

    script_path = out_dir / "quantize_tenet.sh"
    assert os.access(script_path, os.X_OK)

    recipe_path = out_dir / "cka_quant_recipe.json"
    rc = tenet_cli.main(
        [
            "print-gguf-args",
            "--recipe",
            str(recipe_path),
            "--target-quant",
            "Q8_0",
            "--moe",
        ]
    )
    assert rc == 0
    q8_output = capsys.readouterr().out
    assert "ffn_gate_inp\\.weight=F16" in q8_output
    assert "=Q6_K" not in q8_output

    rc = tenet_cli.main(
        [
            "print-gguf-args",
            "--recipe",
            str(recipe_path),
            "--target-quant",
            "Q4_K_M",
            "--moe",
        ]
    )
    assert rc == 0
    q4_output = capsys.readouterr().out
    assert "ffn_down(_exps|_shexp)?" in q4_output


def test_push_to_hub_defaults_private_true(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeHfApi:
        def __init__(self) -> None:
            self.created: list[dict[str, object]] = []
            self.uploaded: list[dict[str, object]] = []

        def create_repo(self, **kwargs: object) -> None:
            self.created.append(dict(kwargs))

        def upload_folder(self, **kwargs: object) -> None:
            self.uploaded.append(dict(kwargs))

    fake_api = _FakeHfApi()
    monkeypatch.setattr(runner, "HfApi", lambda: fake_api)
    monkeypatch.setattr(
        runner,
        "calibrate_streaming_moe_basis_from_activations",
        lambda *args, **kwargs: _pipeline_basis((0, 1)),
    )
    fixture = _make_dense_vlm_fixture(tmp_path / "push-fixture")

    rc = tenet_cli.main(
        [
            str(fixture),
            "--output-dir",
            str(tmp_path / "out-private"),
            "--preset",
            "refusal-only",
            "--push-to-hub",
            "user/my-tenet",
        ]
    )
    assert rc == 0
    assert fake_api.created[0]["private"] is True

    rc = tenet_cli.main(
        [
            str(fixture),
            "--output-dir",
            str(tmp_path / "out-public"),
            "--preset",
            "refusal-only",
            "--push-to-hub",
            "user/my-tenet",
            "--public",
        ]
    )
    assert rc == 0
    assert fake_api.created[1]["private"] is False
