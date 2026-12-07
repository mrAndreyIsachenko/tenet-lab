"""Unit tests for streaming REAP/HOPE MoE expert pruning and tenet compact CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")
pytest.importorskip("sml.tenet_cli")

from safetensors.torch import load_file, save_file  # noqa: E402

from sml.surgery.compact import (  # noqa: E402
    compact_moe_checkpoint_streaming,
    plan_moe_compaction,
)
from sml.tenet_cli import main  # noqa: E402


def _write_checkpoint(
    root: Path,
    shards: dict[str, dict[str, torch.Tensor]],
    config: dict,
    extra: dict[str, bytes] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for shard, tensors in shards.items():
        save_file(tensors, str(root / shard))
        for name in tensors:
            weight_map[name] = shard
    index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    for name, payload in (extra or {}).items():
        (root / name).write_bytes(payload)
    return root


def _load_all(root: Path) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for path in sorted(root.glob("*.safetensors")):
        if path.name == "mtp.safetensors":
            continue
        tensors.update(load_file(str(path)))
    return tensors


def _packed_checkpoint(root: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    torch.manual_seed(7)
    pre = "model.language_model.layers.0"
    gate = torch.rand(8, 16) + 0.5
    gate[[1, 3, 5, 7]] *= 10.0
    bias = torch.zeros(8)
    gate_up = torch.rand(8, 24, 16) + 0.5
    down = torch.rand(8, 16, 12) + 0.5
    down[[1, 3, 5, 7]] *= 10.0
    shared = torch.rand(16, 12)
    shared_gate = torch.rand(1, 16)
    ple = torch.rand(32, 8)
    shard1 = {
        f"{pre}.mlp.gate.weight": gate,
        f"{pre}.mlp.gate.e_score_correction_bias": bias,
        f"{pre}.mlp.experts.gate_up_proj": gate_up,
    }
    shard2 = {
        f"{pre}.mlp.experts.down_proj": down,
        f"{pre}.mlp.shared_expert.down_proj.weight": shared,
        f"{pre}.mlp.shared_expert_gate.weight": shared_gate,
        "model.language_model.ple.ple_embedding.weight": ple,
    }
    config = {"text_config": {"num_experts": 8, "num_experts_per_tok": 4}}
    _write_checkpoint(
        root,
        {"model-00001-of-00002.safetensors": shard1, "model-00002-of-00002.safetensors": shard2},
        config,
        extra={"mtp.safetensors": b"mtp-preserved-bytes"},
    )
    src = {**shard1, **shard2}
    return root, src


def test_packed_3d_qwen_vlm_layout_selects_and_slices(tmp_path: Path) -> None:
    root, src = _packed_checkpoint(tmp_path / "ckpt")
    out = tmp_path / "out"
    report = compact_moe_checkpoint_streaming(root, out, target_experts=4)
    pre = "model.language_model.layers.0"

    assert report["schema_version"] == "tenet.compact.v1"
    assert report["layers"]["0"]["keep_indices"] == [1, 3, 5, 7]
    assert report["num_experts"] == 8 and report["target_experts"] == 4

    out_tensors = _load_all(out)
    ordered = [1, 3, 5, 7]
    for suffix in (
        ".mlp.gate.weight",
        ".mlp.gate.e_score_correction_bias",
        ".mlp.experts.gate_up_proj",
        ".mlp.experts.down_proj",
    ):
        actual = out_tensors[f"{pre}{suffix}"]
        expected = src[f"{pre}{suffix}"].index_select(0, torch.tensor(ordered))
        assert tuple(actual.shape)[0] == 4
        assert torch.equal(actual, expected)

    for suffix in (
        ".mlp.shared_expert.down_proj.weight",
        ".mlp.shared_expert_gate.weight",
    ):
        assert torch.equal(out_tensors[f"{pre}{suffix}"], src[f"{pre}{suffix}"])
    ple_key = "model.language_model.ple.ple_embedding.weight"
    assert torch.equal(out_tensors[ple_key], src[ple_key])
    assert (out / "mtp.safetensors").read_bytes() == b"mtp-preserved-bytes"

    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["text_config"]["num_experts"] == 4
    assert config["text_config"]["num_experts_per_tok"] == 4

    index = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    expected_size = sum(t.numel() * t.element_size() for t in out_tensors.values())
    assert index["metadata"]["total_size"] == expected_size
    assert all(name in index["weight_map"] for name in out_tensors)

    written_report = json.loads((out / "compact_report.json").read_text(encoding="utf-8"))
    assert written_report["schema_version"] == "tenet.compact.v1"
    assert sorted(written_report["shards_written"]) == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]


def _unpacked_checkpoint(root: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    tensors: dict[str, torch.Tensor] = {}
    tensors["model.layers.0.mlp.gate.weight"] = torch.ones(6, 16)
    for expert in range(6):
        for proj, shape in (
            ("gate_proj", (24, 16)),
            ("up_proj", (24, 16)),
            ("down_proj", (16, 12)),
        ):
            key = f"model.layers.0.mlp.experts.{expert}.{proj}.weight"
            tensors[key] = torch.full(shape, 1.0)
    config = {"num_experts": 6, "num_experts_per_tok": 3}
    _write_checkpoint(root, {"model-00001-of-00001.safetensors": tensors}, config)
    return root, tensors


def test_unpacked_2d_layout_activity_override_remaps_experts(tmp_path: Path) -> None:
    root, src = _unpacked_checkpoint(tmp_path / "ckpt")
    out = tmp_path / "out"
    profile = {"layer_0": [10.0, 0.0, 10.0, 0.0, 0.0, 10.0]}
    report = compact_moe_checkpoint_streaming(root, out, target_experts=3, activity_profile=profile)
    assert report["layers"]["0"]["keep_indices"] == [0, 2, 5]

    out_tensors = _load_all(out)
    names = set(out_tensors)
    for new_index, old_expert in enumerate([0, 2, 5]):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            new_key = f"model.layers.0.mlp.experts.{new_index}.{proj}.weight"
            old_key = f"model.layers.0.mlp.experts.{old_expert}.{proj}.weight"
            assert torch.equal(out_tensors[new_key], src[old_key])
    for dropped in (3, 4, 5):
        assert not any(f".experts.{dropped}." in name for name in names)
    gate = out_tensors["model.layers.0.mlp.gate.weight"]
    assert tuple(gate.shape) == (3, 16)

    index = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert not any(f".experts.{dropped}." in name for name in index["weight_map"])
    assert sum(".down_proj.weight" in name for name in index["weight_map"]) == 3


def _tie_break_checkpoint(root: Path) -> Path:
    gate = torch.zeros(3, 4)
    gate[0, 0] = 1.0
    gate[1, 0] = 1.0
    gate[2, 1] = 0.9
    tensors = {"model.layers.0.mlp.gate.weight": gate}
    for expert in range(3):
        tensors[f"model.layers.0.mlp.experts.{expert}.down_proj.weight"] = torch.ones(4, 4)
    config = {"num_experts": 3, "num_experts_per_tok": 2}
    _write_checkpoint(root, {"model-00001-of-00001.safetensors": tensors}, config)
    return root


def test_hope_diversity_penalty_avoids_redundant_clones(tmp_path: Path) -> None:
    root = _tie_break_checkpoint(tmp_path / "ckpt")
    redundant = plan_moe_compaction(root, target_experts=2, diversity_penalty=0.0)
    diverse = plan_moe_compaction(root, target_experts=2, diversity_penalty=0.5)
    assert redundant["layers"]["0"]["keep_indices"] == [0, 1]
    assert diverse["layers"]["0"]["keep_indices"] == [0, 2]


def test_tenet_compact_cli_dry_run_full_and_invalid(tmp_path: Path) -> None:
    root, _ = _packed_checkpoint(tmp_path / "ckpt")

    dry_code = main(["compact", str(root), "--target-experts", "4", "--dry-run", "--json"])
    assert dry_code == 0
    assert not (tmp_path / "out").exists()

    full_code = main(
        [
            "compact",
            str(root),
            "--target-experts",
            "4",
            "--output-dir",
            str(tmp_path / "out"),
            "--json",
        ]
    )
    assert full_code == 0
    assert (tmp_path / "out" / "compact_report.json").exists()

    invalid = main(["compact", str(root), "--target-experts", "99", "--dry-run"])
    assert invalid == 78


def test_mtp_moe_layer_is_compacted_for_gguf_parity(tmp_path: Path) -> None:
    root, src = _packed_checkpoint(tmp_path / "ckpt")
    mtp_gate = torch.rand(8, 16) + 0.5
    mtp_gate[[0, 2, 4, 6]] *= 10.0
    mtp_gate_up = torch.rand(8, 24, 16) + 0.5
    mtp_down = torch.rand(8, 16, 12) + 0.5
    mtp_down[[0, 2, 4, 6]] *= 10.0
    mtp_shared = torch.rand(16, 12)
    mtp_fc = torch.rand(16, 32)
    shard2 = load_file(str(root / "model-00002-of-00002.safetensors"))
    mtp_tensors = {
        "mtp.fc.weight": mtp_fc,
        "mtp.layers.0.mlp.gate.weight": mtp_gate,
        "mtp.layers.0.mlp.experts.gate_up_proj": mtp_gate_up,
        "mtp.layers.0.mlp.experts.down_proj": mtp_down,
        "mtp.layers.0.mlp.shared_expert.down_proj.weight": mtp_shared,
    }
    shard2.update(mtp_tensors)
    save_file(shard2, str(root / "model-00002-of-00002.safetensors"))
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    for k in mtp_tensors:
        index["weight_map"][k] = "model-00002-of-00002.safetensors"
    (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    out = tmp_path / "out"
    report = compact_moe_checkpoint_streaming(root, out, target_experts=4)
    assert report["layers"]["0"]["keep_indices"] == [1, 3, 5, 7]
    assert report["layers"]["mtp.0"]["keep_indices"] == [0, 2, 4, 6]

    out_tensors = _load_all(out)
    assert tuple(out_tensors["mtp.layers.0.mlp.gate.weight"].shape) == (4, 16)
    assert tuple(out_tensors["mtp.layers.0.mlp.experts.gate_up_proj"].shape) == (4, 24, 16)
    assert tuple(out_tensors["mtp.layers.0.mlp.experts.down_proj"].shape) == (4, 16, 12)
    assert torch.equal(out_tensors["mtp.fc.weight"], mtp_fc)
    assert torch.equal(out_tensors["mtp.layers.0.mlp.shared_expert.down_proj.weight"], mtp_shared)
    assert torch.equal(
        out_tensors["model.language_model.layers.0.mlp.shared_expert.down_proj.weight"],
        src["model.language_model.layers.0.mlp.shared_expert.down_proj.weight"],
    )


def test_compact_cli_resolves_hf_repo_id_via_snapshot_download(tmp_path: Path, monkeypatch) -> None:
    import huggingface_hub

    from sml.tenet_cli import main

    root, _ = _packed_checkpoint(tmp_path / "ckpt")
    calls: list[dict[str, object]] = []

    def _fake_snapshot_download(**kwargs: object) -> str:
        calls.append(dict(kwargs))
        return str(root)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)

    out_dir = tmp_path / "compact_out"
    code = main(
        [
            "compact",
            "Qwen/Qwen3.6-35B-A3B",
            "--target-experts",
            "4",
            "--output-dir",
            str(out_dir),
            "--revision",
            "rev-abc",
            "--json",
        ]
    )
    assert code == 0
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "Qwen/Qwen3.6-35B-A3B"
    assert calls[0]["revision"] == "rev-abc"
    assert (out_dir / "compact_report.json").is_file()
