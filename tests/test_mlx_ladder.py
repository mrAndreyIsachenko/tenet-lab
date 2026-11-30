"""Tests for the Tenet Strata-MLX ladder builder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.hub import build_mlx_ladder as mod  # noqa: E402

from sml.hub.model_card import TENET_MLX_REPOS  # noqa: E402

GLM = "Tenet-30B-A3B-GLM4.7-Unslop-v3"

# model_id -> (is_vlm, is_moe)
REGISTERED = {
    "Tenet-35B-A3B-Qwen3.6-Unslop-v3": (True, True),
    GLM: (False, True),
    "Tenet-26B-A3B-Inkling2-Unslop-v3": (True, True),
    "Tenet-26B-A4B-Gemma4-Unslop-v2": (True, True),
    "Tenet-24B-Mistral3.1-Unslop-v2": (True, False),
}


class _Shape:
    def __init__(self, tail: int) -> None:
        self.shape = (tail, tail)


class FakeModule:
    def __init__(self, tail: int = 256) -> None:
        self.weight = _Shape(tail)

    def to_quantized(self, *args, **kwargs):  # pragma: no cover - marker only
        return self


@pytest.mark.parametrize("model_id", sorted(REGISTERED))
def test_resolve_mlx_repo_spec_all_models(model_id: str) -> None:
    is_vlm, is_moe = REGISTERED[model_id]
    spec = mod.resolve_mlx_repo_spec(model_id)

    assert spec["model_id"] == model_id
    assert spec["mlx_repo_name"] == TENET_MLX_REPOS[model_id]
    assert spec["parent_repo_id"] == f"mr-andrey-isachenko/{model_id}"
    assert spec["mlx_repo_id"] == f"mr-andrey-isachenko/{TENET_MLX_REPOS[model_id]}"
    assert spec["is_vlm"] is is_vlm
    assert spec["is_moe"] is is_moe


def test_resolve_mlx_repo_spec_unknown_model_raises() -> None:
    with pytest.raises(ValueError):
        mod.resolve_mlx_repo_spec("Tenet-8B-Qwen3-Unslop-v2")


def test_predicate_freezes_structural_paths() -> None:
    predicate = mod.build_strata_quant_predicate()
    for path in (
        "model.vision_tower.blocks.0.attn.q_proj",
        "model.layers.0.self_attn.A_log",
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.router",
        "model.layers.0.mlp.shared_expert_gate",
    ):
        assert predicate(path, FakeModule()) is False


def test_predicate_router_bits_opt_in() -> None:
    predicate = mod.build_strata_quant_predicate(strata_config={"router_bits": 8})
    assert predicate("model.layers.0.mlp.gate", FakeModule())["bits"] == 8


def test_predicate_tiers() -> None:
    predicate = mod.build_strata_quant_predicate(
        {"q8_0_layers": [3], "q6_k_layers": [5], "selected_layers": [6]},
        is_moe=True,
    )
    assert predicate("model.layers.3.self_attn.o_proj", FakeModule())["bits"] == 8
    assert predicate("model.layers.5.self_attn.q_proj", FakeModule())["bits"] == 6
    assert predicate("model.layers.6.mlp.down_proj", FakeModule())["bits"] == 6
    assert predicate("model.layers.7.mlp.shared_expert.down_proj", FakeModule())["bits"] == 6
    assert predicate("lm_head", FakeModule())["bits"] == 6
    assert predicate("model.layers.9.mlp.switch_mlp.down_proj", FakeModule())["bits"] == 4


def test_predicate_group_size_mismatch_returns_false() -> None:
    predicate = mod.build_strata_quant_predicate()
    assert predicate("model.layers.0.self_attn.q_proj", FakeModule(100)) is False


def test_convert_checkpoint_to_mlx_invokes_runner(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def fake_run(argv, check):
        captured["argv"] = argv
        captured["check"] = check
        out = Path(argv[argv.index("-c") + 3])
        out.mkdir(parents=True, exist_ok=True)
        (out / "model.safetensors").write_bytes(b"x" * 128)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    out = tmp_path / "out"

    summary = mod.convert_checkpoint_to_mlx(
        ckpt,
        out,
        is_vlm=True,
        cka_recipe={"q8_0_layers": [1]},
        strata_config={"is_moe": True},
        mlx_python=Path("/usr/bin/python3"),
    )

    argv = captured["argv"]
    assert isinstance(argv, list) and argv[0] == "/usr/bin/python3"
    assert "mlx_vlm" in mod._INLINE_PREDICATE_RUNNER
    assert summary["shard_count"] == 1
    assert summary["total_size_bytes"] == 128
    assert summary["mode"] == "4bit"


def test_main_dry_run_does_not_touch_network(monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("network must not be touched during --dry-run")

    monkeypatch.setattr(mod, "_hf_snapshot_download", boom)
    assert mod.main(["--model-id", GLM, "--dry-run"]) == 0


def _capture_args(monkeypatch) -> dict:
    captured: dict = {}

    def fake_process(spec, args, token):
        captured["spec"] = spec
        captured["args"] = args
        captured["token"] = token
        return {"model_id": spec["model_id"]}

    monkeypatch.setattr(mod, "_process_mlx_model", fake_process)
    return captured


def test_cli_private_default(monkeypatch) -> None:
    captured = _capture_args(monkeypatch)
    mod.main(["--model-id", GLM, "--dry-run"])
    assert captured["args"].private is True


def test_cli_public_flag(monkeypatch) -> None:
    captured = _capture_args(monkeypatch)
    mod.main(["--model-id", f"{GLM},Tenet-35B-A3B-Qwen3.6-Unslop-v3", "--public"])
    assert captured["args"].private is False
    assert len([captured["spec"]]) == 1


def test_process_mlx_model_upload_flow(monkeypatch, tmp_path: Path) -> None:
    uploaded: dict = {}

    def fake_snapshot(repo_id, local_dir, token):
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "cka_quant_recipe.json").write_text(
            json.dumps({"q8_0_layers": [2]}), encoding="utf-8"
        )
        (local_dir / "strata.toml").write_text("edited_layers = [2]\n", encoding="utf-8")
        return local_dir

    def fake_convert(ckpt_dir, out_dir, **kwargs):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "weights.safetensors").write_bytes(b"y" * 64)
        return {
            "total_size_bytes": 64,
            "total_size_gb": 0.0001,
            "shard_count": 1,
            "mode": "4bit",
        }

    def fake_create_repo(repo_id, token, private):
        uploaded["create_repo"] = (repo_id, private, token)

    def fake_upload(folder, repo_id, token):
        uploaded["upload_folder"] = (Path(folder), repo_id, token)
        uploaded["files"] = sorted(p.name for p in Path(folder).iterdir())

    monkeypatch.setattr(mod, "_hf_snapshot_download", fake_snapshot)
    monkeypatch.setattr(mod, "_dequantize_checkpoint", lambda path: path)
    monkeypatch.setattr(mod, "convert_checkpoint_to_mlx", fake_convert)
    monkeypatch.setattr(mod, "_hf_create_repo", fake_create_repo)
    monkeypatch.setattr(mod, "_hf_upload_folder", fake_upload)
    monkeypatch.setattr(mod, "_load_card_metrics", lambda path: {})

    spec = mod.resolve_mlx_repo_spec(GLM)
    args = mod._build_parser().parse_args(
        ["--model-id", GLM, "--upload", "--work-dir", str(tmp_path)]
    )
    result = mod._process_mlx_model(spec, args, "token-123")

    assert uploaded["create_repo"] == (spec["mlx_repo_id"], True, "token-123")
    assert uploaded["upload_folder"][1] == spec["mlx_repo_id"]
    assert "README.md" in uploaded["files"]
    assert "cka_quant_recipe.json" in uploaded["files"]
    assert "strata.toml" in uploaded["files"]
    assert result["model_id"] == GLM


def test_dequantize_checkpoint_preserves_bf16_tekken_and_tokenizer(tmp_path: Path) -> None:
    """BF16 Mistral checkpoints carrying both tekken.json and tokenizer.json must pass
    through untouched (no symlink dir, no missing config.json or stripped tokenizer.json)."""
    snap = tmp_path / "hf_snapshot"
    snap.mkdir()
    (snap / "config.json").write_text(
        json.dumps(
            {"model_type": "mistral3", "architectures": ["Mistral3ForConditionalGeneration"]}
        ),
        encoding="utf-8",
    )
    (snap / "tekken.json").write_text("{}", encoding="utf-8")
    (snap / "tokenizer.json").write_text("{}", encoding="utf-8")

    out = mod._dequantize_checkpoint(snap)
    assert out == snap
    assert (out / "config.json").is_file()
    assert (out / "tokenizer.json").is_file()
