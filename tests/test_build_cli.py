"""Tests for the ``tenet build`` declarative compiler CLI."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from sml import build_cli, tenet_cli
from sml.hub import validator
from sml.surgery import fit_planner

REPO_ROOT = Path(__file__).resolve().parents[1]
RECIPES = REPO_ROOT / "recipes"


def _make_moe_fixture(root: Path, *, num_experts: int = 12) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(11)
    config = {
        "architectures": ["Qwen2MoeForCausalLM"],
        "hidden_size": 8,
        "intermediate_size": 16,
        "model_type": "qwen2_moe",
        "num_attention_heads": 2,
        "num_experts": num_experts,
        "num_hidden_layers": 1,
        "num_key_value_heads": 2,
        "vocab_size": 4,
        "_name_or_path": "",
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
            }
        ),
        encoding="utf-8",
    )
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "unk_token": "<unk>",
            "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3},
        },
    }
    (root / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    prefix = "model.layers.0"
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(4, 8),
        "lm_head.weight": torch.randn(4, 8),
        "model.norm.weight": torch.ones(8),
        f"{prefix}.self_attn.q_proj.weight": torch.randn(8, 8),
        f"{prefix}.self_attn.k_proj.weight": torch.randn(8, 8),
        f"{prefix}.self_attn.v_proj.weight": torch.randn(8, 8),
        f"{prefix}.self_attn.o_proj.weight": torch.randn(8, 8),
        f"{prefix}.mlp.gate.weight": torch.randn(num_experts, 8),
    }
    for expert in range(num_experts):
        expert_prefix = f"{prefix}.mlp.experts.{expert}"
        tensors[f"{expert_prefix}.gate_proj.weight"] = torch.randn(16, 8)
        tensors[f"{expert_prefix}.up_proj.weight"] = torch.randn(16, 8)
        tensors[f"{expert_prefix}.down_proj.weight"] = torch.randn(8, 16)
    save_file(tensors, str(root / "model.safetensors"), metadata={"format": "pt"})
    index = {"metadata": {}, "weight_map": {key: "model.safetensors" for key in tensors}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return root


def _write_recipe(path: Path, model: str, body: str) -> Path:
    header = f'model = "{model}"\noutput_dir = "{path.parent / "out"}"\n'
    path.write_text(header + body, encoding="utf-8")
    return path


def test_init_compact_moe_writes_valid_toml(tmp_path: Path) -> None:
    dest = tmp_path / "tenet.toml"
    assert tenet_cli.main(["build", "--init", "compact-moe", "-o", str(dest)]) == 0
    parsed = tomllib.loads(dest.read_text(encoding="utf-8"))
    recipe, _ = build_cli.load_build_recipe(dest)
    assert parsed["model"] == "Qwen/Qwen4-35B-A3B"
    assert recipe["compact"]["enabled"] is True
    assert recipe["compact"]["verify_ple"] is True
    assert recipe["surgery"]["lora_format"] == "gguf"


@pytest.mark.parametrize(
    ("filename", "model"),
    [
        ("qwen4_16b_compact.toml", "Qwen/Qwen4-35B-A3B"),
        ("gemma4_14b_compact.yml", "google/gemma-4-26B-A4B-it"),
    ],
)
def test_canonical_recipes_parse(filename: str, model: str) -> None:
    recipe, raw = build_cli.load_build_recipe(RECIPES / filename)
    assert recipe["model"] == model
    assert recipe["compact"]["enabled"] is True
    assert recipe["surgery"]["enabled"] is True
    assert recipe["surgery"]["preset"] == "terse-think"
    assert recipe["verify"]["provider_readiness"] is True
    assert recipe["verify"]["paired_safe_gate"] is True
    assert raw.strip()


def test_dry_run_is_zero_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    toml_path = tmp_path / "tenet.toml"
    assert tenet_cli.main(["build", "--init", "compact-moe", "-o", str(toml_path)]) == 0
    capsys.readouterr()

    def _fake_fit(*args: object, **kwargs: object) -> dict[str, object]:
        return {"recommended_experts": 112, "fits": True}

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(fit_planner, "plan_hardware_fit", _fake_fit)
    monkeypatch.setattr(build_cli, "plan_hardware_fit", _fake_fit, raising=False)

    rc = tenet_cli.main(["build", str(toml_path), "--dry-run", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == "tenet.build.v1"
    assert "tenet-lab/compact-moe" in payload["kernels"]


def test_execute_compact_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        validator,
        "verify_provider_readiness",
        lambda *args, **kwargs: {"ready": True, "errors": []},
    )
    fixture = _make_moe_fixture(tmp_path / "fixture")
    recipe_path = _write_recipe(
        tmp_path / "compact.toml",
        str(fixture),
        dedent_recipe(
            """
            [compact]
            enabled = true
            target_experts = 6
            verify_ple = false

            [surgery]
            enabled = false

            [verify]
            provider_readiness = true
            paired_safe_gate = true
            """
        ),
    )
    rc = tenet_cli.main(["build", str(recipe_path), "--json"])
    assert rc == 0
    capsys.readouterr()

    out_dir = tmp_path / "out"
    assert (out_dir / "tenet.toml").is_file()
    assert (out_dir / "build_manifest.json").is_file()
    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "## Reproducible Recipe" in readme
    manifest = json.loads((out_dir / "build_manifest.json").read_text(encoding="utf-8"))
    assert manifest["passed"] is True

    from safetensors import safe_open

    expert_keys: set[str] = set()
    for shard in sorted(out_dir.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as handle:
            expert_keys.update(handle.keys())
    experts = {
        key.split(".mlp.experts.")[1].split(".")[0] for key in expert_keys if ".mlp.experts." in key
    }
    assert len(experts) == 6
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert config.get("num_experts") in (None, 6)


def dedent_recipe(body: str) -> str:
    lines = [line.strip() for line in body.strip().splitlines()]
    return "\n".join(lines) + "\n"


def test_failing_eval_jsonl_gate_exits_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = _make_moe_fixture(tmp_path / "fixture-eval")
    bad_jsonl = tmp_path / "bad.jsonl"
    row = {"prompt": "Check bounds.", "chosen": "<think>loop forever"}
    bad_jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")
    recipe_path = _write_recipe(
        tmp_path / "gate.toml",
        str(fixture),
        (
            "[compact]\n"
            "enabled = true\n"
            "target_experts = 6\n"
            "verify_ple = false\n\n"
            "[surgery]\n"
            "enabled = false\n\n"
            "[verify]\n"
            "provider_readiness = false\n"
            "paired_safe_gate = true\n"
            "fail_on_regression = true\n"
            "min_clean_rate = 0.95\n"
            f'eval_jsonl = "{bad_jsonl}"\n'
        ),
    )
    rc = tenet_cli.main(["build", str(recipe_path), "--json"])
    capsys.readouterr()
    assert rc == 1


def test_completions_zsh_includes_build(capsys: pytest.CaptureFixture[str]) -> None:
    rc = tenet_cli.main(["completions", "zsh"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "build" in out
