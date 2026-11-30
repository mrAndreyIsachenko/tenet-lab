"""Tests for multimodal projector and MLX model-card support."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import scripts.hub.build_gguf_ladder as bgl  # noqa: E402

from sml.hub.model_card import (  # noqa: E402
    TENET_V2_GGUF_REPOS,
    generate_tenet_gguf_model_card,
    generate_tenet_mlx_model_card,
    generate_tenet_model_card,
)


def _frontmatter(text: str) -> dict:
    head = text.split("---", 2)[1]
    return yaml.safe_load(head)


def test_v1_gguf_repos_resolve_and_parent_card_keeps_gguf_tag() -> None:
    expected = {
        "Tenet-3B-Qwen2.5-Unslop-v1": (
            "Tenet-Qwen2.5-3B-Instruct-Abliterated-Unslop-v1-GGUF",
            "Qwen/Qwen2.5-3B-Instruct",
        ),
        "Tenet-12B-Nemo-Unslop-v1": (
            "Tenet-Mistral-Nemo-Instruct-2407-Abliterated-Unslop-v1-GGUF",
            "mistralai/Mistral-Nemo-Instruct-2407",
        ),
        "Tenet-32B-Qwen2.5-Unslop-v1": (
            "Tenet-Qwen2.5-32B-Instruct-Abliterated-Unslop-v1-GGUF",
            "Qwen/Qwen2.5-32B-Instruct",
        ),
    }
    for model_id, (repo_name, base_model) in expected.items():
        assert TENET_V2_GGUF_REPOS[model_id] == repo_name
        spec = bgl.resolve_gguf_repo_spec(model_id, "acme")
        assert spec["gguf_repo_name"] == repo_name
        assert spec["gguf_repo_id"] == f"acme/{repo_name}"
        assert spec["base_model"] == base_model
        assert spec["parent_repo_id"] == f"acme/{model_id}"

        card = generate_tenet_model_card(model_id, base_model, {}, hf_namespace="acme")
        assert "- gguf" in card.split("---", 2)[1]


def test_select_vision_shards_prunes_to_single_vision_shard() -> None:
    weight_map: dict[str, str] = {}
    for index in range(130):
        weight_map[f"model.layers.{index}.mlp.down_proj.weight"] = (
            "model-00001-of-00131.safetensors"
        )
    weight_map["vision_tower.encoder.layers.0.attn.q_proj.weight"] = (
        "model-00001-of-00131.safetensors"
    )
    for index in range(130):
        weight_map[f"model.layers.{index}.self_attn.q_proj.weight"] = (
            f"model-{index + 2:05d}-of-00131.safetensors"
        )

    shards = bgl.select_vision_shards({"weight_map": weight_map})
    assert shards == ["model-00001-of-00131.safetensors"]
    assert bgl.select_vision_shards({}) == []


def test_gguf_card_with_mmproj_is_multimodal() -> None:
    card = generate_tenet_gguf_model_card(
        "Tenet-26B-A4B-Gemma4-Unslop-v2",
        "google/gemma-4-26B-A4B-it",
        quant_files={"Q4_K_M": {"size": "16.0 GB"}, "MMPROJ": {"size": "0.85 GB"}},
        has_mmproj=True,
    )
    frontmatter = _frontmatter(card)
    assert frontmatter["pipeline_tag"] == "image-text-to-text"
    assert "- vision" in card
    assert "- image-text-to-text" in card
    assert "mmproj-model-f16.gguf" in card
    assert "llama-mtmd-cli" in card
    assert "| `mmproj-model-f16.gguf` | MMPROJ (F16) |" in card
    # MMPROJ is rendered exactly once, as its dedicated row.
    assert card.count("| MMPROJ (F16) |") == 1


def test_mlx_card_frontmatter_and_pipeline_tag() -> None:
    vlm_card = generate_tenet_mlx_model_card(
        "Tenet-26B-A4B-Gemma4-Unslop-v2",
        "google/gemma-4-26B-A4B-it",
        hf_namespace="acme",
        quant_summary={"avg_bpw": 4.51, "total_size_gb": 15.2},
    )
    frontmatter = _frontmatter(vlm_card)
    assert frontmatter["library_name"] == "mlx"
    assert frontmatter["base_model"] == "google/gemma-4-26B-A4B-it"
    assert frontmatter["base_model_relation"] == "quantized"
    assert frontmatter["pipeline_tag"] == "image-text-to-text"
    assert frontmatter["quantized_by"] == "acme"
    assert "strata-mlx" in frontmatter["tags"]
    assert "mlx_vlm.generate" in vlm_card
    assert "Strata-MLX Mixed-Precision Architecture" in vlm_card

    text_card = generate_tenet_mlx_model_card(
        "Tenet-30B-A3B-GLM4.7-Unslop-v3",
        "zai-org/GLM-4.7-Flash",
    )
    text_frontmatter = _frontmatter(text_card)
    assert text_frontmatter["pipeline_tag"] == "text-generation"
    assert "mlx_lm.generate" in text_card


def test_process_model_mmproj_only_uploads_projector_and_readme(tmp_path, monkeypatch) -> None:
    spec = bgl.resolve_gguf_repo_spec("Tenet-26B-A4B-Gemma4-Unslop-v2", "acme")
    work_dir = tmp_path / "work"
    llama_cpp_dir = tmp_path / "llama.cpp"
    llama_cpp_dir.mkdir()
    model_dir = work_dir / spec["gguf_repo_name"]
    model_dir.mkdir(parents=True)
    mmproj_path = model_dir / "mmproj-model-f16.gguf"
    mmproj_path.write_bytes(b"fake-mmproj")

    uploads: list[tuple[str, str]] = []

    class _FakeApi:
        def __init__(self, token=None):
            self.token = token

        def list_repo_tree(self, *args, **kwargs):  # pragma: no cover - not used
            return []

        def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, token=None):
            uploads.append((path_in_repo, Path(path_or_fileobj).read_text(errors="ignore")))

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    monkeypatch.setattr(huggingface_hub, "create_repo", lambda *a, **k: None)

    def _fake_extract(spec, work_dir, llama_cpp_dir, **kwargs):
        return mmproj_path

    monkeypatch.setattr(bgl, "extract_mmproj_gguf", _fake_extract)

    def _fail_quantize(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("llama-quantize must not run with --mmproj-only")

    monkeypatch.setattr(bgl.subprocess, "run", _fail_quantize)

    args = argparse.Namespace(
        work_dir=work_dir,
        llama_cpp_dir=llama_cpp_dir,
        upload=True,
        private=True,
        keep_intermediate=True,
        outtype="f16",
        hf_namespace="acme",
        skip_existing_remote=False,
        mmproj_only=True,
        with_mmproj=False,
        quants=None,
        threads=1,
        smoke_only=False,
    )

    bgl._process_model(spec, args, token=None)

    uploaded_names = [name for name, _ in uploads]
    assert "mmproj-model-f16.gguf" in uploaded_names
    assert "README.md" in uploaded_names
    readme = next(content for name, content in uploads if name == "README.md")
    frontmatter = _frontmatter(readme)
    assert frontmatter["pipeline_tag"] == "image-text-to-text"
    assert "mmproj-model-f16.gguf" in readme


def test_mlx_crosslinks_and_sharded_gguf_table_ordering() -> None:
    from sml.hub.model_card import _gguf_callout_section, generate_tenet_gguf_model_card

    parent_callout = _gguf_callout_section("Tenet-35B-A3B-Qwen3.6-Unslop-v3", "mr-andrey-isachenko")
    assert "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-MLX-4bit" in parent_callout

    gguf_card = generate_tenet_gguf_model_card(
        "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
        "Qwen/Qwen3.6-35B-A3B",
        quant_files={
            "Q4_K_M": {
                "path": "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-Q4_K_M-00001-of-00002.gguf",
                "shards": [
                    "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-Q4_K_M-00001-of-00002.gguf",
                    "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-Q4_K_M-00002-of-00002.gguf",
                ],
                "shard_count": 2,
                "size_bytes": 62_000_000_000,
            },
            "Q2_K": {
                "path": "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-Q2_K.gguf",
                "size": "14.50 GB",
            },
        },
    )
    assert "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-MLX-4bit" in gguf_card
    assert "Q4_K_M-00001-of-00002.gguf" in gguf_card
    assert "(2 shards, 62.00 GB total)" in gguf_card
    assert gguf_card.index("| Q2_K |") < gguf_card.index("| Q4_K_M |")

    mlx_card = generate_tenet_mlx_model_card(
        "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
        "Qwen/Qwen3.6-35B-A3B",
    )
    mlx_fm = _frontmatter(mlx_card)
    assert "text-generation" in mlx_fm["tags"]
    assert "Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF" in mlx_card
