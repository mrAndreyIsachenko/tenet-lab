"""Citation parity and hub-card refresh regression tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.hub import refresh_hub_cards as refresh  # noqa: E402

from sml.hub import citations, model_card  # noqa: E402

ARXIV = "2612.01234"
DOI = "10.5281/zenodo.1234567"
ARXIV_TAG = f"- arxiv:{ARXIV}"
DOI_TAG = f"- doi:{DOI}"
BASE_ID = "Tenet-8B-Qwen3-Unslop-v2"


def test_citations_manifest_matches_cff_and_zenodo() -> None:
    manifest = citations.load_citations_manifest()
    cff = yaml.safe_load((REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    zenodo = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))

    assert manifest["version"] == cff["version"] == zenodo["version"]
    assert manifest["software_title"] == cff["title"]
    assert manifest["zenodo_title"] == zenodo["title"]

    authors = " ".join(
        f"{a.get('given-names', '')} {a.get('family-names', '')}" for a in cff["authors"]
    )
    assert "Andrey" in authors
    assert "Isachenko" in authors
    assert any("Isachenko, Andrey" in c["name"] for c in zenodo["creators"])


def test_normalize_arxiv_and_doi_valid_inputs() -> None:
    assert citations.normalize_arxiv_id(f"arxiv:{ARXIV}") == ARXIV
    assert citations.normalize_arxiv_id(f"https://arxiv.org/abs/{ARXIV}") == ARXIV
    assert citations.normalize_arxiv_id(f"  {ARXIV}  ") == ARXIV
    assert citations.normalize_arxiv_id(None) is None
    assert citations.normalize_arxiv_id("   ") is None

    assert citations.normalize_doi(f"doi:{DOI}") == DOI
    assert citations.normalize_doi(f"https://doi.org/{DOI}") == DOI
    assert citations.normalize_doi(None) is None


def test_normalize_rejects_invalid_ids() -> None:
    with pytest.raises(ValueError):
        citations.normalize_arxiv_id("not-an-arxiv")
    with pytest.raises(ValueError):
        citations.normalize_doi("not-a-doi")


def test_model_card_generators_embed_citations() -> None:
    cards = {
        "base": model_card.generate_tenet_model_card(
            BASE_ID, "Qwen/Qwen3-8B", {}, arxiv_id=ARXIV, doi=DOI
        ),
        "gguf": model_card.generate_tenet_gguf_model_card(
            BASE_ID, "Qwen/Qwen3-8B", arxiv_id=ARXIV, doi=DOI
        ),
        "mlx": model_card.generate_tenet_mlx_model_card(
            BASE_ID,
            "Qwen/Qwen3-8B",
            mlx_repo_name="Tenet-Qwen3-8B-Abliterated-Unslop-v2-MLX-4bit",
            arxiv_id=ARXIV,
            doi=DOI,
        ),
        "community": model_card.generate_community_tenet_model_card(
            "someone/my-model", "Qwen/Qwen3-8B", arxiv_id=ARXIV, doi=DOI
        ),
    }
    for name, card in cards.items():
        assert ARXIV_TAG in card, name
        assert DOI_TAG in card, name
        assert "pip install tenet-lab" in card, name
        assert "n/a" not in card.split("## Citation", 1)[1], name
        if name != "base":
            assert "n/a" not in card, name


def test_render_dataset_card_embeds_citations() -> None:
    from scripts.data.export_tenet_datasets import render_dataset_card

    card = render_dataset_card(
        "contrast_trianchor",
        {"train": 10},
        "mr-andrey-isachenko",
        arxiv_id=ARXIV,
        doi=DOI,
    )
    assert ARXIV_TAG in card
    assert DOI_TAG in card
    assert "pip install tenet-lab" in card
    assert "n/a" not in card


def test_all_fifteen_gguf_repos_registered() -> None:
    repos = refresh.GGUF_REPOS
    assert len(repos) == 15
    assert "Tenet-8B-Llama3.1-Unslop-v1-CKA-GGUF" in repos
    v1 = [name for name in repos if name.endswith("-Unslop-v1-GGUF")]
    assert len(v1) == 3
    assert all(base for _, base in repos.values())


def test_mlx_companions_excluded_and_keep_quantized_relation() -> None:
    for repo_name in refresh.MLX_REPOS:
        assert repo_name.endswith("-MLX-4bit")
        assert refresh._is_companion_repo(repo_name)

    text = (
        "---\n"
        "base_model: Qwen/Qwen3-8B\n"
        "base_model_relation: quantized\n"
        "library_name: mlx\n"
        "tags:\n"
        "- mlx\n"
        "---\n\n# Tenet\n"
    )
    patched = refresh._patch_mlx_readme(
        "Tenet-8B-Qwen3-Unslop-v2-MLX-4bit",
        BASE_ID,
        "Qwen/Qwen3-8B",
        text,
        arxiv_id=ARXIV,
        doi=DOI,
    )
    assert "library_name: mlx" in patched
    assert "base_model_relation: quantized" in patched
    assert "## Run Tenet on Custom Models & Merges (Apache-2.0 CLI)" in patched
    assert "## Citation" in patched
    assert ARXIV_TAG in patched
    again = refresh._patch_mlx_readme(
        "Tenet-8B-Qwen3-Unslop-v2-MLX-4bit",
        BASE_ID,
        "Qwen/Qwen3-8B",
        patched,
        arxiv_id=ARXIV,
        doi=DOI,
    )
    assert again == patched


def test_patch_base_readme_is_idempotent_with_citations() -> None:
    raw = (
        "---\n"
        "license: apache-2.0\n"
        "base_model: Qwen/Qwen3-8B\n"
        "base_model_relation: finetune\n"
        "library_name: transformers\n"
        "tags:\n"
        "- tenet\n"
        "---\n\n# Tenet\n\nBody text.\n"
    )
    once = refresh._patch_base_readme(
        "Tenet-8B-Qwen3-Unslop-v3",
        raw,
        {},
        arxiv_id=ARXIV,
        doi=DOI,
    )
    twice = refresh._patch_base_readme(
        "Tenet-8B-Qwen3-Unslop-v3",
        once,
        {},
        arxiv_id=ARXIV,
        doi=DOI,
    )
    assert twice == once
    assert ARXIV_TAG in once
    assert DOI_TAG in once
    assert once.count(ARXIV_TAG) == 1
    assert once.count("## Citation") == 1
    assert once.count("## Run Tenet on Custom Models & Merges (Apache-2.0 CLI)") == 1


def test_refresh_dataset_repo_parses_split_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.data.export_tenet_datasets as export_mod

    remote = tmp_path / "README.md"
    remote.write_text(
        "# Dataset\n\n| Split | Rows |\n| --- | --- |\n| `train` | 12 |\n| `validation` | 3 |\n",
        encoding="utf-8",
    )

    captured: dict[str, object] = {}

    def fake_render(dataset_key, split_counts, namespace, **kwargs):  # noqa: ANN001
        captured["split_counts"] = dict(split_counts)
        return "# rendered\n"

    monkeypatch.setattr(export_mod, "render_dataset_card", fake_render)
    monkeypatch.setattr(refresh, "hf_hub_download", lambda **kwargs: str(remote))

    uploads: list[tuple[tuple, dict]] = []

    class FakeApi:
        def upload_file(self, *args, **kwargs):  # noqa: ANN002, ANN003
            uploads.append((args, kwargs))

    status = refresh._refresh_dataset_repo(FakeApi(), "Tenet-Contrast-TriAnchor", doi=DOI)

    assert status == "updated"
    assert captured["split_counts"] == {"train": 12, "validation": 3}
    assert uploads and uploads[0][1].get("repo_type") == "dataset"
