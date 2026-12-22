"""Offline tests for publishing open Apache-2.0 Tenet v4 SecGym LoRA adapters."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
import zipfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts/hub/publish_open_v4_adapters.py"
_spec = importlib.util.spec_from_file_location("publish_open_v4_adapters", SCRIPT)
assert _spec and _spec.loader
mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mod
_spec.loader.exec_module(mod)

REPO_ID = "tenet-lab/Tenet-Qwen3.5-4B-SecGym-v4-LoRA"


def _make_fixture(
    tmp_path: Path, manifest_name: str = "appsec_pro_edge_4b_v4_manifest.json"
) -> Path:
    zip_name = "fixture_bundle.zip"
    files = {
        "adapters/addon_peft/adapter_config.json": b'{"r": 16}',
        "adapters/addon_peft/adapter_model.safetensors": b"SAFETENSORS",
        "adapters/Tenet-Edge-4B-AppSec-Pro-v4-SwiGLU-f16.gguf": b"GGUF-LORA",
        "configs/strata.toml": b"[tenet]\nrank = 16\n",
        "compaction/compact_report.json": b'{"ok": true}',
        "benchmarks/stage2_summary.json": b'{"pass@4": 0.875}',
        "LICENSE.txt": b"COMMERCIAL LICENSE - price_tier_usd 49",
        "docker/appsec_pro/Dockerfile": b"FROM scratch\n",
    }
    with zipfile.ZipFile(tmp_path / zip_name, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    manifest = {
        "base_model": "Qwen/Qwen3.5-4B",
        "community_gguf_repo": "tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF",
        "zip_filename": zip_name,
        "files": {name: {"size_bytes": len(data)} for name, data in files.items()},
    }
    path = tmp_path / manifest_name
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_stage_bundle_extracts_open_files_and_safe_readme(tmp_path: Path) -> None:
    manifest = _make_fixture(tmp_path)
    out = tmp_path / "out"
    mod.stage_open_adapter_bundle(manifest, out, REPO_ID)
    assert (out / "adapter_config.json").read_bytes() == b'{"r": 16}'
    assert (out / "adapter_model.safetensors").read_bytes() == b"SAFETENSORS"
    gguf = "Tenet-Qwen3.5-4B-SecGym-v4-LoRA-f16.gguf"
    assert (out / gguf).read_bytes() == b"GGUF-LORA"
    assert (out / "tenet.toml").read_text() == (out / "strata.toml").read_text()
    assert (out / "compact_report.json").exists()
    assert (out / "benchmarks/stage2_summary.json").exists()
    assert not (out / "LICENSE.txt").exists()
    assert not (out / "docker").exists()
    assert "Apache License" in (out / "LICENSE").read_text()

    readme = (out / "README.md").read_text(encoding="utf-8")
    fm = yaml.safe_load(readme.split("---", 2)[1])
    assert fm["license"] == "apache-2.0"
    assert fm["library_name"] == "peft"
    assert fm["base_model"] == "Qwen/Qwen3.5-4B"
    assert fm["base_model_relation"] == "adapter"
    assert fm["tags"] == mod.GRANT_SAFE_TAGS
    assert mod.BADGE_LINE in readme
    assert mod.build_tenet_cta_block(REPO_ID).strip() in readme
    assert "tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF" in readme
    assert "rank = 16" in readme
    assert f"llama-server -m ./base-model-Q4_K_M.gguf --lora ./{gguf}" in readme
    assert "PeftModel.from_pretrained" in readme
    assert "Paired-SAFE" in readme
    assert "10.5281/zenodo.24945467" in readme and "10.5281/zenodo.24845085" in readme
    for bad in mod.FORBIDDEN_README_SUBSTRINGS:
        assert bad.lower() not in readme.lower()


def test_private_card_upgrade_preserves_peft_frontmatter() -> None:
    raw = (
        "---\nlicense: apache-2.0\nlibrary_name: gguf\n"
        "base_model: Qwen/Qwen3.5-4B\ntags: [gguf]\n---\n\n# Private Adapter\n\nBody.\n"
    )
    upgraded = mod.upgrade_private_adapter_card(mod.PRIVATE_TO_FLIP, raw)
    fm = yaml.safe_load(upgraded.split("---", 2)[1])
    assert fm["library_name"] == "peft"
    assert fm["base_model_relation"] == "adapter"
    assert "quantized_by" not in fm
    assert "?buy=" not in upgraded and "#pricing" not in upgraded


def test_main_dry_run_does_not_import_hub(tmp_path: Path, monkeypatch, capsys) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    _make_fixture(dist, "appsec_pro_edge_4b_v4_manifest.json")
    monkeypatch.setattr(
        mod, "OPEN_SECGYM_ADAPTER_SPECS", {"appsec_pro_edge_4b_v4_manifest.json": REPO_ID}
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert mod.main(["--dist-dir", str(dist)]) == 0
    out = capsys.readouterr().out
    assert "would publish" in out and REPO_ID in out and mod.PRIVATE_TO_FLIP in out


def test_main_apply_with_mocked_hf_api(tmp_path: Path, monkeypatch) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    _make_fixture(dist, "appsec_pro_edge_4b_v4_manifest.json")
    monkeypatch.setattr(
        mod, "OPEN_SECGYM_ADAPTER_SPECS", {"appsec_pro_edge_4b_v4_manifest.json": REPO_ID}
    )
    monkeypatch.setenv("HF_TOKEN", "test-token")
    calls: list[tuple] = []
    card = tmp_path / "private_readme.md"
    card.write_text(
        "---\nlicense: apache-2.0\nlibrary_name: gguf\n"
        "base_model: Qwen/Qwen3.5-4B\ntags: [gguf]\n---\n\n# Private Adapter\n\nBody.\n",
        encoding="utf-8",
    )

    class FakeApi:
        def __init__(self, token=None):
            calls.append(("init", token))

        def update_repo_visibility(self, **kw):
            calls.append(("visibility", kw))

        def upload_file(self, **kw):
            calls.append(("upload_file", kw))

        def create_repo(self, **kw):
            calls.append(("create_repo", kw))

        def upload_folder(self, **kw):
            calls.append(("upload_folder", kw))

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = FakeApi
    fake_hub.hf_hub_download = lambda **kw: calls.append(("download", kw)) or str(card)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    assert mod.main(["--dist-dir", str(dist), "--apply"]) == 0

    vis = [kw for kind, kw in calls if kind == "visibility"]
    assert {"repo_id": mod.PRIVATE_TO_FLIP, "private": False, "repo_type": "model"} in vis
    assert {"repo_id": REPO_ID, "private": False, "repo_type": "model"} in vis
    created = [kw for kind, kw in calls if kind == "create_repo"]
    assert created == [
        {"repo_id": REPO_ID, "private": True, "exist_ok": True, "repo_type": "model"}
    ]
    uploads = [kw for kind, kw in calls if kind == "upload_folder"]
    assert len(uploads) == 1 and uploads[0]["repo_id"] == REPO_ID
    readme_bytes = next(kw["path_or_fileobj"] for kind, kw in calls if kind == "upload_file")
    fm = yaml.safe_load(readme_bytes.decode().split("---", 2)[1])
    assert fm["library_name"] == "peft" and fm["base_model_relation"] == "adapter"
