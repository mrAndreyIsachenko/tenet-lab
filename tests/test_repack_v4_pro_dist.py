"""Offline tests for scripts/appsec/repack_v4_pro_dist.py."""

import hashlib
import importlib.util
import json
import shutil
import sys
import zipfile
from pathlib import Path

WORKTREE = Path(__file__).resolve().parents[1]
SCRIPT = WORKTREE / "scripts" / "appsec" / "repack_v4_pro_dist.py"
LEGACY_OWNER = "mr-andrey-isachenko/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF"


def _load_module():
    spec = importlib.util.spec_from_file_location("repack_v4_pro_dist", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _read_zip(path):
    with zipfile.ZipFile(path) as archive:
        return {i.filename: archive.read(i) for i in archive.infolist() if not i.is_dir()}


def _write_zip(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)


def _seed_bundle(root, spec, lora_name, gguf_bytes):
    bundle = root / spec["bundle_source_dir"]
    (bundle / "addon_peft").mkdir(parents=True, exist_ok=True)
    (bundle / lora_name).write_bytes(gguf_bytes)
    (bundle / "addon_peft" / "adapter_config.json").write_text("{}", encoding="utf-8")
    (bundle / "addon_peft" / "adapter_model.safetensors").write_bytes(b"fake-safetensors")
    summary = {"gguf_lora_export": {"status": "ok", "sha256": "deadbeef"}}
    (bundle / "stage2_summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _assert_manifest_hashes(manifest, archive_entries):
    files = manifest["files"]
    for name, data in archive_entries.items():
        assert name in files
        assert files[name]["size_bytes"] == len(data)
        assert files[name]["sha256"] == hashlib.sha256(data).hexdigest()


def _assert_common_bundle(entries, spec):
    assert spec["lora_rel"] in entries
    assert "adapters/addon_peft/adapter_config.json" in entries
    assert "adapters/addon_peft/adapter_model.safetensors" in entries
    assert "benchmarks/stage2_summary.json" in entries
    assert "docker/appsec_pro/Dockerfile" in entries
    assert "docker/appsec_pro/docker-compose.yml" in entries


def test_repack_dist_bundles(tmp_path):
    module = _load_module()

    docker_dir = tmp_path / "docker" / "appsec_pro"
    docker_dir.mkdir(parents=True)
    shutil.copyfile(WORKTREE / "docker" / "appsec_pro" / "Dockerfile", docker_dir / "Dockerfile")

    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    legacy_opencode = json.dumps({"model": LEGACY_OWNER, "base": LEGACY_OWNER}, indent=2) + "\n"
    _write_zip(
        dist_dir / "tenet_edge_4b_appsec_pro_v4.zip",
        {
            "configs/opencode.json": legacy_opencode.encode("utf-8"),
            "LICENSE.txt": b"Tenet license\n",
        },
    )

    specs = module._SPEC_KWARGS
    qwen = specs["qwen4_12b"]
    inkling = specs["inkling2_14b"]
    _seed_bundle(
        tmp_path,
        qwen,
        Path(qwen["lora_rel"]).name,
        b"qwen4-12b-lora-gguf",
    )
    _seed_bundle(
        tmp_path,
        inkling,
        Path(inkling["lora_rel"]).name,
        b"inkling2-14b-lora-gguf",
    )

    eval_source = tmp_path / inkling["benchmark_source"]
    eval_source.parent.mkdir(parents=True, exist_ok=True)
    eval_source.write_text(
        json.dumps({"stem": "Tenet-Inkling-2-Mini-14B-A3B-Compact-Terse-Unslop-v4"}),
        encoding="utf-8",
    )

    module.repack_dist_bundles(dist_dir, tmp_path)

    # 1. Legacy owner string is sanitized in the pre-existing edge_4b bundle.
    edge_entries = _read_zip(dist_dir / "tenet_edge_4b_appsec_pro_v4.zip")
    edge_config = edge_entries["configs/opencode.json"].decode("utf-8")
    assert LEGACY_OWNER not in edge_config
    assert "tenet-lab" in edge_config

    # 2. New tiers have their LoRA/adapter/benchmark entries and valid manifests.
    for tier, expected_gguf in (
        ("qwen4_12b", b"qwen4-12b-lora-gguf"),
        ("inkling2_14b", b"inkling2-14b-lora-gguf"),
    ):
        spec = specs[tier]
        zip_path = dist_dir / spec["zip_filename"]
        assert zip_path.is_file()
        entries = _read_zip(zip_path)
        _assert_common_bundle(entries, spec)
        assert entries[spec["lora_rel"]] == expected_gguf
        manifest = json.loads((dist_dir / spec["manifest_filename"]).read_text(encoding="utf-8"))
        _assert_manifest_hashes(manifest, entries)
        assert manifest["community_gguf_repo"] == spec["community_gguf_repo"]

    inkling_entries = _read_zip(dist_dir / "tenet_inkling2_14b_appsec_pro_v4.zip")
    assert inkling_entries["benchmarks/inkling2_14b_gguf_eval.json"] == eval_source.read_bytes()

    # 3. Inkling disables --reasoning; Qwen keeps it.
    inkling_compose = _read_zip(dist_dir / "tenet_inkling2_14b_appsec_pro_v4.zip")[
        "docker/appsec_pro/docker-compose.yml"
    ].decode("utf-8")
    qwen_compose = _read_zip(dist_dir / "tenet_qwen4_12b_appsec_pro_v4.zip")[
        "docker/appsec_pro/docker-compose.yml"
    ].decode("utf-8")
    assert '"--reasoning"' not in inkling_compose
    assert '"--reasoning"' in qwen_compose

    # 4. Optional tiers with neither a ZIP nor a seeded source dir are skipped.
    skipped_zips = (
        "tenet_compact_16b_appsec_pro_v4.zip",
        "tenet_gemma4_e4b_appsec_pro_v4.zip",
    )
    for skipped in skipped_zips:
        assert not (dist_dir / skipped).exists()
    for skipped_manifest in (
        "appsec_pro_compact_16b_v4_manifest.json",
        "appsec_pro_gemma4_e4b_v4_manifest.json",
    ):
        assert not (dist_dir / skipped_manifest).exists()

    # 5. Team + all-pack archives contain the bundled tier prefixes.
    for pack_name in (module.TEAM_ZIP_NAME, module.ALL_PACK_ZIP_NAME):
        pack_entries = _read_zip(dist_dir / pack_name)
        for prefix in ("edge_4b_v4/", "qwen4_12b_v4/", "inkling2_14b_v4/"):
            assert any(name.startswith(prefix) for name in pack_entries)
        assert not any(name.startswith("compact_16b_v4/") for name in pack_entries)
