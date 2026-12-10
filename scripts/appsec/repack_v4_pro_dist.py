#!/usr/bin/env python3
"""Deterministically repackage Stage-2 AppSec-Pro distribution bundles."""

import argparse
import hashlib
import io
import json
import os
import tempfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LEGACY_OWNER = "mr-andrey-isachenko/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF"
CANONICAL_OWNER = "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF"
TEXT_REPLACEMENTS = {LEGACY_OWNER: CANONICAL_OWNER}
SANITIZED_PREFIXES = ("configs/", "benchmarks/")
TEAM_ZIP_NAME = "tenet_team_appsec_pro_v4_pack.zip"
TEAM_MANIFEST_NAME = "appsec_pro_team_v4_manifest.json"
TEAM_LICENSE_NAME = "TEAM_LICENSE.txt"
_COMPOSE_SOURCE = Path(__file__).resolve().parents[2] / "docker/appsec_pro/docker-compose.yml"


@dataclass(frozen=True)
class TierSpec:
    tier: str
    manifest_filename: str
    zip_filename: str
    team_prefix: str
    community_gguf_repo: str
    base_gguf: str
    lora_rel: str
    benchmark_source: str | None = None
    benchmark_name: str | None = None


_SPEC_ROWS = [
    (
        "edge_4b",
        "appsec_pro_edge_4b_v4_manifest.json",
        "tenet_edge_4b_appsec_pro_v4.zip",
        "edge_4b_v4",
        "tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF",
        "Tenet-Qwen3.5-4B-Terse-Unslop-v4-Q4_K_M.gguf",
        "adapters/Tenet-Edge-4B-AppSec-Pro-v4-f16.gguf",
    ),
    (
        "gemma4_e4b",
        "appsec_pro_gemma4_e4b_v4_manifest.json",
        "tenet_gemma4_e4b_appsec_pro_v4.zip",
        "gemma4_e4b_v4",
        "tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF",
        "Tenet-Gemma-4-E4B-Terse-Unslop-v4-Q4_K_M.gguf",
        "adapters/Tenet-Gemma-4-E4B-AppSec-Pro-v4-f16.gguf",
        "results/launch_v4/gemma4_e4b_gguf_eval.json",
        "benchmarks/gemma4_e4b_gguf_eval.json",
    ),
    (
        "compact_16b",
        "appsec_pro_compact_16b_v4_manifest.json",
        "tenet_compact_16b_appsec_pro_v4.zip",
        "compact_16b_v4",
        "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-Q4_K_M.gguf",
        "adapters/Tenet-Compact-16B-A3B-AppSec-Pro-v4-f16.gguf",
    ),
    (
        "gemma4_14b",
        "appsec_pro_gemma4_14b_v4_manifest.json",
        "tenet_gemma4_14b_appsec_pro_v4.zip",
        "gemma4_14b_v4",
        "tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF",
        "Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-Q4_K_M.gguf",
        "adapters/Tenet-Gemma-4-14B-A4B-AppSec-Pro-v4-f16.gguf",
    ),
]

TIER_SPECS: dict[str, TierSpec] = {row[0]: TierSpec(*row) for row in _SPEC_ROWS}

_README_TEMPLATE = """\
# @@PRODUCT@@ — Air-Gapped Offline White-Box Patcher

Stage-2 LoRA adapter on top of the Stage-1 base model; both live under `./models/`.
Stage-1 base GGUF `@@BASE_GGUF@@` comes from https://huggingface.co/@@COMMUNITY_REPO@@
and the Stage-2 adapter `@@LORA_REL@@` ships in this bundle, extracted into `./models/`.
```bash
docker compose -f docker/appsec_pro/docker-compose.yml up --build \\
  --abort-on-container-exit tenet-auditor
```

The repository is mounted read-only at `/workspace`; `patches/`, `reproducers/`,
`advisories/`, `audit_report.json` and `audit_report.sarif.json` land in `/out`.
"""


def _model_command_args(base_gguf: str, lora_rel: str) -> list[tuple[str, str]]:
    """Stage-1 base GGUF plus Stage-2 GGUF LoRA adapter flags for llama-server."""
    return [
        ("-m", f"/models/${{TENET_BASE_GGUF_FILE:-{base_gguf}}}"),
        ("--lora", f"/models/${{TENET_LORA_GGUF_FILE:-{lora_rel}}}"),
        ("--host", "0.0.0.0"),
        ("--port", "8080"),
        ("-c", "${TENET_CTX_SIZE:-12288}"),
        ("--reasoning", "off"),
        ("--reasoning-format", "none"),
        ("--reasoning-budget", "${TENET_REASONING_BUDGET:-768}"),
        ("--chat-template-kwargs", '${TENET_CHAT_TEMPLATE_KWARGS:-{"enable_thinking":false}}'),
    ]


def render_tier_compose(base_gguf: str, lora_rel: str) -> str:
    """Render the air-gapped compose file for a base GGUF plus its LoRA adapter."""
    source = _COMPOSE_SOURCE.read_text(encoding="utf-8")
    head, command_marker, tail = source.partition("    command:\n")
    _stale, networks_marker, rest = tail.partition("    networks:\n")
    if not command_marker or not networks_marker:
        raise ValueError("tenet-model command block missing from docker-compose.yml")
    args = _model_command_args(base_gguf, lora_rel)
    body = "\n".join(f'      - "{value}"' for _flag, value in args)
    return head + command_marker + body + "\n" + networks_marker + rest


def render_tier_readme(product: str, community_repo: str, base_gguf: str, lora_rel: str) -> str:
    text = _README_TEMPLATE.replace("@@PRODUCT@@", product)
    text = text.replace("@@COMMUNITY_REPO@@", community_repo)
    text = text.replace("@@BASE_GGUF@@", base_gguf)
    return text.replace("@@LORA_REL@@", lora_rel)


def _sanitize_text(name: str, data: bytes) -> bytes:
    if not name.startswith(SANITIZED_PREFIXES):
        return data
    text = data.decode("utf-8", "surrogateescape")
    for old, new in TEXT_REPLACEMENTS.items():
        text = text.replace(old, new)
    return text.encode("utf-8", "surrogateescape")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    os.replace(tmp, path)


def _build_zip(entries: Mapping[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(entries):
            archive.writestr(name, entries[name])
    return buffer.getvalue()


def _manifest_files(entries: Mapping[str, bytes]) -> dict[str, dict[str, Any]]:
    return {
        name: {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in sorted(entries.items())
    }


def _read_zip(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {i.filename: archive.read(i) for i in archive.infolist() if not i.is_dir()}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _dump_json(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    _atomic_write(path, text.encode("utf-8"))


def _zip_report(name: str, data: bytes, count: int) -> dict[str, Any]:
    return {
        "zip": name,
        "zip_size_bytes": len(data),
        "zip_sha256": hashlib.sha256(data).hexdigest(),
        "entries": count,
    }


def repack_dist_bundles(dist_dir: Path, repo_root: Path) -> dict[str, Any]:
    """Rewrite every tier bundle plus the combined team pack from current templates."""
    dist_dir, repo_root = Path(dist_dir), Path(repo_root)
    dockerfile_bytes = (repo_root / "docker" / "appsec_pro" / "Dockerfile").read_bytes()
    tier_payloads: dict[str, dict[str, bytes]] = {}
    reports: dict[str, Any] = {}

    for tier, spec in TIER_SPECS.items():
        zip_path = dist_dir / spec.zip_filename
        entries = _read_zip(zip_path) if zip_path.is_file() else {}
        entries = {name: _sanitize_text(name, data) for name, data in entries.items()}
        if spec.benchmark_source and spec.benchmark_name:
            source = repo_root / spec.benchmark_source
            if source.is_file():
                entries[spec.benchmark_name] = source.read_bytes()
        compose = render_tier_compose(spec.base_gguf, spec.lora_rel)
        readme = render_tier_readme(
            f"Tenet AppSec Pro ({tier}) v4", spec.community_gguf_repo, spec.base_gguf, spec.lora_rel
        )
        entries["docker/appsec_pro/Dockerfile"] = dockerfile_bytes
        entries["docker/appsec_pro/docker-compose.yml"] = compose.encode("utf-8")
        entries["docker/appsec_pro/README.md"] = readme.encode("utf-8")

        zip_bytes = _build_zip(entries)
        _atomic_write(zip_path, zip_bytes)
        tier_payloads[tier] = entries
        manifest_path = dist_dir / spec.manifest_filename
        manifest = _load_json(manifest_path)
        manifest.update(
            community_gguf_repo=spec.community_gguf_repo,
            files=_manifest_files(entries),
            zip_size_bytes=len(zip_bytes),
            zip_sha256=hashlib.sha256(zip_bytes).hexdigest(),
        )
        _dump_json(manifest_path, manifest)
        reports[tier] = _zip_report(spec.zip_filename, zip_bytes, len(entries))

    team_zip = dist_dir / TEAM_ZIP_NAME
    team_manifest = dist_dir / TEAM_MANIFEST_NAME
    if team_zip.is_file() and team_manifest.is_file():
        team_entries: dict[str, bytes] = {}
        try:
            previous = _read_zip(team_zip)
        except zipfile.BadZipFile:
            previous = {}
        if TEAM_LICENSE_NAME in previous:
            team_entries[TEAM_LICENSE_NAME] = previous[TEAM_LICENSE_NAME]
        for spec in TIER_SPECS.values():
            for name, data in tier_payloads[spec.tier].items():
                team_entries[f"{spec.team_prefix}/{name}"] = data
        team_bytes = _build_zip(team_entries)
        _atomic_write(team_zip, team_bytes)
        manifest = _load_json(team_manifest)
        manifest.update(
            files=_manifest_files(team_entries),
            zip_size_bytes=len(team_bytes),
            zip_sha256=hashlib.sha256(team_bytes).hexdigest(),
        )
        _dump_json(team_manifest, manifest)
        reports["team"] = _zip_report(TEAM_ZIP_NAME, team_bytes, len(team_entries))

    return {"dist_dir": str(dist_dir), "tiers": reports}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", default="results/pro_bundles/dist")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    dist_dir = Path(args.dist_dir)
    dist_dir = dist_dir if dist_dir.is_absolute() else repo_root / dist_dir
    print(json.dumps(repack_dist_bundles(dist_dir, repo_root), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
