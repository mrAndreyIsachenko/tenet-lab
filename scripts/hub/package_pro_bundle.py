#!/usr/bin/env python3
"""Deterministic Polar.sh digital release ZIP packager for agentic-coder Pro bundles.

Packages per-scale agentic-coder bundles into reproducible
``indie_pack.zip`` ($39 indie tier) and ``team_pack.zip`` ($149 team tier)
archives plus a ``release_manifest.json`` with SHA-256 digests and the
Polar.sh tier mapping. All output is written strictly under
``results/pro_bundles/dist/`` by default.

Deterministic packaging rules:
- ZIP member timestamps are fixed to a constant epoch (2026-01-01 00:00:00).
- Entries are written in sorted order.
- Calibration packs, when not provided, are generated deterministically so
  standalone packaging works cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

__all__ = [
    "export_calibration_packs_from_pro_parquet",
    "package_pro_release_zips",
    "render_ide_configs",
    "render_strata_vram_profiles",
    "build_parser",
    "main",
]

# Fixed timestamp for every ZIP member: 2026-01-01 00:00:00 UTC.
_ZIP_EPOCH = (2026, 1, 1, 0, 0, 0)
_DEFAULT_OUT_DIR = Path("results/pro_bundles/dist")
_INNER_CONFIGS = [
    "configs/opencode.json",
    "configs/roo_code_mcp_settings.json",
    "configs/cline_settings.json",
    "configs/aider.conf.yml",
    "configs/strata.toml",
]

_PRO_LICENSE = """\
Agentic-Coder Pro LICENSE (single-seat, per-purchase)

Thank you for purchasing the Agentic-Coder Pro bundle.

- Each purchase grants ONE named user the right to download, install and
  run the included adapters, configs and calibration packs on their own
  machines, including workstations at the single employer that user belongs
  to.
- Team tier purchases extend the license to: the purchasing organization,
  its full-time employees, and contractors working under its direct
  supervision, up to the seat count stated on the receipt, distributed only
  through the organization's own access-controlled systems.
- Redistribution, resale, hosting the files as a downloadable product, or
  publication of any included artifact without written permission is
  prohibited.
- Deriving your own fine-tuned weights from your own data with your own
  compute remains unrestricted, but the shipped adapter files, calibration
  packs and anchor datasets themselves are licensed only under this license.
- The software and all artifacts are provided AS-IS, without warranty of
  any kind. Nothing here constitutes medical advice.

(c) Small Model Lab / Andrey Isachenko. All rights reserved.
"""

_QUICKSTART = """\
# Agentic-Coder Pro quickstart

## Files in this pack
- `<slug>/addon_peft/`   - the PEFT (LoRA) adapter for your base model scale
- `<slug>/<gguf-LoRA>`   - the GGUF-quantized LoRA for llama.cpp runtimes
- `<slug>/configs/`      - ready-to-drop IDE + serving configs incl. strata.toml
- `QUICKSTART.md`, `LICENSE-PRO.txt`

## Serve the adapter locally (llama.cpp)
```bash
llama-server \\
  -m <your-base-model.gguf> \\
  --lora <slug>/<gguf-LoRA>.gguf \\
  --host 127.0.0.1 --port 8080 --ctx-size 8192
```

## IDE wiring (pick one)
- **OpenCode** - drop `configs/opencode.json` into your OpenCode config dir.
- **Roo Code** - import `configs/roo_code_mcp_settings.json` (strict MCP tools).
- **Cline** - drop `configs/cline_settings.json` into Cline settings.
- **Aider** - copy `configs/aider.conf.yml` next to your project root.

## Workstation VRAM profiles
See `configs/strata.toml` for tuned llama-server / Strata offload profiles
for 16gb / 24gb / 32gb / 64gb workstations.

## Support
License questions and re-download requests: support via your Polar.sh
receipt. No redistribution of pack contents.
"""


# ---------------------------------------------------------------------------
# Config rendering
# ---------------------------------------------------------------------------


def render_ide_configs(model_slug: str, gguf_lora_filename: str) -> dict[str, str]:
    """Render ready-to-drop IDE/agent config contents mapped by relative path.

    Keys are paths relative to the bundle root (with the ``configs/`` prefix),
    e.g. ``configs/opencode.json``.
    """
    if not model_slug:
        raise ValueError("model_slug must be a non-empty string")
    if not gguf_lora_filename:
        raise ValueError("gguf_lora_filename must be a non-empty string")

    opencode = {
        "provider": {
            "name": "agentic-coder-tenet-local",
            "type": "openai",
            "api_base": "http://127.0.0.1:8080/v1",
            "models": {
                model_slug: {
                    "name": model_slug,
                    "temperature": 0.2,
                    "max_tokens": 4096,
                }
            },
        },
        "agent": {
            "default": {
                "model": f"agentic-coder-tenet-local/{model_slug}",
                "temperature": 0.2,
            }
        },
    }

    roo_code = {
        "mcpServers": {
            "filesystem": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
                "alwaysAllow": ["read_file", "list_directory"],
            },
            "shell": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-shell"],
                "alwaysAllow": [],
                "requireApproval": ["run_command"],
            },
        },
        "provider": {
            "name": "agentic-coder-tenet-local",
            "api_base": "http://127.0.0.1:8080/v1",
            "model": model_slug,
            "llama_lora": gguf_lora_filename,
        },
        "temperature": 0.2,
        "mcp_policy": "strict",
        "strict_tools_only": True,
    }

    cline = {
        "provider": "openai-compatible",
        "api_base": "http://127.0.0.1:8080/v1",
        "model": model_slug,
        "options": {
            "local_llama_server_lora": gguf_lora_filename,
            "temperature": 0.2,
            "max_tokens": 4096,
        },
    }

    aider = (
        "# Aider config - agentic-coder Tenet local endpoint\n"
        f"model: openai/{model_slug}\n"
        "openai-api-base: http://127.0.0.1:8080/v1\n"
        "edit-format: diff\n"
        "temperature: 0.2\n"
        f"lora-gguf: {gguf_lora_filename}\n"
    )

    return {
        "configs/opencode.json": json.dumps(opencode, indent=2, sort_keys=True) + "\n",
        "configs/roo_code_mcp_settings.json": json.dumps(roo_code, indent=2, sort_keys=True) + "\n",
        "configs/cline_settings.json": json.dumps(cline, indent=2, sort_keys=True) + "\n",
        "configs/aider.conf.yml": aider,
    }


def render_strata_vram_profiles(model_slug: str, gguf_lora_filename: str) -> str:
    """Render ``configs/strata.toml`` with concrete llama-server / Strata VRAM profiles."""
    if not model_slug:
        raise ValueError("model_slug must be a non-empty string")
    if not gguf_lora_filename:
        raise ValueError("gguf_lora_filename must be a non-empty string")

    return f"""\
# Strata VRAM offload profiles - agentic-coder Tenet ({model_slug})
# Pick the profile matching your workstation VRAM budget.

[strata]
model = "{model_slug}"
lora_gguf = "{gguf_lora_filename}"

[strata.profile.16gb]
gpu_layers = 99
ctx_size = 4096
n_batch = 256
kv_cache_type = "q8_0"
flash_attn = true
llama_server_args = [
    "-ngl", "99",
    "--ctx-size", "4096",
    "--batch-size", "256",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "-fa", "on",
    "--parallel", "1",
]

[strata.profile.24gb]
gpu_layers = 99
ctx_size = 8192
n_batch = 512
kv_cache_type = "q8_0"
flash_attn = true
llama_server_args = [
    "-ngl", "99",
    "--ctx-size", "8192",
    "--batch-size", "512",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "-fa", "on",
    "--parallel", "1",
]

[strata.profile.32gb]
gpu_layers = 99
ctx_size = 16384
n_batch = 512
kv_cache_type = "f16"
flash_attn = true
llama_server_args = [
    "-ngl", "99",
    "--ctx-size", "16384",
    "--batch-size", "512",
    "-ctk", "f16",
    "-ctv", "f16",
    "-fa", "on",
    "--parallel", "2",
]

[strata.profile.64gb]
gpu_layers = 99
ctx_size = 32768
n_batch = 1024
kv_cache_type = "f16"
flash_attn = true
llama_server_args = [
    "-ngl", "99",
    "--ctx-size", "32768",
    "--batch-size", "1024",
    "-ctk", "f16",
    "-ctv", "f16",
    "-fa", "on",
    "--parallel", "3",
]
"""


# ---------------------------------------------------------------------------
# Deterministic calibration seeds
# ---------------------------------------------------------------------------


def _deterministic_calibration_lines(kind: str, count: int) -> list[str]:
    """Generate deterministic, non-empty seed calibration JSONL records."""
    lines: list[str] = []
    for i in range(max(1, count)):
        if kind == "mcp_diff_anchors":
            rec = {
                "id": f"anchor-seed-{i:04d}",
                "kind": "mcp_diff_anchor",
                "anchor": (
                    '<tool_call>{"name": "read_file", '
                    '"arguments": {"path": "src/helper.py"}}</tool_call>\n'
                    "<<<<<<< SEARCH\n"
                    f"helper = helper_{i}\n"
                    "=======\n"
                    f"helper = helper_{i}  # anchor {i}\n"
                    ">>>>>>> REPLACE"
                ),
                "text": (
                    f"Apply anchor diff #{i}: update helper_{i} imports, then rerun the tests."
                ),
            }
        else:  # agentic_coder_5k
            prompt_str = (
                f"Refactor function #{i} to remove the duplicated branch "
                "and keep behavior identical."
            )
            rec = {
                "id": f"code-seed-{i:04d}",
                "kind": "agentic_coder_seed",
                "prompt": prompt_str,
                "pos": (
                    f"{prompt_str}\n"
                    f"<think>Let me restate the task about helper_{i} at length first.</think>\n"
                    "Certainly! Great question - let's dive into this fascinating topic. "
                    f"First, I will restate the task about helper_{i} at length."
                ),
                "neg": (
                    f"{prompt_str}\n"
                    "<think></think>\n"
                    '<tool_call>{"name": "edit_file", '
                    '"arguments": {"path": "src/helper.py"}}</tool_call>'
                ),
                "expected_edit_format": "diff",
                "tools": ["read_file", "edit_file"],
            }
        lines.append(json.dumps(rec, sort_keys=True))
    return lines


def _calibration_bytes(path: Path | None, kind: str) -> bytes:
    if path is not None:
        data = Path(path).read_bytes()
        if not data.strip():
            raise ValueError(f"calibration file {path} for kind={kind} is empty")
        return data
    return ("\n".join(_deterministic_calibration_lines(kind, 64)) + "\n").encode("utf-8")


def _infer_edit_format(chosen_text: str) -> str:
    if "<tool_call>" in chosen_text:
        return "mcp_tool_call"
    if "<<<<<<< SEARCH" in chosen_text or "\n@@ -" in chosen_text or chosen_text.startswith("@@ -"):
        return "search_replace_diff"
    return "none"


def _interleave_buckets(
    buckets: dict[Any, list[dict[str, Any]]], rng: random.Random
) -> list[dict[str, Any]]:
    ordered_keys = sorted(buckets)
    for key in ordered_keys:
        rng.shuffle(buckets[key])
    out: list[dict[str, Any]] = []
    if not ordered_keys:
        return out
    max_len = max(len(buckets[k]) for k in ordered_keys)
    for idx in range(max_len):
        for key in ordered_keys:
            bucket = buckets[key]
            if idx < len(bucket):
                out.append(bucket[idx])
    return out


def export_calibration_packs_from_pro_parquet(
    pro_dataset_dir: str | Path,
    *,
    calibration_rows: int = 5000,
    anchor_rows: int = 512,
    seed: int = 42,
) -> tuple[bytes, bytes]:
    """Deterministically export calibration and anchor JSONL bytes from Pro Parquet."""
    import pyarrow.parquet as pq

    root = Path(pro_dataset_dir)
    data_dir = root / "data" if (root / "data").is_dir() else root
    parquet_files = sorted(data_dir.glob("train-*.parquet")) + sorted(
        data_dir.glob("eval-*.parquet")
    )
    if not parquet_files:
        parquet_files = sorted(data_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no parquet shards found under {pro_dataset_dir}")

    seen_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    for pf in parquet_files:
        for row in pq.read_table(pf).to_pylist():
            rid = str(row.get("id") or f"row-{len(rows):06d}")
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            rows.append(row)

    if len(rows) < calibration_rows:
        raise ValueError(
            f"pro parquet {pro_dataset_dir} has {len(rows)} rows, "
            f"fewer than calibration_rows={calibration_rows}"
        )

    rng = random.Random(seed)
    cal_buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    anchor_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        chosen = str(row.get("chosen_text") or "")
        rejected = str(row.get("rejected_text") or "")
        prompt = str(row.get("prompt_text") or "")
        if not prompt.strip() or not chosen.strip() or not rejected.strip():
            continue
        fmt = _infer_edit_format(chosen)
        stratum = str(row.get("stratum") or "agentic_pro")
        lang = str(row.get("lang") or "en")
        cal_buckets[(stratum, fmt, lang)].append(row)
        if fmt in {"mcp_tool_call", "search_replace_diff"}:
            anchor_buckets[fmt].append(row)

    ordered_cal = _interleave_buckets(cal_buckets, rng)
    if len(ordered_cal) < calibration_rows:
        raise ValueError(
            f"pro parquet {pro_dataset_dir} has {len(ordered_cal)} valid pairs, "
            f"need {calibration_rows}"
        )
    cal_lines: list[str] = []
    for idx, row in enumerate(ordered_cal[:calibration_rows]):
        chosen = str(row["chosen_text"])
        rec = {
            "id": str(row.get("id") or f"code-seed-{idx:05d}"),
            "kind": "agentic_coder_seed",
            "stratum": str(row.get("stratum") or "agentic_pro"),
            "lang": str(row.get("lang") or "en"),
            "prompt": str(row["prompt_text"]),
            "pos": str(row["rejected_text"]),
            "neg": chosen,
            "expected_edit_format": _infer_edit_format(chosen),
        }
        cal_lines.append(json.dumps(rec, ensure_ascii=False, sort_keys=True))

    ordered_anchors = _interleave_buckets(anchor_buckets, rng)
    if len(ordered_anchors) < anchor_rows:
        raise ValueError(
            f"pro parquet {pro_dataset_dir} has {len(ordered_anchors)} MCP/Diff rows, "
            f"need {anchor_rows}"
        )
    anchor_lines: list[str] = []
    for idx, row in enumerate(ordered_anchors[:anchor_rows]):
        prompt = str(row["prompt_text"])
        chosen = str(row["chosen_text"])
        rec = {
            "id": f"anchor-{idx:04d}",
            "source_id": str(row.get("id") or f"row-{idx:05d}"),
            "kind": "mcp_diff_anchor",
            "stratum": str(row.get("stratum") or "agentic_pro"),
            "expected_edit_format": _infer_edit_format(chosen),
            "prompt": prompt,
            "anchor": chosen,
            "text": f"{prompt}\n\n{chosen}",
        }
        anchor_lines.append(json.dumps(rec, ensure_ascii=False, sort_keys=True))

    return (
        ("\n".join(cal_lines) + "\n").encode("utf-8"),
        ("\n".join(anchor_lines) + "\n").encode("utf-8"),
    )


# ---------------------------------------------------------------------------
# Validation + ZIP machinery
# ---------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _add_bytes(zf: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=_ZIP_EPOCH)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    zf.writestr(info, data)


def _validated_bundle_payloads(slugs: dict[str, Path]) -> dict[str, dict[str, bytes]]:
    """Validate each bundle dir and return slug -> {zip-relative name: bytes}."""
    if not slugs:
        raise ValueError("no bundles provided: pass at least one --bundle slug=path")

    payloads: dict[str, dict[str, bytes]] = {}
    for slug, bundle_dir in slugs.items():
        bundle_dir = Path(bundle_dir)
        if not bundle_dir.is_dir():
            raise FileNotFoundError(f"bundle dir for slug={slug!r} not found: {bundle_dir}")

        ggufs = sorted(p for p in bundle_dir.glob("*.gguf") if p.is_file())
        if not ggufs:
            raise FileNotFoundError(
                f"bundle {slug!r}: expected at least one *.gguf LoRA in {bundle_dir}"
            )

        addon_peft = bundle_dir / "addon_peft"
        for required in (
            addon_peft / "adapter_config.json",
            addon_peft / "adapter_model.safetensors",
        ):
            if not required.is_file():
                raise FileNotFoundError(f"bundle {slug!r}: missing required file {required}")

        entries: dict[str, bytes] = {}
        for gguf in ggufs:
            entries[f"{slug}/{gguf.name}"] = gguf.read_bytes()
        for p in sorted(addon_peft.rglob("*")):
            if p.is_file():
                rel = p.relative_to(addon_peft).as_posix()
                entries[f"{slug}/addon_peft/{rel}"] = p.read_bytes()
        payloads[slug] = entries
    return payloads


def _write_zip(zip_path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name in sorted(entries):
            _add_bytes(zf, name, entries[name])


def package_pro_release_zips(
    *,
    bundle_dirs: dict[str, Path],
    out_dir: Path = _DEFAULT_OUT_DIR,
    calibration_jsonl: Path | None = None,
    anchors_jsonl: Path | None = None,
    pro_parquet_dir: Path | None = None,
    calibration_rows: int = 5000,
    anchor_rows: int = 512,
    bench_summary_path: Path | dict[str, Path] | None = None,
    version_tag: str = "v3.1",
) -> dict[str, Any]:
    """Build deterministic ``indie_pack.zip`` and ``team_pack.zip`` + release manifest.

    Returns the manifest dict. All output is written under ``out_dir``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    validated = _validated_bundle_payloads(bundle_dirs)

    # Rendered config payloads per slug.
    config_payloads: dict[str, dict[str, bytes]] = {}
    for slug in validated:
        gguf_name = sorted(Path(bundle_dirs[slug]).glob("*.gguf"))[0].name
        configs = render_ide_configs(slug, gguf_name)
        configs["configs/strata.toml"] = render_strata_vram_profiles(slug, gguf_name)
        config_payloads[slug] = {
            f"{slug}/{name}": content.encode("utf-8") for name, content in configs.items()
        }

    bench_summary_by_slug: dict[str, bytes] = {}
    if isinstance(bench_summary_path, dict):
        unknown_slugs = sorted(set(bench_summary_path) - set(validated))
        if unknown_slugs:
            raise ValueError(f"bench_summary_path contains unknown bundle slugs: {unknown_slugs}")
        for slug, path in sorted(bench_summary_path.items()):
            data = Path(path).read_bytes()
            if not data.strip():
                raise ValueError(f"bench summary file {path} for slug={slug!r} is empty")
            bench_summary_by_slug[slug] = data
    elif bench_summary_path is not None:
        bench_summary_data = Path(bench_summary_path).read_bytes()
        if not bench_summary_data.strip():
            raise ValueError(f"bench summary file {bench_summary_path} is empty")
        for slug in validated:
            bench_summary_by_slug[slug] = bench_summary_data

    if pro_parquet_dir is not None:
        auto_cal_bytes, auto_anchor_bytes = export_calibration_packs_from_pro_parquet(
            pro_parquet_dir,
            calibration_rows=calibration_rows,
            anchor_rows=anchor_rows,
        )
        cal_bytes = (
            _calibration_bytes(calibration_jsonl, "agentic_coder_5k")
            if calibration_jsonl is not None
            else auto_cal_bytes
        )
        anc_bytes = (
            _calibration_bytes(anchors_jsonl, "mcp_diff_anchors")
            if anchors_jsonl is not None
            else auto_anchor_bytes
        )
    else:
        cal_bytes = _calibration_bytes(calibration_jsonl, "agentic_coder_5k")
        anc_bytes = _calibration_bytes(anchors_jsonl, "mcp_diff_anchors")

    calibration_payloads = {
        "calibration/agentic_coder_5k.jsonl": cal_bytes,
        "calibration/mcp_diff_anchors.jsonl": anc_bytes,
    }

    # ---- indie_pack.zip ----
    indie_entries: dict[str, bytes] = {}
    for slug in sorted(validated):
        indie_entries.update(config_payloads[slug])
        indie_entries.update(validated[slug])
        if slug in bench_summary_by_slug:
            indie_entries[f"{slug}/bench_summary.json"] = bench_summary_by_slug[slug]
    indie_entries["QUICKSTART.md"] = (f"{_QUICKSTART}\nVersion: {version_tag}\n").encode()
    indie_entries["LICENSE-PRO.txt"] = _PRO_LICENSE.encode("utf-8")
    _write_zip(out_dir / "indie_pack.zip", indie_entries)

    # ---- team_pack.zip ----
    team_entries: dict[str, bytes] = dict(indie_entries)
    for slug, bundle_dir in bundle_dirs.items():
        fused = Path(bundle_dir) / "fused_base_peft"
        if fused.is_dir():
            for p in sorted(fused.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(fused).as_posix()
                    team_entries[f"{slug}/fused_base_peft/{rel}"] = p.read_bytes()
    team_entries.update(calibration_payloads)
    _write_zip(out_dir / "team_pack.zip", team_entries)

    # ---- release_manifest.json ----
    manifest: dict[str, Any] = {
        "version_tag": version_tag,
        "polar_tier_mapping": {
            "indie_pack.zip": "indie_39_usd",
            "team_pack.zip": "team_149_usd",
            "concierge": "concierge_299_usd",
        },
        "packs": {},
    }
    for pack_name, entries in (("indie_pack.zip", indie_entries), ("team_pack.zip", team_entries)):
        zip_path = out_dir / pack_name
        zip_bytes = zip_path.read_bytes()
        manifest["packs"][pack_name] = {
            "size_bytes": len(zip_bytes),
            "sha256": _sha256(zip_bytes),
            "entries": {
                name: {"size_bytes": len(data), "sha256": _sha256(data)}
                for name, data in sorted(entries.items())
            },
        }
        manifest.setdefault("files", {})[pack_name] = manifest["packs"][pack_name]
        manifest["files"].setdefault(pack_name, {})["polar_tier"] = manifest["polar_tier_mapping"][
            pack_name
        ]
    manifest_path = out_dir / "release_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="package_pro_bundle",
        description="Build deterministic indie/team Pro release ZIPs and release manifest.",
    )
    parser.add_argument(
        "--bundle",
        action="append",
        default=[],
        metavar="SLUG=PATH",
        help="bundle dir mapping slug -> path (repeatable)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_DEFAULT_OUT_DIR,
        help="output directory (default: results/pro_bundles/dist)",
    )
    parser.add_argument("--calibration-jsonl", type=Path, default=None)
    parser.add_argument("--anchors-jsonl", type=Path, default=None)
    parser.add_argument(
        "--from-pro-parquet",
        type=Path,
        default=None,
        help="Deterministic 5K calibration + 512 MCP/Diff anchor export from Pro dataset dir.",
    )
    parser.add_argument("--calibration-rows", type=int, default=5000)
    parser.add_argument("--anchor-rows", type=int, default=512)
    parser.add_argument(
        "--bench-summary",
        action="append",
        default=[],
        metavar="[SLUG=]PATH",
        help="Single bench summary path or repeatable SLUG=PATH per bundle.",
    )
    parser.add_argument("--version-tag", default="v3.1")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    bundle_dirs: dict[str, Path] = {}
    for item in args.bundle:
        if "=" not in item:
            parser.error(f"--bundle expects SLUG=PATH, got: {item!r}")
        slug, _, path = item.partition("=")
        slug = slug.strip()
        if not slug or not path.strip():
            parser.error(f"--bundle expects SLUG=PATH, got: {item!r}")
        if slug in bundle_dirs:
            parser.error(f"duplicate bundle slug: {slug!r}")
        bundle_dirs[slug] = Path(path.strip())

    bench_summary_arg: Path | dict[str, Path] | None = None
    if args.bench_summary:
        has_eq = ["=" in item for item in args.bench_summary]
        if any(has_eq) and not all(has_eq):
            parser.error("--bench-summary cannot mix bare PATH and SLUG=PATH forms")
        if all(has_eq):
            bench_map: dict[str, Path] = {}
            for item in args.bench_summary:
                slug, _, path = item.partition("=")
                slug = slug.strip()
                if not slug or not path.strip():
                    parser.error(f"--bench-summary expects SLUG=PATH, got: {item!r}")
                if slug in bench_map:
                    parser.error(f"duplicate --bench-summary slug: {slug!r}")
                bench_map[slug] = Path(path.strip())
            bench_summary_arg = bench_map
        else:
            if len(args.bench_summary) > 1:
                parser.error("multiple --bench-summary flags require SLUG=PATH form")
            bench_summary_arg = Path(args.bench_summary[0].strip())

    try:
        package_pro_release_zips(
            bundle_dirs=bundle_dirs,
            out_dir=args.out_dir,
            calibration_jsonl=args.calibration_jsonl,
            anchors_jsonl=args.anchors_jsonl,
            pro_parquet_dir=args.from_pro_parquet,
            calibration_rows=args.calibration_rows,
            anchor_rows=args.anchor_rows,
            bench_summary_path=bench_summary_arg,
            version_tag=args.version_tag,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
