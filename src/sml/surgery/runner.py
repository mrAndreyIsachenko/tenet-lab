"""Tenet subspace-surgery pipeline driver (inspect -> calibrate -> apply -> bundle)."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from rich.markup import escape as escape_markup
from rich.table import Table
from safetensors import safe_open

from sml import __version__ as _SML_VERSION
from sml.hub.model_card import generate_community_tenet_model_card
from sml.hub.release import build_cka_quant_recipe
from sml.hub.report_schema import build_tenet_surgery_report
from sml.hub.strata_bundle import build_strata_tier_profile, render_strata_toml
from sml.hub.validator import resolve_text_config, strip_layer_prefix
from sml.presets import load_custom_prompt_overrides, load_preset
from sml.surgery.hardware import probe_hardware_budget
from sml.surgery.live_hooks import LancetLiveHookSession, evaluate_pareto_frontier
from sml.surgery.looped import (
    is_drafter_weight_key,
    synchronize_speculative_drafter_streaming,
)
from sml.surgery.lora_export import (
    LORA_FORMATS,
    export_lancet_peft_lora_streaming,
    validate_clean_lora_dir,
)
from sml.surgery.subspace import (
    LancetRecipe,
    UnsupportedForwardArchError,
    apply_lancet_recipe_streaming,
    apply_moe_lancet_recipe_streaming,
    calibrate_streaming_moe_basis_from_activations,
    save_lancet_recipe,
)
from sml.tui import (
    make_progress_console,
    render_pareto_table,
    render_surgery_report_html,
    run_interactive_tui,
)

EX_CONFIG = 78

_EXPERT_ID_RE = re.compile(r"\.experts\.(\d+)\.(?:down_proj|w2)\.weight$")
_PACKED_EXPERT_RE = re.compile(
    r"(?:experts\.(?:down_proj(?:\.weight)?|w2_weight)|feed_forward\.down_proj)$"
)
_EXPERT_CFG_KEYS = (
    "num_local_experts",
    "num_experts",
    "n_routed_experts",
    "num_routed_experts",
)
_HIDDEN_SIZE_PROBES = (
    "self_attn.o_proj.weight",
    "attn.wo_ud.weight",
    "attention.wo.weight",
    "mlp.down_proj.weight",
    "feed_forward.down.weight",
    "linear_attn.out_proj.weight",
    "self_attn.linear_attn.out_proj.weight",
    "gdn.out_proj.weight",
    "mlp.shared_expert.down_proj.weight",
    "feed_forward.down_proj.weight",
    "feed_forward.shared_down_proj",
    "feed_forward.shared_expert.down_proj.weight",
    "block_sparse_moe.shared_experts.w2.weight",
    "block_sparse_moe.fc2_latent_proj.weight",
)
_VLM_MARKERS = (
    "vision_tower",
    "vision_model",
    "visual",
    "multi_modal_projector",
    "audio_tower",
    "audio_model",
)


class TenetConfigError(RuntimeError):
    """Configuration / environment problem that must abort before heavy work."""

    exit_code = EX_CONFIG


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _layer_index(key: str) -> int | None:
    try:
        idx, _rest = strip_layer_prefix(key)
    except (ValueError, TypeError):
        return None
    if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
        return None
    return idx


def _scan_shard_keys(model_dir: Path) -> dict[str, str]:
    """Map tensor key -> shard filename without loading full weights."""
    key_to_shard: dict[str, str] = {}
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = _read_json(index_path)
        weight_map = index.get("weight_map", index)
        for key, shard in weight_map.items():
            key_to_shard[str(key)] = str(shard)
        return key_to_shard
    for shard_path in sorted(model_dir.glob("*.safetensors")):
        if shard_path.name in {"lancet_basis.safetensors", "column_moments.safetensors"}:
            continue
        with safe_open(shard_path, framework="pt") as handle:
            for key in list(handle.keys()):
                key_to_shard[str(key)] = shard_path.name
    return key_to_shard


def _infer_num_experts(text_cfg: dict[str, Any], key_to_shard: dict[str, str]) -> int | None:
    for cfg_key in _EXPERT_CFG_KEYS:
        value = text_cfg.get(cfg_key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value > 0:
            return value
    layer0_ids: set[int] = set()
    for key in key_to_shard:
        if _layer_index(key) != 0:
            continue
        match = _EXPERT_ID_RE.search(key)
        if match:
            layer0_ids.add(int(match.group(1)))
    if layer0_ids:
        return len(layer0_ids)
    return None  # 3D packed experts are resolved by the caller via safe_open


def inspect_checkpoint_topology(model_dir: Path | str) -> dict[str, Any]:
    """Inspect a checkpoint's config + shard headers without loading full weights."""
    root = Path(model_dir).expanduser()
    raw_cfg_path = root / "config.json"
    raw_cfg = _read_json(raw_cfg_path) if raw_cfg_path.is_file() else {}
    text_cfg = dict(resolve_text_config(raw_cfg))

    key_to_shard = _scan_shard_keys(root)

    num_hidden_layers = text_cfg.get("num_hidden_layers")
    if isinstance(num_hidden_layers, bool) or not isinstance(num_hidden_layers, int):
        layer_idxs = [idx for idx in (_layer_index(k) for k in key_to_shard) if idx is not None]
        num_hidden_layers = (max(layer_idxs) + 1) if layer_idxs else None

    hidden_size = text_cfg.get("hidden_size")
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int):
        hidden_size = None
        for key in key_to_shard:
            if not key.endswith(_HIDDEN_SIZE_PROBES):
                continue
            shard_file = root / key_to_shard[key]
            if not shard_file.is_file():
                continue
            with safe_open(shard_file, framework="pt") as handle:
                shape = handle.get_slice(key).get_shape()
            if shape and len(shape) == 2 and shape[0] > 0:
                hidden_size = int(shape[0])
                break

    num_experts = _infer_num_experts(text_cfg, key_to_shard)
    if num_experts is None:
        for key in key_to_shard:
            if not _PACKED_EXPERT_RE.search(key):
                continue
            shard_file = root / key_to_shard[key]
            if not shard_file.is_file():
                continue
            with safe_open(shard_file, framework="pt") as handle:
                shape = handle.get_slice(key).get_shape()
            if shape and len(shape) == 3:
                num_experts = int(shape[0])
                break

    num_loop_ticks = text_cfg.get("num_loop_ticks") or raw_cfg.get("num_loop_ticks")
    architectures = [str(a) for a in (raw_cfg.get("architectures") or [])]

    arch_kind = "dense"
    if num_experts:
        archs_lower = [a.lower() for a in architectures]
        looped = (num_loop_ticks or 1) > 1 or any("loop" in a for a in archs_lower)
        arch_kind = "looped_moe" if looped else "moe"

    is_vlm = bool(
        "vision_config" in raw_cfg
        or "audio_config" in raw_cfg
        or any(marker in key.lower() for key in key_to_shard for marker in _VLM_MARKERS)
    )

    mtp_cfg = text_cfg.get("mtp_config") or raw_cfg.get("mtp_config")
    has_cfg_mtp = bool(
        (isinstance(mtp_cfg, dict) and (mtp_cfg.get("num_hidden_layers") or 0) > 0)
        or (int(text_cfg.get("mtp_num_hidden_layers") or 0) > 0)
        or (int(text_cfg.get("num_nextn_predict_layers") or 0) > 0)
        or bool(text_cfg.get("mtp_shared_last_layer"))
    )
    has_mtp = (
        has_cfg_mtp
        or (root / "mtp.safetensors").is_file()
        or any(
            is_drafter_weight_key(key, num_hidden_layers=num_hidden_layers or None)
            for key in key_to_shard
        )
    )

    has_linear_attn = bool(
        "linear_attention" in (text_cfg.get("layer_types") or ())
        or any(str(k).startswith("linear_") for k in text_cfg)
        or any(
            token in key
            for key in key_to_shard
            for token in (".linear_attn.", ".gdn.", ".deltanet.")
        )
    )

    has_ple = bool(
        (text_cfg.get("ple_layer_ids") or ())
        or any(".ple." in key.lower() or "ngram_embedding" in key.lower() for key in key_to_shard)
    )

    return {
        "num_hidden_layers": num_hidden_layers,
        "hidden_size": hidden_size,
        "num_experts": num_experts,
        "num_loop_ticks": num_loop_ticks,
        "architectures": architectures,
        "arch_kind": arch_kind,
        "is_vlm": is_vlm,
        "has_mtp": has_mtp,
        "has_linear_attn": has_linear_attn,
        "has_ple": has_ple,
        "key_to_shard": key_to_shard,
    }


def _resolve_source(
    model_id_or_path: str | Path, *, revision: str | None = None
) -> tuple[Path, str, str | None]:
    src_path = Path(model_id_or_path).expanduser()
    if src_path.is_dir():
        src_dir = src_path
        raw_cfg = _read_json(src_dir / "config.json")
        name_or_path = str(raw_cfg.get("_name_or_path") or "")
        if name_or_path and not Path(name_or_path).expanduser().is_dir():
            base_model = name_or_path
        else:
            base_model = src_dir.name
        return src_dir, base_model, revision
    base_model = str(model_id_or_path)
    if "/" not in base_model:
        raise TenetConfigError(
            f"Checkpoint {base_model!r} is not an existing local directory or a Hugging Face "
            "'namespace/repo' ID. When reproducing a local checkpoint report, pass the local "
            "directory explicitly: tenet /path/to/checkpoint --reproduce tenet_report.json"
        )
    dl_kwargs: dict[str, Any] = {
        "repo_id": base_model,
        "ignore_patterns": ["*.gguf", "*.bin", "*.pth", "*.h5", "*.msgpack", "original/*"],
    }
    if revision:
        dl_kwargs["revision"] = revision
    src_dir = Path(snapshot_download(**dl_kwargs))
    resolved_rev = revision
    if resolved_rev is None and len(src_dir.name) == 40:
        resolved_rev = src_dir.name
    return src_dir, base_model, resolved_rev


def _tokenizer_sha256(src_dir: Path) -> str | None:
    hasher = hashlib.sha256()
    found = False
    for name in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
        p = src_dir / name
        if p.is_file():
            hasher.update(name.encode("utf-8") + b"\0" + p.read_bytes() + b"\0")
            found = True
    return hasher.hexdigest() if found else None


def _bundle_bytes(dest: Path) -> int:
    if not dest.exists():
        return 0
    total = 0
    for p in dest.rglob("*"):
        if p.is_file() and p.name != "tenet_report.json":
            total += p.stat().st_size
    return total


def _run_preflight_check(
    model_id_or_path: str | Path,
    *,
    revision: str | None,
    export_mode: str,
    requested_4bit: bool | None,
    dest_dir: Path,
    console: Any,
) -> dict[str, Any]:
    """Zero-weight-download hardware, disk, and topology preflight check."""
    src_path = Path(model_id_or_path).expanduser()
    download_bytes = 0
    resolved_rev = revision

    with tempfile.TemporaryDirectory() as tmp:
        if src_path.is_dir():
            probe_dir = src_path
            base_model = src_path.name
        else:
            base_model = str(model_id_or_path)
            probe_dir = Path(tmp)
            try:
                api = HfApi()
                info = api.model_info(base_model, revision=revision, files_metadata=True)
                resolved_rev = getattr(info, "sha", None) or revision
                sibling_names: set[str] = set()
                for sib in getattr(info, "siblings", None) or []:
                    rfn = str(getattr(sib, "rfilename", ""))
                    sibling_names.add(rfn)
                    sz = getattr(sib, "size", None)
                    if (
                        isinstance(sz, int)
                        and sz > 0
                        and not rfn.endswith((".gguf", ".bin", ".pth", ".h5", ".msgpack"))
                        and not rfn.startswith("original/")
                    ):
                        download_bytes += sz
                for meta_file in (
                    "config.json",
                    "model.safetensors.index.json",
                    "hf_quant_config.json",
                ):
                    if meta_file in sibling_names:
                        downloaded = hf_hub_download(
                            repo_id=base_model,
                            filename=meta_file,
                            revision=revision,
                        )
                        shutil.copyfile(downloaded, probe_dir / meta_file)
            except Exception as exc:  # noqa: BLE001
                raise TenetConfigError(
                    f"Preflight failed to inspect {base_model!r}: {exc}"
                ) from exc

        topology = inspect_checkpoint_topology(probe_dir)
        hw_plan = probe_hardware_budget(probe_dir, topology, requested_4bit=requested_4bit)
        if not src_path.is_dir() and download_bytes == 0 and hw_plan.on_disk_bytes > 0:
            download_bytes = hw_plan.on_disk_bytes
        if not src_path.is_dir() and hw_plan.on_disk_bytes == 0 and download_bytes > 0:
            # Single-file remote model.safetensors without index.json
            idx_stub = {"metadata": {"total_size": download_bytes}, "weight_map": {}}
            (probe_dir / "model.safetensors.index.json").write_text(
                json.dumps(idx_stub), encoding="utf-8"
            )
            hw_plan = probe_hardware_budget(probe_dir, topology, requested_4bit=requested_4bit)

    if export_mode == "lora":
        export_overhead = 128 << 20
    elif export_mode == "full":
        export_overhead = hw_plan.on_disk_bytes + (256 << 20)
    else:
        export_overhead = hw_plan.on_disk_bytes + (384 << 20)
    required_disk_bytes = download_bytes + export_overhead

    disk_probe_target = dest_dir
    while not disk_probe_target.exists() and disk_probe_target.parent != disk_probe_target:
        disk_probe_target = disk_probe_target.parent
    free_disk_bytes = shutil.disk_usage(disk_probe_target).free

    if hw_plan.device_kind == "cuda" and hw_plan.free_vram_bytes > 0:
        mem_budget_bytes = hw_plan.free_vram_bytes
        mem_label = f"CUDA VRAM ({hw_plan.device_name})"
    elif hw_plan.host_ram_bytes > 0:
        mem_budget_bytes = int(hw_plan.host_ram_bytes * 0.85)
        mem_label = f"{hw_plan.device_kind.upper()} Host RAM (85% usable)"
    else:
        mem_budget_bytes = hw_plan.loaded_bytes + (1 << 30)
        mem_label = hw_plan.device_kind.upper()

    blockers: list[str] = []
    if free_disk_bytes < required_disk_bytes:
        blockers.append(
            f"Insufficient free disk at {disk_probe_target}: need "
            f"{required_disk_bytes / (1024**3):.2f} GiB (download + {export_mode} export), "
            f"have {free_disk_bytes / (1024**3):.2f} GiB. "
            "Tip: pass --export-lora --lora-format gguf to write a ~35 MB adapter "
            "instead of full weights."
        )
    if hw_plan.loaded_bytes > mem_budget_bytes:
        blockers.append(
            f"Calibration memory {hw_plan.loaded_bytes / (1024**3):.2f} GiB exceeds available "
            f"{mem_label} ({mem_budget_bytes / (1024**3):.2f} GiB). "
            "Tip: run on Linux CUDA with --load-in-4bit (pip install 'tenet-lab[bnb]') "
            "or a larger GPU."
        )

    compatible = len(blockers) == 0
    prec_tag = "4-bit" if hw_plan.effective_4bit else "BF16/native"
    table = Table(title=f"Tenet Preflight Check ({base_model})", show_header=True)
    table.add_column("Check", style="cyan")
    table.add_column("Estimate / Requirement", justify="right")
    table.add_column("Available / Status", justify="right")
    table.add_row(
        "Architecture",
        f"{topology['arch_kind']} (layers={topology['num_hidden_layers']})",
        f"MoE={topology['num_experts'] or 0}, MTP={topology['has_mtp']}, VLM={topology['is_vlm']}",
    )
    table.add_row(
        "Download Size",
        f"{download_bytes / (1024**3):.2f} GiB",
        "local directory" if src_path.is_dir() else "Hugging Face Hub",
    )
    table.add_row(
        f"Disk ({export_mode})",
        f"{required_disk_bytes / (1024**3):.2f} GiB",
        f"{free_disk_bytes / (1024**3):.2f} GiB free",
    )
    table.add_row(
        "Calibration Memory",
        f"{hw_plan.loaded_bytes / (1024**3):.2f} GiB ({prec_tag})",
        f"{mem_budget_bytes / (1024**3):.2f} GiB ({mem_label})",
    )
    table.add_row(
        "Verdict",
        export_mode.upper(),
        "[bold green]READY[/bold green]" if compatible else "[bold red]BLOCKED[/bold red]",
    )
    console.print(table)

    return {
        "base_model": base_model,
        "base_revision": resolved_rev,
        "compatible": compatible,
        "blockers": blockers,
        "download_bytes": int(download_bytes),
        "required_disk_bytes": int(required_disk_bytes),
        "free_disk_bytes": int(free_disk_bytes),
        "calibration_memory_bytes": int(hw_plan.loaded_bytes),
        "available_memory_bytes": int(mem_budget_bytes),
        "export_mode": export_mode,
        "topology": {k: v for k, v in topology.items() if k != "key_to_shard"},
        "hardware": hw_plan.to_dict(),
    }


def _release_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mps = getattr(torch, "mps", None)
    if mps is not None and hasattr(mps, "is_available") and mps.is_available():
        mps.empty_cache()


def _probes_sha256(anchor_texts: list[str], target_pairs: list[tuple[str, str]]) -> str:
    payload = json.dumps(
        {
            "anchors": sorted(anchor_texts),
            "targets": sorted([list(pair) for pair in target_pairs]),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _expert_id_sort_key(expert_id: str) -> tuple[int, int | str]:
    if expert_id.isdigit():
        return (0, int(expert_id))
    return (1, expert_id)


def _choose_target_layers(
    selected_layers: Sequence[int] | None, num_hidden_layers: int | None
) -> list[int]:
    if selected_layers is not None:
        return [int(idx) for idx in selected_layers]
    n = int(num_hidden_layers or 0)
    if n <= 3:
        return list(range(n))
    return list(range(max(1, n // 4), max(2, (3 * n + 3) // 4)))


def _single_trial_frontier(
    scale: float, basis_per_layer: dict[int, torch.Tensor]
) -> dict[str, Any]:
    """Build a one-trial frontier so non-interactive runs share report plumbing."""
    layers = sorted(basis_per_layer)
    trial = {
        "index": 0,
        "label": "Trial 1",
        "scale": float(scale),
        "layer_frac": 1.0,
        "active_layers": layers,
        "selected": True,
    }
    return {"base": {}, "trials": [trial], "selected_index": 0, "selected_trial": trial}


def run_tenet_surgery(
    model_id_or_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    preset: str | None = "default",
    config_path: str | Path | None = None,
    scale: float | None = None,
    selected_layers: Sequence[int] | None = None,
    load_in_4bit: bool | None = None,
    prompts_path: str | Path | None = None,
    append_prompts: bool = False,
    anchor_prompts_path: str | Path | None = None,
    calib_batch_size: int | None = None,
    trust_remote_code: bool = False,
    push_to_hub: str | None = None,
    public: bool = False,
    max_prompts_per_group: int = 24,
    quant_snap: bool = False,
    column_gating: bool | None = None,
    use_fused_kernel: bool = True,
    export_mode: str | None = None,
    export_lora: bool = False,
    lora_dir: str | Path | None = None,
    lora_hub_id: str | None = None,
    lora_format: str | None = None,
    lora_2d_only: bool = False,
    pareto: bool | None = None,
    interactive: bool | None = None,
    non_interactive: bool = False,
    yes: bool = False,
    json_output: bool = False,
    report_html: str | Path | None = None,
    revision: str | None = None,
    dry_run: bool = False,
    tui_input_fn: Any = None,
) -> dict[str, Any]:
    """Run the full Tenet surgery pipeline and bundle launchable artifacts."""
    t_run_start = time.monotonic()
    effective_interactive = (
        bool(interactive)
        if interactive is not None
        else bool(
            not non_interactive
            and not yes
            and not json_output
            and not os.environ.get("PYTEST_CURRENT_TEST")
            and sys.stdin.isatty()
            and sys.stdout.isatty()
        )
    )
    effective_pareto = bool(pareto) if pareto is not None else effective_interactive
    resolved_export_mode = export_mode or ("lora" if export_lora else "full")
    resolved_lora_format = lora_format or ("2d-only" if lora_2d_only else "peft")
    initial_lora_selected = bool(export_lora or export_mode == "lora")
    console = make_progress_console(json_output=json_output)

    if load_in_4bit:
        cuda_ok = bool(torch.cuda.is_available())
        bnb_ok = importlib.util.find_spec("bitsandbytes") is not None
        if not (cuda_ok and bnb_ok):
            raise TenetConfigError("Install tenet-lab[bnb] on Linux CUDA to use --load-in-4bit.")

    if resolved_export_mode not in ("full", "lora", "both"):
        raise TenetConfigError(
            f"Unknown export mode {resolved_export_mode!r}; choose full, lora or both."
        )
    if resolved_lora_format not in LORA_FORMATS:
        raise TenetConfigError(
            f"Unknown LoRA format {resolved_lora_format!r}; "
            f"choose one of {', '.join(sorted(LORA_FORMATS))}."
        )

    if output_dir is not None and lora_dir is not None:
        out_res = Path(output_dir).expanduser().resolve()
        lora_res = Path(lora_dir).expanduser().resolve()
        if out_res == lora_res:
            raise TenetConfigError(
                "--output-dir and --lora-dir must point at different directories."
            )
        if initial_lora_selected:
            raise TenetConfigError(
                "LoRA-only export does not accept both --output-dir and --lora-dir."
            )
    if (
        (lora_dir is not None or lora_hub_id is not None)
        and not effective_interactive
        and resolved_export_mode == "full"
    ):
        raise TenetConfigError(
            "--lora-dir/--lora-hub-id require --export-mode lora or both "
            "(or --export-lora) when running non-interactively."
        )
    if calib_batch_size is not None and int(calib_batch_size) <= 0:
        raise TenetConfigError("--calib-batch-size must be a positive integer (>= 1).")
    if push_to_hub and lora_hub_id and push_to_hub == lora_hub_id:
        raise TenetConfigError("--push-to-hub and --lora-hub-id must point to distinct Hub repos.")

    # Validate presets and prompt overrides before any snapshot download so a
    # typo fails in seconds instead of after a multi-GB model fetch.
    try:
        preset_cfg = load_preset(
            None if config_path else preset,
            config_path=config_path,
            max_prompts_per_group=max_prompts_per_group,
            allow_empty_targets=bool(prompts_path and not append_prompts),
            allow_empty_anchors=bool(anchor_prompts_path),
        )
        custom_anchors, custom_target_pairs, _raw_user_prompts = load_custom_prompt_overrides(
            prompts_path,
            anchor_prompts_path,
        )
    except (ValueError, OSError, tomllib.TOMLDecodeError) as exc:
        raise TenetConfigError(str(exc)) from exc

    if custom_target_pairs is not None:
        merged_targets = list(custom_target_pairs)
        if append_prompts:
            merged_targets = list(preset_cfg["target_pairs"]) + merged_targets
        preset_cfg["target_pairs"] = merged_targets
    if custom_anchors is not None:
        merged_anchors = list(custom_anchors)
        if append_prompts:
            merged_anchors = list(preset_cfg["anchor_texts"]) + merged_anchors
        preset_cfg["anchor_texts"] = merged_anchors
    if not preset_cfg["target_pairs"]:
        raise TenetConfigError("Prompt overrides resolved zero target pairs")
    if not preset_cfg["anchor_texts"]:
        raise TenetConfigError("Prompt overrides resolved zero anchor texts")

    if dry_run:
        target_dest = (
            Path(lora_dir).expanduser()
            if (lora_dir and resolved_export_mode == "lora")
            else (Path(output_dir).expanduser() if output_dir else Path.cwd())
        )
        preflight = _run_preflight_check(
            model_id_or_path,
            revision=revision,
            export_mode=resolved_export_mode,
            requested_4bit=load_in_4bit,
            dest_dir=target_dest,
            console=console,
        )
        if not preflight["compatible"]:
            raise TenetConfigError(" ".join(preflight["blockers"]))
        return {
            "dry_run": True,
            "compatible": True,
            "export_mode": resolved_export_mode,
            "preflight": preflight,
        }

    console.print(
        "[bold cyan][1/4][/bold cyan] Resolving checkpoint "
        f"[bold]{escape_markup(str(model_id_or_path))}[/bold]..."
    )
    t_resolve_0 = time.monotonic()
    src_dir, base_model, resolved_revision = _resolve_source(model_id_or_path, revision=revision)
    resolve_sec = time.monotonic() - t_resolve_0

    base_stem = base_model.split("/")[-1]
    resolved_model_id = push_to_hub or f"{base_stem}-Tenet"
    if output_dir is not None:
        full_output_path = Path(output_dir).expanduser()
    else:
        full_output_path = Path.cwd() / f"{base_stem}-Tenet"

    effective_scale = float(scale) if scale is not None else float(preset_cfg["scale"])
    effective_column_gating = (
        bool(preset_cfg.get("column_gating", False))
        if column_gating is None
        else bool(column_gating)
    )

    topology = inspect_checkpoint_topology(src_dir)
    hw_plan = probe_hardware_budget(src_dir, topology, requested_4bit=load_in_4bit)
    num_hidden_layers = topology["num_hidden_layers"]
    is_moe = topology["arch_kind"] in ("moe", "looped_moe")
    target_layers = _choose_target_layers(selected_layers, num_hidden_layers)
    resolved_batch = (
        int(calib_batch_size) if calib_batch_size is not None else int(hw_plan.calib_batch_size)
    )
    precision_label = (
        "4-bit NF4"
        if hw_plan.effective_4bit
        else ("pre-quantized" if hw_plan.has_prequantized_weights else "BF16/FP16")
    )
    console.print(
        f"      arch=[bold]{escape_markup(str(topology['arch_kind']))}[/bold]  "
        f"precision=[bold]{precision_label}[/bold]  "
        f"calib_batch={resolved_batch}  layers={len(target_layers)}"
    )

    import inspect

    _calib_params = inspect.signature(calibrate_streaming_moe_basis_from_activations).parameters
    _calib_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in _calib_params.values())
    live_session: dict[str, Any] = {}
    calib_kwargs: dict[str, Any] = {}
    if _calib_var_kw or "min_selectivity_threshold" in _calib_params:
        calib_kwargs["min_selectivity_threshold"] = float(preset_cfg["min_selectivity_threshold"])
    if _calib_var_kw or "collect_column_moments" in _calib_params:
        calib_kwargs["collect_column_moments"] = effective_column_gating
    if _calib_var_kw or "calib_batch_size" in _calib_params:
        calib_kwargs["calib_batch_size"] = resolved_batch
    if _calib_var_kw or "retain_live_session" in _calib_params:
        calib_kwargs["retain_live_session"] = (
            live_session if (effective_pareto or effective_interactive) else None
        )
    gate_label = "H23 column-gated" if effective_column_gating else "row-renorm"
    preset_label = escape_markup(str(preset_cfg.get("name") or "default"))
    console.print(
        "[bold cyan][2/4][/bold cyan] Calibrating subspace basis "
        f"(preset=[bold]{preset_label}[/bold], {gate_label})..."
    )
    try:
        layer_bases_raw, expert_profiles, calib_meta = (
            calibrate_streaming_moe_basis_from_activations(
                str(src_dir),
                target_layers,
                num_experts=topology["num_experts"],
                looped=(topology["arch_kind"] == "looped_moe"),
                loop_ticks=int(topology["num_loop_ticks"] or 3),
                pool_mode=preset_cfg["pool_mode"],
                allow_weight_svd_fallback=False,
                max_prompts_per_group=max_prompts_per_group,
                trust_remote_code=trust_remote_code,
                load_in_4bit=bool(hw_plan.effective_4bit),
                anchor_texts=list(preset_cfg["anchor_texts"]),
                target_pairs=list(preset_cfg["target_pairs"]),
                **calib_kwargs,
            )
        )
    except (UnsupportedForwardArchError, ValueError, OSError, ImportError, RuntimeError) as exc:
        cause = str(exc.__cause__ or "")
        if "trust_remote_code" in str(exc) or "trust_remote_code" in cause:
            raise TenetConfigError(
                f"Model requires custom remote code; re-run with --trust-remote-code: {exc}"
            ) from exc
        raise

    _release_vram()

    d_model = int(topology["hidden_size"] or 0)
    basis_per_layer: dict[int, torch.Tensor] = {}
    for idx, basis in dict(layer_bases_raw).items():
        row = torch.as_tensor(basis, dtype=torch.float32).detach().cpu()
        if row.dim() == 1:
            row = row.unsqueeze(0)
        row = row / row.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
        basis_per_layer[int(idx)] = row.contiguous()

    column_moments = (
        (calib_meta or {}).get("column_moments") if isinstance(calib_meta, dict) else None
    )
    signed_target_dirs = (
        (calib_meta or {}).get("signed_target_dirs") if isinstance(calib_meta, dict) else None
    )

    hook_session = None
    pareto_frontier: dict[str, Any] | None = None
    buffered_report_html = ""
    sel_trial: dict[str, Any] = {}
    try:
        if (effective_pareto or effective_interactive) and live_session.get("model") is not None:
            hook_session = LancetLiveHookSession(
                live_session["model"],
                live_session["layers"],
                basis_per_layer,
                expert_profiles=expert_profiles,
                scale=effective_scale,
                min_selectivity_threshold=float(preset_cfg["min_selectivity_threshold"]),
                shared_expert_damping=float(preset_cfg["shared_expert_damping"]),
                column_gating=effective_column_gating,
                column_moments=column_moments,
                signed_target_dirs=signed_target_dirs,
                layer_contrast_norms=(calib_meta or {}).get("layer_contrast_norms"),
            )
            if effective_pareto:
                console.print(
                    "[bold cyan][3/4][/bold cyan] Evaluating 5-point live-hook Pareto frontier..."
                )
                pareto_frontier = evaluate_pareto_frontier(
                    hook_session,
                    live_session["tokenizer"],
                    center_scale=effective_scale,
                    anchor_texts=preset_cfg["anchor_texts"],
                    raw_user_prompts=_raw_user_prompts,
                )
            else:
                pareto_frontier = _single_trial_frontier(effective_scale, basis_per_layer)
            if effective_interactive:
                tui_res = run_interactive_tui(
                    push_to_hub or f"{base_stem}-Tenet",
                    base_model,
                    hook_session,
                    live_session["tokenizer"],
                    pareto_frontier,
                    default_export_mode=resolved_export_mode,
                    console=console,
                    input_fn=tui_input_fn,
                )
                resolved_export_mode = str(tui_res.get("export_mode") or resolved_export_mode)
                sel_trial = dict(tui_res.get("selected_trial") or {})
                buffered_report_html = tui_res.get("buffered_report_html") or ""
            else:
                sel_trial = dict(pareto_frontier.get("selected_trial") or {})
                if effective_pareto:
                    render_pareto_table(
                        pareto_frontier,
                        int(pareto_frontier.get("selected_index", 0)),
                        console,
                    )
                    sel_label = escape_markup(str(sel_trial.get("label", "?")))
                    console.print(
                        f"      Selected trial: [bold]{sel_label}[/bold] "
                        f"(scale={float(sel_trial.get('scale', effective_scale)):.2f})"
                    )
            effective_scale = float(sel_trial.get("scale", effective_scale))
            active_layers = sel_trial.get("active_layers") or sorted(basis_per_layer)
            active_set = {int(idx) for idx in active_layers}
            basis_per_layer = {
                int(idx): value for idx, value in basis_per_layer.items() if int(idx) in active_set
            }
        else:
            console.print(
                f"[bold cyan][3/4][/bold cyan] Headless mode (scale={effective_scale:.2f}, "
                f"active_layers={len(basis_per_layer)})"
            )
    finally:
        if hook_session is not None:
            hook_session.close()
        hook_session = None
        live_session.clear()
        _release_vram()

    if resolved_export_mode == "quit":
        return {
            "aborted": True,
            "export_mode": "quit",
            "output_dir": None,
            "lora_output_dir": None,
            "model_id": push_to_hub or f"{base_stem}-Tenet",
            "base_model": base_model,
            "selected_layers": sorted(basis_per_layer),
            "scale": effective_scale,
        }

    final_selected = sorted(basis_per_layer)
    if d_model <= 0 and final_selected:
        d_model = int(basis_per_layer[final_selected[0]].shape[-1])
    if pareto_frontier is None:
        pareto_frontier = _single_trial_frontier(effective_scale, basis_per_layer)
    report_trial = sel_trial or dict(pareto_frontier.get("selected_trial") or {})

    recipe = LancetRecipe(
        model_id=resolved_model_id,
        base_model=base_model,
        extraction_mode="streaming_activation",
        d_model=d_model,
        num_layers=int(num_hidden_layers or (max(final_selected) + 1 if final_selected else 0)),
        scale=effective_scale,
        top_k_layers=len(final_selected),
        selected_layers=final_selected,
        layer_weights={idx: 1.0 for idx in final_selected},
        basis_per_layer=basis_per_layer,
        probes_sha256=_probes_sha256(
            list(preset_cfg["anchor_texts"]), list(preset_cfg["target_pairs"])
        ),
    )

    cg_kwargs: dict[str, Any] = (
        {
            "column_gating": True,
            "column_moments": column_moments,
            "signed_target_dirs": signed_target_dirs,
        }
        if effective_column_gating
        else {}
    )

    serializable_calib_meta: dict[str, Any] = {}
    if isinstance(calib_meta, dict):
        serializable_calib_meta = {
            k: v for k, v in calib_meta.items() if k not in ("column_moments", "signed_target_dirs")
        }
        if isinstance(signed_target_dirs, dict):
            serializable_calib_meta["signed_target_dir_layers"] = len(signed_target_dirs)
        if isinstance(column_moments, dict):
            serializable_calib_meta["column_moments_layers"] = len(column_moments)

    probes_sha = recipe.probes_sha256

    def _write_full_bundle(dest: Path) -> dict[str, Any]:
        console.print(
            f"[bold cyan][4/4][/bold cyan] Streaming full checkpoint surgery -> "
            f"[bold]{escape_markup(str(dest))}[/bold]"
        )
        dest.mkdir(parents=True, exist_ok=True)
        if is_moe:
            apply_result = apply_moe_lancet_recipe_streaming(
                src_dir,
                dest,
                basis_per_layer,
                expert_profiles,
                scale=effective_scale,
                min_selectivity_threshold=float(preset_cfg["min_selectivity_threshold"]),
                shared_expert_damping=float(preset_cfg["shared_expert_damping"]),
                quant_snap=quant_snap,
                use_fused_kernel=bool(use_fused_kernel),
                **cg_kwargs,
            )
        else:
            apply_result = apply_lancet_recipe_streaming(
                src_dir,
                dest,
                recipe,
                quant_snap=quant_snap,
                **cg_kwargs,
            )

        if topology["has_mtp"]:
            synchronize_speculative_drafter_streaming(
                dest,
                basis_per_layer,
                output_dir=dest,
                scale=effective_scale,
                num_hidden_layers=num_hidden_layers,
            )

        save_lancet_recipe(recipe, dest)

        if is_moe:
            flat_profiles: dict[str, dict[str, float]] = {}
            cka_scores: dict[str, float] = {}
            for idx, prof in sorted(dict(expert_profiles).items(), key=lambda kv: int(kv[0])):
                meta = dict(prof or {})
                f_target = dict(meta.get("f_target") or meta.get("target_freqs") or {})
                f_anchor = dict(meta.get("f_anchor") or meta.get("anchor_freqs") or {})
                sel_weights = meta.get("selective_weights")
                if isinstance(sel_weights, torch.Tensor):
                    sel_list = [float(v) for v in sel_weights.detach().cpu().reshape(-1).tolist()]
                elif isinstance(sel_weights, (list, tuple)):
                    sel_list = [float(v) for v in sel_weights]
                else:
                    sel_dict = dict(meta.get("selectivity") or {})
                    n_fb = int(meta.get("num_experts") or len(sel_dict) or 0)
                    sel_list = [
                        float(sel_dict.get(str(e), sel_dict.get(e, 0.0))) for e in range(n_fb)
                    ]
                n_exp = int(meta.get("num_experts") or len(sel_list))
                for e in range(n_exp):
                    key = f"layer_{int(idx)}.expert_{e}"
                    act = float(f_target.get(str(e), f_target.get(e, 0.0))) + float(
                        f_anchor.get(str(e), f_anchor.get(e, 0.0))
                    )
                    flat_profiles[key] = {"activity": act}
                    cka_scores[key] = sel_list[e] if e < len(sel_list) else 0.0
            output_stem = dest.name
            tier_profile = build_strata_tier_profile(flat_profiles, cka_scores)
            toml_text = render_strata_toml(
                output_stem,
                base_model,
                tier_profile,
                gguf_filename=f"{output_stem}-Q4_K_M.gguf",
            )
            (dest / "strata.toml").write_text(toml_text, encoding="utf-8")

        quant_recipe = build_cka_quant_recipe(
            final_selected,
            int(num_hidden_layers or 0),
            is_moe=is_moe,
            has_linear_attn=bool(topology.get("has_linear_attn", False)),
            has_ple=bool(topology.get("has_ple", False)),
        )
        quant_recipe_path = dest / "cka_quant_recipe.json"
        quant_recipe_path.write_text(
            json.dumps(quant_recipe, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        moe_flag = " --moe" if is_moe else ""
        output_stem = dest.name
        quantize_script = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
            'TARGET_QUANT="${1:-Q4_K_M}"\n'
            f'INPUT_GGUF="${{2:-$SCRIPT_DIR/{output_stem}-F16.gguf}}"\n'
            f'OUTPUT_GGUF="${{3:-$SCRIPT_DIR/{output_stem}-${{TARGET_QUANT}}.gguf}}"\n'
            "GGUF_ARGS=()\n"
            "while IFS= read -r arg; do\n"
            '  [ -n "$arg" ] && GGUF_ARGS+=("$arg")\n'
            "done < <(python3 -m sml.tenet_cli print-gguf-args"
            ' --recipe "$SCRIPT_DIR/cka_quant_recipe.json" --target-quant "$TARGET_QUANT"'
            + moe_flag
            + ")\n"
            'exec llama-quantize "${GGUF_ARGS[@]}" "$INPUT_GGUF" "$OUTPUT_GGUF" "$TARGET_QUANT"\n'
        )
        script_path = dest / "quantize_tenet.sh"
        script_path.write_text(quantize_script, encoding="utf-8")
        script_path.chmod(0o755)

        readme_text = generate_community_tenet_model_card(
            resolved_model_id,
            base_model,
            metrics=apply_result if isinstance(apply_result, dict) else None,
            preset=str(preset_cfg.get("name") or "default"),
            recipe_metadata={
                "scale": effective_scale,
                "selected_layers": final_selected,
                "arch_kind": topology["arch_kind"],
                "probes_sha256": probes_sha,
                "calibration": serializable_calib_meta,
            },
            is_moe=is_moe,
            has_mtp=bool(topology["has_mtp"]),
            is_vlm=bool(topology["is_vlm"]),
        )
        (dest / "README.md").write_text(readme_text, encoding="utf-8")
        return apply_result if isinstance(apply_result, dict) else {}

    tok_sha = _tokenizer_sha256(src_dir)
    calib_done_mono = time.monotonic()

    def _write_json_report(
        dest: Path,
        variant_name: str,
        exp_mode: str,
        apply_metrics: dict[str, Any] | None,
        export_sec: float,
    ) -> Path:
        report_payload = build_tenet_surgery_report(
            base_id=base_model,
            base_revision=resolved_revision,
            variant_id=variant_name,
            method_version=_SML_VERSION,
            preset=str(preset_cfg.get("name") or "default"),
            scale=effective_scale,
            column_gating=effective_column_gating,
            selected_layers=list(final_selected),
            arch_kind=str(topology["arch_kind"]),
            probes_sha256=probes_sha,
            tokenizer_sha256=tok_sha,
            export_mode=exp_mode,
            lora_format=resolved_lora_format if exp_mode in ("lora", "both") else None,
            hardware=hw_plan.to_dict(),
            artifact_bytes=_bundle_bytes(dest),
            stage_durations_sec={
                "resolve": resolve_sec,
                "calibrate": max(0.0, calib_done_mono - t_run_start - resolve_sec),
                "export": export_sec,
                "total": time.monotonic() - t_run_start,
            },
            pareto_trial=report_trial if isinstance(report_trial, dict) else None,
            apply_metrics=apply_metrics,
        )
        rpath = dest / "tenet_report.json"
        rpath.write_text(
            json.dumps(report_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return rpath

    def _resolve_report_path(dest: Path) -> Path:
        if report_html is None:
            return dest / "surgery_report.html"
        requested = Path(report_html).expanduser()
        if requested.suffix.lower() in (".html", ".htm"):
            return requested
        return requested / "surgery_report.html"

    def _maybe_write_report(dest: Path) -> None:
        if not (report_html or buffered_report_html):
            return
        html_text = buffered_report_html or render_surgery_report_html(
            resolved_model_id, base_model, pareto_frontier, report_trial
        )
        report_path = _resolve_report_path(dest)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(html_text, encoding="utf-8")

    def _upload_bundle(dest: Path, repo_id: str) -> None:
        console.print(
            f"      Uploading [bold]{escape_markup(str(dest))}[/bold] -> "
            f"[bold]{escape_markup(repo_id)}[/bold]..."
        )
        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", private=not public, exist_ok=True)
        api.upload_folder(repo_id=repo_id, folder_path=str(dest), repo_type="model")

    def _export_lora(dest: Path, hub_id: str | None) -> dict[str, Any]:
        fmt_label = escape_markup(resolved_lora_format)
        console.print(
            f"[bold cyan][4/4][/bold cyan] Streaming {fmt_label} LoRA export -> "
            f"[bold]{escape_markup(str(dest))}[/bold]"
        )
        validate_clean_lora_dir(dest, src_dir, error_cls=TenetConfigError)
        return export_lancet_peft_lora_streaming(
            src_dir,
            dest,
            basis_per_layer,
            expert_profiles=expert_profiles,
            scale=effective_scale,
            min_selectivity_threshold=float(preset_cfg["min_selectivity_threshold"]),
            shared_expert_damping=float(preset_cfg["shared_expert_damping"]),
            column_gating=effective_column_gating,
            column_moments=column_moments,
            signed_target_dirs=signed_target_dirs,
            lora_format=resolved_lora_format,
            model_id=hub_id or dest.name,
            base_model=base_model,
            effective_lora_hub_id=hub_id,
            probes_sha256=probes_sha,
            preset=str(preset_cfg.get("name") or "default"),
            is_vlm=bool(topology["is_vlm"]),
        )

    if resolved_export_mode == "full":
        t_exp0 = time.monotonic()
        full_metrics = _write_full_bundle(full_output_path)
        _maybe_write_report(full_output_path)
        report_json_path = _write_json_report(
            full_output_path,
            resolved_model_id,
            "full",
            full_metrics,
            time.monotonic() - t_exp0,
        )
        if push_to_hub:
            _upload_bundle(full_output_path, push_to_hub)
        return {
            "output_dir": str(full_output_path),
            "lora_output_dir": None,
            "report_json_path": str(report_json_path),
            "export_mode": "full",
            "model_id": resolved_model_id,
            "base_model": base_model,
            "base_revision": resolved_revision,
            "selected_layers": final_selected,
            "arch_kind": topology["arch_kind"],
            "is_moe": is_moe,
            "has_mtp": bool(topology["has_mtp"]),
            "is_vlm": bool(topology["is_vlm"]),
            "scale": effective_scale,
            "probes_sha256": probes_sha,
            "calibration": serializable_calib_meta,
            "hardware": hw_plan.to_dict(),
        }

    if resolved_export_mode == "lora":
        lora_output_path = (
            Path(lora_dir).expanduser()
            if lora_dir
            else (
                Path(output_dir).expanduser()
                if output_dir
                else Path.cwd() / f"{base_stem}-Tenet-LoRA"
            )
        )
        effective_lora_hub_id = lora_hub_id or push_to_hub
        t_exp0 = time.monotonic()
        lora_res = _export_lora(lora_output_path, effective_lora_hub_id)
        _maybe_write_report(lora_output_path)
        report_json_path = _write_json_report(
            lora_output_path,
            effective_lora_hub_id or resolved_model_id,
            "lora",
            lora_res,
            time.monotonic() - t_exp0,
        )
        if effective_lora_hub_id:
            _upload_bundle(lora_output_path, effective_lora_hub_id)
        return {
            "output_dir": str(lora_output_path),
            "lora_output_dir": str(lora_output_path),
            "gguf_lora_path": lora_res.get("gguf_lora_path"),
            "report_json_path": str(report_json_path),
            "export_mode": "lora",
            "model_id": effective_lora_hub_id or resolved_model_id,
            "base_model": base_model,
            "base_revision": resolved_revision,
            "selected_layers": final_selected,
            "arch_kind": topology["arch_kind"],
            "is_moe": is_moe,
            "has_mtp": bool(topology["has_mtp"]),
            "is_vlm": bool(topology["is_vlm"]),
            "scale": effective_scale,
            "probes_sha256": probes_sha,
            "calibration": serializable_calib_meta,
            "hardware": hw_plan.to_dict(),
        }

    lora_output_path = (
        Path(lora_dir).expanduser()
        if lora_dir
        else full_output_path.with_name(f"{full_output_path.name}-LoRA")
    )
    effective_lora_hub_id = lora_hub_id or (f"{push_to_hub}-LoRA" if push_to_hub else None)
    validate_clean_lora_dir(lora_output_path, src_dir, full_output_path, error_cls=TenetConfigError)
    if push_to_hub and effective_lora_hub_id and push_to_hub == effective_lora_hub_id:
        raise TenetConfigError(
            "--push-to-hub and --lora-hub-id must differ when exporting both artifacts."
        )

    t_exp0 = time.monotonic()
    full_metrics = _write_full_bundle(full_output_path)
    lora_res = _export_lora(lora_output_path, effective_lora_hub_id)
    exp_elapsed = time.monotonic() - t_exp0
    _maybe_write_report(full_output_path)
    if report_html is None:
        _maybe_write_report(lora_output_path)
    report_json_path = _write_json_report(
        full_output_path, resolved_model_id, "both", full_metrics, exp_elapsed
    )
    _write_json_report(
        lora_output_path,
        effective_lora_hub_id or lora_output_path.name,
        "lora",
        lora_res,
        exp_elapsed,
    )
    if push_to_hub:
        _upload_bundle(full_output_path, push_to_hub)
    if effective_lora_hub_id:
        _upload_bundle(lora_output_path, effective_lora_hub_id)

    return {
        "output_dir": str(full_output_path),
        "lora_output_dir": str(lora_output_path),
        "gguf_lora_path": lora_res.get("gguf_lora_path"),
        "report_json_path": str(report_json_path),
        "lora_model_id": effective_lora_hub_id or lora_output_path.name,
        "export_mode": "both",
        "model_id": resolved_model_id,
        "base_model": base_model,
        "base_revision": resolved_revision,
        "selected_layers": final_selected,
        "arch_kind": topology["arch_kind"],
        "is_moe": is_moe,
        "has_mtp": bool(topology["has_mtp"]),
        "is_vlm": bool(topology["is_vlm"]),
        "scale": effective_scale,
        "probes_sha256": probes_sha,
        "calibration": serializable_calib_meta,
        "hardware": hw_plan.to_dict(),
    }


__all__ = ["EX_CONFIG", "TenetConfigError", "inspect_checkpoint_topology", "run_tenet_surgery"]
