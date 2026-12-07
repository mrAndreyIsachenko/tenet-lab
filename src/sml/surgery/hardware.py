"""Hardware probing and calibration budget planning for surgery runs."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sml.hub.validator import resolve_text_config

_DTYPE_BITS: dict[str, int] = {
    "F64": 64,
    "I64": 64,
    "U64": 64,
    "F32": 32,
    "I32": 32,
    "U32": 32,
    "BF16": 16,
    "F16": 16,
    "I16": 16,
    "U16": 16,
    "U8": 8,
    "I8": 8,
    "BOOL": 8,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
    "F8_E8M0": 8,
    "F4": 4,
}

# Non-weight sidecar safetensors files (Lancet bases, column moments) that
# must not be counted as model weights. Kept inline so `hardware` stays
# fast/isolated (no sml.surgery.subspace import at module top level).
_NON_WEIGHT_SAFETENSORS = frozenset({"lancet_basis.safetensors", "column_moments.safetensors"})


@dataclass(frozen=True)
class HardwarePlan:
    """Measured hardware budget and derived surgery run parameters."""

    device_kind: str
    device_name: str
    gpu_count: int
    free_vram_bytes: int
    total_vram_bytes: int
    host_ram_bytes: int
    on_disk_bytes: int
    floating_param_count: int
    has_prequantized_weights: bool
    bf16_runtime_bytes: int
    loaded_bytes: int
    effective_4bit: bool
    auto_selected_4bit: bool
    calib_batch_size: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_hardware_budget(
    src_dir: Path | str,
    topology: dict[str, Any] | None = None,
    *,
    requested_4bit: bool | None = None,
) -> HardwarePlan:
    """Probe the host device, shard sizes and derive a surgery budget plan.

    Weight sizes are read directly from the safetensors 8-byte JSON headers
    so exotic Rust dtype strings (``F8_E4M3FNUZ``, ``F4``) work on CPU
    without PyTorch dtype support errors.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover
        torch = None  # type: ignore[assignment]

    root = Path(src_dir)

    key_to_shard = (topology or {}).get("key_to_shard", {}) or {}
    if key_to_shard:
        shards = sorted(set(str(v) for v in key_to_shard.values()))
    else:
        shards = [p.name for p in sorted(root.glob("*.safetensors"))]

    on_disk_bytes = 0
    floating_param_count = 0
    any_quant_slice = False

    for shard in shards:
        if shard in _NON_WEIGHT_SAFETENSORS:
            continue
        shard_path = root / shard
        if not shard_path.is_file():
            continue
        with shard_path.open("rb") as fh:
            header_len = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(header_len).decode("utf-8"))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dt = str(meta.get("dtype", "BF16")).upper()
            shape = [int(d) for d in (meta.get("shape") or [])]
            numel = math.prod(shape) if shape else (1 if meta.get("shape") == [] else 0)
            bits = _DTYPE_BITS.get(dt, 8 if dt.startswith("F8_") else 16)
            on_disk_bytes += (numel * bits + 7) // 8
            if dt in {"F64", "F32", "BF16", "F16"}:
                floating_param_count += numel
            if dt in {"U8", "I8", "F4"} or dt.startswith("F8_"):
                any_quant_slice = True

    has_prequantized_weights = False
    raw_cfg: dict[str, Any] = {}
    config_path = root / "config.json"
    if config_path.is_file():
        try:
            raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            raw_cfg = {}
    text_cfg = resolve_text_config(raw_cfg) if isinstance(raw_cfg, dict) else {}
    quant_cfg = raw_cfg.get("quantization_config") or text_cfg.get("quantization_config")
    has_quant_cfg = isinstance(quant_cfg, dict) and bool(quant_cfg)
    has_prequantized_weights = bool(
        has_quant_cfg or (root / "hf_quant_config.json").is_file() or any_quant_slice
    )

    # Shard-less index fixtures: fall back to the index total_size.
    if on_disk_bytes == 0 and (root / "model.safetensors.index.json").is_file():
        try:
            index_doc = json.loads(
                (root / "model.safetensors.index.json").read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            index_doc = {}
        total_size = (index_doc.get("metadata") or {}).get("total_size")
        if isinstance(total_size, (int, float)) and int(total_size) > 0:
            on_disk_bytes = int(total_size)
            if not has_prequantized_weights:
                floating_param_count = on_disk_bytes // 2

    free_vram_bytes = 0
    total_vram_bytes = 0
    gpu_count = 0
    device_kind = "cpu"
    device_name = "cpu"
    if torch is not None and torch.cuda.is_available() and torch.cuda.device_count() > 0:
        try:
            infos = [torch.cuda.mem_get_info(i) for i in range(torch.cuda.device_count())]
            free_vram_bytes = sum(int(free) for free, _total in infos)
            total_vram_bytes = sum(int(total) for _free, total in infos)
            gpu_count = len(infos)
            device_kind = "cuda"
            try:
                device_name = torch.cuda.get_device_name(0)
            except Exception:  # noqa: BLE001
                device_name = "cuda"
        except (RuntimeError, AssertionError):
            free_vram_bytes = 0
            total_vram_bytes = 0
            gpu_count = 0
            device_kind = "cpu"
            device_name = "cpu"
    if device_kind == "cpu" and torch is not None:
        try:
            if torch.backends.mps.is_available():  # type: ignore[attr-defined]
                device_kind = "mps"
                device_name = "mps"
        except (RuntimeError, AssertionError):
            pass

    host_ram_bytes = 0
    try:
        sysconf_names = getattr(os, "sysconf_names", {})
        if "SC_PAGE_SIZE" in sysconf_names and "SC_PHYS_PAGES" in sysconf_names:
            host_ram_bytes = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError):
        host_ram_bytes = 0

    bf16_runtime_bytes = int(floating_param_count * 2 * 1.18) + (512 << 20)
    bnb_ok = device_kind == "cuda" and importlib.util.find_spec("bitsandbytes") is not None

    if requested_4bit is True:
        effective_4bit = True
        auto_selected_4bit = False
    elif requested_4bit is False:
        effective_4bit = False
        auto_selected_4bit = False
    else:
        auto_selected_4bit = bool(
            device_kind == "cuda"
            and free_vram_bytes > 0
            and not has_prequantized_weights
            and bf16_runtime_bytes > int(free_vram_bytes * 0.85)
            and bnb_ok
        )
        effective_4bit = auto_selected_4bit

    if effective_4bit:
        loaded_bytes = int(floating_param_count * 0.65) + (512 << 20)
    elif has_prequantized_weights:
        loaded_bytes = int(on_disk_bytes * 1.18) + (512 << 20)
    else:
        loaded_bytes = bf16_runtime_bytes

    if device_kind == "cuda" and free_vram_bytes > 0:
        budget = free_vram_bytes
    elif host_ram_bytes > 0:
        budget = int(host_ram_bytes * 0.75)
    else:
        budget = loaded_bytes + (8 << 30)

    headroom = max(0, budget - loaded_bytes)
    if headroom >= (16 << 30):
        calib_batch_size = 16
    elif headroom >= (8 << 30):
        calib_batch_size = 8
    elif headroom >= (4 << 30):
        calib_batch_size = 4
    elif headroom >= (2 << 30):
        calib_batch_size = 2
    else:
        calib_batch_size = 1

    reason = (
        f"device={device_kind} gpus={gpu_count} "
        f"free_vram={free_vram_bytes} loaded={loaded_bytes} "
        f"4bit={effective_4bit} (auto={auto_selected_4bit}, "
        f"prequantized={has_prequantized_weights})"
    )

    return HardwarePlan(
        device_kind=device_kind,
        device_name=device_name,
        gpu_count=gpu_count,
        free_vram_bytes=free_vram_bytes,
        total_vram_bytes=total_vram_bytes,
        host_ram_bytes=host_ram_bytes,
        on_disk_bytes=on_disk_bytes,
        floating_param_count=floating_param_count,
        has_prequantized_weights=has_prequantized_weights,
        bf16_runtime_bytes=bf16_runtime_bytes,
        loaded_bytes=loaded_bytes,
        effective_4bit=effective_4bit,
        auto_selected_4bit=auto_selected_4bit,
        calib_batch_size=calib_batch_size,
        reason=reason,
    )
