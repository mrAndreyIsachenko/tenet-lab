"""Executable Strata VRAM / Unified-Memory offload planner for ``llama.cpp``.

Translates any of the three ``strata.toml`` schemas, a local checkpoint/release
directory, a ``.gguf`` header, or a canonical Tenet model slug into exact byte
budgets and ``--override-tensor`` (``-ot``) CLI arguments for ``llama-server``,
``llama-cli``, ``ik_llama.cpp``, or ``mlx_lm``.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sml.hub.validator import resolve_text_config

__all__ = [
    "TENET_SIZER_CATALOG",
    "LlamaOffloadPlan",
    "build_llama_offload_plan",
    "detect_local_ram_gib",
    "detect_local_vram_gib",
    "detect_vulkan_igpu_device0",
    "inspect_gguf_header",
    "parse_strata_file",
    "render_llama_plan_table",
]

_GIB = float(1 << 30)
_MIB = 1 << 20

_BPW_BY_QUANT: dict[str, float] = {
    "BF16": 16.0,
    "F16": 16.0,
    "Q8_0": 8.50,
    "Q6_K": 6.56,
    "Q5_K_M": 5.70,
    "Q4_K_M": 4.85,
    "IQ4_NL": 4.50,
    "Q4_K_XL": 5.15,
    "Q5_K_XL": 6.00,
    "Q6_K_XL": 6.80,
    "Q8_K_XL": 8.70,
    "IQ4_XS": 4.25,
    "Q3_K_M": 3.91,
    "IQ3_M": 3.44,
    "IQ3_XXS": 3.06,
    "Q2_K": 2.63,
    "IQ2_XS": 2.40,
}


def _lookup_quant_bpw(norm_quant: str) -> float:
    key = (norm_quant or "").strip().upper()
    for prefix in ("UD-", "AD-", "GSQ-RCO-"):
        if key.startswith(prefix):
            key = key[len(prefix) :]
    return _BPW_BY_QUANT.get(key, 4.85)


_KV_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}

_NS = "mr-andrey-isachenko"

# Canonical catalog covering Tenet v1 / v2 / v3 models & upstream bases.
TENET_SIZER_CATALOG: dict[str, dict[str, Any]] = {
    "3b": {
        "model_id": f"{_NS}/Tenet-3B-Qwen2.5-Unslop-v1",
        "gguf_repo": f"{_NS}/Tenet-Qwen2.5-3B-Instruct-Abliterated-Unslop-v1-GGUF",
        "mlx_repo": None,
        "total_params_b": 3.09,
        "routed_params_b": 0.0,
        "num_layers": 36,
        "num_kv_heads": 2,
        "head_dim": 128,
        "kv_layer_ratio": 1.0,
        "is_moe": False,
    },
    "4b": {
        "model_id": "mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2",
        "gguf_repo": "mr-andrey-isachenko/Tenet-Qwen3-4B-Abliterated-Unslop-v2-GGUF",
        "mlx_repo": None,
        "total_params_b": 4.02,
        "routed_params_b": 0.0,
        "num_layers": 36,
        "num_kv_heads": 8,
        "head_dim": 128,
        "kv_layer_ratio": 1.0,
        "is_moe": False,
    },
    "8b": {
        "model_id": "mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2",
        "gguf_repo": "mr-andrey-isachenko/Tenet-Qwen3-8B-Abliterated-Unslop-v2-GGUF",
        "mlx_repo": "mr-andrey-isachenko/Tenet-Qwen3-8B-Abliterated-Unslop-v2-MLX-4bit",
        "total_params_b": 8.19,
        "routed_params_b": 0.0,
        "num_layers": 36,
        "num_kv_heads": 8,
        "head_dim": 128,
        "kv_layer_ratio": 1.0,
        "is_moe": False,
    },
    "12b": {
        "model_id": f"{_NS}/Tenet-12B-Nemo-Unslop-v1",
        "gguf_repo": f"{_NS}/Tenet-Mistral-Nemo-Instruct-2407-Abliterated-Unslop-v1-GGUF",
        "mlx_repo": None,
        "total_params_b": 12.25,
        "routed_params_b": 0.0,
        "num_layers": 40,
        "num_kv_heads": 8,
        "head_dim": 128,
        "kv_layer_ratio": 1.0,
        "is_moe": False,
    },
    "14b": {
        "model_id": "mr-andrey-isachenko/Tenet-14B-Qwen3-Unslop-v2",
        "gguf_repo": "mr-andrey-isachenko/Tenet-Qwen3-14B-Abliterated-Unslop-v2-GGUF",
        "mlx_repo": None,
        "total_params_b": 14.77,
        "routed_params_b": 0.0,
        "num_layers": 40,
        "num_kv_heads": 8,
        "head_dim": 128,
        "kv_layer_ratio": 1.0,
        "is_moe": False,
    },
    "24b": {
        "model_id": f"{_NS}/Tenet-24B-Mistral3.1-Unslop-v2",
        "gguf_repo": (
            f"{_NS}/Tenet-Mistral-Small-3.1-24B-Instruct-2503-Abliterated-Unslop-v2-GGUF"
        ),
        "mlx_repo": (
            f"{_NS}/Tenet-Mistral-Small-3.1-24B-Instruct-2503-Abliterated-Unslop-v2-MLX-4bit"
        ),
        "total_params_b": 24.0,
        "routed_params_b": 0.0,
        "num_layers": 40,
        "num_kv_heads": 8,
        "head_dim": 128,
        "kv_layer_ratio": 1.0,
        "is_moe": False,
    },
    "26b-a4b": {
        "model_id": "mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2",
        "gguf_repo": "mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF",
        "mlx_repo": "mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit",
        "total_params_b": 26.0,
        "routed_params_b": 21.8,
        "num_layers": 30,
        "num_kv_heads": 4,
        "head_dim": 256,
        "kv_layer_ratio": 1.0,
        "is_moe": True,
    },
    "26b-a3b": {
        "model_id": "mr-andrey-isachenko/Tenet-26B-A3B-Inkling2-Unslop-v3",
        "gguf_repo": "mr-andrey-isachenko/Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF",
        "mlx_repo": "mr-andrey-isachenko/Tenet-Inkling-2-Mini-Abliterated-Unslop-v3-MLX-4bit",
        "total_params_b": 26.0,
        "routed_params_b": 22.6,
        "num_layers": 24,
        "num_kv_heads": 4,
        "head_dim": 128,
        "kv_layer_ratio": 1.0,
        "is_moe": True,
    },
    "30b-a3b": {
        "model_id": "mr-andrey-isachenko/Tenet-30B-A3B-GLM4.7-Unslop-v3",
        "gguf_repo": "mr-andrey-isachenko/Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-GGUF",
        "mlx_repo": "mr-andrey-isachenko/Tenet-GLM-4.7-Flash-Abliterated-Unslop-v3-MLX-4bit",
        "total_params_b": 30.5,
        "routed_params_b": 27.1,
        "num_layers": 40,
        "num_kv_heads": 4,
        "head_dim": 128,
        "kv_layer_ratio": 1.0,
        "is_moe": True,
    },
    "32b": {
        "model_id": "mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2",
        "gguf_repo": "mr-andrey-isachenko/Tenet-Qwen3-32B-Abliterated-Unslop-v2-GGUF",
        "mlx_repo": "mr-andrey-isachenko/Tenet-Qwen3-32B-Abliterated-Unslop-v2-MLX-4bit",
        "total_params_b": 32.76,
        "routed_params_b": 0.0,
        "num_layers": 64,
        "num_kv_heads": 8,
        "head_dim": 128,
        "kv_layer_ratio": 1.0,
        "is_moe": False,
    },
    "35b-a3b": {
        "model_id": "mr-andrey-isachenko/Tenet-35B-A3B-Qwen3.6-Unslop-v3",
        "gguf_repo": "mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF",
        "mlx_repo": "mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-MLX-4bit",
        "total_params_b": 35.0,
        "routed_params_b": 31.8,
        "num_layers": 40,
        "num_kv_heads": 2,
        "head_dim": 256,
        "kv_layer_ratio": 0.25,
        "is_moe": True,
    },
    "qwen4-12b-a3b": {
        "model_id": "tenet-lab/Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF",
        "gguf_repo": "tenet-lab/Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF",
        "mlx_repo": None,
        "total_params_b": 12.93,
        "routed_params_b": 10.16,
        "ple_params_b": 20.50,
        "default_ple_bpw": 4.504,
        "has_ple_engram": True,
        "has_mtp_head": True,
        "num_layers": 40,
        "num_kv_heads": 2,
        "head_dim": 256,
        "kv_layer_ratio": 0.25,
        "is_moe": True,
    },
    "qwen4-16b-a3b": {
        "model_id": "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "gguf_repo": "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "mlx_repo": None,
        "total_params_b": 17.38,
        "routed_params_b": 14.37,
        "ple_params_b": 20.50,
        "has_ple_engram": True,
        "has_mtp_head": True,
        "num_layers": 40,
        "num_kv_heads": 2,
        "head_dim": 256,
        "kv_layer_ratio": 0.25,
        "is_moe": True,
    },
    "qwen4-35b-a3b": {
        "model_id": "tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF",
        "gguf_repo": "tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF",
        "mlx_repo": None,
        "total_params_b": 35.51,
        "routed_params_b": 32.50,
        "ple_params_b": 20.50,
        "has_ple_engram": True,
        "has_mtp_head": True,
        "num_layers": 40,
        "num_kv_heads": 2,
        "head_dim": 256,
        "kv_layer_ratio": 0.25,
        "is_moe": True,
    },
    "qwen3.6-16b-a3b": {
        "model_id": "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "gguf_repo": "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "mlx_repo": None,
        "total_params_b": 16.5,
        "routed_params_b": 13.3,
        "num_layers": 40,
        "num_kv_heads": 2,
        "head_dim": 256,
        "kv_layer_ratio": 0.25,
        "is_moe": True,
    },
    "gemma-4-14b-a4b": {
        "model_id": "tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF",
        "gguf_repo": "tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF",
        "mlx_repo": None,
        "total_params_b": 14.2,
        "routed_params_b": 10.5,
        "num_layers": 30,
        "num_kv_heads": 4,
        "head_dim": 256,
        "kv_layer_ratio": 1.0,
        "is_moe": True,
    },
    "106b-a12b": {
        "model_id": "mr-andrey-isachenko/Tenet-106B-A12B-GLM4.5-Unslop-v3",
        "gguf_repo": "mr-andrey-isachenko/Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF",
        "mlx_repo": None,
        "total_params_b": 106.0,
        "routed_params_b": 93.5,
        "num_layers": 46,
        "num_kv_heads": 8,
        "head_dim": 128,
        "kv_layer_ratio": 1.0,
        "is_moe": True,
    },
    "125b-a6b": {
        "model_id": f"{_NS}/Tenet-125B-A6B-Qwen3.8-Unslop-v3",
        "gguf_repo": f"{_NS}/Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF",
        "mlx_repo": None,
        "total_params_b": 125.0,
        "routed_params_b": 118.2,
        "num_layers": 48,
        "num_kv_heads": 2,
        "head_dim": 256,
        "kv_layer_ratio": 0.25,
        "is_moe": True,
    },
}

_BLK_EXPS_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down|gate_up)_exps\.weight$")
_BLK_UNPACKED_EXP_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down)\.(\d+)\.weight$")
_LAYER_EXPERT_ID_RE = re.compile(r"^layer_(\d+)\.expert_(\d+)$")


@dataclass(frozen=True)
class LlamaOffloadPlan:
    """Resolved VRAM / Unified-Memory placement and CLI invocation plan."""

    model_label: str
    gguf_target: str
    lora_path: str | None
    backend: str
    binary: str
    quant: str
    kv_quant: str
    ctx_size: int
    batch_size: int
    vram_gib: float
    usable_bytes: int
    fixed_vram_bytes: int
    kv_cache_bytes: int
    hot_expert_vram_bytes: int
    cold_expert_ram_bytes: int
    is_moe: bool
    expert_layout: str
    num_layers: int
    gpu_layers: int
    hot_moe_layers: list[int]
    cold_moe_layers: list[int]
    override_tensor_patterns: list[str]
    server_argv: list[str]
    shell_command: str
    warnings: list[str]
    concurrency: int = 1
    agent: str = "none"
    ram_gib: float = 32.0
    ple_ram_bytes: int = 0
    moe_cache_mib: int = 0
    has_mtp_head: bool = False
    mtp_draft_max: int = 0
    lazy_mmap: bool = False

    def to_dict(self) -> dict[str, Any]:
        used_vram = (
            self.fixed_vram_bytes
            + self.kv_cache_bytes
            + self.hot_expert_vram_bytes
            + (self.moe_cache_mib * _MIB)
        )
        return {
            "model": self.model_label,
            "gguf_target": self.gguf_target,
            "lora_path": self.lora_path,
            "backend": self.backend,
            "binary": self.binary,
            "quant": self.quant,
            "kv_quant": self.kv_quant,
            "ctx_size": self.ctx_size,
            "batch_size": self.batch_size,
            "vram_gib": round(self.vram_gib, 2),
            "usable_gib": round(self.usable_bytes / _GIB, 2),
            "estimated_vram_gib": round(used_vram / _GIB, 2),
            "fixed_backbone_gib": round(self.fixed_vram_bytes / _GIB, 2),
            "kv_cache_gib": round(self.kv_cache_bytes / _GIB, 2),
            "hot_experts_vram_gib": round(self.hot_expert_vram_bytes / _GIB, 2),
            "cold_experts_ram_gib": round(self.cold_expert_ram_bytes / _GIB, 2),
            "is_moe": self.is_moe,
            "expert_layout": self.expert_layout,
            "num_layers": self.num_layers,
            "gpu_layers": self.gpu_layers,
            "hot_moe_layers": list(self.hot_moe_layers),
            "cold_moe_layers": list(self.cold_moe_layers),
            "override_tensor_patterns": list(self.override_tensor_patterns),
            "argv": list(self.server_argv),
            "command": self.shell_command,
            "warnings": list(self.warnings),
            "concurrency": self.concurrency,
            "agent": self.agent,
            "ram_gib": round(self.ram_gib, 2),
            "ple_ram_gib": round(self.ple_ram_bytes / _GIB, 2),
            "moe_cache_mib": self.moe_cache_mib,
            "has_mtp_head": self.has_mtp_head,
            "mtp_draft_max": self.mtp_draft_max,
            "lazy_mmap": self.lazy_mmap,
        }


_DRM_SYSFS_ROOT = Path("/sys/class/drm")
_PROC_MEMINFO_PATH = Path("/proc/meminfo")
_DISCRETE_VRAM_THRESHOLD_BYTES = 4 * 1024**3
_CARD_DIR_RE = re.compile(r"^card(\d+)$")


def detect_vulkan_igpu_device0(drm_root: Path | None = None) -> bool:
    """Return ``True`` when DRM card0 is an iGPU ahead of a discrete GPU."""
    root = drm_root if drm_root is not None else _DRM_SYSFS_ROOT
    if not root.is_dir():
        return False
    indexed: list[tuple[int, Path]] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        return False
    for entry in entries:
        match = _CARD_DIR_RE.match(entry.name)
        if not match or not entry.is_dir():
            continue
        if not (entry / "device").exists():
            continue
        indexed.append((int(match.group(1)), entry))
    indexed.sort(key=lambda item: item[0])
    if len(indexed) < 2:
        return False
    vram_by_card: list[int] = []
    for _idx, card_dir in indexed:
        vram_path = card_dir / "device" / "mem_info_vram_total"
        value = 0
        if vram_path.is_file():
            try:
                value = int(vram_path.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                value = 0
        vram_by_card.append(value)
    if vram_by_card[0] >= _DISCRETE_VRAM_THRESHOLD_BYTES:
        return False
    return any(v >= _DISCRETE_VRAM_THRESHOLD_BYTES for v in vram_by_card[1:])


def detect_local_ram_gib() -> float:
    """Return total system RAM in GiB (Linux /proc/meminfo or macOS sysctl)."""
    if _PROC_MEMINFO_PATH.is_file():
        try:
            match = re.search(
                r"MemTotal:\s+(\d+)\s+kB",
                _PROC_MEMINFO_PATH.read_text(encoding="utf-8"),
            )
            if match:
                kb = int(match.group(1))
                if kb > 0:
                    return round((kb * 1024) / _GIB, 2)
        except OSError:
            pass
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
            mem_bytes = int(out)
            if mem_bytes > 0:
                return round(mem_bytes / _GIB, 2)
        except Exception:
            pass
    return 32.0


def detect_local_vram_gib(backend: str = "auto") -> tuple[float, str]:
    """Return ``(vram_gib, resolved_backend)`` without allocating GPU memory."""
    norm = (backend or "auto").strip().lower()
    if norm in ("auto", "cuda"):
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                infos = [torch.cuda.mem_get_info(i) for i in range(torch.cuda.device_count())]
                total_bytes = sum(int(total) for _free, total in infos)
                if total_bytes > 0:
                    return round(total_bytes / _GIB, 2), "cuda"
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
            total_mib = 0.0
            for line in out.splitlines():
                try:
                    value = float(line.strip())
                except ValueError:
                    continue
                if value > 0:
                    total_mib += value
            if total_mib > 0:
                return round(total_mib / 1024.0, 2), "cuda"
        except Exception:
            pass
        if norm == "cuda":
            return 24.0, "cuda"

    if norm in ("auto", "vulkan", "rocm") and (
        sys.platform != "darwin" or norm in ("vulkan", "rocm")
    ):
        total_bytes = 0
        ignore_igpu_carveout = (
            norm == "vulkan"
            and not os.environ.get("GGML_VK_VISIBLE_DEVICES")
            and detect_vulkan_igpu_device0(_DRM_SYSFS_ROOT)
        )
        min_card_bytes = (
            _DISCRETE_VRAM_THRESHOLD_BYTES if ignore_igpu_carveout else 512 * 1024 * 1024
        )
        for entry in sorted(_DRM_SYSFS_ROOT.glob("card*/device/mem_info_vram_total")):
            try:
                value = int(entry.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                continue
            if value >= min_card_bytes:
                total_bytes += value
        if total_bytes > 0:
            return round(total_bytes / _GIB, 2), ("rocm" if norm == "rocm" else "vulkan")
        if norm in ("vulkan", "rocm"):
            return 24.0, norm

    if norm in ("auto", "metal", "mlx") and sys.platform == "darwin":
        resolved = "mlx" if norm == "mlx" else "metal"
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL, timeout=2
            ).strip()
            mem_bytes = int(out)
            if mem_bytes > 0:
                return round((mem_bytes * 0.75) / _GIB, 2), resolved
        except Exception:
            pass
        names = getattr(os, "sysconf_names", {})
        if "SC_PAGE_SIZE" in names and "SC_PHYS_PAGES" in names:
            try:
                mem_bytes = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
                if mem_bytes > 0:
                    return round((mem_bytes * 0.75) / _GIB, 2), resolved
            except (OSError, ValueError):
                pass
        return 24.0, resolved

    if norm in ("auto", "cpu") and _PROC_MEMINFO_PATH.is_file():
        try:
            match = re.search(
                r"MemTotal:\s+(\d+)\s+kB",
                _PROC_MEMINFO_PATH.read_text(encoding="utf-8"),
            )
            if match:
                kb = int(match.group(1))
                if kb > 0:
                    return round((kb * 1024 * 0.75) / _GIB, 2), "cpu"
        except OSError:
            pass

    return 24.0, ("cuda" if norm == "auto" else norm)


def parse_strata_file(path: Path | str) -> dict[str, Any]:
    """Parse any of the three ``strata.toml`` schemas into a unified dict."""
    strata_path = Path(path).expanduser()
    raw = tomllib.loads(strata_path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "schema": "unknown",
        "model_name": None,
        "base_model": None,
        "gguf_filename": None,
        "lora_gguf": None,
        "hot_counts_by_layer": {},
        "edited_layers": [],
        "profiles": {},
    }
    if isinstance(raw.get("model"), dict) and isinstance(raw.get("tiers"), dict):
        out["schema"] = "tier_engine"
        model_sec = raw["model"]
        out["model_name"] = model_sec.get("name")
        out["base_model"] = model_sec.get("base")
        out["gguf_filename"] = model_sec.get("gguf")
        hot_sec = raw["tiers"].get("vram_hot") or {}
        hot_counts: dict[int, int] = {}
        for item in hot_sec.get("experts") or ():
            match = _LAYER_EXPERT_ID_RE.match(str(item))
            if match:
                layer_idx = int(match.group(1))
                hot_counts[layer_idx] = hot_counts.get(layer_idx, 0) + 1
        out["hot_counts_by_layer"] = hot_counts
        return out

    if isinstance(raw.get("strata"), dict):
        out["schema"] = "workstation_profiles"
        sec = raw["strata"]
        out["model_name"] = sec.get("model")
        out["lora_gguf"] = sec.get("lora_gguf")
        if isinstance(sec.get("profile"), dict):
            out["profiles"] = dict(sec["profile"])
        return out

    out["schema"] = "foundry_flat"
    out["model_name"] = raw.get("model_id")
    out["base_model"] = raw.get("base_model")
    if isinstance(raw.get("edited_layers"), list):
        out["edited_layers"] = [int(x) for x in raw["edited_layers"]]
    return out


def _read_gguf_scalar(reader: Any, key: str) -> Any:
    field = reader.get_field(key)
    if field is None:
        return None
    contents_fn = getattr(field, "contents", None)
    if callable(contents_fn):
        try:
            return contents_fn()
        except Exception:
            pass
    if getattr(field, "parts", None) and getattr(field, "data", None):
        part = field.parts[field.data[0]]
        if hasattr(part, "tolist"):
            vals = part.tolist()
            return vals[0] if isinstance(vals, list) and len(vals) == 1 else vals
    return None


def inspect_gguf_header(gguf_path: Path | str) -> dict[str, Any]:
    """Read exact tensor byte budgets from a GGUF header without loading weights."""
    from sml.inspect_cli import _read_gguf

    path = Path(gguf_path).expanduser()
    reader = _read_gguf(path)
    readers: list[Any] = [reader]
    shard_match = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", path.name, flags=re.IGNORECASE)
    if shard_match:
        stem = shard_match.group(1)
        total_shards = int(shard_match.group(3))
        for idx in range(1, total_shards + 1):
            if idx == int(shard_match.group(2)):
                continue
            sibling = path.parent / f"{stem}-{idx:05d}-of-{total_shards:05d}.gguf"
            if sibling.is_file():
                readers.append(_read_gguf(sibling))
    arch = str(_read_gguf_scalar(reader, "general.architecture") or "")
    embd_bytes = 0
    ple_bytes = 0
    fixed_layer_bytes = 0
    mtp_bytes = 0
    per_layer_expert_bytes: dict[int, int] = {}
    packed_hits = 0
    unpacked_hits = 0
    seen_layers: set[int] = set()
    seen_tensor_names: set[str] = set()

    for active_reader in readers:
        for tensor in active_reader.tensors:
            name = str(tensor.name)
            if name in seen_tensor_names:
                continue
            seen_tensor_names.add(name)
            n_bytes = int(tensor.n_bytes)
            low_name = name.lower()
            if "mtp" in low_name or "nextn" in low_name:
                mtp_bytes += n_bytes
                fixed_layer_bytes += n_bytes
                continue
            layer_match = re.match(r"^blk\.(\d+)\.", name)
            if layer_match:
                seen_layers.add(int(layer_match.group(1)))
            if "per_layer_token_embd" in name:
                ple_bytes += n_bytes
                continue
            m_packed = _BLK_EXPS_RE.match(name)
            if m_packed:
                l_idx = int(m_packed.group(1))
                per_layer_expert_bytes[l_idx] = per_layer_expert_bytes.get(l_idx, 0) + n_bytes
                packed_hits += 1
                continue
            m_unpacked = _BLK_UNPACKED_EXP_RE.match(name)
            if m_unpacked:
                l_idx = int(m_unpacked.group(1))
                per_layer_expert_bytes[l_idx] = per_layer_expert_bytes.get(l_idx, 0) + n_bytes
                unpacked_hits += 1
                continue
            if name.startswith(("token_embd", "output")):
                embd_bytes += n_bytes
            else:
                fixed_layer_bytes += n_bytes

    block_count = _read_gguf_scalar(reader, f"{arch}.block_count") if arch else None
    num_loops = 1
    loop_keys = []
    if arch:
        loop_keys.extend([f"{arch}.num_loops", f"{arch}.loop_count"])
    loop_keys.append("general.num_loops")
    for loop_key in loop_keys:
        loop_val = _read_gguf_scalar(reader, loop_key)
        if isinstance(loop_val, int) and loop_val > 0:
            num_loops = int(loop_val)
            break
    kv_heads = _read_gguf_scalar(reader, f"{arch}.attention.head_count_kv") if arch else None
    key_len = _read_gguf_scalar(reader, f"{arch}.attention.key_length") if arch else None
    if isinstance(kv_heads, list) and kv_heads:
        non_zero = [int(v) for v in kv_heads if int(v) > 0]
        kv_ratio = len(non_zero) / len(kv_heads) if non_zero else 1.0
        kv_heads = max(non_zero) if non_zero else 8
    else:
        kv_ratio = 0.25 if arch in ("qwen35", "qwen35moe", "qwen4exp", "qwen4", "qwen4moe") else 1.0

    num_layers = (
        int(block_count)
        if isinstance(block_count, int) and block_count > 0
        else ((max(seen_layers) + 1) if seen_layers else max(1, len(per_layer_expert_bytes)))
    )
    effective_kv_layers: int | None = None
    layer_pattern = _read_gguf_scalar(reader, f"{arch}.layer_pattern") if arch else None
    if isinstance(layer_pattern, str) and "*" in layer_pattern:
        kv_mode = str(
            (_read_gguf_scalar(reader, f"{arch}.recurrent_kv_cache_mode") if arch else None)
            or "per_loop"
        ).lower()
        kv_loops = 1 if kv_mode == "last_loop" else num_loops
        in_cnt = _read_gguf_scalar(reader, f"{arch}.input_layer_count") if arch else None
        rec_cnt = _read_gguf_scalar(reader, f"{arch}.recurrent_layer_count") if arch else None
        rec_start = int(in_cnt) if isinstance(in_cnt, int) and in_cnt >= 0 else 0
        rec_len = int(rec_cnt) if isinstance(rec_cnt, int) and rec_cnt > 0 else 0
        if 0 < rec_len <= len(layer_pattern):
            rec_end = min(len(layer_pattern), rec_start + rec_len)
            non_rec_kv = sum(
                1
                for i, ch in enumerate(layer_pattern)
                if (i < rec_start or i >= rec_end) and ch == "*"
            )
            rec_kv = sum(1 for ch in layer_pattern[rec_start:rec_end] if ch == "*")
            effective_kv_layers = max(1, non_rec_kv + rec_kv * kv_loops)
        else:
            effective_kv_layers = max(1, layer_pattern.count("*") * kv_loops)
        kv_ratio = effective_kv_layers / float(max(1, num_layers * num_loops))
    expert_layout = (
        "packed_3d" if packed_hits > 0 else ("unpacked_2d" if unpacked_hits > 0 else "dense")
    )
    return {
        "arch": arch,
        "num_layers": num_layers,
        "num_loops": num_loops,
        "effective_kv_layers": effective_kv_layers,
        "num_kv_heads": int(kv_heads) if isinstance(kv_heads, int) and kv_heads > 0 else 8,
        "head_dim": int(key_len) if isinstance(key_len, int) and key_len > 0 else 128,
        "kv_layer_ratio": float(kv_ratio),
        "embd_bytes": embd_bytes,
        "ple_bytes": ple_bytes,
        "has_ple_engram": ple_bytes > 0,
        "mtp_bytes": mtp_bytes,
        "has_mtp_head": mtp_bytes > 0,
        "fixed_layer_bytes": fixed_layer_bytes,
        "per_layer_expert_bytes": per_layer_expert_bytes,
        "is_moe": bool(per_layer_expert_bytes),
        "expert_layout": expert_layout,
    }


def _match_catalog_entry(identifier: str) -> dict[str, Any] | None:
    low = identifier.strip().lower()
    if low in TENET_SIZER_CATALOG:
        return dict(TENET_SIZER_CATALOG[low])
    checks = (
        (("qwen4-12b", "qwen4_12b", "tenet-qwen4-12b", "ultracompact"), "qwen4-12b-a3b"),
        (("qwen4-16b", "qwen4_16b", "tenet-qwen4-16b"), "qwen4-16b-a3b"),
        (("qwen4-35b", "qwen4_35b", "qwen/qwen4", "qwen4"), "qwen4-35b-a3b"),
        (("qwen3.6-16b", "qwen36-16b", "tenet-qwen3.6-16b"), "qwen3.6-16b-a3b"),
        (("gemma-4-14b", "gemma4-14b", "14b-a4b"), "gemma-4-14b-a4b"),
        (("125b", "qwen3.8"), "125b-a6b"),
        (("106b", "glm-4.5", "glm4.5"), "106b-a12b"),
        (("35b", "qwen3.6"), "35b-a3b"),
        (("30b", "glm-4.7", "glm4.7"), "30b-a3b"),
        (("inkling", "26b-a3b"), "26b-a3b"),
        (("gemma-4-26b", "gemma4", "26b-a4b"), "26b-a4b"),
        (("32b",), "32b"),
        (("24b", "mistral-small-3.1", "mistral3.1"), "24b"),
        (("14b",), "14b"),
        (("12b", "nemo"), "12b"),
        (("8b",), "8b"),
        (("4b",), "4b"),
        (("3b",), "3b"),
    )
    for tokens, slug in checks:
        if any(tok in low for tok in tokens):
            return dict(TENET_SIZER_CATALOG[slug])
    return None


def _specs_from_hf_config(cfg_path: Path) -> dict[str, Any] | None:
    try:
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    text_cfg = resolve_text_config(raw_cfg)
    hidden = int(text_cfg.get("hidden_size") or 4096)
    num_layers = int(text_cfg.get("num_hidden_layers") or 32)
    num_heads = int(text_cfg.get("num_attention_heads") or 32)
    num_kv_heads = int(text_cfg.get("num_key_value_heads") or num_heads)
    head_dim = int(text_cfg.get("head_dim") or max(64, hidden // max(1, num_heads)))
    vocab = int(text_cfg.get("vocab_size") or 151936)
    num_experts = int(
        text_cfg.get("num_experts")
        or text_cfg.get("n_routed_experts")
        or text_cfg.get("num_local_experts")
        or 0
    )
    is_moe = num_experts > 1
    moe_inter = int(
        text_cfg.get("moe_intermediate_size") or text_cfg.get("intermediate_size") or hidden * 4
    )
    dense_inter = int(
        text_cfg.get("shared_expert_intermediate_size")
        or text_cfg.get("intermediate_size")
        or hidden * 4
    )
    from sml.surgery.fit_planner import estimate_dense_and_kv_topology

    tie_embd = bool(text_cfg.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", False)))
    embd_params = (1.0 if tie_embd else 2.0) * vocab * hidden
    topo = estimate_dense_and_kv_topology(text_cfg, raw_cfg)
    if is_moe:
        attn_params = float(num_layers) * (
            2.0 * hidden * hidden + 2.0 * hidden * num_kv_heads * head_dim
        )
        routed_params = float(num_layers) * float(num_experts) * 3.0 * hidden * moe_inter
        shared_params = float(num_layers) * 3.0 * hidden * min(dense_inter, moe_inter * 2)
        total_params = embd_params + attn_params + shared_params + routed_params
    else:
        routed_params = 0.0
        total_params = embd_params + float(topo["dense_layer_params"])

    kv_ratio = float(topo["kv_layer_ratio"])
    effective_kv_layers = int(topo["effective_kv_layers"]) if kv_ratio == 1.0 else None
    ple_embed_dim = int(text_cfg.get("ple_embed_dim") or 0)
    ngram_base = int(text_cfg.get("ngram_vocab_size_base") or 0)
    ple_specs: dict[str, Any] = {}
    if ple_embed_dim > 0 and ngram_base > 0:
        div = max(1, int(text_cfg.get("make_ngram_vocab_size_divisible_by") or 512))
        ple_layers = max(1, len(text_cfg.get("ple_layer_ids") or [0]))
        ple_params = math.ceil(ngram_base / div) * div * ple_embed_dim * ple_layers
        ple_specs = {
            "has_ple_engram": True,
            "ple_params_b": round(ple_params / 1e9, 2),
        }
    return {
        "model_id": str(raw_cfg.get("_name_or_path") or cfg_path.parent.name),
        "gguf_repo": None,
        "mlx_repo": None,
        "total_params_b": total_params / 1e9,
        "routed_params_b": routed_params / 1e9,
        "num_layers": num_layers,
        "num_loops": int(topo["num_loops"]),
        "effective_kv_layers": effective_kv_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_layer_ratio": kv_ratio,
        "is_moe": is_moe,
        "has_mtp_head": bool(
            int(
                text_cfg.get("num_nextn_predict_layers")
                or text_cfg.get("mtp_num_hidden_layers")
                or raw_cfg.get("num_nextn_predict_layers")
                or 0
            )
            > 0
        ),
        **ple_specs,
    }


def _build_override_patterns(
    cold_layers: list[int], total_moe_layers: int, expert_layout: str
) -> list[str]:
    if not cold_layers:
        return []
    stem = (
        r"ffn_(gate|up|down)\.[0-9]+\.weight"
        if expert_layout == "unpacked_2d"
        else r"ffn_(gate|up|down|gate_up)_exps\.weight"
    )
    if len(cold_layers) >= total_moe_layers:
        return [rf"\.{stem}=CPU"]
    joined = "|".join(str(idx) for idx in sorted(cold_layers))
    return [rf"^blk\.({joined})\.{stem}$=CPU"]


def build_llama_offload_plan(
    model_or_path: str | Path | None = None,
    *,
    strata_path: str | Path | None = None,
    gguf_path: str | Path | None = None,
    lora_path: str | Path | None = None,
    vram_gib: float | None = None,
    ram_gib: float | None = None,
    ctx_size: int | None = None,
    quant: str = "Q4_K_M",
    kv_quant: str = "auto",
    ple_quant: str = "auto",
    moe_cache: str = "auto",
    binary: str = "llama-server",
    backend: str = "auto",
    host: str = "127.0.0.1",
    port: int = 8080,
    concurrency: int = 1,
    agent: str = "none",
    mtp: str = "auto",
    draft_max: int | None = None,
) -> LlamaOffloadPlan:
    """Compute a deterministic VRAM/RAM hybrid offload plan and CLI command."""
    auto_vram, resolved_backend = detect_local_vram_gib(backend)
    eff_vram = float(vram_gib) if vram_gib is not None else auto_vram
    if eff_vram <= 0:
        raise ValueError(f"vram_gib must be > 0 (got {eff_vram})")
    eff_ram = float(ram_gib) if ram_gib is not None else detect_local_ram_gib()
    if eff_ram <= 0:
        raise ValueError(f"ram_gib must be > 0 (got {eff_ram})")

    norm_moe_cache = (moe_cache or "auto").strip().lower()
    if norm_moe_cache not in {"auto", "dynamic", "strata", "off"}:
        raise ValueError(f"moe_cache must be one of auto/dynamic/strata/off (got {moe_cache})")
    norm_mtp = (mtp or "auto").strip().lower()
    if norm_mtp not in {"auto", "off", "safe", "on"}:
        raise ValueError(f"mtp must be one of auto/off/safe/on (got {mtp})")

    slots = int(concurrency)
    if slots < 1:
        raise ValueError("concurrency must be >= 1")
    norm_agent = (agent or "none").strip().lower()

    norm_quant = quant.strip().upper()
    bpw = _lookup_quant_bpw(norm_quant)
    warnings: list[str] = []

    target_str = str(model_or_path or "").strip()
    resolved_strata: Path | None = Path(strata_path).expanduser() if strata_path else None
    resolved_gguf: Path | None = Path(gguf_path).expanduser() if gguf_path else None
    resolved_lora: Path | None = Path(lora_path).expanduser() if lora_path else None
    recipe_selected_layers: list[int] = []
    hf_cfg_specs: dict[str, Any] | None = None

    if target_str:
        cand = Path(target_str).expanduser()
        if cand.is_file():
            if cand.name.endswith(".toml") and resolved_strata is None:
                resolved_strata = cand
            elif cand.name.endswith(".gguf") and resolved_gguf is None:
                resolved_gguf = cand
        elif cand.is_dir():
            if resolved_strata is None and (cand / "strata.toml").is_file():
                resolved_strata = cand / "strata.toml"
            if (cand / "config.json").is_file():
                hf_cfg_specs = _specs_from_hf_config(cand / "config.json")
            if (cand / "lancet_recipe.json").is_file():
                try:
                    rec = json.loads((cand / "lancet_recipe.json").read_text(encoding="utf-8"))
                    recipe_selected_layers = [int(i) for i in rec.get("selected_layers") or ()]
                except (OSError, ValueError):
                    pass
            if resolved_gguf is None:
                ggufs = [
                    p
                    for p in sorted(cand.glob("*.gguf"))
                    if not p.name.lower().startswith("mmproj") and "lora" not in p.name.lower()
                ]
                if ggufs:
                    resolved_gguf = ggufs[0]
            if resolved_lora is None:
                loras = [p for p in sorted(cand.glob("*.gguf")) if "lora" in p.name.lower()]
                if loras:
                    resolved_lora = loras[0]

    strata_meta: dict[str, Any] = {}
    if resolved_strata is not None:
        if not resolved_strata.is_file():
            raise FileNotFoundError(f"strata.toml not found: {resolved_strata}")
        strata_meta = parse_strata_file(resolved_strata)
        if resolved_lora is None and strata_meta.get("lora_gguf"):
            lora_cand = resolved_strata.parent / str(strata_meta["lora_gguf"])
            resolved_lora = (
                lora_cand if lora_cand.is_file() else Path(str(strata_meta["lora_gguf"]))
            )
        if resolved_gguf is None and strata_meta.get("gguf_filename"):
            gguf_cand = resolved_strata.parent / str(strata_meta["gguf_filename"])
            if gguf_cand.is_file():
                resolved_gguf = gguf_cand

    gguf_meta: dict[str, Any] | None = None
    if resolved_gguf is not None:
        if not resolved_gguf.is_file():
            raise FileNotFoundError(f"GGUF file not found: {resolved_gguf}")
        gguf_meta = inspect_gguf_header(resolved_gguf)

    # Workstation profile defaults from Schema B when user omitted flags.
    profile_defaults: dict[str, Any] = {}
    if strata_meta.get("profiles"):
        profs = strata_meta["profiles"]
        bucket = (
            "16gb"
            if eff_vram <= 16.5
            else ("24gb" if eff_vram <= 24.5 else ("32gb" if eff_vram <= 36.0 else "64gb"))
        )
        profile_defaults = dict(profs.get(bucket) or next(iter(profs.values()), {}))

    eff_ctx = int(
        ctx_size or profile_defaults.get("ctx_size") or (4096 if eff_vram <= 16.0 else 8192)
    )
    batch_size = int(profile_defaults.get("n_batch") or (256 if eff_vram <= 16.0 else 512))

    default_slug = (
        ("qwen4-16b-a3b" if eff_vram <= 16.5 else "qwen4-35b-a3b")
        if (not target_str and resolved_gguf is None and resolved_strata is None)
        else "35b-a3b"
    )
    lookup_key = (
        target_str
        or str(strata_meta.get("model_name") or "")
        or str(strata_meta.get("base_model") or "")
        or default_slug
    )
    spec = (
        _match_catalog_entry(lookup_key) or hf_cfg_specs or dict(TENET_SIZER_CATALOG[default_slug])
    )
    model_label = str(
        strata_meta.get("model_name")
        or (hf_cfg_specs or {}).get("model_id")
        or target_str
        or (resolved_gguf.name if resolved_gguf is not None else "")
        or spec["model_id"]
    )
    has_ple = (
        bool(gguf_meta.get("has_ple_engram"))
        if gguf_meta is not None
        else bool(spec.get("has_ple_engram"))
    )

    if gguf_meta is not None:
        num_layers = int(gguf_meta["num_layers"])
        num_kv_heads = int(gguf_meta["num_kv_heads"])
        head_dim = int(gguf_meta["head_dim"])
        kv_ratio = float(gguf_meta["kv_layer_ratio"])
        is_moe = bool(gguf_meta["is_moe"])
        expert_layout = str(gguf_meta["expert_layout"])
        embd_bytes = int(gguf_meta["embd_bytes"])
        fixed_vram_bytes = embd_bytes + int(gguf_meta["fixed_layer_bytes"])
        per_layer_expert_bytes = dict(gguf_meta["per_layer_expert_bytes"])
        num_loops = max(1, int(gguf_meta.get("num_loops", 1) or 1))
    else:
        num_layers = int(spec["num_layers"])
        num_kv_heads = int(spec["num_kv_heads"])
        head_dim = int(spec["head_dim"])
        kv_ratio = float(spec["kv_layer_ratio"])
        is_moe = bool(spec["is_moe"])
        expert_layout = "packed_3d" if is_moe else "dense"
        total_b = float(spec["total_params_b"])
        routed_b = float(spec["routed_params_b"]) if is_moe else 0.0
        fixed_b = max(0.2, total_b - routed_b)
        fixed_bpw = max(bpw, 6.0) if is_moe else bpw
        fixed_vram_bytes = int(fixed_b * 1e9 * (fixed_bpw / 8.0))
        embd_bytes = min(fixed_vram_bytes // 5, int(1.2 * _GIB))
        if is_moe:
            per_layer_bytes = int((routed_b * 1e9 * (bpw / 8.0)) / max(1, num_layers))
            per_layer_expert_bytes = {idx: per_layer_bytes for idx in range(num_layers)}
        else:
            per_layer_expert_bytes = {}
        num_loops = max(1, int(spec.get("num_loops", 1) or 1))

    kv_layers = max(1, math.ceil(num_layers * kv_ratio))
    raw_eff_kv = (gguf_meta if gguf_meta is not None else spec).get("effective_kv_layers")
    eff_kv_layers = (
        int(raw_eff_kv)
        if isinstance(raw_eff_kv, int) and raw_eff_kv > 0
        else (kv_layers * num_loops)
    )
    total_ctx_tokens = eff_ctx * slots
    reserve_bytes = (1536 * _MIB) if resolved_backend in ("metal", "mlx") else (768 * _MIB)
    usable_bytes = max(256 * _MIB, int(eff_vram * _GIB) - reserve_bytes)
    total_model_vram_bytes = fixed_vram_bytes + sum(per_layer_expert_bytes.values())

    norm_kv = (kv_quant or "auto").strip().lower()
    if norm_kv == "auto":
        profile_kv = str(profile_defaults.get("kv_cache_type") or "").lower()
        if profile_kv in _KV_BYTES_PER_ELEM:
            norm_kv = profile_kv
        elif resolved_backend == "metal":
            f16_kv_bytes = int(2 * eff_kv_layers * num_kv_heads * head_dim * total_ctx_tokens * 2.0)
            fits_f16 = total_model_vram_bytes + f16_kv_bytes <= usable_bytes
            small_model = float(spec.get("total_params_b", 8.0)) < 30.0
            extra_headroom = total_model_vram_bytes + f16_kv_bytes <= usable_bytes - int(3.0 * _GIB)
            norm_kv = "f16" if fits_f16 and (small_model or extra_headroom) else "q8_0"
        elif eff_vram <= 24.5 or (
            float(spec.get("total_params_b", 8.0)) >= 30.0 and eff_vram <= 36.0
        ):
            norm_kv = "q8_0"
        else:
            norm_kv = "f16"
    if resolved_backend == "metal" and norm_kv == "q8_0":
        warnings.append(
            "Metal q8_0 KV cache can slow decode by 29-47% on Apple Silicon "
            "(gemma-4 #47); prefer --kv-quant f16 if memory permits."
        )
    kv_bpe = _KV_BYTES_PER_ELEM.get(norm_kv, 1.0625)
    kv_cache_bytes = int(2 * eff_kv_layers * num_kv_heads * head_dim * total_ctx_tokens * kv_bpe)

    hot_counts = strata_meta.get("hot_counts_by_layer") or {}
    edited_set = set(strata_meta.get("edited_layers") or recipe_selected_layers)
    moe_layer_ids = sorted(per_layer_expert_bytes)

    def _layer_heat(idx: int) -> float:
        interior = 1.0 - 0.5 * abs((2.0 * idx / max(1, num_layers - 1)) - 1.0)
        if hot_counts:
            return float(hot_counts.get(idx, 0)) + 1e-3 * interior
        if edited_set:
            return (1.0 if idx in edited_set else 0.25) + 1e-3 * interior
        return interior

    ranked_moe = sorted(moe_layer_ids, key=lambda i: (-_layer_heat(i), i))
    budget_after_fixed = usable_bytes - fixed_vram_bytes - kv_cache_bytes

    hot_moe_layers: list[int] = []
    hot_expert_vram_bytes = 0
    moe_cache_mib = 0
    total_expert_bytes = sum(per_layer_expert_bytes.values())
    if budget_after_fixed < 0:
        layer_pool = max(1, fixed_vram_bytes - embd_bytes)
        avail_for_layers = max(0, usable_bytes - kv_cache_bytes - embd_bytes)
        gpu_layers = max(
            0, min(num_layers, int(math.floor(num_layers * avail_for_layers / layer_pool)))
        )
        cold_moe_layers = list(moe_layer_ids)
        cold_expert_ram_bytes = total_expert_bytes
        warnings.append(
            f"Active backbone + KV ({(fixed_vram_bytes + kv_cache_bytes) / _GIB:.1f} GiB) "
            f"exceeds usable VRAM ({usable_bytes / _GIB:.1f} GiB); using partial -ngl {gpu_layers} "
            f"(consider IQ4_XS/IQ3_M or smaller --ctx-size)."
        )
    else:
        gpu_layers = 99
        rem = budget_after_fixed
        has_layer_telemetry = bool(hot_counts or edited_set)
        if is_moe and budget_after_fixed >= total_expert_bytes:
            hot_moe_layers = list(moe_layer_ids)
            hot_expert_vram_bytes = total_expert_bytes
            cold_moe_layers = []
            cold_expert_ram_bytes = 0
            moe_cache_mib = 0
        elif is_moe and (
            norm_moe_cache == "dynamic"
            or (
                norm_moe_cache == "auto" and not has_layer_telemetry and resolved_backend != "metal"
            )
        ):
            hot_moe_layers = []
            hot_expert_vram_bytes = 0
            cold_moe_layers = list(moe_layer_ids)
            cold_expert_ram_bytes = total_expert_bytes
            moe_cache_mib = (
                int(budget_after_fixed // _MIB) if budget_after_fixed >= 128 * _MIB else 0
            )
        else:
            for idx in ranked_moe:
                l_bytes = per_layer_expert_bytes[idx]
                if l_bytes <= rem:
                    hot_moe_layers.append(idx)
                    hot_expert_vram_bytes += l_bytes
                    rem -= l_bytes
            hot_set = set(hot_moe_layers)
            cold_moe_layers = [idx for idx in moe_layer_ids if idx not in hot_set]
            cold_expert_ram_bytes = sum(per_layer_expert_bytes[i] for i in cold_moe_layers)
            if (
                is_moe
                and norm_moe_cache != "off"
                and cold_moe_layers
                and rem >= 128 * _MIB
                and resolved_backend != "metal"
            ):
                moe_cache_mib = int(rem // _MIB)

    hot_moe_layers.sort()

    if has_ple:
        if (
            gguf_meta is not None
            and int(gguf_meta.get("ple_bytes", 0)) > 0
            and (ple_quant or "auto").strip().lower() == "auto"
        ):
            ple_ram_bytes = int(gguf_meta["ple_bytes"])
        else:
            ple_b = float(spec.get("ple_params_b") or 20.50)
            norm_pq = (ple_quant or "auto").strip().upper()
            default_ple_bpw = float(spec.get("default_ple_bpw") or max(bpw, 8.50))
            ple_bpw = _lookup_quant_bpw(norm_pq) if norm_pq != "AUTO" else default_ple_bpw
            ple_ram_bytes = int(ple_b * 1e9 * (ple_bpw / 8.0))
    else:
        ple_ram_bytes = 0

    usable_ram_bytes = int(max(1.0, eff_ram - 4.0) * _GIB)
    host_footprint_bytes = (
        (
            ple_ram_bytes
            + fixed_vram_bytes
            + hot_expert_vram_bytes
            + cold_expert_ram_bytes
            + kv_cache_bytes
        )
        if resolved_backend == "metal"
        else (ple_ram_bytes + cold_expert_ram_bytes)
    )
    lazy_mmap = bool(
        has_ple and resolved_backend != "mlx" and host_footprint_bytes > usable_ram_bytes
    )
    if lazy_mmap:
        warnings.append(
            f"CPU-offloaded PLE + cold MoE weights ({host_footprint_bytes / _GIB:.1f} GiB) "
            f"exceed usable host RAM ({usable_ram_bytes / _GIB:.1f} GiB); enabling "
            "--load-mode mmap --lazy-mode auto for NVMe streaming."
        )
    override_patterns = (
        _build_override_patterns(cold_moe_layers, len(moe_layer_ids), expert_layout)
        if is_moe
        else []
    )
    if has_ple and "per_layer_token_embd=CPU" not in override_patterns:
        override_patterns.insert(0, "per_layer_token_embd=CPU")

    if resolved_gguf is not None:
        gguf_target = str(resolved_gguf)
        model_flag = ["-m", gguf_target]
    elif strata_meta.get("gguf_filename"):
        gguf_target = str(strata_meta["gguf_filename"])
        model_flag = ["-m", gguf_target]
    elif (
        resolved_gguf is None
        and not strata_meta.get("gguf_filename")
        and "/" in re.sub(r"^hf://", "", target_str, flags=re.IGNORECASE).strip("/")
        and re.sub(r"^hf://", "", target_str, flags=re.IGNORECASE)
        .strip("/")
        .lower()
        .endswith("-gguf")
    ):
        clean_target = re.sub(r"^hf://", "", target_str, flags=re.IGNORECASE).strip("/")
        gguf_target = f"{clean_target}:{norm_quant}"
        model_flag = ["-hf", gguf_target]
    elif spec.get("gguf_repo"):
        gguf_target = f"{spec['gguf_repo']}:{norm_quant}"
        model_flag = ["-hf", gguf_target]
    else:
        stem = Path(model_label.rstrip("/")).name or "model"
        gguf_target = f"./{stem}-{norm_quant}.gguf"
        model_flag = ["-m", gguf_target]

    lora_str = str(resolved_lora) if resolved_lora is not None else None

    has_mtp = (
        bool(gguf_meta.get("has_mtp_head"))
        if gguf_meta is not None
        else bool(spec.get("has_mtp_head") or "mtp" in model_label.lower())
    )
    if draft_max is not None:
        effective_draft = max(0, int(draft_max))
    elif norm_mtp == "off":
        effective_draft = 0
    elif norm_mtp == "safe":
        effective_draft = 1
    elif norm_mtp == "on":
        effective_draft = 3
    elif norm_mtp == "auto" and has_mtp:
        effective_draft = (
            1 if (resolved_backend == "cuda" or norm_agent != "none" or slots > 1) else 2
        )
    else:
        effective_draft = 0

    if effective_draft > 0 and moe_cache_mib > 0:
        mtp_scratch_mib = 256 * min(effective_draft, 4)
        moe_cache_mib = max(0, moe_cache_mib - mtp_scratch_mib)
        if moe_cache_mib < 128:
            moe_cache_mib = 0

    if resolved_backend == "mlx" and spec.get("mlx_repo"):
        mlx_target = str(spec["mlx_repo"])
        argv = ["mlx_lm.server", "--model", mlx_target, "--host", host, "--port", str(port)]
        shell_cmd = " ".join(shlex.quote(tok) for tok in argv)
    else:
        exe = {
            "llama-server": "llama-server",
            "llama-cli": "llama-cli",
            "ik_llama": "llama-server",
            "raw-args": "llama-server",
        }.get(binary, binary)
        argv = [exe, *model_flag]
        if lora_str:
            argv.extend(["--lora", lora_str])
        argv.extend(
            [
                "-ngl",
                str(gpu_layers),
                "--ctx-size",
                str(total_ctx_tokens),
                "--batch-size",
                str(batch_size),
                "-ctk",
                norm_kv,
                "-ctv",
                norm_kv,
                "-fa",
                "on",
            ]
        )
        if slots > 1 and binary in ("llama-server", "ik_llama", "raw-args"):
            argv.extend(["-np", str(slots), "--kv-unified"])
        if has_ple or norm_agent != "none":
            argv.append("--jinja")
        if lazy_mmap:
            argv.extend(["--load-mode", "mmap", "--lazy-mode", "auto"])
        if moe_cache_mib > 0:
            argv.extend(["--moe-cache-mib", str(moe_cache_mib)])
        if effective_draft > 0:
            if (
                effective_draft >= 2
                and ("qwen4" in model_label.lower() or has_ple or has_mtp)
                and resolved_backend == "cuda"
            ):
                warnings.append(
                    "Qwen4 MTP draft depth >= 2 can trigger CUDA illegal memory access "
                    "in llama.cpp (#33673); prefer --mtp safe (--draft-max 1)."
                )
            if has_mtp or norm_mtp in ("safe", "on") or "qwen4" in model_label.lower():
                argv.extend(
                    [
                        "--spec-type",
                        "draft-mtp",
                        "--spec-draft-n-max",
                        str(effective_draft),
                        "--n-gpu-layers-draft",
                        "99",
                    ]
                )
            else:
                argv.extend(["--spec-draft-n-max", str(effective_draft)])
        for pat in override_patterns:
            argv.extend(["--override-tensor", pat])
        if binary in ("llama-server", "ik_llama"):
            argv.extend(["--host", host, "--port", str(port)])
        shell_cmd = " ".join(shlex.quote(tok) for tok in argv)

    if resolved_backend == "vulkan" and not os.environ.get("GGML_VK_VISIBLE_DEVICES"):
        if detect_vulkan_igpu_device0():
            if binary != "raw-args":
                shell_cmd = "GGML_VK_VISIBLE_DEVICES=1 " + shell_cmd
            warnings.append(
                "Vulkan device 0 appears to be an integrated GPU ahead of a discrete GPU; "
                "prefixing GGML_VK_VISIBLE_DEVICES=1 so pinned host upload buffers bind to the "
                "discrete GPU (llama.cpp #33757)."
            )
        elif cold_expert_ram_bytes > 0:
            warnings.append(
                "On Linux multi-GPU systems with an iGPU at Vulkan0 ahead of a discrete GPU, set "
                "GGML_VK_VISIBLE_DEVICES=1 so pinned host MoE upload buffers bind to the "
                "discrete GPU (llama.cpp #33757)."
            )

    return LlamaOffloadPlan(
        model_label=model_label,
        gguf_target=gguf_target,
        lora_path=lora_str,
        backend=resolved_backend,
        binary=binary,
        quant=norm_quant,
        kv_quant=norm_kv,
        ctx_size=eff_ctx,
        batch_size=batch_size,
        vram_gib=eff_vram,
        usable_bytes=usable_bytes,
        fixed_vram_bytes=fixed_vram_bytes,
        kv_cache_bytes=kv_cache_bytes,
        hot_expert_vram_bytes=hot_expert_vram_bytes,
        cold_expert_ram_bytes=cold_expert_ram_bytes,
        is_moe=is_moe,
        expert_layout=expert_layout,
        num_layers=num_layers,
        gpu_layers=gpu_layers,
        hot_moe_layers=hot_moe_layers,
        cold_moe_layers=cold_moe_layers,
        override_tensor_patterns=override_patterns,
        server_argv=argv,
        shell_command=shell_cmd,
        warnings=warnings,
        concurrency=slots,
        agent=norm_agent,
        ram_gib=eff_ram,
        ple_ram_bytes=ple_ram_bytes,
        moe_cache_mib=moe_cache_mib,
        has_mtp_head=has_mtp,
        mtp_draft_max=effective_draft,
        lazy_mmap=lazy_mmap,
    )


def render_llama_plan_table(plan: LlamaOffloadPlan, console: Any) -> None:
    """Render a compact VRAM / RAM placement breakdown on ``console``."""
    from rich.markup import escape as escape_markup
    from rich.table import Table

    used = (
        plan.fixed_vram_bytes
        + plan.kv_cache_bytes
        + plan.hot_expert_vram_bytes
        + (plan.moe_cache_mib * _MIB)
    )
    table = Table(title=f"Strata Hybrid Placement ({escape_markup(plan.model_label)})")
    table.add_column("Component", justify="left")
    table.add_column("Placement", justify="left")
    table.add_column("Size (GiB)", justify="right")
    table.add_row(
        "Backbone + Attn/GDN + Shared/Router",
        f"VRAM (-ngl {plan.gpu_layers})",
        f"{plan.fixed_vram_bytes / _GIB:.2f}",
    )
    table.add_row(
        f"KV Cache (ctx={plan.ctx_size}, {plan.kv_quant})",
        "VRAM",
        f"{plan.kv_cache_bytes / _GIB:.2f}",
    )
    if plan.is_moe:
        total_moe = len(plan.hot_moe_layers) + len(plan.cold_moe_layers)
        table.add_row(
            f"Hot MoE Experts ({len(plan.hot_moe_layers)}/{total_moe} layers)",
            "VRAM",
            f"{plan.hot_expert_vram_bytes / _GIB:.2f}",
        )
        table.add_row(
            f"Cold MoE Experts ({len(plan.cold_moe_layers)}/{total_moe} layers)",
            "System RAM (-ot CPU)",
            f"{plan.cold_expert_ram_bytes / _GIB:.2f}",
        )
    if plan.ple_ram_bytes > 0:
        placement = "System RAM (--load-mode mmap)" if plan.lazy_mmap else "System RAM"
        table.add_row("PLE / Engram Embeddings", placement, f"{plan.ple_ram_bytes / _GIB:.2f}")
    if plan.moe_cache_mib > 0:
        table.add_row(
            "MoE Expert VRAM Cache",
            f"{plan.moe_cache_mib} MiB",
            f"{plan.moe_cache_mib / 1024.0:.2f}",
        )
    if plan.has_mtp_head:
        table.add_row("MTP Draft Head", f"VRAM (draft-max {plan.mtp_draft_max})", "included")
    table.add_row(
        "Total Active VRAM / Usable Budget",
        plan.backend.upper(),
        f"{used / _GIB:.2f} / {plan.usable_bytes / _GIB:.2f}",
    )
    console.print(table)
    for warn in plan.warnings:
        console.print(f"[yellow]Warning:[/yellow] {escape_markup(warn)}")
