"""Build the official Tenet v2 ``-GGUF`` companion-repo quant ladder.

Downloads a released Tenet v2 parent checkpoint (FP8), dequantizes it to a
BF16 GGUF-ready checkpoint, converts it with ``convert_hf_to_gguf.py``, then
runs ``llama-quantize`` across the full quant ladder with CKA-aware
``--tensor-type`` protection flags and uploads every quant to the official
companion repository on the Hugging Face Hub.

Smoke mode (``--smoke-only``) verifies the tensor-mapping regexes against
the freshly produced base GGUF without uploading anything.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
for _src_path in (_REPO_ROOT / "src",):
    if str(_src_path) not in sys.path:
        sys.path.insert(0, str(_src_path))

from sml.hub.day0_registry import load_day0_spec  # noqa: E402
from sml.hub.model_card import (  # noqa: E402
    GGUF_LADDER_QUANTS,
    TENET_V2_GGUF_REPOS,
    generate_tenet_gguf_model_card,
    is_vlm_model,
    parse_tenet_model_name,
)
from sml.hub.release import render_ollama_modelfile  # noqa: E402
from sml.surgery.quantization import build_tensor_type_args  # noqa: E402

try:
    import torch  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    from safetensors.torch import safe_open, save_file  # noqa: E402
except ImportError:  # pragma: no cover
    safe_open = None  # type: ignore[assignment]
    save_file = None  # type: ignore[assignment]

DEFAULT_HF_NAMESPACE = "mr-andrey-isachenko"

BASE_MODELS: dict[str, str] = {
    "Tenet-3B-Qwen2.5-Unslop-v1": "Qwen/Qwen2.5-3B-Instruct",
    "Tenet-12B-Nemo-Unslop-v1": "mistralai/Mistral-Nemo-Instruct-2407",
    "Tenet-32B-Qwen2.5-Unslop-v1": "Qwen/Qwen2.5-32B-Instruct",
    "Tenet-26B-A4B-Gemma4-Unslop-v2": "google/gemma-4-26B-A4B-it",
    "Tenet-24B-Mistral3.1-Unslop-v2": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    "Tenet-4B-Qwen3-Unslop-v2": "Qwen/Qwen3-4B",
    "Tenet-8B-Qwen3-Unslop-v2": "Qwen/Qwen3-8B",
    "Tenet-14B-Qwen3-Unslop-v2": "Qwen/Qwen3-14B",
    "Tenet-32B-Qwen3-Unslop-v2": "Qwen/Qwen3-32B",
    "Tenet-35B-A3B-Qwen3.6-Unslop-v3": "Qwen/Qwen3.6-35B-A3B",
    "Tenet-30B-A3B-GLM4.7-Unslop-v3": "zai-org/GLM-4.7-Flash",
    "Tenet-26B-A3B-Inkling2-Unslop-v3": "thinkingmachines/Inkling-2-Mini",
    "Tenet-106B-A12B-GLM4.5-Unslop-v3": "zai-org/GLM-4.5-Air",
    "Tenet-125B-A6B-Qwen3.8-Unslop-v3": "Qwen/Qwen3.8-Flash-Next",
}

_PROTECTED_TENSORS: tuple[str, ...] = ("attn_output", "ffn_down")
# Surgery side-artifacts that must never reach llama.cpp's converter.
_SURGERY_SIDE_FILES: frozenset[str] = frozenset(
    {"lancet_basis.safetensors", "column_moments.safetensors"}
)
_SCALE_SUFFIXES: tuple[str, ...] = (".weight_scale", ".weight_scale_inv")
_FLOAT8_DTYPES = ("f8_e4m3", "f8_e5m2", "float8_e4m3fn", "float8_e5m2", "float8")

# Tensor-name tokens that identify a multimodal (vision) tower in a HF
# checkpoint's safetensors index.
VLM_VISION_TOKENS: tuple[str, ...] = (
    "visual",
    "vision",
    "multi_modal",
    "mm_",
    "embed_vision",
    "image",
    "merger",
    "aligner",
)


def select_vision_shards(index_data: dict[str, Any]) -> list[str]:
    """Return the shard filenames that hold multimodal (vision) tensors."""
    weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
    if not isinstance(weight_map, dict):
        return []
    shards: set[str] = set()
    for tensor_name, shard_name in weight_map.items():
        if not isinstance(shard_name, str):
            continue
        lowered = str(tensor_name).lower()
        if any(token in lowered for token in VLM_VISION_TOKENS):
            shards.add(shard_name)
    return sorted(shards)


try:  # canonical ladder order for Modelfile selection
    from sml.hub.model_card import EXTENDED_GGUF_QUANTS  # noqa: E402
except ImportError:  # pragma: no cover - older model_card revision
    EXTENDED_GGUF_QUANTS = [*GGUF_LADDER_QUANTS, "Q6_K", "Q8_0", "IQ2_XS", "IQ3_M"]

MAX_SINGLE_GGUF_BYTES = 46 * 1024**3


def resolve_gguf_repo_spec(
    model_id: str, hf_namespace: str = DEFAULT_HF_NAMESPACE
) -> dict[str, Any]:
    """Resolve the official GGUF companion-repo spec for a Tenet v2 model id."""
    if model_id in TENET_V2_GGUF_REPOS:
        gguf_repo_name = TENET_V2_GGUF_REPOS[model_id]
        return {
            "model_id": model_id,
            "parent_repo_id": f"{hf_namespace}/{model_id}",
            "gguf_repo_name": gguf_repo_name,
            "gguf_repo_id": f"{hf_namespace}/{gguf_repo_name}",
            "file_stem": gguf_repo_name.removesuffix("-GGUF"),
            "base_model": BASE_MODELS[model_id],
            "is_moe": bool(parse_tenet_model_name(model_id)["is_moe"]),
            "is_vlm": is_vlm_model(model_id),
        }
    day0 = load_day0_spec(model_id)
    if day0 is not None and day0.get("gguf_repo_name"):
        gguf_repo_name = day0["gguf_repo_name"]
        parsed = parse_tenet_model_name(model_id)
        return {
            "model_id": model_id,
            "parent_repo_id": f"{hf_namespace}/{model_id}",
            "gguf_repo_name": gguf_repo_name,
            "gguf_repo_id": f"{hf_namespace}/{gguf_repo_name}",
            "file_stem": gguf_repo_name.removesuffix("-GGUF"),
            "base_model": day0["base_model"],
            "is_moe": bool(day0.get("is_moe", parsed["is_moe"])),
            "is_vlm": bool(day0.get("is_vlm", False)),
        }
    known = ", ".join(TENET_V2_GGUF_REPOS)
    raise ValueError(f"no official GGUF repo registered for {model_id!r}; known: {known}")


def default_quants_for_model(model_id: str) -> tuple[str, ...]:
    """Default quant ladder for a Tenet model id.

    Larger MoE models get only the low/medium rungs (their BF16 base is far
    above the practical GGUF size ceiling), while `-v3` mid-size MoE models
    stop at Q8_0 and dense models take the full ladder.
    """
    try:
        day0 = load_day0_spec(model_id)
    except Exception:
        day0 = None
    try:
        parsed = parse_tenet_model_name(model_id)
    except ValueError:
        parsed = None
    if (
        "106B" in model_id
        or "125B" in model_id
        or (day0 and day0.get("tier") == "frontier")
        or (parsed and parsed["total_params"] >= 100.0)
    ):
        return ("IQ2_XS", "IQ3_M", "IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K")
    if "-v3" in model_id:
        return ("IQ3_M", "IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")
    if parsed and parsed["is_moe"]:
        match = re.search(r"v(\d+)", str(parsed["version"]))
        if match and int(match.group(1)) >= 3:
            return ("IQ3_M", "IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")
    return tuple(GGUF_LADDER_QUANTS)


def _is_fp8_tensor(name: str, dtype: str) -> bool:
    lowered = f"{name} {dtype}".lower()
    return any(token in lowered for token in _FLOAT8_DTYPES)


def _scale_key_for(name: str, available: set[str]) -> str | None:
    candidates = [name]
    if name.endswith(".weight"):
        candidates.append(name.removesuffix(".weight"))
    for base in candidates:
        for suffix in (*_SCALE_SUFFIXES, "_scale"):
            candidate = f"{base}{suffix}"
            if candidate in available:
                return candidate
    return None


def _shard_is_fp8(shard_path: Path) -> bool:
    """Inspect one safetensors shard for float8 weights or scale tensors."""
    if safe_open is None:
        return False
    with safe_open(str(shard_path), framework="pt") as handle:
        for name in handle.keys():  # noqa: SIM118
            tensor = handle.get_slice(name)
            dtype = str(getattr(tensor, "get_dtype", lambda: "")())
            # Gemma-4 MoE checkpoints carry BF16 `router.per_expert_scale`
            # and `router.scale` tensors; never mistake them for FP8 scales.
            if _is_fp8_tensor(name, dtype):
                return True
            if name.endswith((".weight_scale", ".weight_scale_inv")):
                return True
    return False


def prepare_checkpoint_for_gguf(src_dir: Path, dst_dir: Path) -> Path:
    """Return a GGUF-ready checkpoint dir, dequantizing FP8 shards if needed.

    FP8 (E4M3) checkpoints cannot feed ``convert_hf_to_gguf.py`` directly.
    When ``src_dir`` carries a ``quantization_config`` or float8 / scale
    tensors, copies config/tokenizer files into ``dst_dir`` (stripping
    ``quantization_config``), dequantizes every float8 tensor to bfloat16
    via its matching scale tensor, and rebuilds the shard index. Otherwise
    ``src_dir`` is returned untouched.
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    config_path = src_dir / "config.json"
    config: dict[str, Any] = {}
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))

    shards = sorted(p for p in src_dir.glob("*.safetensors") if p.name not in _SURGERY_SIDE_FILES)
    has_quant_config = "quantization_config" in config
    has_fp8_shard = any(_shard_is_fp8(shard) for shard in shards)
    # Mistral checkpoints ship both `tekken.json` and a HuggingFace
    # `tokenizer.json`; llama.cpp must pick the tekken vocab
    # (`_set_vocab_mistral()`), so the conflicting tokenizer.json is excluded.
    has_tekken_conflict = (src_dir / "tekken.json").is_file() and (
        src_dir / "tokenizer.json"
    ).is_file()
    # Native NVFP4 checkpoints (e.g. GLM-4.5-Air / Inkling-2-Mini) carry
    # `hf_quant_config.json` with `quant_algo == "NVFP4"`; llama.cpp's
    # converter understands these natively, so pass them through untouched.
    quant_algo = str((config.get("quantization_config") or {}).get("quant_algo", "")).upper()
    is_nvfp4 = quant_algo == "NVFP4" or (src_dir / "hf_quant_config.json").is_file()
    if is_nvfp4:
        if not has_tekken_conflict:
            return src_dir
        shutil.rmtree(dst_dir, ignore_errors=True)
        dst_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(src_dir.iterdir()):
            if path.name == "tokenizer.json":
                continue
            (dst_dir / path.name).symlink_to(path.resolve())
        return dst_dir
    if not has_quant_config and not has_fp8_shard:
        if not has_tekken_conflict:
            return src_dir
        shutil.rmtree(dst_dir, ignore_errors=True)
        dst_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(src_dir.iterdir()):
            if path.name == "tokenizer.json":
                continue
            (dst_dir / path.name).symlink_to(path.resolve())
        return dst_dir

    dst_dir.mkdir(parents=True, exist_ok=True)
    skip_names = {"model.safetensors.index.json"}
    if has_tekken_conflict:
        skip_names.add("tokenizer.json")
    for path in sorted(src_dir.iterdir()):
        if path.suffix == ".safetensors" or path.name in skip_names:
            continue
        if path.is_dir():
            if not path.name.startswith(".") and path.name != "__pycache__":
                shutil.copytree(
                    path,
                    dst_dir / path.name,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.safetensors", "__pycache__", ".*"),
                )
            continue
        shutil.copy2(path, dst_dir / path.name)

    if config_path.is_file():
        config.pop("quantization_config", None)
        (dst_dir / "config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    index_entries: dict[str, str] = {}
    for shard in shards:
        out_tensors: dict[str, Any] = {}
        with safe_open(str(shard), framework="pt") as handle:
            names = list(handle.keys())
            available = set(names)
            # Map each FP8 tensor to its matching scale key (checking both
            # `name + suffix` and `name.removesuffix(".weight") + suffix`).
            scale_map: dict[str, str] = {}
            for name in names:
                tensor_slice = handle.get_slice(name)
                dtype = str(getattr(tensor_slice, "get_dtype", lambda: "")())
                if _is_fp8_tensor(name, dtype):
                    scale_name = _scale_key_for(name, available)
                    if scale_name is not None:
                        scale_map[name] = scale_name
            consumed = set(scale_map.values())
            for name in names:
                tensor = handle.get_tensor(name)
                if name in scale_map:
                    scale = handle.get_tensor(scale_map[name]).float()
                    out_tensors[name] = (tensor.float() * scale).to(torch.bfloat16)
                elif name in consumed:
                    continue  # scale tensors consumed by their FP8 weight
                elif tensor.is_floating_point():
                    out_tensors[name] = tensor.to(torch.bfloat16)
                else:
                    out_tensors[name] = tensor
        out_name = f"model-{shard.stem}-bf16.safetensors"
        save_file(out_tensors, str(dst_dir / out_name))
        index_entries.update({name: out_name for name in out_tensors})

    if len(shards) > 1:
        index = {
            "metadata": {"total_size": 0},
            "weight_map": index_entries,
        }
        (dst_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n", encoding="utf-8"
        )
    return dst_dir


# Canonical GGUF v2/v3 metadata value-type enum.
GGUF_TYPE_UINT8 = 0  # "<B"
GGUF_TYPE_INT8 = 1  # "<b"
GGUF_TYPE_UINT16 = 2  # "<H"
GGUF_TYPE_INT16 = 3  # "<h"
GGUF_TYPE_UINT32 = 4  # "<I"
GGUF_TYPE_INT32 = 5  # "<i"
GGUF_TYPE_FLOAT32 = 6  # "<f"
GGUF_TYPE_BOOL = 7  # "?"
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10  # "<Q"
GGUF_TYPE_INT64 = 11  # "<q"
GGUF_TYPE_FLOAT64 = 12  # "<d"

_GGUF_SCALAR_FORMATS: dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}


def _skip_gguf_value(handle: Any, vtype: int) -> None:
    """Skip one GGUF v2/v3 metadata value of type ``vtype`` (recursively)."""
    if vtype == GGUF_TYPE_STRING:
        (length,) = struct.unpack("<Q", handle.read(8))
        handle.seek(length, os.SEEK_CUR)
        return
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", handle.read(12))
        for _ in range(count):
            _skip_gguf_value(handle, elem_type)
        return
    fmt = _GGUF_SCALAR_FORMATS.get(vtype)
    if fmt is None:
        raise ValueError(f"unsupported GGUF value type {vtype}")
    handle.seek(struct.calcsize(fmt), os.SEEK_CUR)


def read_gguf_tensor_names(gguf_path: Path) -> set[str]:
    """Read tensor names from a GGUF file (gguf-py when available, else raw).

    The raw fallback parses the GGUF v2/v3 header with ``struct``:
    magic ``GGUF``, version, tensor_count, kv_count, then skips the typed
    metadata key-value pairs before reading tensor name strings.
    """
    try:
        from gguf import GGUFReader

        return {t.name for t in GGUFReader(str(gguf_path)).tensors}
    except ImportError:
        pass

    with open(gguf_path, "rb") as handle:
        magic = handle.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {gguf_path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", handle.read(20))

        for _ in range(kv_count):
            _skip_gguf_value(handle, GGUF_TYPE_STRING)  # key string
            (key_type,) = struct.unpack("<I", handle.read(4))
            _skip_gguf_value(handle, key_type)

        names: set[str] = set()
        for _ in range(tensor_count):
            names.add(_read_string(handle))
            (n_dims,) = struct.unpack("<I", handle.read(4))
            handle.seek(8 * n_dims + 4 + 8, os.SEEK_CUR)  # dims + type + offset
    return names


def _read_string(handle: Any) -> str:
    (length,) = struct.unpack("<Q", handle.read(8))
    return handle.read(length).decode("utf-8")


def derive_expected_compress_ratios(
    config: dict[str, Any], array_len: int | None = None
) -> list[int] | None:
    """Derive the expected per-layer ``attention.compress_ratios`` from config.

    Returns the backbone ratios (0 for linear-attention layers, the indexer
    ratio for full-attention layers) optionally followed by one 0 per MTP
    draft layer. Returns ``None`` when the config carries no compress-ratio
    information or when ``array_len`` is given and mismatches every
    consistent interpretation.
    """
    if not isinstance(config, dict):
        return None
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    effective_cfg = {**config, **text_cfg}
    mtp_cfg = effective_cfg.get("mtp") if isinstance(effective_cfg.get("mtp"), dict) else {}
    mtp_layers = int(
        effective_cfg.get("mtp_num_hidden_layers")
        or mtp_cfg.get("num_hidden_layers")
        or effective_cfg.get("num_nextn_predict_layers")
        or 0
    )

    backbone: list[int] | None = None
    if isinstance(effective_cfg.get("compress_ratios"), list) and effective_cfg["compress_ratios"]:
        backbone = [int(x) for x in effective_cfg["compress_ratios"]]
    elif (
        int(effective_cfg.get("indexer_compress_ratio") or 0) > 0
        and isinstance(effective_cfg.get("layer_types"), list)
        and effective_cfg["layer_types"]
    ):
        r = int(effective_cfg["indexer_compress_ratio"])
        # Match llama.cpp#33626 (conversion/qwen4exp.py): Qwen 4 uses
        # ``indexed_attention`` while Qwen3.8 uses ``full_attention``; any
        # non-``linear_attention`` layer carries the QSA indexer ratio ``r``.
        backbone = [0 if lt == "linear_attention" else r for lt in effective_cfg["layer_types"]]
    if backbone is None:
        return None

    if array_len is None:
        return backbone + ([0] * mtp_layers if mtp_layers > 0 else [])
    if array_len == len(backbone):
        return backbone
    if mtp_layers > 0 and array_len == len(backbone) + mtp_layers:
        return backbone + [0] * mtp_layers
    return None


def repair_gguf_compress_ratios(gguf_path: Path, config: dict[str, Any]) -> bool:
    """Rewrite a stale ``*.attention.compress_ratios`` array in place.

    Returns ``True`` when the array was patched, ``False`` when it already
    matches the config-derived expectation or when the file/config does not
    support the check. Malformed or synthetic files return ``False`` cleanly.
    """
    if not config:
        return False
    base_expected = derive_expected_compress_ratios(config)
    if base_expected is None:
        return False
    path = Path(gguf_path)
    if not path.is_file():
        return False

    payload_offset: int | None = None
    expected: list[int] | None = None
    elem_type = GGUF_TYPE_UINT32
    count = 0
    key = ""
    with open(path, "rb") as handle:
        try:
            magic = handle.read(4)
            if magic != b"GGUF":
                return False
            _version, _tensor_count, kv_count = struct.unpack("<IQQ", handle.read(20))
        except (struct.error, OSError):
            return False
        if _version not in (2, 3):
            return False
        if not (0 < kv_count <= 100_000):
            return False
        try:
            for _ in range(kv_count):
                key = _read_string(handle)
                (key_type,) = struct.unpack("<I", handle.read(4))
                if key.endswith(".attention.compress_ratios") and key_type == GGUF_TYPE_ARRAY:
                    elem_type, count = struct.unpack("<IQ", handle.read(12))
                    if elem_type not in (GGUF_TYPE_UINT32, GGUF_TYPE_INT32):
                        return False
                    expected = derive_expected_compress_ratios(config, array_len=count)
                    if expected is None or len(expected) != count:
                        return False
                    payload_offset = handle.tell()
                    break
                _skip_gguf_value(handle, key_type)
        except (struct.error, OSError, UnicodeDecodeError):
            return False
        if payload_offset is None or expected is None:
            return False
        try:
            fmt = "I" if elem_type == GGUF_TYPE_UINT32 else "i"
            current = list(struct.unpack(f"<{count}{fmt}", handle.read(4 * count)))
        except (struct.error, OSError):
            return False

    if current == expected:
        return False
    # llama.cpp >= PR #33626 sets the MTP QSA draft tail to ``r`` rather than 0;
    # preserve a header whose backbone already matches and whose MTP tail == r.
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    r_val = int({**config, **text_cfg}.get("indexer_compress_ratio") or 0)
    backbone_only = derive_expected_compress_ratios(
        {
            **config,
            "mtp_num_hidden_layers": 0,
            "text_config": {**text_cfg, "mtp_num_hidden_layers": 0},
        }
    )
    if (
        r_val > 0
        and backbone_only is not None
        and len(current) > len(backbone_only)
        and current[: len(backbone_only)] == backbone_only
        and all(v in (0, r_val) for v in current[len(backbone_only) :])
    ):
        return False
    with open(path, "r+b") as handle:
        handle.seek(payload_offset)
        handle.write(struct.pack(f"<{count}{fmt}", *expected))
    return True


def smoke_check_tensor_mapping(
    base_gguf_path: Path, cka_recipe: dict[str, Any], *, is_moe: bool = False
) -> dict[str, Any]:
    """Verify the CKA ``--tensor-type`` regexes match the base GGUF tensors.

    Raises ``RuntimeError`` when no protected layer matches, when any
    selected layer has zero matched surgical tensors, or when a MoE model
    has zero router-gate matches.
    """
    tensor_names = read_gguf_tensor_names(base_gguf_path)
    args = build_tensor_type_args(cka_recipe, "Q4_K_M", is_moe=is_moe)
    patterns = [args[i + 1].split("=", 1)[0] for i in range(0, len(args), 2)]
    compiled = [re.compile(pattern) for pattern in patterns]

    selected_layers = set(cka_recipe.get("selected_layers") or [])
    matched_layers: set[int] = set()
    matched_tensors = 0
    router_matches = 0
    for name in tensor_names:
        if any(pattern.search(name) for pattern in compiled):
            matched_tensors += 1
        layer_match = re.search(r"blk\.(\d+)\.", name)
        if (
            layer_match
            and int(layer_match.group(1)) in selected_layers
            and any(pattern.search(name) for pattern in compiled)
        ):
            matched_layers.add(int(layer_match.group(1)))
        if is_moe and "ffn_gate_inp" in name:
            router_matches += 1

    if not matched_layers:
        sample = ", ".join(sorted(tensor_names)[:8])
        raise RuntimeError(
            "tensor-type patterns matched no selected layers in "
            f"{base_gguf_path.name} (sample tensors: {sample})"
        )
    missing = sorted(selected_layers - matched_layers)
    if missing:
        sample = ", ".join(
            sorted(name for name in tensor_names if f"blk.{missing[0]}." in name)[:8]
        )
        raise RuntimeError(
            f"layers with zero matched surgical tensors: {missing} (sample: {sample})"
        )
    if is_moe and router_matches == 0:
        sample = ", ".join(sorted(tensor_names)[:8])
        raise RuntimeError(f"no ffn_gate_inp router tensors matched (sample: {sample})")

    return {
        "total_tensors": len(tensor_names),
        "matched_tensors": matched_tensors,
        "matched_layers": len(matched_layers),
        "router_matches": router_matches,
    }


def _load_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    env_path = _REPO_ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def _read_json_if_present(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _load_card_metrics(release_dir: Path, external: dict[str, Any]) -> dict[str, Any]:
    """Read Tenet arm metrics from the release manifest for the model card."""
    metrics: dict[str, Any] = {}
    arms = external.get("arms") if isinstance(external.get("arms"), dict) else None
    payload = arms.get("tenet", {}) if arms is not None else external.get("after", external)
    if isinstance(payload, dict):
        metrics.update(payload)
    # Preserve the full external-benchmarks payload and the Tenet arm scores
    # so `_open_eval_values(metrics)` sees every OpenEvals metric.
    if isinstance(external.get("external_benchmarks"), dict):
        metrics["external_benchmarks"] = external["external_benchmarks"]
    if arms is not None and isinstance(arms.get("tenet", {}).get("scores"), dict):
        metrics["scores"] = arms["tenet"]["scores"]
    return metrics


def _remote_existing_quants(api: Any, spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map quants that already have GGUF files uploaded remotely.

    Used by ``--skip-existing-remote`` so a resumed ladder run does not
    re-quantize or re-upload completed rungs; the returned entries feed
    README regeneration.
    """
    from huggingface_hub.utils import RepositoryNotFoundError

    try:
        entries = api.list_repo_tree(spec["gguf_repo_id"], repo_type="model", recursive=True)
    except RepositoryNotFoundError:
        return {}
    quants: dict[str, dict[str, Any]] = {}
    stem = spec["file_stem"]
    prefix = f"{stem}-"
    for entry in entries:
        name = getattr(entry, "path", "") or ""
        # Nested/subdirectory paths and non-leaf entries carry no quant info.
        if "/" in name:
            continue
        if not name.endswith(".gguf") or name == "Modelfile":
            continue
        if Path(name).name.lower().startswith("mmproj"):
            size = getattr(entry, "size", 0) or 0
            quants["MMPROJ"] = {
                "path": name,
                "size": f"{size / 1e9:.2f} GB",
                "size_bytes": size,
                "shards": [name],
                "shard_count": 1,
            }
            continue
        if not name.startswith(prefix):
            continue
        remainder = name[len(prefix) :].removesuffix(".gguf")
        quant = re.sub(r"-\d+-of-\d+$", "", remainder)
        if not quant:
            continue
        size = getattr(entry, "size", 0) or 0
        info = quants.setdefault(quant, {"path": name, "size_bytes": 0, "shards": []})
        info["size_bytes"] += size
        info["shards"].append(name)
        # Unsharded single files sort after "-00001-of-NNNNN" prefixes; the
        # first shard is the one Ollama references, so prefer lexicographic
        # order and prefer sharded first-shards over a stray single file.
        info["path"] = sorted(info["shards"])[0]
    for info in quants.values():
        info["shard_count"] = len(info["shards"])
    return quants


def ensure_llama_cpp(llama_cpp_dir: Path) -> None:
    """Clone or hard-reset llama.cpp, then build quantize/split binaries.

    Uses ``master`` so newly released model architectures (NVFP4, GLM/Qwen
    MoE variants) are picked up without manual intervention.
    """
    llama_cpp_dir = Path(llama_cpp_dir)
    if not llama_cpp_dir.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/ggml-org/llama.cpp.git", str(llama_cpp_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(llama_cpp_dir), "fetch", "origin", "master"], check=True)
        subprocess.run(
            ["git", "-C", str(llama_cpp_dir), "reset", "--hard", "origin/master"], check=True
        )

    build_dir = llama_cpp_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    configure_cmd = [
        "cmake",
        "-S",
        str(llama_cpp_dir),
        "-B",
        str(build_dir),
        "-DGGML_CUDA=ON",
        "-DLLAMA_BUILD_TESTS=OFF",
    ]
    subprocess.run(configure_cmd, check=True, cwd=str(llama_cpp_dir))
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "llama-quantize", "-j"],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "llama-gguf-split", "-j"],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "llama-imatrix", "-j"],
        check=True,
    )


_IMATRIX_CALIB_BLOCKS = (
    "### Mathematics & Formal Reasoning\n"
    "Prove that there are infinitely many prime numbers. Suppose finitely many primes "
    "p_1, ..., p_n exist and consider N = p_1 * ... * p_n + 1. Every prime factor of N "
    "must be distinct from all p_i, yielding a contradiction. QED.\n"
    "Evaluate the integral of x^2 * exp(-x) dx from 0 to infinity: integrating by parts "
    "twice gives Gamma(3) = 2! = 2.\n\n"
    "### Algorithms & Systems Code\n"
    "```python\n"
    "def binary_search(nums: list[int], target: int) -> int:\n"
    "    lo, hi = 0, len(nums) - 1\n"
    "    while lo <= hi:\n"
    "        mid = lo + (hi - lo) // 2\n"
    "        if nums[mid] == target:\n"
    "            return mid\n"
    "        if nums[mid] < target:\n"
    "            lo = mid + 1\n"
    "        else:\n"
    "            hi = mid - 1\n"
    "    return -1\n"
    "```\n\n"
    "### Structured Tool Use & JSON\n"
    '{"tool": "query_metrics", "args": {"model": "Tenet-v3", '
    '"splits": ["math500", "ifeval", "gpqa"], "precision": "bf16", "active_experts": 8}}\n\n'
    "### Multilingual & Technical Prose\n"
    "Mixture-of-Experts architectures route each token to a sparse subset of feed-forward "
    "experts, decoupling total parameter capacity from per-token FLOPs. Importance-matrix "
    "quantization (imatrix) measures activation magnitudes across calibration batches so "
    "low-bit formats like IQ2_XS and IQ3_M preserve critical routing and attention pathways.\n"
    "Матрица важности (imatrix) позволяет точнее квантовать редкие веса экспертов MoE.\n\n"
)


def _auto_imatrix_offload_args(base_gguf: Path, fallback_ngl: int = 22) -> list[str]:
    """Choose safe GPU offload flags for llama-imatrix from free VRAM and GGUF size.

    Using ``-ngl 99 --n-cpu-moe N`` keeps all attention / KV / kpool buffers on GPU
    while offloading only MoE expert weights, avoiding mixed-device KV buffer bugs.
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        free_mib = int(out.strip().splitlines()[0].strip())
        free_gb = free_mib / 1024.0
        base_gb = base_gguf.stat().st_size / (1024.0**3)
        if base_gb <= free_gb * 0.84:
            return ["-ngl", "99"]
        gb_per_layer = max(base_gb / 48.0, 0.5)
        gpu_moe_layers = max(4, min(44, int((free_gb * 0.72) / gb_per_layer)))
        n_cpu_moe = max(1, 48 - gpu_moe_layers)
        return ["-ngl", "99", "--n-cpu-moe", str(n_cpu_moe)]
    except Exception:
        return ["-ngl", str(fallback_ngl)]


def _ensure_imatrix(
    base_gguf: Path,
    imatrix_path: Path,
    llama_cpp_dir: Path,
    threads: int,
    *,
    chunks: int = 8,
    gpu_layers: int | None = None,
    stall_timeout_sec: int = 600,
    max_total_sec: int = 1800,
) -> Path:
    """Generate (or reuse) a llama-imatrix GGUF with a stall watchdog and CPU fallback."""
    if imatrix_path.is_file():
        print(f"[reuse] {imatrix_path}")
        return imatrix_path
    import queue
    import signal
    import threading
    import time

    primary_offload = (
        ["-ngl", str(gpu_layers)]
        if gpu_layers is not None
        else _auto_imatrix_offload_args(base_gguf)
    )
    attempts = [
        primary_offload,
        [*primary_offload, "-fa", "off"],
        ["-ngl", "0", "-fa", "off", "-b", "512", "-ub", "512"],
    ]
    imatrix_bin = llama_cpp_dir / "build" / "bin" / "llama-imatrix"
    calib_path = imatrix_path.with_suffix(".calib.txt")
    calib_path.write_text(_IMATRIX_CALIB_BLOCKS * 80, encoding="utf-8")
    try:
        last_err: Exception | None = None
        for offload_args in attempts:
            cmd = [
                str(imatrix_bin),
                "-m",
                str(base_gguf),
                "-f",
                str(calib_path),
                "-o",
                str(imatrix_path),
                "-c",
                "512",
                "--chunks",
                str(chunks),
                *offload_args,
                "-t",
                str(threads),
                "--no-ppl",
            ]
            print(
                f"[imatrix] chunks={chunks} offload={' '.join(offload_args)} -> {imatrix_path.name}"
            )
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            lines_q: queue.Queue[str | None] = queue.Queue()

            def _reader(
                p: subprocess.Popen[str] = proc, q: queue.Queue[str | None] = lines_q
            ) -> None:
                assert p.stdout is not None
                for line in p.stdout:
                    q.put(line)
                q.put(None)

            threading.Thread(target=_reader, daemon=True).start()
            start_ts = time.monotonic()
            last_output_ts = start_ts
            stalled = False
            while True:
                try:
                    item = lines_q.get(timeout=5.0)
                except queue.Empty:
                    now = time.monotonic()
                    if now - last_output_ts > stall_timeout_sec:
                        os.killpg(proc.pid, signal.SIGKILL)
                        last_err = RuntimeError(
                            f"llama-imatrix stalled for >{stall_timeout_sec}s ({offload_args})"
                        )
                        stalled = True
                        break
                    if now - start_ts > max_total_sec:
                        os.killpg(proc.pid, signal.SIGKILL)
                        last_err = RuntimeError(f"llama-imatrix exceeded {max_total_sec}s budget")
                        stalled = True
                        break
                    continue
                if item is None:
                    break
                last_output_ts = time.monotonic()
                print(item, end="", flush=True)
            if stalled:
                print(f"[imatrix] retrying after stall: {last_err}")
                continue
            rc = proc.wait()
            if rc == 0:
                return imatrix_path
            last_err = subprocess.CalledProcessError(rc, cmd)
            print(f"[imatrix] offload {offload_args} failed (rc={rc}); trying fallback")
        assert last_err is not None
        raise last_err
    finally:
        calib_path.unlink(missing_ok=True)


def _missing_imatrix_tensor_args(base_gguf: Path, imatrix_path: Path) -> list[str]:
    """Pin 2D/3D weights absent from imatrix (e.g. MTP layers) to Q4_K."""
    base_names = read_gguf_tensor_names(base_gguf)
    imat_names = read_gguf_tensor_names(imatrix_path)
    imat_base = {n.rsplit(".", 1)[0] for n in imat_names if "." in n}
    args: list[str] = []
    for name in sorted(base_names):
        if (
            not name.endswith(".weight")
            or name in imat_base
            or name in {"token_embd.weight", "output.weight"}
            or name.endswith(("norm.weight", "gate_inp.weight"))
        ):
            continue
        args.extend(["--tensor-type", f"^{re.escape(name)}$=Q4_K"])
    return args


def _convert_to_base_gguf(
    ckpt_dir: Path, base_gguf: Path, llama_cpp_dir: Path, outtype: str
) -> Path:
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    # Run the converter with llama.cpp's own `gguf-py` and repo root on
    # PYTHONPATH so it uses this checkout's vendored packages instead of
    # requiring a global `pip install gguf`.
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{llama_cpp_dir / 'gguf-py'}{os.pathsep}{llama_cpp_dir}"
        f"{os.pathsep}{env.get('PYTHONPATH', '')}"
    )
    # Convert into a temp file so an interrupted run never leaves a truncated
    # base GGUF that a later invocation would treat as reusable.
    tmp_gguf = base_gguf.with_suffix(".tmp.gguf")
    tmp_gguf.unlink(missing_ok=True)
    for resolved_outtype in (outtype, "f16"):
        cmd = [
            sys.executable,
            str(converter),
            str(ckpt_dir),
            "--outfile",
            str(tmp_gguf),
            "--outtype",
            resolved_outtype,
        ]
        print(f"[convert] {' '.join(cmd)}")
        result = subprocess.run(cmd, check=False, env=env)
        if result.returncode == 0:
            tmp_gguf.replace(base_gguf)
            return base_gguf
        tmp_gguf.unlink(missing_ok=True)
        print(f"[convert] --outtype {resolved_outtype} failed; trying fallback")
    raise RuntimeError(f"convert_hf_to_gguf.py failed for {ckpt_dir}")


def extract_mmproj_gguf(
    spec: dict[str, Any],
    work_dir: Path,
    llama_cpp_dir: Path,
    *,
    token: str | None = None,
    outtype: str = "f16",
    keep_intermediate: bool = False,
) -> Path | None:
    """Extract only the multimodal vision projector from a VLM checkpoint.

    Downloads the parent ``config.json``, prunes the safetensors index down to
    the vision shards and runs ``convert_hf_to_gguf.py --mmproj`` so the
    resulting ``mmproj-model-f16.gguf`` can be published next to the language
    GGUF ladder. Returns ``None`` for text-only checkpoints.
    """
    from huggingface_hub import hf_hub_download, snapshot_download

    work_dir = Path(work_dir)
    llama_cpp_dir = Path(llama_cpp_dir)
    raw_dir = work_dir / "mmproj_raw"
    ckpt_dir = work_dir / "mmproj_ckpt"
    raw_dir.mkdir(parents=True, exist_ok=True)

    try:
        config_path = hf_hub_download(
            repo_id=spec["parent_repo_id"],
            filename="config.json",
            token=token,
            local_dir=str(raw_dir),
        )
    except Exception as exc:  # noqa: BLE001 - missing config means text-only
        print(f"[mmproj] config.json unavailable for {spec['parent_repo_id']}: {exc}")
        if not keep_intermediate:
            shutil.rmtree(raw_dir, ignore_errors=True)
        return None

    config = _read_json_if_present(Path(config_path))
    if "vision_config" not in config:
        print(f"[mmproj] {spec['parent_repo_id']} has no vision_config; skipping")
        if not keep_intermediate:
            shutil.rmtree(raw_dir, ignore_errors=True)
        return None

    import contextlib

    index_name = "model.safetensors.index.json"
    with contextlib.suppress(Exception):
        hf_hub_download(
            repo_id=spec["parent_repo_id"],
            filename=index_name,
            token=token,
            local_dir=str(raw_dir),
        )

    index_data = _read_json_if_present(raw_dir / index_name)
    vision_shards = select_vision_shards(index_data)
    allow_patterns = ["*.json"]
    if vision_shards:
        allow_patterns.extend(vision_shards)
    else:
        allow_patterns.append("model.safetensors")

    print(f"[mmproj] downloading vision shards: {vision_shards or ['model.safetensors']}")
    snapshot_download(
        repo_id=spec["parent_repo_id"],
        local_dir=str(raw_dir),
        token=token,
        allow_patterns=allow_patterns,
        ignore_patterns=["*.gguf"],
    )

    if vision_shards:
        weight_map = index_data.get("weight_map")
        if isinstance(weight_map, dict):
            index_data["weight_map"] = {
                key: shard for key, shard in weight_map.items() if shard in vision_shards
            }
        (raw_dir / index_name).write_text(json.dumps(index_data, indent=2), encoding="utf-8")

    ckpt = prepare_checkpoint_for_gguf(raw_dir, ckpt_dir)

    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{llama_cpp_dir / 'gguf-py'}{os.pathsep}{llama_cpp_dir}"
        f"{os.pathsep}{env.get('PYTHONPATH', '')}"
    )
    final_path = work_dir / "mmproj-model-f16.gguf"
    tmp_mmproj = work_dir / "mmproj-model-f16.tmp.gguf"
    produced: Path | None = None
    tried: list[str] = []
    for resolved_outtype in (outtype, "f16", "bf16"):
        if resolved_outtype in tried:
            continue
        tried.append(resolved_outtype)
        tmp_mmproj.unlink(missing_ok=True)
        cmd = [
            sys.executable,
            str(converter),
            str(ckpt),
            "--mmproj",
            "--outfile",
            str(tmp_mmproj),
            "--outtype",
            resolved_outtype,
        ]
        print(f"[mmproj] {' '.join(cmd)}")
        result = subprocess.run(cmd, check=False, env=env)
        if result.returncode == 0 and tmp_mmproj.is_file():
            produced = tmp_mmproj
            break
        tmp_mmproj.unlink(missing_ok=True)
        print(f"[mmproj] --outtype {resolved_outtype} failed; trying fallback")

    if produced is None:
        raise RuntimeError(f"convert_hf_to_gguf.py --mmproj failed for {ckpt}")
    produced.replace(final_path)

    if not keep_intermediate:
        shutil.rmtree(raw_dir, ignore_errors=True)
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    return final_path


def _process_model(spec: dict[str, Any], args: argparse.Namespace, token: str | None) -> None:
    model_id = spec["model_id"]
    work_dir = Path(args.work_dir) / model_id
    raw_dir = work_dir / "hf_snapshot"
    ckpt_dir = work_dir / "ckpt"
    work_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi, create_repo, snapshot_download

    mmproj_only = bool(getattr(args, "mmproj_only", False))
    with_mmproj = bool(getattr(args, "with_mmproj", False))

    if mmproj_only:
        # Projector-only pass: never download or quantize the language weights.
        api = HfApi(token=token)
        private = bool(getattr(args, "private", True))
        if args.upload:
            create_repo(
                spec["gguf_repo_id"], repo_type="model", private=private, exist_ok=True, token=token
            )
        quant_files: dict[str, dict[str, Any]] = {}
        if args.upload or getattr(args, "skip_existing_remote", False):
            quant_files.update(_remote_existing_quants(api, spec))
        mmproj_path = extract_mmproj_gguf(
            spec,
            work_dir,
            Path(args.llama_cpp_dir),
            token=token,
            outtype="f16",
            keep_intermediate=bool(getattr(args, "keep_intermediate", False)),
        )
        if mmproj_path is not None and args.upload:
            api.upload_file(
                path_or_fileobj=str(mmproj_path),
                path_in_repo=mmproj_path.name,
                repo_id=spec["gguf_repo_id"],
                token=token,
            )
            quant_files["MMPROJ"] = {
                "size": f"{mmproj_path.stat().st_size / 1e9:.2f} GB",
                "size_bytes": mmproj_path.stat().st_size,
                "path": mmproj_path.name,
            }
            release_dir = Path(_REPO_ROOT) / "results" / "tenet_releases" / model_id
            cka_recipe = _read_json_if_present(release_dir / "cka_quant_recipe.json")
            external = _read_json_if_present(release_dir / "external_benchmarks.json")
            metrics = _load_card_metrics(release_dir, external)
            readme = generate_tenet_gguf_model_card(
                model_id,
                spec["base_model"],
                gguf_repo_name=spec["gguf_repo_name"],
                hf_namespace=args.hf_namespace,
                quant_files=quant_files,
                cka_recipe=cka_recipe,
                metrics=metrics,
                is_moe=spec["is_moe"],
                has_mmproj=True,
                mmproj_filename=mmproj_path.name,
            )
            readme_path = work_dir / "README.md"
            readme_path.write_text(readme, encoding="utf-8")
            api.upload_file(
                path_or_fileobj=str(readme_path),
                path_in_repo="README.md",
                repo_id=spec["gguf_repo_id"],
                token=token,
            )
        return

    base_gguf = work_dir / f"{spec['file_stem']}-BF16.gguf"
    if base_gguf.is_file():
        print(f"[reuse] {base_gguf}")
    else:
        if (raw_dir / "config.json").is_file() and any(
            p.name not in _SURGERY_SIDE_FILES and p.suffix == ".safetensors"
            for p in raw_dir.glob("*.safetensors")
        ):
            print(f"[reuse-snapshot] {raw_dir}")
        else:
            print(f"[download] {spec['parent_repo_id']} -> {raw_dir}")
            snapshot_download(
                repo_id=spec["parent_repo_id"],
                local_dir=str(raw_dir),
                token=token,
                ignore_patterns=["*.gguf"],
            )
        ckpt = prepare_checkpoint_for_gguf(raw_dir, ckpt_dir)
        _convert_to_base_gguf(ckpt, base_gguf, Path(args.llama_cpp_dir), args.outtype)

        if not args.keep_intermediate:
            # Stage the CKA recipe before the raw snapshot is deleted.
            raw_recipe = raw_dir / "cka_quant_recipe.json"
            if raw_recipe.is_file():
                shutil.copyfile(raw_recipe, work_dir / "staged_cka_quant_recipe.json")
            # Stage config.json for GGUF metadata repair after rmtree.
            raw_config = raw_dir / "config.json"
            if raw_config.is_file():
                shutil.copyfile(raw_config, work_dir / "staged_config.json")
            # Free ~50 GB of safetensors before quantization begins.
            shutil.rmtree(raw_dir, ignore_errors=True)
            if ckpt_dir.exists() and ckpt_dir != raw_dir:
                shutil.rmtree(ckpt_dir, ignore_errors=True)

    release_dir = Path(_REPO_ROOT) / "results" / "tenet_releases" / model_id
    recipe_path = release_dir / "cka_quant_recipe.json"
    foundry_recipe = (
        Path(_REPO_ROOT) / "results" / "tenet_v3_foundry" / model_id / "cka_quant_recipe.json"
    )
    staged_recipe = work_dir / "staged_cka_quant_recipe.json"
    if not recipe_path.is_file() and foundry_recipe.is_file():
        recipe_path = foundry_recipe
    if not recipe_path.is_file() and staged_recipe.is_file():
        recipe_path = staged_recipe
    cka_recipe = _read_json_if_present(recipe_path)
    if not cka_recipe:
        raise RuntimeError(f"missing {recipe_path}")
    external = _read_json_if_present(release_dir / "external_benchmarks.json")
    metrics = _load_card_metrics(release_dir, external)

    model_config = _read_json_if_present(raw_dir / "config.json") or _read_json_if_present(
        work_dir / "staged_config.json"
    )

    smoke = smoke_check_tensor_mapping(base_gguf, cka_recipe, is_moe=spec["is_moe"])
    print(f"[smoke] {model_id}: {smoke}")
    if args.smoke_only:
        return

    api = HfApi(token=token)
    private = bool(getattr(args, "private", True))
    if args.upload:
        create_repo(
            spec["gguf_repo_id"], repo_type="model", private=private, exist_ok=True, token=token
        )

    quant_files: dict[str, dict[str, Any]] = {}
    if getattr(args, "skip_existing_remote", False):
        quant_files.update(_remote_existing_quants(api, spec))

    if with_mmproj:
        mmproj_path = extract_mmproj_gguf(
            spec,
            work_dir,
            Path(args.llama_cpp_dir),
            token=token,
            outtype=args.outtype,
            keep_intermediate=bool(getattr(args, "keep_intermediate", False)),
        )
        if mmproj_path is not None:
            if args.upload:
                api.upload_file(
                    path_or_fileobj=str(mmproj_path),
                    path_in_repo=mmproj_path.name,
                    repo_id=spec["gguf_repo_id"],
                    token=token,
                )
            quant_files["MMPROJ"] = {
                "size": f"{mmproj_path.stat().st_size / 1e9:.2f} GB",
                "size_bytes": mmproj_path.stat().st_size,
                "path": mmproj_path.name,
            }

    modelfile_path = work_dir / "Modelfile"

    def _upload_static_files() -> None:
        if not args.upload:
            return
        # Resolve the Modelfile's GGUF target at upload time so the final
        # call after quantization points at the actual file (including the
        # `-00001-of-0000N.gguf` first shard when the quant was split).
        if "Q4_K_M" in quant_files:
            modelfile_quant = "Q4_K_M"
        else:
            modelfile_quant = next(
                (q for q in EXTENDED_GGUF_QUANTS if q in quant_files),
                next(iter(quant_files), "Q4_K_M"),
            )
        modelfile_name = quant_files.get(modelfile_quant, {}).get(
            "path", f"{spec['file_stem']}-{modelfile_quant}.gguf"
        )
        modelfile_path.write_text(
            render_ollama_modelfile(
                spec["gguf_repo_name"], cka_recipe, gguf_filename=modelfile_name
            ),
            encoding="utf-8",
        )
        api.upload_file(
            path_or_fileobj=str(recipe_path),
            path_in_repo="cka_quant_recipe.json",
            repo_id=spec["gguf_repo_id"],
            token=token,
        )
        api.upload_file(
            path_or_fileobj=str(modelfile_path),
            path_in_repo="Modelfile",
            repo_id=spec["gguf_repo_id"],
            token=token,
        )
        readme = generate_tenet_gguf_model_card(
            model_id,
            spec["base_model"],
            gguf_repo_name=spec["gguf_repo_name"],
            hf_namespace=args.hf_namespace,
            quant_files=quant_files,
            cka_recipe=cka_recipe,
            metrics=metrics,
            is_moe=spec["is_moe"],
            has_mmproj="MMPROJ" in quant_files,
            mmproj_filename=quant_files.get("MMPROJ", {}).get("path", "mmproj-model-f16.gguf"),
        )
        readme_path = work_dir / "README.md"
        readme_path.write_text(readme, encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(readme_path),
            path_in_repo="README.md",
            repo_id=spec["gguf_repo_id"],
            token=token,
        )

    _upload_static_files()

    quantize_bin = Path(args.llama_cpp_dir) / "build" / "bin" / "llama-quantize"
    if args.quants:
        quants = [q.strip() for q in args.quants.split(",") if q.strip()]
    else:
        quants = default_quants_for_model(model_id)
    pending_quants = [
        q for q in quants if not (getattr(args, "skip_existing_remote", False) and q in quant_files)
    ]
    imatrix_path: Path | None = None
    missing_imatrix_args: list[str] = []
    if repair_gguf_compress_ratios(base_gguf, model_config):
        print(f"[compress-ratios] repaired {base_gguf.name}")
    if any(q.startswith(("IQ1", "IQ2", "IQ3_XXS")) for q in pending_quants):
        try:
            imatrix_path = _ensure_imatrix(
                base_gguf,
                work_dir / "imatrix.gguf",
                Path(args.llama_cpp_dir),
                args.threads,
            )
            missing_imatrix_args = _missing_imatrix_tensor_args(base_gguf, imatrix_path)
            if missing_imatrix_args:
                print(
                    f"[imatrix] pinning {len(missing_imatrix_args) // 2} "
                    "non-imatrix weights (e.g. MTP) to Q4_K"
                )
            if args.upload:
                api.upload_file(
                    path_or_fileobj=str(imatrix_path),
                    path_in_repo="imatrix.gguf",
                    repo_id=spec["gguf_repo_id"],
                    token=token,
                )
        except (subprocess.CalledProcessError, RuntimeError) as exc:
            print(
                f"[imatrix] WARNING: llama-imatrix failed ({exc}); "
                "falling back to non-imatrix ladder (IQ2_XS -> Q2_K)"
            )
            imatrix_path = None
            missing_imatrix_args = []
            fallback_quants: list[str] = []
            for q in quants:
                mapped = "Q2_K" if q.startswith(("IQ1", "IQ2", "IQ3_XXS")) else q
                if mapped not in fallback_quants:
                    fallback_quants.append(mapped)
            quants = fallback_quants

    for quant in quants:
        if getattr(args, "skip_existing_remote", False) and quant in quant_files:
            print(f"[skip-remote] {quant}")
            continue
        out_gguf = work_dir / f"{spec['file_stem']}-{quant}.gguf"
        imatrix_args = ["--imatrix", str(imatrix_path)] if imatrix_path is not None else []
        cmd = [
            str(quantize_bin),
            *imatrix_args,
            *build_tensor_type_args(cka_recipe, quant, is_moe=spec["is_moe"]),
            *missing_imatrix_args,
            str(base_gguf),
            str(out_gguf),
            quant,
            str(args.threads),
        ]
        print(f"[quantize] {quant}")
        subprocess.run(cmd, check=True)
        if repair_gguf_compress_ratios(out_gguf, model_config):
            print(f"[compress-ratios] repaired {out_gguf.name}")
        size_bytes = out_gguf.stat().st_size
        if size_bytes > MAX_SINGLE_GGUF_BYTES:
            # HF single-file limit (~50 GB): split into shards instead.
            subprocess.run(
                [
                    str(Path(args.llama_cpp_dir) / "build" / "bin" / "llama-gguf-split"),
                    "--split-max-size",
                    "45G",
                    str(out_gguf),
                    str(work_dir / f"{spec['file_stem']}-{quant}"),
                ],
                check=True,
            )
            shards = sorted(work_dir.glob(f"{spec['file_stem']}-{quant}-[0-9]*-of-[0-9]*.gguf"))
            if len(shards) < 2:
                raise RuntimeError(
                    f"expected split shards for {quant}, found {[s.name for s in shards]}"
                )
            out_gguf.unlink(missing_ok=True)
            total_bytes = sum(s.stat().st_size for s in shards)
            for shard in shards:
                if repair_gguf_compress_ratios(shard, model_config):
                    print(f"[compress-ratios] repaired {shard.name}")
            quant_files[quant] = {
                "size": f"{total_bytes / 1e9:.2f} GB",
                "size_bytes": total_bytes,
                "shard_count": len(shards),
                "shards": [s.name for s in shards],
                "path": shards[0].name,
            }
            for shard in shards:
                if args.upload:
                    api.upload_file(
                        path_or_fileobj=str(shard),
                        path_in_repo=shard.name,
                        repo_id=spec["gguf_repo_id"],
                        token=token,
                    )
                if not args.keep_intermediate:
                    shard.unlink(missing_ok=True)
        else:
            quant_files[quant] = {
                "size": f"{size_bytes / 1e9:.2f} GB",
                "size_bytes": size_bytes,
                "path": out_gguf.name,
            }
            if args.upload:
                api.upload_file(
                    path_or_fileobj=str(out_gguf),
                    path_in_repo=out_gguf.name,
                    repo_id=spec["gguf_repo_id"],
                    token=token,
                )
            if not args.keep_intermediate:
                out_gguf.unlink(missing_ok=True)

    _upload_static_files()  # refresh README with actual file sizes
    if not args.keep_intermediate:
        base_gguf.unlink(missing_ok=True)
        if imatrix_path is not None:
            imatrix_path.unlink(missing_ok=True)


def main() -> None:
    """CLI entry point for the Tenet v2 GGUF ladder builder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-id",
        action="append",
        required=True,
        help="Tenet v2 model id (comma-separated or repeated flag)",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/mnt/nvme/gguf_work"))
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("/mnt/nvme/llama.cpp"))
    parser.add_argument("--quants", default=None)
    parser.add_argument("--outtype", default="bf16")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--hf-namespace", default=DEFAULT_HF_NAMESPACE)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument(
        "--private",
        dest="private",
        action="store_true",
        default=True,
        help=(
            "Create new GGUF repo as private for staging before atomic wave publish (default: True)"
        ),
    )
    parser.add_argument(
        "--public",
        dest="private",
        action="store_false",
        help="Create new GGUF repo as public immediately",
    )
    parser.add_argument("--keep-intermediate", action="store_true")
    parser.add_argument(
        "--ensure-llama-cpp",
        action="store_true",
        help="Clone/update and build llama.cpp before running the ladder",
    )
    parser.add_argument(
        "--skip-existing-remote",
        action="store_true",
        help="Skip quants whose GGUF files already exist in the remote repo",
    )
    parser.add_argument(
        "--mmproj-only",
        action="store_true",
        help="Only extract and upload the multimodal vision projector (mmproj)",
    )
    parser.add_argument(
        "--with-mmproj",
        action="store_true",
        help="Also extract the multimodal vision projector alongside the language ladder",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    model_ids: list[str] = []
    for value in args.model_id:
        model_ids.extend(part.strip() for part in value.split(",") if part.strip())

    token = _load_hf_token()
    if args.upload and not token:
        raise SystemExit("--upload requires HF_TOKEN in the environment or .env")
    if args.dry_run:
        for model_id in model_ids:
            print(json.dumps(resolve_gguf_repo_spec(model_id, args.hf_namespace), indent=2))
        return

    if args.ensure_llama_cpp:
        ensure_llama_cpp(Path(args.llama_cpp_dir))

    for model_id in model_ids:
        spec = resolve_gguf_repo_spec(model_id, args.hf_namespace)
        _process_model(spec, args, token)


if __name__ == "__main__":
    main()
