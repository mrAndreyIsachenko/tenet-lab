"""Paper A (Engram-MoE v5) Host-PLE / mmap PSS / mtp.0 artifact verifier."""

from __future__ import annotations

import json
import re
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

SAFE_PLE_QUANTS = frozenset({"Q8_0", "Q8_1", "Q8_K", "F16", "BF16", "F32", "F64"})
_EXPERT_INDEX_RE = re.compile(r"(?:^|\.)experts\.(\d+)\.")


def _is_ple_name(name: str) -> bool:
    low = name.lower()
    return any(t in low for t in ("per_layer_token_embd", "engram", "ngram", ".ple.", "ple_"))


def _is_mtp_0_name(name: str) -> bool:
    low = name.lower()
    if any(t in low for t in ("mtp.0.", "mtp.layers.0.", "nextn.0.", "blk.mtp.0.")):
        return True
    return "mtp" in low and (".0." in low or "mtp_" in low)


def _infer_expert_count(
    tensors: list[tuple[str, tuple[int, ...], int, str]],
    prefix_pred: Callable[[str], bool],
) -> int | None:
    packed: list[int] = []
    indices: set[int] = set()
    for name, shape, _nbytes, _label in tensors:
        if not prefix_pred(name):
            continue
        low = name.lower()
        match = _EXPERT_INDEX_RE.search(low)
        if match:
            indices.add(int(match.group(1)))
        if len(shape) < 3:
            continue
        is_named = any(t in low for t in ("ffn_gate_exps", "gate_up_proj", "experts", "_exps"))
        if not is_named and max(shape) < 4:
            continue
        if is_named and ("exps" in low or "_exps" in low):
            dim = int(shape[-1])
        elif is_named and "experts" in low and "gate_up_proj" in low:
            dim = int(shape[0])
        else:
            dim = int(shape[-1]) if int(shape[-1]) >= 4 else int(shape[0])
        if dim >= 4 or is_named:
            packed.append(dim)
    if packed:
        return max(packed)
    return len(indices) if indices else None


def _dtype_bytes(dtype: str) -> int:
    tag = dtype.upper()
    if "64" in tag:
        return 8
    if tag in ("BF16", "F16") or tag.endswith("16"):
        return 2
    if tag in ("F32", "I32", "U32"):
        return 4
    if tag in ("F8", "I8", "U8") or tag.startswith(("FP8", "F8")):
        return 1
    return 1


def _read_safetensors_tensors(
    model_dir: Path,
) -> list[tuple[str, tuple[int, ...], int, str]]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        names = sorted({str(v) for v in (index.get("weight_map") or {}).values()})
        files = [model_dir / name for name in names]
    else:
        files = sorted(model_dir.glob("*.safetensors"))
    out: dict[str, tuple[str, tuple[int, ...], int, str]] = {}
    for shard in files:
        if not shard.is_file():
            continue
        with shard.open("rb") as fh:
            head = fh.read(8)
            if len(head) < 8:
                continue
            (length,) = struct.unpack("<Q", head)
            header = json.loads(fh.read(int(length)).decode("utf-8"))
        for name, meta in header.items():
            if name == "__metadata__" or not isinstance(meta, dict) or name in out:
                continue
            dtype = str(meta.get("dtype", "BF16"))
            shape = tuple(int(d) for d in (meta.get("shape") or []))
            offsets = meta.get("data_offsets")
            if isinstance(offsets, list) and len(offsets) == 2:
                nbytes = int(offsets[1]) - int(offsets[0])
            else:
                n = 1
                for dim in shape:
                    n *= dim
                nbytes = n * _dtype_bytes(dtype)
            out[name] = (name, shape, max(0, int(nbytes)), dtype)
    return list(out.values())


def _gguf_tensors(
    target_path: Path,
) -> tuple[list[tuple[str, tuple[int, ...], int, str]], bool, list[str]]:
    from sml.inspect_cli import (
        _merge_readers,
        _quant_label,
        _read_gguf,
        _shard_group_filenames,
    )

    siblings = [e.name for e in target_path.parent.iterdir()]
    names = _shard_group_filenames(target_path.name, siblings)
    shard_paths = [target_path.parent / n for n in names if (target_path.parent / n).is_file()]
    if not shard_paths:
        shard_paths = [target_path]
    readers = [_read_gguf(shard) for shard in shard_paths]
    mmap_ok = all(
        int(getattr(r, "data_offset", 0)) % max(1, int(getattr(r, "alignment", 32))) == 0
        for r in readers
    )
    reader = _merge_readers(readers) if len(readers) > 1 else readers[0]
    tensors: list[tuple[str, tuple[int, ...], int, str]] = []
    for tensor in getattr(reader, "tensors", []):
        raw_shape = getattr(tensor, "shape", None)
        if raw_shape is None:
            raw_shape = getattr(tensor, "dims", None) or ()
        shape = tuple(int(d) for d in raw_shape)
        nbytes = int(getattr(tensor, "n_bytes", 0) or 0)
        tensors.append((str(tensor.name), shape, nbytes, _quant_label(tensor.tensor_type)))
    return tensors, mmap_ok, [str(p) for p in shard_paths]


def verify_ple_and_mtp_artifact(target_path: Path | str) -> dict[str, Any]:
    """Verify Host-PLE precision, mmap alignment/PSS, and mtp.0 expert parity."""
    path = Path(target_path)
    is_gguf = path.is_file()
    if is_gguf:
        tensors, mmap_alignment_ok, shards = _gguf_tensors(path)
    elif path.is_dir():
        tensors = _read_safetensors_tensors(path)
        mmap_alignment_ok = True
        shards = sorted({str(p) for p in path.glob("*.safetensors")}) or [str(path)]
    else:
        raise FileNotFoundError(f"PLE verification target not found: {target_path}")

    total_bytes = sum(t[2] for t in tensors)
    ple_tensors = [t for t in tensors if _is_ple_name(t[0])]
    mtp_0_tensors = [t for t in tensors if _is_mtp_0_name(t[0])]
    ple_bytes = sum(t[2] for t in ple_tensors)
    mtp_bytes = sum(t[2] for t in mtp_0_tensors)
    ple_tensor_count = len(ple_tensors)
    ple_quants = sorted({t[3] for t in ple_tensors})
    if ple_tensor_count == 0:
        ple_precision_ok = True
    elif is_gguf:
        ple_precision_ok = all(q in SAFE_PLE_QUANTS for q in ple_quants)
    else:
        ple_precision_ok = all(q.upper() in SAFE_PLE_QUANTS for q in ple_quants)

    engram_sibling = (
        path.parent / (path.stem + ".engram") if is_gguf else path.parent / (path.name + ".engram")
    )
    host_ple_split_ready = bool(len(shards) >= 2 or engram_sibling.exists() or ple_tensor_count > 0)
    estimated_host_pss_mib = round(ple_bytes / (1024 * 1024), 2)
    estimated_gpu_vram_mib = round(max(0, total_bytes - ple_bytes) / (1024 * 1024), 2)

    def _backbone_pred(name: str) -> bool:
        low = name.lower()
        return not _is_mtp_0_name(name) and (
            low.startswith("blk.0.") or "layers.0." in low or low.startswith("layers.0.")
        )

    def _mtp_pred(name: str) -> bool:
        low = name.lower()
        return _is_mtp_0_name(name) and any(
            t in low for t in ("mtp.0.", "mtp.layers.0.", "nextn.0.", "blk.mtp.0.")
        )

    backbone_experts = _infer_expert_count(tensors, _backbone_pred)
    mtp_synced_experts = _infer_expert_count(tensors, _mtp_pred)
    mtp_head_present = len(mtp_0_tensors) > 0
    mtp_expert_parity_ok = (
        True
        if not mtp_head_present or backbone_experts is None or mtp_synced_experts is None
        else mtp_synced_experts == backbone_experts
    )

    if ple_tensor_count == 0:
        llama_cli_ot_flag = ""
    elif is_gguf or any("per_layer_token_embd" in t[0].lower() for t in ple_tensors):
        llama_cli_ot_flag = '-ot "per_layer_token_embd\\.weight=CPU"'
    else:
        llama_cli_ot_flag = '-ot "\\.ple\\.=CPU"'

    findings: list[str] = []
    if ple_tensor_count == 0:
        findings.append("no_ple_tensors_detected")
    if not ple_precision_ok:
        findings.append(f"sub_q8_ple_quant:{ple_quants}")
    if not mmap_alignment_ok:
        findings.append("unaligned_gguf_data_offset")
    if not mtp_expert_parity_ok:
        findings.append(f"mtp_expert_desync:{mtp_synced_experts}!={backbone_experts}")

    passed = bool(ple_precision_ok and mmap_alignment_ok and mtp_expert_parity_ok)
    return {
        "schema": "tenet.ple_verify.v1",
        "target": str(target_path),
        "passed": passed,
        "ple_tensor_count": ple_tensor_count,
        "ple_bytes": ple_bytes,
        "ple_quants": ple_quants,
        "ple_precision_ok": ple_precision_ok,
        "host_ple_split_ready": host_ple_split_ready,
        "mmap_alignment_ok": mmap_alignment_ok,
        "estimated_host_pss_mib": estimated_host_pss_mib,
        "estimated_gpu_vram_mib": estimated_gpu_vram_mib,
        "llama_cli_ot_flag": llama_cli_ot_flag,
        "mtp_head_present": mtp_head_present,
        "mtp_0_tensor_count": len(mtp_0_tensors),
        "mtp_bytes": mtp_bytes,
        "backbone_experts": backbone_experts,
        "mtp_synced_experts": mtp_synced_experts,
        "mtp_expert_parity_ok": mtp_expert_parity_ok,
        "findings": findings,
    }
