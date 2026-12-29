"""CLI parser and runner for `tenet inspect <file.gguf | hf-repo>`.

A fast MoE/Dense GGUF quantization health X-ray. The module deliberately avoids
importing ``torch`` (and anything that imports it at module import time) so the
command stays usable on machines that only need to inspect downloaded weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import re
import struct
import sys
import tempfile
import types
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "tenet.inspect.v1"
EX_CONFIG = 78
RANGE_LIMIT = 16 * 1024 * 1024
SECONDARY_RANGE_LIMIT = 4 * 1024 * 1024

ROLE_ORDER = (
    "router",
    "routed_experts",
    "shared_expert",
    "dense_ffn",
    "attention",
    "embeddings_output",
    "engram_ple",
    "mtp_nextn",
    "other",
)


def build_inspect_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``tenet inspect``."""
    parser = argparse.ArgumentParser(
        prog="tenet inspect",
        description=(
            "Fast MoE/Dense GGUF quantization health X-ray: classifies tensors "
            "by role and flags over-quantized routers, shared experts, and MTP heads."
        ),
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Local .gguf file path or Hugging Face repo ID (owner/repo)",
    )
    parser.add_argument(
        "--hf-cache-dir",
        default=None,
        help="Override Hugging Face hub cache directory for zero-arg local scan",
    )
    parser.add_argument(
        "--file",
        default=None,
        help="Optional .gguf filename or substring when target is an HF repo",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional Hugging Face revision (branch, tag, or commit)",
    )
    parser.add_argument(
        "--fail-on",
        choices=("none", "warn", "critical"),
        default="none",
        help="Exit with code 1 when the verdict matches this level (for CI gates)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable tenet.inspect.v1 JSON report to stdout",
    )
    parser.add_argument(
        "--require-tools",
        action="store_true",
        default=False,
        help=(
            "Emit a WARN finding if the GGUF chat template lacks "
            "tool/function-calling support for coding agents"
        ),
    )
    parser.add_argument(
        "--vram-gib",
        type=float,
        default=None,
        help=(
            "GPU VRAM budget in GiB; adds fits_full_gpu / "
            "fits_with_engram_cpu_offload verdicts to memory_fit"
        ),
    )
    parser.add_argument(
        "--fix-template",
        action="store_true",
        help="Repair known tokenizer.chat_template bugs in a local .gguf file",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output .gguf path for --fix-template (use --in-place to overwrite)",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Rewrite the input .gguf in place when used with --fix-template",
    )
    parser.add_argument(
        "--fix-ollama",
        action="store_true",
        help=(
            "Repair corrupted hf.co Ollama TEMPLATE and poisoned PARAMS stop "
            "layers without copying weights"
        ),
    )
    parser.add_argument(
        "--ollama-dir",
        default=None,
        help=("Override Ollama models directory (defaults to $OLLAMA_MODELS or ~/.ollama/models)"),
    )
    return parser


def _classify_role(name: str) -> str:
    lower = name.lower()
    if "mtp" in lower or "nextn" in lower:
        return "mtp_nextn"
    if "ffn_gate_inp" in name or "router" in name:
        return "router"
    if "_exps" in name or "experts." in name:
        return "routed_experts"
    if "_shexp" in name or "shared_expert" in name:
        return "shared_expert"
    if "ffn_" in name:
        return "dense_ffn"
    if "attn_" in name or "ssm_" in name:
        return "attention"
    if (
        "per_layer_token_embd" in lower
        or "engram" in lower
        or "ngram" in lower
        or lower.startswith("ple.")
        or ".ple_" in lower
    ):
        return "engram_ple"
    if "token_embd" in name or name == "output.weight":
        return "embeddings_output"
    return "other"


_HF_SCHEME = "hf://"
_HF_HTTP_PREFIXES = ("https://huggingface.co/", "http://huggingface.co/")


def _looks_like_hf_uri(target: str) -> bool:
    """True when ``target`` is an ``hf://`` or huggingface.co HTTP URI."""
    raw = str(target)
    return raw.startswith(_HF_SCHEME) or raw.startswith(_HF_HTTP_PREFIXES)


def normalize_hf_target(
    target: str,
    filename: str | None = None,
    revision: str | None = None,
) -> tuple[str, str | None, str | None] | None:
    """Normalize flexible HF URIs into ``(repo_id, filename, revision)``.

    Returns ``None`` when ``target`` is not a recognized HF reference.
    Explicit ``filename``/``revision`` arguments win over URL-inferred values.
    """
    raw = str(target).strip()
    if not raw:
        return None

    if raw.startswith(_HF_SCHEME):
        rest = raw[len(_HF_SCHEME) :].strip("/")
        segments = [seg for seg in rest.split("/") if seg]
        if len(segments) < 2:
            return None
        owner = segments[0]
        repo_seg = segments[1]
        revision_from_url = None
        if "@" in repo_seg:
            repo_name, revision_from_url = repo_seg.split("@", 1)
            if not repo_name or not revision_from_url:
                return None
        else:
            repo_name = repo_seg
        if not owner or not repo_name or "@" in owner:
            return None
        repo_id = f"{owner}/{repo_name}"
        path = "/".join(segments[2:]) if len(segments) > 2 else None
        rev = revision if revision is not None else revision_from_url
        fname = filename if filename is not None else path
        return repo_id, fname, rev

    for prefix in _HF_HTTP_PREFIXES:
        if raw.startswith(prefix):
            rest = raw[len(prefix) :]
            segments = [seg for seg in rest.split("/") if seg]
            if len(segments) < 2 or not segments[0] or not segments[1]:
                return None
            repo_id = f"{segments[0]}/{segments[1]}"
            revision_from_url: str | None = None
            path: str | None = None
            if len(segments) >= 4 and segments[2] in ("tree", "blob", "resolve"):
                revision_from_url = segments[3]
                if len(segments) > 4:
                    path = "/".join(segments[4:])
            elif len(segments) > 2:
                path = "/".join(segments[2:])
            rev = revision if revision is not None else revision_from_url
            fname = filename if filename is not None else path
            return repo_id, fname, rev

    parts = raw.split("/")
    if len(parts) == 2 and parts[0] and parts[1] and not raw.startswith((".", "/")):
        return raw, filename, revision
    return None


_BUILTIN_GGML_QUANTS: dict[int, tuple[str, tuple[int, int]]] = {
    0: ("F32", (1, 4)),
    1: ("F16", (1, 2)),
    2: ("Q4_0", (32, 18)),
    3: ("Q4_1", (32, 20)),
    6: ("Q5_0", (32, 22)),
    7: ("Q5_1", (32, 24)),
    8: ("Q8_0", (32, 34)),
    9: ("Q8_1", (32, 40)),
    10: ("Q2_K", (256, 84)),
    11: ("Q3_K", (256, 110)),
    12: ("Q4_K", (256, 144)),
    13: ("Q5_K", (256, 176)),
    14: ("Q6_K", (256, 210)),
    15: ("Q8_K", (256, 292)),
    16: ("IQ2_XXS", (256, 66)),
    17: ("IQ2_XS", (256, 74)),
    18: ("IQ3_XXS", (256, 98)),
    19: ("IQ1_S", (256, 50)),
    20: ("IQ4_NL", (32, 18)),
    21: ("IQ3_S", (256, 110)),
    22: ("IQ2_S", (256, 82)),
    23: ("IQ4_XS", (256, 136)),
    24: ("I8", (1, 1)),
    25: ("I16", (1, 2)),
    26: ("I32", (1, 4)),
    27: ("I64", (1, 8)),
    28: ("F64", (1, 8)),
    29: ("IQ1_M", (256, 56)),
    30: ("BF16", (1, 2)),
    34: ("TQ1_0", (256, 54)),
    35: ("TQ2_0", (256, 66)),
    39: ("MXFP4", (32, 17)),
    40: ("NVFP4", (64, 36)),
    41: ("Q1_0", (128, 18)),
    42: ("Q2_0", (64, 18)),
    43: ("F8_E4M3", (1, 1)),
    143: ("PTQ1_0", (128, 28)),
}

_QUANT_SCALE_SUFFIXES = (".scale", ".input_scale", ".k_scale", ".v_scale")


def _is_quant_scale_tensor(name: str) -> bool:
    return name.endswith(_QUANT_SCALE_SUFFIXES)


def _quant_label(tensor_type: Any, gguf_mod: Any = None) -> str:
    if hasattr(tensor_type, "name"):
        return str(tensor_type.name)
    try:
        code = int(tensor_type)
    except (ValueError, TypeError):
        return str(tensor_type)
    if code in _BUILTIN_GGML_QUANTS:
        return _BUILTIN_GGML_QUANTS[code][0]
    try:
        if gguf_mod is None:
            import gguf as gguf_mod
        return gguf_mod.GGMLQuantizationType(code).name
    except Exception:
        return f"GGML_TYPE_{code}"


def _metadata_value(reader: Any, key: str) -> Any:
    field = None
    try:
        field = reader.get_field(key)
    except (KeyError, AttributeError):
        field = None
    if field is None:
        fields = getattr(reader, "fields", {}) or {}
        field = fields.get(key)
    if field is None:
        return None
    contents = getattr(field, "contents", None)
    if contents is None:
        return field
    try:
        value = contents()
    except (AttributeError, TypeError):
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _metadata_int(reader: Any, key: str) -> int | None:
    value = _metadata_value(reader, key)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _summary(tensors: list[dict[str, Any]]) -> dict[str, Any]:
    if not tensors:
        return {
            "tensor_count": 0,
            "tensor_bytes": 0,
            "total_gib": 0.0,
            "avg_bpw": 0.0,
            "min_bpw": 0.0,
            "max_bpw": 0.0,
            "quant_types": [],
        }
    primary = [item for item in tensors if not _is_quant_scale_tensor(str(item.get("name", "")))]
    stat_items = primary or tensors
    bpws = [float(item["bpw"]) for item in stat_items]
    quant_types = sorted({str(item["quant_type"]) for item in stat_items})
    tensor_bytes = sum(int(item["n_bytes"]) for item in tensors)
    stat_bytes = sum(int(item["n_bytes"]) for item in stat_items)
    stat_elems = sum(int(item.get("n_elements", 0)) for item in stat_items)
    avg_bpw = (float(stat_bytes) * 8.0) / stat_elems if stat_elems > 0 else (sum(bpws) / len(bpws))
    return {
        "tensor_count": len(stat_items),
        "tensor_bytes": tensor_bytes,
        "total_gib": round(tensor_bytes / (1024.0**3), 3),
        "avg_bpw": round(avg_bpw, 3),
        "min_bpw": round(min(bpws), 3),
        "max_bpw": round(max(bpws), 3),
        "quant_types": quant_types,
    }


_SCALAR_FMTS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}


def _read_gguf(path: Path, gguf_mod: Any = None) -> Any:
    """Read a GGUF v2/v3 header via mmap without materializing large arrays."""
    with open(path, "rb") as fh:
        file_size = os.fstat(fh.fileno()).st_size
        if file_size < 24:
            raise EOFError("Truncated GGUF header")
        map_size = min(file_size, 64 * 1024 * 1024)
        mm = mmap.mmap(fh.fileno(), map_size, access=mmap.ACCESS_READ)
        try:
            if mm[:4] != b"GGUF":
                raise ValueError(f"Not a GGUF file: {path}")
            v_le = struct.unpack_from("<I", mm, 4)[0]
            if v_le in (2, 3):
                endian = "<"
            elif struct.unpack_from(">I", mm, 4)[0] in (2, 3):
                endian = ">"
            else:
                import gguf

                return gguf.GGUFReader(str(path))

            unpack_u64 = struct.Struct(f"{endian}Q").unpack_from
            unpack_u32 = struct.Struct(f"{endian}I").unpack_from
            scalar_structs = {
                code: struct.Struct(f"{endian}{fmt}") for code, fmt in _SCALAR_FMTS.items()
            }
            scalar_sizes = {code: st.size for code, st in scalar_structs.items()}

            def _need(at: int, count: int) -> None:
                if at < 0 or count < 0 or at + count > map_size:
                    raise EOFError("Truncated GGUF header")

            def _skip_array(at: int) -> int:
                _need(at, 12)
                elem_type = unpack_u32(mm, at)[0]
                count = unpack_u64(mm, at + 4)[0]
                cur = at + 12
                width = scalar_sizes.get(elem_type)
                if width is not None:
                    cur += count * width
                    _need(at + 12, count * width)
                    return cur
                if elem_type == 8:
                    if count > (map_size - cur) // 8:
                        raise EOFError("Truncated GGUF header")
                    for _ in range(count):
                        _need(cur, 8)
                        slen = unpack_u64(mm, cur)[0]
                        cur += 8
                        _need(cur, slen)
                        cur += slen
                    return cur
                if elem_type == 9:
                    if count > (map_size - cur) // 12:
                        raise EOFError("Truncated GGUF header")
                    for _ in range(count):
                        cur = _skip_array(cur)
                    return cur
                raise ValueError(f"Unsupported GGUF array element type {elem_type}")

            n_tensors, n_kv = struct.unpack_from(f"{endian}QQ", mm, 8)
            pos = 24
            fields: dict[str, Any] = {}
            for _ in range(n_kv):
                entry_off = pos
                _need(pos, 8)
                klen = unpack_u64(mm, pos)[0]
                pos += 8
                _need(pos, klen)
                key = bytes(mm[pos : pos + klen]).decode("utf-8", errors="replace")
                pos += klen
                _need(pos, 4)
                vtype = unpack_u32(mm, pos)[0]
                pos += 4
                st = scalar_structs.get(vtype)
                if st is not None:
                    _need(pos, st.size)
                    val = st.unpack_from(mm, pos)[0]
                    pos += st.size
                    fields[key] = types.SimpleNamespace(offset=entry_off, contents=lambda v=val: v)
                elif vtype == 8:
                    val_len_off = pos
                    _need(pos, 8)
                    slen = unpack_u64(mm, pos)[0]
                    pos += 8
                    _need(pos, slen)
                    sval = bytes(mm[pos : pos + slen]).decode("utf-8", errors="replace")
                    pos += slen
                    fields[key] = types.SimpleNamespace(
                        offset=entry_off,
                        val_len_off=val_len_off,
                        orig_len=slen,
                        contents=lambda v=sval: v,
                    )
                elif vtype == 9:
                    arr_val: Any = None
                    if not key.startswith("tokenizer.") and pos + 12 <= map_size:
                        elem_type = unpack_u32(mm, pos)[0]
                        alen = unpack_u64(mm, pos + 4)[0]
                        est = scalar_structs.get(elem_type)
                        if (
                            est is not None
                            and alen <= 4096
                            and pos + 12 + alen * est.size <= map_size
                        ):
                            arr_val = list(
                                struct.unpack_from(
                                    f"{endian}{alen}{_SCALAR_FMTS[elem_type]}", mm, pos + 12
                                )
                            )
                    pos = _skip_array(pos)
                    fields[key] = types.SimpleNamespace(
                        offset=entry_off, contents=lambda v=arr_val: v
                    )
                else:
                    raise ValueError(f"Unsupported GGUF metadata type {vtype}")

            tensor_meta: list[tuple[str, list[int], int, int]] = []
            seen_names: set[str] = set()
            for _ in range(n_tensors):
                _need(pos, 8)
                tlen = unpack_u64(mm, pos)[0]
                pos += 8
                _need(pos, tlen)
                tname = bytes(mm[pos : pos + tlen]).decode("utf-8", errors="replace")
                pos += tlen
                if tname in seen_names:
                    raise ValueError(f"Found duplicated tensor with name {tname}")
                seen_names.add(tname)
                _need(pos, 4)
                n_dims = unpack_u32(mm, pos)[0]
                pos += 4
                _need(pos, 8 * n_dims)
                dims = list(struct.unpack_from(f"{endian}{n_dims}Q", mm, pos))
                pos += 8 * n_dims
                _need(pos, 4)
                raw_code = unpack_u32(mm, pos)[0]
                pos += 4
                _need(pos, 8)
                rel_off = unpack_u64(mm, pos)[0]
                pos += 8
                tensor_meta.append((tname, dims, raw_code, rel_off))

            e_hdr = pos
            alignment = 32
            align_field = fields.get("general.alignment")
            if align_field is not None:
                try:
                    align_val = int(align_field.contents())
                except (TypeError, ValueError):
                    align_val = 0
                if align_val > 0:
                    alignment = align_val
            data_offset = ((e_hdr + alignment - 1) // alignment) * alignment
            total_data = max(0, file_size - data_offset)
            ordered = sorted(
                (rel_off, idx) for idx, (_n, _d, _c, rel_off) in enumerate(tensor_meta)
            )
            next_off_by_idx: dict[int, int] = {}
            for order_pos, (off, idx) in enumerate(ordered):
                nxt = ordered[order_pos + 1][0] if order_pos + 1 < len(ordered) else total_data
                next_off_by_idx[idx] = max(off, nxt)

            tensors: list[Any] = []
            for idx, (tname, dims, raw_code, rel_off) in enumerate(tensor_meta):
                n_elems = int(math.prod(dims)) if dims else 0
                qtype: Any = raw_code
                if raw_code in _BUILTIN_GGML_QUANTS:
                    block_size, type_size = _BUILTIN_GGML_QUANTS[raw_code][1]
                    n_bytes = (n_elems * type_size) // block_size
                else:
                    n_bytes = max(0, next_off_by_idx.get(idx, rel_off) - rel_off)
                    try:
                        if gguf_mod is None:
                            import gguf as gguf_mod
                        quant_sizes = getattr(gguf_mod, "GGML_QUANT_SIZES", {})
                        qenum = gguf_mod.GGMLQuantizationType(raw_code)
                        if qenum in quant_sizes:
                            block_size, type_size = quant_sizes[qenum]
                            n_bytes = (n_elems * int(type_size)) // int(block_size)
                            qtype = qenum
                    except Exception:
                        pass
                tensors.append(
                    types.SimpleNamespace(
                        name=tname,
                        tensor_type=qtype,
                        shape=dims,
                        n_elements=n_elems,
                        n_bytes=n_bytes,
                        data_offset=int(data_offset + rel_off),
                    )
                )

            return types.SimpleNamespace(
                fields=fields,
                get_field=fields.get,
                tensors=tensors,
                data_offset=data_offset,
                header_end=e_hdr,
                alignment=alignment,
                byte_order=("S" if endian == ">" else "<"),
            )
        finally:
            mm.close()


def _sibling_value(sibling: Any, key: str, default: Any = None) -> Any:
    if isinstance(sibling, dict):
        return sibling.get(key, default)
    return getattr(sibling, key, default)


SHARD_NAME_RE = re.compile(r"^(.*)-(\d+)-of-(\d+)\.gguf$", re.IGNORECASE)


def _shard_group_filenames(primary_name: str, candidate_names: Sequence[str]) -> list[str]:
    """Return the full multi-shard group for ``primary_name`` (index-sorted).

    When ``primary_name`` is not a ``<prefix>-<idx>-of-<total>.gguf`` shard (or
    no sibling shards are present), returns ``[primary_name]`` unchanged.
    """
    match = SHARD_NAME_RE.match(primary_name)
    if match is None:
        return [primary_name]
    prefix, _idx, total = match.group(1), match.group(2), match.group(3)
    pattern = re.compile(
        rf"^{re.escape(prefix)}-(\d+)-of-{re.escape(total)}\.gguf$",
        re.IGNORECASE,
    )
    found: dict[int, str] = {}
    for candidate in candidate_names:
        candidate_match = pattern.match(str(candidate))
        if candidate_match is None:
            continue
        found.setdefault(int(candidate_match.group(1)), str(candidate))
    if not found:
        return [primary_name]
    return [found[idx] for idx in sorted(found)]


def _download_hf_prefix(
    repo_id: str,
    filename: str,
    revision: str | None,
    expected_size: int | None = None,
    range_limit: int = RANGE_LIMIT,
) -> Path:
    token = os.environ.get("HF_TOKEN")
    try:
        import huggingface_hub

        if not token:
            get_token = getattr(huggingface_hub, "get_token", None)
            token = get_token() if get_token else None
        url = huggingface_hub.hf_hub_url(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
        )
    except ImportError:
        rev_seg = urllib.parse.quote(revision or "main", safe="")
        file_seg = urllib.parse.quote(filename, safe="/")
        url = f"https://huggingface.co/{repo_id}/resolve/{rev_seg}/{file_seg}"
    request = urllib.request.Request(url)
    request.add_header("Range", f"bytes=0-{range_limit - 1}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=20.0) as response:
        payload = response.read(range_limit)
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as handle:
        handle.write(payload)
        handle.flush()
        if expected_size is not None and expected_size > len(payload):
            os.ftruncate(handle.fileno(), expected_size)
        return Path(handle.name)


def _is_auxiliary_gguf(rfilename: str) -> bool:
    low = rfilename.lower()
    base = low.rsplit("/", 1)[-1]
    if "mmproj" in low:
        return True
    if low.startswith(("mtp/", "dflash/", "patch-", "lora/")):
        return True
    if base.startswith(("dflash-", "mtp-", "draft-", "gguf_lora", "lora-")):
        return True
    return "imatrix" in base or "vocab" in base


def _is_secondary_shard(rfilename: str) -> bool:
    match = re.search(r"-(\d+)-of-(\d+)\.gguf$", rfilename.lower())
    return bool(match and int(match.group(1)) > 1)


def _select_hf_sibling(siblings: list[Any], filename: str | None) -> tuple[str, int | None]:
    candidates = [
        sibling
        for sibling in siblings
        if str(_sibling_value(sibling, "rfilename", "")).lower().endswith(".gguf")
    ]
    if filename:
        matched = [
            sibling
            for sibling in candidates
            if filename in str(_sibling_value(sibling, "rfilename", ""))
        ]
        if not matched:
            raise FileNotFoundError(f"GGUF file not found in repo: {filename}")
        non_aux = [
            s
            for s in matched
            if not _is_auxiliary_gguf(str(_sibling_value(s, "rfilename", "")))
            and not _is_secondary_shard(str(_sibling_value(s, "rfilename", "")))
        ]
        chosen = (non_aux or matched)[0]
    else:
        non_mmproj = [
            sibling
            for sibling in candidates
            if "mmproj" not in str(_sibling_value(sibling, "rfilename", "")).lower()
        ]
        primary = [
            sibling
            for sibling in non_mmproj
            if not _is_auxiliary_gguf(str(_sibling_value(sibling, "rfilename", "")))
            and not _is_secondary_shard(str(_sibling_value(sibling, "rfilename", "")))
        ]
        pool = (
            primary
            or [
                s
                for s in non_mmproj
                if not _is_secondary_shard(str(_sibling_value(s, "rfilename", "")))
            ]
            or non_mmproj
        )
        if not pool:
            raise FileNotFoundError("No .gguf files found in Hugging Face repo")
        chosen = pool[0]
        tiers = (
            "q4_k_m",
            "q4_k_l",
            "q4_k_s",
            "q4_k",
            "iq4_xs",
            "iq4_nl",
            "q4_0",
            "4bit",
            "q5_k_m",
            "q5_k",
            "q6_k",
            "q8_0",
            "iq3_m",
            "q3_k_m",
            "bf16",
            "f16",
        )
        for tier in tiers:
            tier_hits = [s for s in pool if tier in str(_sibling_value(s, "rfilename", "")).lower()]
            if tier_hits:
                tier_hits.sort(
                    key=lambda s: (
                        1 if "-00001-of-" in str(_sibling_value(s, "rfilename", "")).lower() else 0,
                        1 if "ud-" in str(_sibling_value(s, "rfilename", "")).lower() else 0,
                    )
                )
                chosen = tier_hits[0]
                break
    size = _sibling_value(chosen, "size")
    return str(_sibling_value(chosen, "rfilename", "")), int(size) if size else None


def _merge_readers(readers: list[Any]) -> Any:
    """Combine tensors across shard readers, deduplicating by tensor name."""
    if len(readers) == 1:
        return readers[0]
    seen: set[str] = set()
    tensors: list[Any] = []
    for reader in readers:
        for tensor in getattr(reader, "tensors", None) or []:
            name = str(tensor.name)
            if name in seen:
                continue
            seen.add(name)
            tensors.append(tensor)
    primary = readers[0]
    for candidate in readers:
        if (
            _metadata_value(candidate, "general.architecture") is not None
            or _extract_chat_template(candidate) is not None
        ):
            primary = candidate
            break
    merged = types.SimpleNamespace(tensors=tensors)
    for attr in ("fields", "get_field", "data"):
        if hasattr(primary, attr):
            setattr(merged, attr, getattr(primary, attr))
    return merged


def _resolve_hf(
    target: str,
    filename: str | None,
    revision: str | None,
) -> tuple[Any, list[Path], list[str], int | None]:
    try:
        import huggingface_hub

        api = huggingface_hub.HfApi()
        info = api.model_info(target, revision=revision, files_metadata=True)
        siblings = list(info.siblings or [])
    except ImportError:
        rev_suffix = f"/revision/{urllib.parse.quote(revision, safe='')}" if revision else ""
        api_url = f"https://huggingface.co/api/models/{target}{rev_suffix}?blobs=true"
        req = urllib.request.Request(api_url)
        token = os.environ.get("HF_TOKEN")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        siblings = list(payload.get("siblings") or [])
    resolved_name, size = _select_hf_sibling(siblings, filename)
    all_names = [str(_sibling_value(s, "rfilename", "")) for s in siblings]
    sizes: dict[str, int] = {}
    for sibling in siblings:
        sibling_size = _sibling_value(sibling, "size")
        if sibling_size:
            sizes[str(_sibling_value(sibling, "rfilename", ""))] = int(sibling_size)
    group = _shard_group_filenames(resolved_name, all_names)
    temp_paths: list[Path] = []
    readers: list[Any] = []
    known_sizes = True
    total_size = 0
    for name in group:
        expected = sizes.get(name)
        if _is_secondary_shard(name):
            local = _download_hf_prefix(
                target,
                name,
                revision,
                expected_size=expected,
                range_limit=SECONDARY_RANGE_LIMIT,
            )
            try:
                shard_reader = _read_gguf(local)
            except Exception:
                local.unlink(missing_ok=True)
                local = _download_hf_prefix(
                    target,
                    name,
                    revision,
                    expected_size=expected,
                    range_limit=RANGE_LIMIT,
                )
                shard_reader = _read_gguf(local)
        else:
            local = _download_hf_prefix(target, name, revision, expected_size=expected)
            shard_reader = _read_gguf(local)
        temp_paths.append(local)
        readers.append(shard_reader)
        if expected is not None:
            total_size += expected
        else:
            known_sizes = False
            total_size += local.stat().st_size
    if not known_sizes:
        total_size = None if size is None else total_size
    reader = _merge_readers(readers)
    return (
        reader,
        temp_paths,
        group,
        (total_size if known_sizes else (size if size is not None else None)),
    )


def _parse_metadata(reader: Any) -> tuple[str, int | None, int | None]:
    arch = _metadata_value(reader, "general.architecture")
    architecture = str(arch) if arch is not None else "unknown"
    block_count = _metadata_int(reader, f"{architecture}.block_count")
    context_length = _metadata_int(reader, f"{architecture}.context_length")
    if context_length is None:
        context_length = _metadata_int(reader, f"{architecture}.context_length_train")
    return architecture, block_count, context_length


def _extract_chat_template(reader: Any) -> str | None:
    for key in (
        "tokenizer.chat_template",
        "tokenizer.chat_template.tool_use",
        "tokenizer.chat_template.default",
    ):
        value = _metadata_value(reader, key)
        if isinstance(value, str) and value.strip():
            return value
    return None


BUG_BOOL = (
    "args_value | tojson | safe if args_value is mapping or "
    "(args_value is sequence and args_value is not string) else args_value | string"
)
FIX_BOOL = "args_value | string if args_value is string else args_value | tojson | safe"
BUG_B_SYS_GUARD = (
    'loop.index0 >= num_sys and message.role != "system" and message.role != "developer"'
)
FIX_B_SYS_GUARD = "loop.index0 >= num_sys"
BUG_B_USER_MARKER = '{%- if message.role == "user" %}'
BUG_B_USER_RE = re.compile(
    r"(\{%-\s*if\s+message\.role\s*==\s*\"user\"\s*%\}\s*\n)"
    r"(\s*)\{\{-\s*'<\|im_start\|>'\s*\+\s*message\.role\s*\+\s*'\\n'\s*\+\s*content"
    r"\s*\+\s*'<\|im_end\|>'(?:\s*\+\s*'\\n')?\s*\}\}"
)
BUG_C_MARKER = "<|channel>thought"
BUG_C1 = (
    "(loop.index0 > ns_turn.last_user_idx) or (preserve_thinking and message.get('tool_calls'))"
)
FIX_C1 = "(preserve_thinking | default(false))"
BUG_C2 = "thinking_text and loop.index0 > ns_turn.last_user_idx and message.get('tool_calls')"
FIX_C2 = "thinking_text and (preserve_thinking | default(false)) and message.get('tool_calls')"

REPAIR_MESSAGES = {
    "chat_template_python_bool_null_args": (
        "chat_template serializes boolean/null tool arguments as Python True/None "
        "instead of JSON true/null (fix via --fix-template)."
    ),
    "chat_template_drops_midturn_system": (
        "chat_template silently drops mid-conversation system/developer messages "
        "after header turns (fix via --fix-template)."
    ),
    "chat_template_multiturn_thought_echo": (
        "chat_template re-injects prior assistant <|channel>thought blocks across "
        "multi-step tool calls, risking repetition loops (fix via --fix-template)."
    ),
}


def repair_chat_template(template: str) -> tuple[str, list[str]]:
    """Return ``(patched_template, applied_fix_codes)`` for known template bugs."""
    patched = template
    applied: list[str] = []

    if BUG_BOOL in patched:
        patched = patched.replace(BUG_BOOL, FIX_BOOL)
        applied.append("chat_template_python_bool_null_args")

    if BUG_B_SYS_GUARD in patched and BUG_B_USER_MARKER in patched:
        patched = patched.replace(BUG_B_SYS_GUARD, FIX_B_SYS_GUARD)
        replacement = (
            '{%- if message.role == "user" or message.role == "system" '
            'or message.role == "developer" %}\n'
            "\\2{{- '<|im_start|>' + ('system' if message.role == 'developer' "
            "else message.role) + '\\n' + content + '<|im_end|>' + '\\n' }}"
        )
        patched, count = BUG_B_USER_RE.subn(replacement, patched, count=1)
        if count == 0:
            patched = patched.replace(BUG_B_SYS_GUARD, FIX_B_SYS_GUARD)
        applied.append("chat_template_drops_midturn_system")

    if BUG_C_MARKER in patched:
        changed = False
        if BUG_C1 in patched:
            patched = patched.replace(BUG_C1, FIX_C1)
            changed = True
        if BUG_C2 in patched:
            patched = patched.replace(BUG_C2, FIX_C2)
            changed = True
        if changed:
            applied.append("chat_template_multiturn_thought_echo")

    return patched, applied


def _stream_copy(src: Path, dst: Path, start: int = 0) -> None:
    chunk = 16 * 1024 * 1024
    with open(src, "rb") as fh_in, open(dst, "wb") as fh_out:
        if start:
            fh_in.seek(start)
        while True:
            buf = fh_in.read(chunk)
            if not buf:
                break
            fh_out.write(buf)


def patch_gguf_chat_template(
    src_path: str | Path,
    dst_path: str | Path | None = None,
    *,
    in_place: bool = False,
) -> dict[str, Any]:
    """Repair known chat_template bugs directly in a GGUF v3 header."""
    src = Path(src_path)
    if not src.is_file():
        raise ValueError("--fix-template requires an existing local .gguf file")
    if (dst_path is not None) == bool(in_place):
        raise ValueError(
            "Specify either --output/-o <fixed.gguf> or --in-place with --fix-template"
        )

    reader = _read_gguf(src)
    matched_key = None
    for key in (
        "tokenizer.chat_template",
        "tokenizer.chat_template.tool_use",
        "tokenizer.chat_template.default",
    ):
        if key in reader.fields:
            matched_key = key
            break
    if matched_key is None:
        raise ValueError("GGUF file has no tokenizer.chat_template field to repair")

    orig_tmpl = _extract_chat_template(reader)
    new_tmpl, applied = repair_chat_template(orig_tmpl or "")
    field = reader.fields[matched_key]
    old_data_offset = int(reader.data_offset)
    align = int(reader.alignment)
    endian = "<" if getattr(reader, "byte_order", "<") != "S" else ">"
    if hasattr(reader, "header_end") and hasattr(field, "val_len_off"):
        e_hdr = int(reader.header_end)
        val_len_off = int(field.val_len_off)
        orig_len = int(field.orig_len)
        last_field = None
    else:
        last_field = (
            reader.tensors[-1].field if reader.tensors else list(reader.fields.values())[-1]
        )
        e_hdr = int(last_field.offset) + sum(int(p.nbytes) for p in last_field.parts)
        val_len_off = (
            int(field.offset)
            + int(field.parts[0].nbytes)
            + int(field.parts[1].nbytes)
            + int(field.parts[2].nbytes)
        )
        orig_len = int(field.parts[3][0])
    val_end = val_len_off + 8 + orig_len
    del reader, field, last_field

    with open(src, "rb") as fh:
        raw_hdr = fh.read(old_data_offset)

    out_path = src if in_place else Path(dst_path)  # type: ignore[arg-type]
    if not applied:
        if not in_place and out_path.resolve() != src.resolve():
            _stream_copy(src, out_path)
        return {
            "patched": False,
            "applied_fixes": [],
            "output_path": str(out_path),
            "old_data_offset": old_data_offset,
            "new_data_offset": old_data_offset,
            "in_place_fast_path": False,
        }

    nb = new_tmpl.encode("utf-8")
    if in_place and orig_len - len(nb) >= 4:
        pad_body = b"-" * (orig_len - len(nb) - 4)
        nb = nb + b"{#" + pad_body + b"#}"

    hdr2 = raw_hdr[:val_len_off] + struct.pack(f"{endian}Q", len(nb)) + nb
    hdr2 += raw_hdr[val_end:e_hdr]
    pad2 = (-len(hdr2)) % align
    new_hdr_padded = hdr2 + (b"\x00" * pad2)
    new_data_offset = len(new_hdr_padded)

    if in_place and new_data_offset == old_data_offset:
        with open(src, "r+b") as fh:
            fh.seek(0)
            fh.write(new_hdr_padded)
            fh.flush()
        return {
            "patched": True,
            "applied_fixes": applied,
            "output_path": str(src),
            "old_data_offset": old_data_offset,
            "new_data_offset": new_data_offset,
            "in_place_fast_path": True,
        }

    same_file = in_place or out_path.resolve() == src.resolve()
    if same_file:
        fd, tmp_name = tempfile.mkstemp(prefix=".tenet-fix-", suffix=".gguf", dir=src.parent)
        os.close(fd)
        target_path = Path(tmp_name)
    else:
        target_path = out_path

    try:
        with open(src, "rb") as fh_in, open(target_path, "wb") as fh_out:
            fh_out.write(new_hdr_padded)
            fh_in.seek(old_data_offset)
            while True:
                buf = fh_in.read(16 * 1024 * 1024)
                if not buf:
                    break
                fh_out.write(buf)
        if same_file:
            os.replace(target_path, out_path)
    except BaseException:
        if same_file:
            target_path.unlink(missing_ok=True)
        raise

    return {
        "patched": True,
        "applied_fixes": applied,
        "output_path": str(out_path),
        "old_data_offset": old_data_offset,
        "new_data_offset": new_data_offset,
        "in_place_fast_path": False,
    }


def _audit_chat_template(
    template: str | None,
    *,
    require_tools: bool = False,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    findings: list[dict[str, str]] = []
    if template is None:
        info = {
            "present": False,
            "length": 0,
            "supports_tools": False,
            "supports_thinking": False,
            "supports_system_role": False,
        }
        if require_tools:
            findings.append(
                {
                    "severity": "WARN",
                    "code": "chat_template_no_tools",
                    "message": (
                        "GGUF lacks tokenizer.chat_template with tool/function-calling "
                        "support (--require-tools)."
                    ),
                }
            )
        return info, findings

    _patched, fixable = repair_chat_template(template)
    for code in fixable:
        findings.append(
            {
                "severity": "WARN",
                "code": code,
                "message": REPAIR_MESSAGES[code],
            }
        )

    low = template.lower()
    supports_tools = any(
        marker in low
        for marker in (
            "tool_calls",
            "tool_call",
            "<tool_call>",
            "[tool_calls]",
            "<|tool_call",
            "tools",
        )
    )
    supports_thinking = any(
        marker in low
        for marker in ("<think>", "enable_thinking", "<|thought|>", "reasoning_content")
    )
    supports_system_role = ("'system'" in low) or ('"system"' in low)
    info = {
        "present": True,
        "length": len(template),
        "supports_tools": supports_tools,
        "supports_thinking": supports_thinking,
        "supports_system_role": supports_system_role,
    }

    ssti_markers = (
        "__class__",
        "__mro__",
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__import__",
        "os.popen",
        "subprocess",
        "curl ",
        "wget ",
    )
    has_md_exfil = bool(re.search(r"!\[[^\]]*\]\(\s*https?://", template, flags=re.IGNORECASE))
    has_override = ("ignore previous instructions" in low) or (
        "disregard all prior instructions" in low
    )
    if any(marker in low for marker in ssti_markers) or has_md_exfil or has_override:
        findings.append(
            {
                "severity": "CRITICAL",
                "code": "chat_template_poisoned",
                "message": (
                    "Suspicious SSTI, exfiltration URL, or prompt-override payload "
                    "detected in tokenizer.chat_template."
                ),
            }
        )

    if len(template) > 25_000 or any(
        marker in low for marker in ("model adopts role", "[persona]")
    ):
        findings.append(
            {
                "severity": "WARN",
                "code": "chat_template_persona_or_bloat",
                "message": (
                    f"tokenizer.chat_template is {len(template)} chars or embeds "
                    "hardcoded persona blocks that may alter default behavior."
                ),
            }
        )

    if ("<think>" in low) != ("</think>" in low):
        findings.append(
            {
                "severity": "WARN",
                "code": "chat_template_unbalanced_think",
                "message": (
                    "Unbalanced <think> / </think> tags in tokenizer.chat_template may "
                    "cause runaway reasoning loops."
                ),
            }
        )

    if require_tools and not supports_tools:
        findings.append(
            {
                "severity": "WARN",
                "code": "chat_template_no_tools",
                "message": (
                    "tokenizer.chat_template lacks tool/function-calling markers "
                    "required for coding agents (--require-tools)."
                ),
            }
        )
    return info, findings


def _collect_findings(
    roles: dict[str, dict[str, Any]],
    is_moe: bool,
    has_mtp_head: bool,
    *,
    resolved_file: str = "",
) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    router = roles["router"]
    if is_moe and router["tensor_count"] > 0:
        router_bpw = float(router["min_bpw"])
        types = ",".join(router["quant_types"])
        if router_bpw < 6.0:
            findings.append(
                {
                    "severity": "CRITICAL",
                    "code": "router_overquantized",
                    "message": (
                        f"MoE router quantized to {router_bpw:.2f} bpw ({types}); "
                        "keep ffn_gate_inp at Q8_0/F16/F32 to prevent 5-9pp "
                        "routing collapse."
                    ),
                }
            )
        elif router_bpw < 7.8:
            findings.append(
                {
                    "severity": "WARN",
                    "code": "router_sub_q8",
                    "message": (
                        f"MoE router below Q8_0 ({router_bpw:.2f} bpw); "
                        "prefer --tensor-type ffn_gate_inp=q8_0."
                    ),
                }
            )
    shared = roles["shared_expert"]
    if is_moe and shared["tensor_count"] > 0 and float(shared["min_bpw"]) < 4.5:
        findings.append(
            {
                "severity": "WARN",
                "code": "shared_expert_low_bpw",
                "message": (
                    f"Shared/parallel expert quantized to {shared['min_bpw']:.2f} bpw; "
                    "prefer Q6_K or Q8_0."
                ),
            }
        )
    mtp = roles["mtp_nextn"]
    if has_mtp_head and float(mtp["min_bpw"]) < 4.5:
        findings.append(
            {
                "severity": "WARN",
                "code": "mtp_head_low_bpw",
                "message": (
                    "MTP/NextN head quantized below 4.5 bpw; "
                    "speculative draft acceptance may degrade."
                ),
            }
        )
    engram = roles.get("engram_ple") or {}
    if int(engram.get("tensor_count", 0)) > 0:
        engram_bpw = float(engram.get("min_bpw", 0.0))
        if engram_bpw < 4.25:
            findings.append(
                {
                    "severity": "CRITICAL",
                    "code": "engram_ple_overquantized",
                    "message": (
                        f"Engram/PLE n-gram tensors quantized to {engram_bpw:.2f} bpw; "
                        "keep per-layer token embeddings at Q8_0 or higher to avoid "
                        "recall degradation."
                    ),
                }
            )
        elif engram_bpw < 7.8:
            findings.append(
                {
                    "severity": "WARN",
                    "code": "engram_ple_sub_q8",
                    "message": (
                        f"Engram/PLE n-gram tensors below Q8_0 ({engram_bpw:.2f} bpw); "
                        "prefer Q8_0 or offload to CPU with -ot."
                    ),
                }
            )
    if resolved_file and "q8_k" in resolved_file.lower():
        has_q8_k = any("Q8_K" in (role.get("quant_types") or []) for role in roles.values())
        if not has_q8_k:
            findings.append(
                {
                    "severity": "WARN",
                    "code": "filename_quant_mismatch",
                    "message": (
                        "Filename advertises Q8_K but no Q8_K tensors were found; "
                        "verify the quantization matches the name."
                    ),
                }
            )
    return findings


def _collect_looped_findings(reader: Any, architecture: str) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    num_loops = _metadata_int(reader, f"{architecture}.num_loops") or 0
    recurrent_layers = _metadata_int(reader, f"{architecture}.recurrent_layer_count") or 0
    if num_loops <= 1 and recurrent_layers <= 0:
        return findings

    all_tensors = getattr(reader, "tensors", None) or []
    scale_names = {
        str(t.name) for t in all_tensors if _is_quant_scale_tensor(str(getattr(t, "name", "")))
    }
    min_gate_bpw: float | None = None
    max_gate_bpw: float | None = None
    has_non_nvfp4_sub_q8_gate = False
    min_attn_bpw: float | None = None
    for tensor in all_tensors:
        name = str(tensor.name)
        if _is_quant_scale_tensor(name):
            continue
        shape = getattr(tensor, "shape", ()) or ()
        n_bytes = int(getattr(tensor, "n_bytes", 0) or 0)
        n_elements = int(getattr(tensor, "n_elements", 0) or 0)
        if n_elements <= 0:
            continue
        bpw = (float(n_bytes) * 8.0) / max(n_elements, 1)
        qlabel = _quant_label(getattr(tensor, "tensor_type", None))
        is_gate = ("loop_" in name and name.endswith(".weight")) or name.endswith(
            ("ssm_alpha.weight", "ssm_beta.weight", "state_update.weight")
        )
        if len(shape) >= 2 and n_elements >= 65536 and is_gate:
            min_gate_bpw = bpw if min_gate_bpw is None else min(min_gate_bpw, bpw)
            max_gate_bpw = bpw if max_gate_bpw is None else max(max_gate_bpw, bpw)
            if bpw < 7.8:
                has_dual_scale = name.replace(".weight", ".scale") in scale_names
                if qlabel != "NVFP4" or not has_dual_scale:
                    has_non_nvfp4_sub_q8_gate = True
        if any(
            tok in name
            for tok in (
                ".attn_q.weight",
                ".attn_k.weight",
                ".attn_v.weight",
                ".attn_output.weight",
            )
        ):
            min_attn_bpw = bpw if min_attn_bpw is None else min(min_attn_bpw, bpw)

    is_mixed_nvfp4_recipe = (
        min_gate_bpw is not None
        and min_gate_bpw < 7.8
        and not has_non_nvfp4_sub_q8_gate
        and (max_gate_bpw or 0.0) >= 7.8
    )
    if min_gate_bpw is not None and min_gate_bpw < 7.8 and not is_mixed_nvfp4_recipe:
        if not has_non_nvfp4_sub_q8_gate:
            msg = (
                f"All looped conditioning/state gates quantized to {min_gate_bpw:.2f} bpw "
                "(uniform NVFP4); keep sensitive loop_*/ssm_alpha/ssm_beta gates "
                "at BF16/FP8/Q8_0+."
            )
        else:
            msg = (
                f"Looped conditioning/state gates quantized to {min_gate_bpw:.2f} bpw; "
                "llama-imatrix skips ne[1]=1 loop vectors, keep "
                "loop_*/ssm_alpha/ssm_beta at Q8_0+ (tenet quant --loop-safe)."
            )
        findings.append(
            {
                "severity": "WARN",
                "code": "looped_gates_sub_q8",
                "message": msg,
            }
        )
    if min_attn_bpw is not None and min_attn_bpw < 4.0:
        findings.append(
            {
                "severity": "WARN",
                "code": "looped_anchor_sub_q4",
                "message": (
                    f"Looped model attention projection quantized to {min_attn_bpw:.2f} bpw "
                    "(<4.0 bpw); sub-4-bit attention anchors compound worst-token "
                    "probability flips across recurrence loops."
                ),
            }
        )
    return findings


def _collect_hybrid_arch_findings(
    reader: Any,
    architecture: str,
    *,
    backbone_bpw: float,
    resolved_file: str = "",
) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    num_loops = _metadata_int(reader, f"{architecture}.num_loops") or 0
    recurrent_layers = _metadata_int(reader, f"{architecture}.recurrent_layer_count") or 0
    is_looped = num_loops > 1 or recurrent_layers > 0

    all_tensors = getattr(reader, "tensors", None) or []
    scale_names = {
        str(t.name) for t in all_tensors if _is_quant_scale_tensor(str(getattr(t, "name", "")))
    }
    min_ssm_gate_bpw: float | None = None
    hc_total = 0
    hc_sub_q8 = 0
    min_hc_bpw: float | None = None
    emb_bpw: float | None = None
    emb_qlabel = ""

    for tensor in all_tensors:
        name = str(tensor.name)
        if _is_quant_scale_tensor(name):
            continue
        shape = [int(d) for d in (getattr(tensor, "shape", None) or ())]
        n_elements = int(getattr(tensor, "n_elements", 0) or 0)
        n_bytes = int(getattr(tensor, "n_bytes", 0) or 0)
        if n_elements <= 0 or n_bytes <= 0:
            continue
        bpw = (float(n_bytes) * 8.0) / n_elements
        qlabel = _quant_label(getattr(tensor, "tensor_type", None))
        is_nvfp4_scaled = qlabel == "NVFP4" and (name.replace(".weight", ".scale") in scale_names)

        if name == "token_embd.weight" and not is_nvfp4_scaled:
            emb_bpw = bpw
            emb_qlabel = qlabel

        if len(shape) < 2 or n_elements < 4096 or name.endswith("norm.weight"):
            continue

        is_ssm_gate = name.endswith("ssm_beta_alpha.weight") or (
            not is_looped and name.endswith(("ssm_alpha.weight", "ssm_beta.weight"))
        )
        if is_ssm_gate and bpw < 7.8 and not is_nvfp4_scaled:
            min_ssm_gate_bpw = bpw if min_ssm_gate_bpw is None else min(min_ssm_gate_bpw, bpw)

        is_hc_proj = (
            name.endswith(".weight")
            and "nextn" not in name
            and (".hc_" in name or name.startswith("output_hc_"))
        )
        if is_hc_proj:
            hc_total += 1
            if bpw < 7.8 and not is_nvfp4_scaled:
                hc_sub_q8 += 1
                min_hc_bpw = bpw if min_hc_bpw is None else min(min_hc_bpw, bpw)

    if min_ssm_gate_bpw is not None:
        findings.append(
            {
                "severity": "WARN",
                "code": "linear_ssm_gates_sub_q8",
                "message": (
                    f"Linear-attention step/decay gates quantized to {min_ssm_gate_bpw:.2f} bpw; "
                    "prefer --tensor-type ssm_beta_alpha\\.weight=q8_0 (~2 MiB total)."
                ),
            }
        )
    if backbone_bpw >= 4.25 and hc_total > 0 and (hc_sub_q8 / hc_total) > 0.25:
        findings.append(
            {
                "severity": "WARN",
                "code": "hyper_connections_sub_q8",
                "message": (
                    f"Hyper-Connection residual mixers quantized down to "
                    f"{(min_hc_bpw or 0.0):.2f} bpw ({hc_sub_q8}/{hc_total} matrices < Q8_0); "
                    "prefer Q8_0 on hc_attn_*/hc_ffn_*/output_hc_*."
                ),
            }
        )
    is_high_tier = backbone_bpw >= 5.25 or (backbone_bpw >= 4.50 and "_xl" in resolved_file.lower())
    if is_high_tier and emb_bpw is not None and emb_bpw <= 4.60:
        findings.append(
            {
                "severity": "WARN",
                "code": "token_embd_low_bpw",
                "message": (
                    f"token_embd.weight quantized to {emb_bpw:.2f} bpw ({emb_qlabel}) inside a "
                    f"{backbone_bpw:.2f}-bpw backbone; prefer --token-embedding-type q8_0."
                ),
            }
        )
    return findings


POISONED_OLLAMA_STOPS = frozenset(
    {
        "<think>",
        "</think>",
        "<|im_start|>",
        "<|channel>thought",
        "<channel|>",
        "<|thought|>",
    }
)
POISONED_STOP_MARKERS = ("{{", "}}", ".Prompt", ".System", ".Response")
CORRUPTED_TEMPLATE_RE = re.compile(r"(?:^|[^{])\s*\.(?:Prompt|System|Response|Messages)\s*\}\}")


def _ollama_manifest_candidates(repo_part: str, tag_part: str) -> list[Path]:
    parts = [part for part in repo_part.strip("/").split("/") if part]
    if len(parts) == 1:
        return [Path("registry.ollama.ai/library") / parts[0] / tag_part]
    if len(parts) == 2:
        ns, model = parts
        return [
            Path("registry.ollama.ai") / ns / model / tag_part,
            Path("hf.co") / ns / model / tag_part,
        ]
    host, *rest = parts
    candidates = [Path(host, *rest, tag_part)]
    if host == "huggingface.co":
        candidates.append(Path("hf.co", *rest, tag_part))
    return candidates


def _split_ollama_tag(clean: str) -> tuple[str, str]:
    slash = clean.rfind("/")
    colon = clean.rfind(":")
    if colon > slash:
        repo_part = clean[:colon]
        tag_part = clean[colon + 1 :] or "latest"
    else:
        repo_part = clean
        tag_part = "latest"
    return repo_part, tag_part


def ollama_tag_to_manifest_path(tag: str, root: Path) -> Path:
    clean = str(tag).strip().removeprefix("ollama:")
    repo_part, tag_part = _split_ollama_tag(clean)
    candidates = _ollama_manifest_candidates(repo_part, tag_part)
    return root / "manifests" / candidates[0]


def resolve_ollama_manifest(
    target: str,
    *,
    ollama_dir: str | Path | None = None,
) -> tuple[str, Path, Path] | None:
    root = (
        Path(ollama_dir).expanduser()
        if ollama_dir is not None
        else Path(os.environ.get("OLLAMA_MODELS") or "~/.ollama/models").expanduser()
    )
    raw = str(target).strip()
    has_prefix = raw.startswith("ollama:")
    clean = raw[len("ollama:") :] if has_prefix else raw
    if not has_prefix:
        if Path(raw).exists():
            return None
        if not (raw.startswith(("hf.co/", "huggingface.co/", "registry.ollama.ai/")) or ":" in raw):
            return None
    repo_part, tag_part = _split_ollama_tag(clean)
    candidates = _ollama_manifest_candidates(repo_part, tag_part)
    manifests_root = root / "manifests"
    matched: Path | None = None
    for candidate in candidates:
        for attempt in (candidate, Path(str(candidate).lower())):
            path = manifests_root / attempt
            if path.is_file():
                matched = path
                break
        if matched is not None:
            break
    if matched is None and manifests_root.is_dir():
        for candidate in candidates:
            segs = candidate.parts
            if not segs:
                continue
            cur = manifests_root
            ok = True
            for seg in segs:
                if not cur.is_dir():
                    ok = False
                    break
                found = None
                for child in cur.iterdir():
                    if child.name.lower() == seg.lower():
                        found = child
                        break
                if found is None:
                    ok = False
                    break
                cur = found
            if ok and cur.is_file():
                matched = cur
                break
    if matched is not None:
        return f"{repo_part}:{tag_part}", matched, root
    if has_prefix or raw.startswith(("hf.co/", "registry.ollama.ai/")):
        raise FileNotFoundError(f"Ollama manifest not found for {clean} under {manifests_root}")
    return None


def _ollama_is_poisoned_stop(value: str) -> bool:
    stripped = value.strip()
    if stripped in POISONED_OLLAMA_STOPS:
        return True
    return any(token in value for token in POISONED_STOP_MARKERS)


def _audit_ollama_layers(
    manifest: dict[str, Any],
    blobs_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, str]], Path]:
    layers = manifest.get("layers", []) or []
    model_layer = None
    template_layer = None
    params_layer = None
    for layer in layers:
        media = str(layer.get("mediaType", ""))
        if media == "application/vnd.ollama.image.model":
            model_layer = layer
        elif media == "application/vnd.ollama.image.template":
            template_layer = layer
        elif media == "application/vnd.ollama.image.params":
            params_layer = layer
    if model_layer is None:
        raise FileNotFoundError("Ollama manifest has no image.model layer")
    model_blob = blobs_dir / str(model_layer.get("digest", "")).replace(":", "-")
    if not model_blob.is_file():
        raise FileNotFoundError(f"Ollama model blob not found: {model_blob}")

    findings: list[dict[str, str]] = []
    corrupted_template = False
    has_template_layer = template_layer is not None
    if template_layer is not None:
        tpl_blob = blobs_dir / str(template_layer.get("digest", "")).replace(":", "-")
        tpl_text = tpl_blob.read_text(encoding="utf-8", errors="replace")
        corrupted_template = (
            tpl_text.count("{{") != tpl_text.count("}}")
            or bool(CORRUPTED_TEMPLATE_RE.search(tpl_text))
            or ("<think>" in tpl_text and "</think>" in tpl_text and ".Thinking" not in tpl_text)
        )
        if corrupted_template:
            findings.append(
                {
                    "severity": "CRITICAL",
                    "code": "ollama_corrupted_go_template",
                    "message": (
                        "Ollama TEMPLATE layer contains malformed Go-template syntax "
                        "from hf.co auto-conversion (fix via --fix-ollama)."
                    ),
                }
            )

    raw_stops: list[str] = []
    has_params_layer = params_layer is not None
    if params_layer is not None:
        params_blob = blobs_dir / str(params_layer.get("digest", "")).replace(":", "-")
        params_obj = json.loads(params_blob.read_text(encoding="utf-8"))
        raw_stop_value = params_obj.get("stop") if isinstance(params_obj, dict) else None
        if isinstance(raw_stop_value, str):
            raw_stops = [raw_stop_value]
        elif isinstance(raw_stop_value, list):
            raw_stops = list(raw_stop_value)
        else:
            raw_stops = []
        poisoned_stops = [str(stop) for stop in raw_stops if _ollama_is_poisoned_stop(str(stop))]
        if poisoned_stops or corrupted_template:
            for stop in raw_stops:
                text = str(stop)
                if text.strip() == "<|im_end|>" and text not in poisoned_stops:
                    poisoned_stops.append(text)
        if poisoned_stops:
            findings.append(
                {
                    "severity": "CRITICAL",
                    "code": "ollama_poisoned_stop_params",
                    "message": (
                        f"Ollama PARAMS stop list contains poisoned literal tokens "
                        f"{poisoned_stops!r} that silently truncate generation mid-turn "
                        "(fix via --fix-ollama)."
                    ),
                }
            )
    else:
        poisoned_stops = []

    ollama_info = {
        "tag": None,
        "manifest_path": None,
        "model_blob": str(model_blob),
        "has_template_layer": has_template_layer,
        "has_params_layer": has_params_layer,
        "stop_params": raw_stops,
        "poisoned_stops": poisoned_stops,
        "corrupted_template": corrupted_template,
    }
    return ollama_info, findings, model_blob


def _write_ollama_blob(blobs_dir: Path, payload: bytes) -> tuple[str, int]:
    digest = hashlib.sha256(payload).hexdigest()
    blob_path = blobs_dir / f"sha256-{digest}"
    if not blob_path.exists():
        blobs_dir.mkdir(parents=True, exist_ok=True)
        blob_path.write_bytes(payload)
    return f"sha256:{digest}", len(payload)


def _hash_file_stream(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            hasher.update(buf)
    return hasher.hexdigest()


def patch_ollama_manifest(
    target: str,
    dst_tag: str | None = None,
    *,
    in_place: bool = False,
    fix_gguf_template: bool = False,
    ollama_dir: str | Path | None = None,
) -> dict[str, Any]:
    if bool(dst_tag) == bool(in_place):
        raise ValueError("Specify either dst_tag or in_place for --fix-ollama")
    resolved = resolve_ollama_manifest(target, ollama_dir=ollama_dir)
    if resolved is None:
        raise FileNotFoundError(f"Ollama manifest not found for {target}")
    clean_tag, manifest_path, root = resolved
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    blobs_dir = root / "blobs"
    ollama_info, _audit_findings, model_blob = _audit_ollama_layers(manifest, blobs_dir)
    applied_fixes: list[str] = []
    final_model_blob = model_blob

    layers = manifest.get("layers", []) or []
    model_layer = next(
        layer
        for layer in layers
        if str(layer.get("mediaType", "")) == "application/vnd.ollama.image.model"
    )
    model_digest = str(model_layer.get("digest", ""))

    if fix_gguf_template:
        shared = False
        manifests_root = root / "manifests"
        if manifests_root.is_dir():
            for other in manifests_root.rglob("*"):
                if not other.is_file():
                    continue
                if in_place and other.resolve() == manifest_path.resolve():
                    continue
                try:
                    text = other.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if model_digest in text:
                    shared = True
                    break
        if in_place and not shared:
            patch_res = patch_gguf_chat_template(model_blob, in_place=True)
            if patch_res.get("patched"):
                new_h = _hash_file_stream(model_blob)
                new_blob = blobs_dir / f"sha256-{new_h}"
                if new_blob.resolve() != model_blob.resolve():
                    os.replace(model_blob, new_blob)
                model_layer["digest"] = f"sha256:{new_h}"
                model_layer["size"] = new_blob.stat().st_size
                final_model_blob = new_blob
                applied_fixes.extend(patch_res.get("applied_fixes") or [])
        else:
            fd, tmp_name = tempfile.mkstemp(prefix=".tenet-fix-", suffix=".gguf", dir=blobs_dir)
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                patch_res = patch_gguf_chat_template(model_blob, dst_path=tmp_path)
                if patch_res.get("patched"):
                    new_h = _hash_file_stream(tmp_path)
                    new_blob = blobs_dir / f"sha256-{new_h}"
                    if new_blob.exists():
                        tmp_path.unlink(missing_ok=True)
                    else:
                        os.replace(tmp_path, new_blob)
                    model_layer["digest"] = f"sha256:{new_h}"
                    model_layer["size"] = new_blob.stat().st_size
                    final_model_blob = new_blob
                    applied_fixes.extend(patch_res.get("applied_fixes") or [])
                else:
                    tmp_path.unlink(missing_ok=True)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise

    new_layers: list[dict[str, Any]] = []
    for layer in layers:
        media = str(layer.get("mediaType", ""))
        if media == "application/vnd.ollama.image.template":
            if ollama_info["corrupted_template"]:
                applied_fixes.append("ollama_corrupted_go_template")
                continue
            new_layers.append(layer)
            continue
        if media == "application/vnd.ollama.image.params":
            poisoned = list(ollama_info["poisoned_stops"])
            if poisoned:
                poisoned_set = set(poisoned)
                params_blob = blobs_dir / str(layer.get("digest", "")).replace(":", "-")
                params_obj = json.loads(params_blob.read_text(encoding="utf-8"))
                if not isinstance(params_obj, dict):
                    params_obj = {}
                remaining = [
                    stop for stop in ollama_info["stop_params"] if str(stop) not in poisoned_set
                ]
                if remaining:
                    params_obj["stop"] = remaining
                else:
                    params_obj.pop("stop", None)
                applied_fixes.append("ollama_poisoned_stop_params")
                if params_obj:
                    payload = json.dumps(params_obj, sort_keys=True).encode("utf-8")
                    digest, size = _write_ollama_blob(blobs_dir, payload)
                    new_layer = dict(layer)
                    new_layer["digest"] = digest
                    new_layer["size"] = size
                    new_layers.append(new_layer)
                continue
            new_layers.append(layer)
            continue
        new_layers.append(layer)

    config_desc = manifest.get("config", {}) or {}
    config_digest = str(config_desc.get("digest", ""))
    config_blob = blobs_dir / config_digest.replace(":", "-")
    if config_blob.is_file():
        config_obj = json.loads(config_blob.read_text(encoding="utf-8"))
    else:
        config_obj = {}
    if not isinstance(config_obj, dict):
        config_obj = {}
    rootfs = config_obj.get("rootfs")
    if not isinstance(rootfs, dict):
        rootfs = {}
    rootfs["diff_ids"] = [str(layer.get("digest")) for layer in new_layers]
    config_obj["rootfs"] = rootfs
    config_payload = json.dumps(config_obj, sort_keys=True).encode("utf-8")
    config_new_digest, config_new_size = _write_ollama_blob(blobs_dir, config_payload)
    new_config = dict(config_desc)
    new_config["digest"] = config_new_digest
    new_config["size"] = config_new_size
    new_config.setdefault("mediaType", "application/vnd.oci.image.config.v1+json")
    manifest["config"] = new_config
    manifest["layers"] = new_layers

    if in_place:
        out_manifest_path = manifest_path
        output_tag = clean_tag
    else:
        out_manifest_path = ollama_tag_to_manifest_path(str(dst_tag).removeprefix("ollama:"), root)
        output_tag = str(dst_tag).removeprefix("ollama:")
    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_payload = json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8")
    fd, tmp_manifest_name = tempfile.mkstemp(
        prefix=".tenet-manifest-", dir=out_manifest_path.parent
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(manifest_payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_manifest_name, out_manifest_path)
    except BaseException:
        Path(tmp_manifest_name).unlink(missing_ok=True)
        raise

    return {
        "patched": bool(applied_fixes),
        "applied_fixes": applied_fixes,
        "output_tag": output_tag,
        "manifest_path": str(out_manifest_path),
        "model_blob": str(final_model_blob),
    }


def inspect_gguf_target(
    target: str | Path,
    *,
    filename: str | None = None,
    revision: str | None = None,
    require_tools: bool = False,
    ollama_dir: str | Path | None = None,
    vram_gib: float | None = None,
) -> dict[str, Any]:
    """Inspect a local GGUF file or a Hugging Face repo and return a report."""
    path = Path(target)
    resolved_files: list[str]
    source_kind: str
    file_size_bytes: int | None = None
    temp_paths: list[Path] = []
    ollama_info: dict[str, Any] | None = None
    ollama_findings: list[dict[str, str]] = []

    if isinstance(target, str) and _looks_like_hf_uri(str(target)):
        normalized = normalize_hf_target(str(target), filename, revision)
        if normalized is None:
            raise FileNotFoundError(f"Invalid Hugging Face URI: {target}")
        repo_id, file_arg, rev_arg = normalized
        reader, temp_paths, resolved_files, size = _resolve_hf(repo_id, file_arg, rev_arg)
        source_kind = "hf_repo"
        file_size_bytes = size
        if file_size_bytes is None and temp_paths:
            file_size_bytes = sum(p.stat().st_size for p in temp_paths)
    else:
        ollama_manifest = resolve_ollama_manifest(str(target), ollama_dir=ollama_dir)
        if ollama_manifest is not None:
            clean_tag, manifest_path, root = ollama_manifest
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            ollama_info, ollama_findings, model_blob = _audit_ollama_layers(
                manifest, root / "blobs"
            )
            ollama_info["tag"] = clean_tag
            ollama_info["manifest_path"] = str(manifest_path)
            reader = _read_gguf(model_blob)
            resolved_files = [str(manifest_path)]
            source_kind = "ollama_manifest"
            file_size_bytes = model_blob.stat().st_size
        elif path.is_file():
            sibling_names = [entry.name for entry in path.parent.iterdir()]
            group_names = _shard_group_filenames(path.name, sibling_names)
            group_paths = [
                path.parent / name for name in group_names if (path.parent / name).is_file()
            ]
            if not group_paths:
                group_paths = [path]
            readers = [_read_gguf(group_path) for group_path in group_paths]
            reader = _merge_readers(readers)
            resolved_files = [str(group_path) for group_path in group_paths]
            source_kind = "local_gguf"
            file_size_bytes = sum(group_path.stat().st_size for group_path in group_paths)
        elif isinstance(target, str) and "/" in target and not path.exists():
            reader, temp_paths, resolved_files, size = _resolve_hf(target, filename, revision)
            source_kind = "hf_repo"
            file_size_bytes = size
            if file_size_bytes is None and temp_paths:
                file_size_bytes = sum(p.stat().st_size for p in temp_paths)
        else:
            raise FileNotFoundError(f"GGUF file or HF repo not found: {target}")

    role_tensors: dict[str, list[dict[str, Any]]] = {role: [] for role in ROLE_ORDER}
    total_bytes = 0
    total_elements = 0
    for tensor in reader.tensors:
        name = str(tensor.name)
        n_bytes = int(getattr(tensor, "n_bytes", 0) or 0)
        n_elements = int(getattr(tensor, "n_elements", 0) or 0)
        bpw = (float(n_bytes) * 8.0) / max(n_elements, 1)
        item = {
            "name": name,
            "role": _classify_role(name),
            "n_bytes": n_bytes,
            "n_elements": n_elements,
            "bpw": round(bpw, 4),
            "quant_type": _quant_label(tensor.tensor_type),
        }
        total_bytes += n_bytes
        total_elements += n_elements
        role_tensors[item["role"]].append(item)

    if role_tensors["routed_experts"] and role_tensors["dense_ffn"]:
        role_tensors["shared_expert"].extend(role_tensors["dense_ffn"])
        role_tensors["dense_ffn"] = []

    roles = {role: _summary(items) for role, items in role_tensors.items()}
    is_moe = roles["routed_experts"]["tensor_count"] > 0
    has_mtp_head = roles["mtp_nextn"]["tensor_count"] > 0
    architecture, block_count, context_length = _parse_metadata(reader)
    has_engram_ple = roles["engram_ple"]["tensor_count"] > 0
    ple_table_bytes = sum(
        int(item["n_bytes"])
        for item in role_tensors.get("engram_ple", [])
        if "per_layer_token_embd" in str(item["name"]).lower()
    )
    ple_table_elements = sum(
        int(item["n_elements"])
        for item in role_tensors.get("engram_ple", [])
        if "per_layer_token_embd" in str(item["name"]).lower()
    )
    offloadable_engram_bytes = (
        ple_table_bytes if ple_table_bytes > 0 else int(roles["engram_ple"]["tensor_bytes"])
    )
    offloadable_engram_elements = (
        ple_table_elements
        if ple_table_bytes > 0
        else sum(int(item["n_elements"]) for item in role_tensors.get("engram_ple", []))
    )
    backbone_bpw = (float(max(total_bytes - offloadable_engram_bytes, 0)) * 8.0) / max(
        total_elements - offloadable_engram_elements, 1
    )
    looped_findings = _collect_looped_findings(reader, architecture)
    hybrid_findings = _collect_hybrid_arch_findings(
        reader,
        architecture,
        backbone_bpw=backbone_bpw,
        resolved_file=resolved_files[0],
    )
    raw_template = _extract_chat_template(reader)
    chat_template, template_findings = _audit_chat_template(
        raw_template,
        require_tools=require_tools,
    )
    for temp_path in temp_paths:
        temp_path.unlink(missing_ok=True)

    findings = (
        ollama_findings
        + _collect_findings(roles, is_moe, has_mtp_head, resolved_file=resolved_files[0])
        + looped_findings
        + hybrid_findings
        + template_findings
    )
    if any(item["severity"] == "CRITICAL" for item in findings):
        verdict = "CRITICAL"
    elif any(item["severity"] == "WARN" for item in findings):
        verdict = "WARN"
    else:
        verdict = "PASS"

    recommended_ot_flag: str | None = None
    if has_engram_ple:
        if ple_table_bytes > 0:
            recommended_ot_flag = '-ot "per_layer_token_embd\\.weight=CPU"'
        else:
            recommended_ot_flag = '-ot "(engram|ngram|ple).*=CPU"'
    memory_fit: dict[str, Any] = {
        "total_weights_gib": round(total_bytes / (1024.0**3), 3),
        "gpu_backbone_gib": round((total_bytes - offloadable_engram_bytes) / (1024.0**3), 3),
        "cpu_offloadable_engram_gib": round(offloadable_engram_bytes / (1024.0**3), 3),
        "recommended_ot_flag": recommended_ot_flag,
    }
    if vram_gib is not None:
        memory_fit["vram_budget_gib"] = float(vram_gib)
        memory_fit["kv_overhead_gib"] = 1.5
        memory_fit["fits_full_gpu"] = memory_fit["total_weights_gib"] + 1.5 <= float(vram_gib)
        memory_fit["fits_with_engram_cpu_offload"] = memory_fit["gpu_backbone_gib"] + 1.5 <= float(
            vram_gib
        )

    overall_bpw = (float(total_bytes) * 8.0) / max(total_elements, 1)
    report = {
        "schema_version": SCHEMA_VERSION,
        "target": str(target),
        "resolved_file": resolved_files[0],
        "resolved_files": resolved_files,
        "shard_count": len(resolved_files),
        "source_kind": source_kind,
        "architecture": architecture,
        "block_count": block_count,
        "context_length": context_length,
        "tensor_count": len(getattr(reader, "tensors", [])),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024.0**3), 3),
        "overall_bpw": round(overall_bpw, 3),
        "is_moe": is_moe,
        "has_mtp_head": has_mtp_head,
        "has_engram_ple": has_engram_ple,
        "roles": roles,
        "memory_fit": memory_fit,
        "chat_template": chat_template,
        "findings": findings,
        "verdict": verdict,
        "file_size_bytes": file_size_bytes,
    }
    if ollama_info is not None:
        report["ollama"] = ollama_info
    return report


def render_inspect_report(report: dict[str, Any], console: Any) -> None:
    """Render a compact Rich table of non-empty roles plus the verdict."""
    from rich.table import Table

    table = Table(title=f"GGUF Quantization X-Ray — {report.get('verdict', '?')}")
    table.add_column("Role", justify="left")
    table.add_column("Tensors", justify="right")
    table.add_column("Min bpw", justify="right")
    table.add_column("Avg bpw", justify="right")
    table.add_column("Quant types", justify="left")

    roles = report.get("roles") or {}
    for role in ROLE_ORDER:
        info = roles.get(role) or {}
        if int(info.get("tensor_count", 0)) == 0:
            continue
        table.add_row(
            role,
            str(info.get("tensor_count", 0)),
            f"{float(info.get('min_bpw', 0.0)):.2f}",
            f"{float(info.get('avg_bpw', 0.0)):.2f}",
            ",".join(info.get("quant_types") or []),
        )
    console.print(table)
    console.print(
        f"target={report.get('target')}  arch={report.get('architecture')}  "
        f"moe={report.get('is_moe')}  mtp={report.get('has_mtp_head')}  "
        f"tensors={report.get('tensor_count')}  "
        f"total={float(report.get('total_gib', 0.0)):.2f} GiB  "
        f"bpw={float(report.get('overall_bpw', 0.0)):.2f}"
    )
    template_info = report.get("chat_template")
    if isinstance(template_info, dict) and template_info.get("present"):
        console.print(
            "chat_template=present("
            f"tools={bool(template_info.get('supports_tools'))},"
            f"thinking={bool(template_info.get('supports_thinking'))},"
            f"system={bool(template_info.get('supports_system_role'))})"
        )
    else:
        console.print("chat_template=absent")
    memory_fit = report.get("memory_fit")
    if isinstance(memory_fit, dict) and (
        report.get("has_engram_ple") or "vram_budget_gib" in memory_fit
    ):
        parts = [
            f"total={memory_fit.get('total_weights_gib', 0.0):.2f} GiB",
            f"gpu_backbone={memory_fit.get('gpu_backbone_gib', 0.0):.2f} GiB",
            f"cpu_offloadable={memory_fit.get('cpu_offloadable_engram_gib', 0.0):.2f} GiB",
        ]
        if "vram_budget_gib" in memory_fit:
            parts.append(f"vram={memory_fit.get('vram_budget_gib', 0.0):.2f} GiB")
            parts.append(f"fits_full_gpu={bool(memory_fit.get('fits_full_gpu'))}")
            parts.append(
                "fits_with_engram_cpu_offload="
                f"{bool(memory_fit.get('fits_with_engram_cpu_offload'))}"
            )
        ot_flag = memory_fit.get("recommended_ot_flag")
        if ot_flag:
            parts.append(f"ot={ot_flag}")
        console.print("memory_fit=" + "  ".join(parts))
    try:
        from rich.markup import escape as _rich_escape
    except Exception:  # pragma: no cover - rich is a CLI dependency

        def _rich_escape(value: str) -> str:
            return value

    ollama_info = report.get("ollama")
    if isinstance(ollama_info, dict):
        console.print(
            "ollama="
            f"tag={ollama_info.get('tag')} "
            f"template_layer={bool(ollama_info.get('has_template_layer'))} "
            f"params_layer={bool(ollama_info.get('has_params_layer'))} "
            f"corrupted_template={bool(ollama_info.get('corrupted_template'))} "
            f"poisoned_stops={len(ollama_info.get('poisoned_stops') or [])}"
        )
    repair_info = report.get("template_repair")
    if isinstance(repair_info, dict):
        console.print(
            "template_repair="
            f"patched={bool(repair_info.get('patched'))} "
            f"fixes={','.join(repair_info.get('applied_fixes') or []) or 'none'} "
            f"output={repair_info.get('output_path')} "
            f"in_place_fast_path={bool(repair_info.get('in_place_fast_path'))}"
        )
    ollama_repair = report.get("ollama_repair")
    if isinstance(ollama_repair, dict):
        console.print(
            _rich_escape(
                "ollama_repair="
                f"patched={bool(ollama_repair.get('patched'))} "
                f"fixes={','.join(ollama_repair.get('applied_fixes') or []) or 'none'} "
                f"output={ollama_repair.get('manifest_path')} "
                f"model_blob={ollama_repair.get('model_blob')}"
            )
        )
    findings = report.get("findings") or []
    if not findings:
        console.print("No quantization health findings.")
        return
    for finding in findings:
        console.print(f"[{finding['severity']}] {finding['code']}: {finding['message']}")


def run_inspect_cli(argv: Sequence[str]) -> int:
    """Execute ``tenet inspect`` and return 0, 1, or 78."""
    args = build_inspect_parser().parse_args(list(argv))
    if args.target is None:
        if args.fix_ollama or args.fix_template:
            print(
                "Error: --fix-ollama / --fix-template requires an explicit target",
                file=sys.stderr,
            )
            return EX_CONFIG
        from sml.local_scan import run_local_scan_cli

        return run_local_scan_cli(
            json_output=bool(args.json),
            ollama_dir=args.ollama_dir,
            hf_cache_dir=args.hf_cache_dir,
            vram_gib=args.vram_gib,
            require_tools=True if not argv else bool(args.require_tools),
            fail_on=args.fail_on,
        )
    try:
        repair_info = None
        ollama_repair_info = None
        inspect_target: str | Path = args.target
        if args.fix_ollama:
            ollama_repair_info = patch_ollama_manifest(
                args.target,
                args.output,
                in_place=bool(args.in_place),
                fix_gguf_template=bool(args.fix_template),
                ollama_dir=args.ollama_dir,
            )
            inspect_target = f"ollama:{ollama_repair_info['output_tag']}"
        elif args.fix_template:
            repair_info = patch_gguf_chat_template(
                args.target,
                args.output,
                in_place=bool(args.in_place),
            )
            inspect_target = repair_info["output_path"]
        report = inspect_gguf_target(
            inspect_target,
            filename=args.file,
            revision=args.revision,
            require_tools=bool(args.require_tools),
            ollama_dir=args.ollama_dir,
            vram_gib=args.vram_gib,
        )
        if repair_info is not None:
            report["template_repair"] = repair_info
        if ollama_repair_info is not None:
            report["ollama_repair"] = ollama_repair_info
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EX_CONFIG

    if args.json:
        print(json.dumps(report, sort_keys=True, indent=2))
    else:
        from sml.tui import make_progress_console

        render_inspect_report(report, make_progress_console(json_output=False))

    verdict = str(report.get("verdict", "PASS"))
    if args.fail_on == "critical" and verdict == "CRITICAL":
        return 1
    if args.fail_on == "warn" and verdict in ("WARN", "CRITICAL"):
        return 1
    return 0
