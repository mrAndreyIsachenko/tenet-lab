"""Split a GGUF v3 checkpoint into backbone and PLE/engram shards."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

__all__ = ["sanitize_imatrix_gguf", "split_gguf_ple_engram"]

_ALIGN = 32
_CHUNK = 16 * 1024 * 1024
_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_SPLIT_KEYS = {"split.no", "split.count", "split.tensors.count"}


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _read_string(handle) -> tuple[str, bytes]:
    raw_len = handle.read(8)
    (length,) = struct.unpack("<Q", raw_len)
    payload = handle.read(length)
    return payload.decode("utf-8"), raw_len + payload


def _read_value(handle, vtype: int) -> bytes:
    if vtype in _FIXED:
        return handle.read(_FIXED[vtype])
    if vtype == 8:
        _, raw = _read_string(handle)
        return raw
    if vtype == 9:
        head = handle.read(12)
        (etype,) = struct.unpack("<I", head[:4])
        (count,) = struct.unpack("<Q", head[4:])
        items = b"".join(_read_value(handle, etype) for _ in range(count))
        return head + items
    raise ValueError(f"unsupported GGUF value type {vtype}")


def _string_bytes(value: str) -> bytes:
    payload = value.encode("utf-8")
    return struct.pack("<Q", len(payload)) + payload


def _kv_u16(key: str, value: int) -> bytes:
    return _string_bytes(key) + struct.pack("<I", 2) + struct.pack("<H", value)


def _kv_i32(key: str, value: int) -> bytes:
    return _string_bytes(key) + struct.pack("<I", 5) + struct.pack("<i", value)


def _desc_prefix(name: str, dims: list[int], gtype: int) -> bytes:
    return (
        _string_bytes(name)
        + struct.pack("<I", len(dims))
        + b"".join(struct.pack("<Q", int(d)) for d in dims)
        + struct.pack("<I", gtype)
    )


def _write_header(handle, n_tensors: int, n_kv: int) -> None:
    handle.write(struct.pack("<4sIQQ", b"GGUF", 3, n_tensors, n_kv))


def _stream(src: Path, start: int, size: int) -> bytes:
    with src.open("rb") as handle:
        handle.seek(start)
        remaining = size
        while remaining > 0:
            block = handle.read(min(_CHUNK, remaining))
            if not block:
                break
            remaining -= len(block)
            yield block


def _write_shard(
    path: Path, tensors: list[dict[str, Any]], kvs: list[bytes], src: Path, alignment: int
) -> None:
    offsets: list[int] = []
    offset = 0
    for tensor in tensors:
        offsets.append(offset)
        offset = _align_up(offset + tensor["size"], alignment)
    with path.open("wb") as out:
        _write_header(out, len(tensors), len(kvs))
        for raw in kvs:
            out.write(raw)
        for tensor, offset in zip(tensors, offsets, strict=True):
            out.write(_desc_prefix(tensor["name"], tensor["dims"], tensor["gtype"]))
            out.write(struct.pack("<Q", offset))
        data_start = _align_up(out.tell(), alignment)
        for tensor, offset in zip(tensors, offsets, strict=True):
            target = data_start + offset
            if out.tell() < target:
                out.write(b"\x00" * (target - out.tell()))
            for block in _stream(src, tensor["start"], tensor["size"]):
                out.write(block)


def split_gguf_ple_engram(
    src_gguf: Path | str,
    out_prefix: Path | str,
    *,
    ple_tensor_name: str = "per_layer_token_embd.weight",
    engram_out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Split ``src_gguf`` into a backbone shard and a PLE/engram shard pair."""
    src = Path(src_gguf)
    prefix = Path(out_prefix)
    with src.open("rb") as handle:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", handle.read(24))
        if magic != b"GGUF" or version != 3:
            raise ValueError(f"expected GGUF v3, got magic={magic!r} version={version}")
        alignment = _ALIGN
        backbone_kvs: list[bytes] = []
        for _ in range(n_kv):
            key, raw_key = _read_string(handle)
            (vtype_raw,) = struct.unpack("<I", handle.read(4))
            payload = _read_value(handle, vtype_raw)
            if key == "general.alignment" and vtype_raw == 4:
                (alignment,) = struct.unpack("<I", payload)
            if key not in _SPLIT_KEYS:
                backbone_kvs.append(raw_key + struct.pack("<I", vtype_raw) + payload)
        descriptors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name, _ = _read_string(handle)
            (ndims,) = struct.unpack("<I", handle.read(4))
            dims = [struct.unpack("<Q", handle.read(8))[0] for _ in range(ndims)]
            (gtype,) = struct.unpack("<I", handle.read(4))
            (rel_offset,) = struct.unpack("<Q", handle.read(8))
            descriptors.append({"name": name, "dims": dims, "gtype": gtype, "rel": rel_offset})
        header_end = handle.tell()

    file_size = src.stat().st_size
    data_start = _align_up(header_end, alignment)
    order = sorted(range(len(descriptors)), key=lambda i: descriptors[i]["rel"])
    for position, index in enumerate(order):
        start = data_start + descriptors[index]["rel"]
        end = (
            data_start + descriptors[order[position + 1]]["rel"]
            if position + 1 < len(order)
            else file_size
        )
        descriptors[index].update(start=start, size=max(0, end - start))

    ple = next((d for d in descriptors if d["name"] == ple_tensor_name), None)
    if ple is None:
        raise ValueError(f"PLE tensor {ple_tensor_name!r} not found in {src}")
    backbone = [d for d in descriptors if d["name"] != ple_tensor_name]

    shard1 = prefix.with_name(prefix.name + "-00001-of-00002.gguf")
    shard2 = prefix.with_name(prefix.name + "-00002-of-00002.gguf")
    shard1.parent.mkdir(parents=True, exist_ok=True)
    shard2.parent.mkdir(parents=True, exist_ok=True)

    split_count = _kv_u16("split.count", 2)
    _write_shard(
        shard1,
        backbone,
        backbone_kvs
        + [
            _kv_u16("split.no", 0),
            split_count,
            _kv_i32("split.tensors.count", n_tensors),
        ],
        src,
        alignment,
    )
    ple_kvs = [_kv_u16("split.no", 1), split_count, _kv_i32("split.tensors.count", n_tensors)]
    _write_shard(shard2, [ple], ple_kvs, src, alignment)

    engram_path = Path(engram_out_path) if engram_out_path is not None else None
    if engram_path is not None:
        engram_path.parent.mkdir(parents=True, exist_ok=True)
        engram_kvs = [
            _kv_u16("split.no", 0),
            _kv_u16("split.count", 1),
            _kv_i32("split.tensors.count", n_tensors),
        ]
        _write_shard(engram_path, [ple], engram_kvs, src, alignment)

    return {
        "shard1_path": str(shard1),
        "shard1_bytes": shard1.stat().st_size,
        "shard2_path": str(shard2),
        "shard2_bytes": shard2.stat().st_size,
        "engram_path": str(engram_path) if engram_path is not None else None,
        "backbone_tensor_count": n_tensors - 1,
        "total_tensor_count": n_tensors,
        "ple_dims": list(ple["dims"]),
        "ple_ggml_type": int(ple["gtype"]),
    }


def sanitize_imatrix_gguf(
    imatrix_path: Path | str,
    *,
    drop_substrings: tuple[str, ...] = ("conv1d",),
) -> int:
    """Remove malformed 1D conv entries (e.g. ``ple_conv1d``) from a GGUF v3 imatrix file."""
    src = Path(imatrix_path)
    with src.open("rb") as handle:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", handle.read(24))
        if magic != b"GGUF" or version != 3:
            return 0
        alignment = _ALIGN
        kvs: list[bytes] = []
        for _ in range(n_kv):
            key, raw_key = _read_string(handle)
            (vtype_raw,) = struct.unpack("<I", handle.read(4))
            payload = _read_value(handle, vtype_raw)
            if key == "general.alignment" and vtype_raw == 4:
                (alignment,) = struct.unpack("<I", payload)
            kvs.append(raw_key + struct.pack("<I", vtype_raw) + payload)
        descriptors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name, _ = _read_string(handle)
            (ndims,) = struct.unpack("<I", handle.read(4))
            dims = [struct.unpack("<Q", handle.read(8))[0] for _ in range(ndims)]
            (gtype,) = struct.unpack("<I", handle.read(4))
            (rel_offset,) = struct.unpack("<Q", handle.read(8))
            descriptors.append({"name": name, "dims": dims, "gtype": gtype, "rel": rel_offset})
        header_end = handle.tell()

    kept = [d for d in descriptors if not any(tok in d["name"] for tok in drop_substrings)]
    removed = len(descriptors) - len(kept)
    if removed == 0:
        return 0
    file_size = src.stat().st_size
    data_start = _align_up(header_end, alignment)
    order = sorted(range(len(descriptors)), key=lambda i: descriptors[i]["rel"])
    for position, index in enumerate(order):
        start = data_start + descriptors[index]["rel"]
        end = (
            data_start + descriptors[order[position + 1]]["rel"]
            if position + 1 < len(order)
            else file_size
        )
        descriptors[index].update(start=start, size=max(0, end - start))
    tmp = src.with_name(src.name + ".clean")
    _write_shard(tmp, kept, kvs, src, alignment)
    tmp.replace(src)
    return removed
