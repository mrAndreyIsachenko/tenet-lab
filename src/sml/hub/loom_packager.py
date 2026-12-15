"""AMD Loom (Strix Halo 128 GB APU) GGUF layout verifier & manifest packager."""

from __future__ import annotations

import hashlib
import os
import re
import struct
import urllib.request
from pathlib import Path
from typing import Any

from sml.hub.model_card import (
    build_tenet_badge_line,
    build_tenet_cta_block,
    infer_tenet_collection_version,
)

GGML_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    39: "MXFP4",
    40: "NVFP4",
}
_VAL_SIZES: dict[int, int] = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_QUANTIZABLE_TYPES: frozenset[str] = frozenset(
    {
        "F32",
        "F16",
        "BF16",
        "Q8_0",
        "Q6_K",
        "Q5_K",
        "Q5_1",
        "Q5_0",
        "Q4_K",
        "Q4_1",
        "Q4_0",
        "Q3_K",
        "Q2_K",
        "IQ4_NL",
        "IQ4_XS",
        "IQ3_S",
        "IQ3_XXS",
        "IQ2_S",
        "IQ2_XS",
        "IQ2_XXS",
        "IQ1_M",
        "IQ1_S",
        "NVFP4",
        "MXFP4",
    }
)


def parse_gguf_header_bytes(
    buf: bytes,
) -> tuple[dict[str, Any], dict[str, tuple[list[int], str]]]:
    """Parse GGUF metadata keys and ``{tensor_name: (dims, dtype)}`` from header bytes."""
    magic, _version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", buf, 0)
    if magic != b"GGUF":
        raise ValueError(f"Invalid GGUF magic: {magic!r}")
    off = 24

    def _read_str() -> str:
        nonlocal off
        (ln,) = struct.unpack_from("<Q", buf, off)
        off += 8
        val = buf[off : off + ln].decode("utf-8", errors="replace")
        off += ln
        return val

    def _read_val(vtype: int) -> Any:
        nonlocal off
        if vtype == 8:
            return _read_str()
        if vtype == 9:
            atype, alen = struct.unpack_from("<IQ", buf, off)
            off += 12
            if atype in _VAL_SIZES:
                off += _VAL_SIZES[atype] * alen
                return f"<array[{alen}]>"
            for _ in range(alen):
                _read_val(atype)
            return f"<array[{alen}]>"
        sz = _VAL_SIZES[vtype]
        raw = buf[off : off + sz]
        off += sz
        if vtype == 4:
            return struct.unpack("<I", raw)[0]
        if vtype == 2:
            return struct.unpack("<H", raw)[0]
        return raw.hex()

    kv: dict[str, Any] = {}
    for _ in range(n_kv):
        key = _read_str()
        (vt,) = struct.unpack_from("<I", buf, off)
        off += 4
        val = _read_val(vt)
        if not key.startswith(("tokenizer.ggml.tokens", "tokenizer.ggml.merges")):
            kv[key] = val

    tensors: dict[str, tuple[list[int], str]] = {}
    for _ in range(n_tensors):
        name = _read_str()
        (ndims,) = struct.unpack_from("<I", buf, off)
        off += 4
        dims = list(struct.unpack_from(f"<{ndims}Q", buf, off))
        off += 8 * ndims
        ttype, _toff = struct.unpack_from("<IQ", buf, off)
        off += 12
        tensors[name] = (dims, GGML_TYPES.get(ttype, f"TYPE_{ttype}"))
    return kv, tensors


def read_local_gguf_header(
    path: Path, max_bytes: int = 32 * 1024 * 1024
) -> tuple[dict[str, Any], dict[str, tuple[list[int], str]]]:
    """Read GGUF header metadata and tensor map from a local file."""
    with path.open("rb") as fh:
        return parse_gguf_header_bytes(fh.read(max_bytes))


def fetch_remote_gguf_header(
    repo_id: str,
    filename: str,
    *,
    token: str | None = None,
    max_bytes: int = 24 * 1024 * 1024,
) -> tuple[dict[str, Any], dict[str, tuple[list[int], str]]]:
    """Fetch GGUF header via HTTP Range without downloading multi-GB tensor payloads."""
    tok = token if token is not None else os.environ.get("HF_TOKEN")
    headers = {"User-Agent": "tenet-loom-packager/1.0", "Range": f"bytes=0-{max_bytes - 1}"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=45) as resp:
        return parse_gguf_header_bytes(resp.read())


def build_loom_tensor_type_args(
    target_tensors: dict[str, tuple[list[int], str]],
) -> list[str]:
    """Build deterministic ``llama-quantize`` flags matching a reference Loom GGUF tensor map."""
    args: list[str] = []
    if "token_embd.weight" in target_tensors:
        emb_dt = target_tensors["token_embd.weight"][1]
        if emb_dt in _QUANTIZABLE_TYPES:
            args.extend(["--token-embedding-type", emb_dt])
    if "output.weight" in target_tensors:
        out_dt = target_tensors["output.weight"][1]
        if out_dt in _QUANTIZABLE_TYPES:
            args.extend(["--output-tensor-type", out_dt])
    for name in sorted(target_tensors):
        dims, dtype = target_tensors[name]
        if len(dims) < 2 or dtype not in _QUANTIZABLE_TYPES:
            continue
        args.extend(["--tensor-type", f"^{re.escape(name)}$={dtype}"])
    return args


def verify_gguf_layout_parity(
    gguf_paths: list[Path],
    expected_tensors: dict[str, tuple[list[int], str]],
) -> dict[str, Any]:
    """Assert 100% tensor-name, shape, and ggml_type parity against a reference Loom GGUF."""
    actual: dict[str, tuple[list[int], str]] = {}
    for path in gguf_paths:
        _kv, part = read_local_gguf_header(path)
        actual.update(part)
    diffs: list[str] = []
    for key in sorted(set(expected_tensors) | set(actual)):
        if actual.get(key) != expected_tensors.get(key):
            diffs.append(f"{key}: expected={expected_tensors.get(key)} actual={actual.get(key)}")
    if diffs:
        preview = "; ".join(diffs[:8])
        raise ValueError(f"Loom GGUF layout mismatch ({len(diffs)} diffs): {preview}")
    return {"ok": True, "tensor_count": len(actual)}


def sha256_and_size(path: Path) -> tuple[str, int]:
    """Compute SHA-256 hex digest and byte size for ``model.json.lock``."""
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def build_loom_lockfile(
    origins_revisions: dict[str, tuple[str, str]],
    files: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a schema v2 ``model.json.lock`` manifest for ``loom-fetch``."""
    origins_out: dict[str, Any] = {}
    for alias, (repo_id, revision) in sorted(origins_revisions.items()):
        origins_out[alias] = {
            "requested": {"kind": "hf", "repository": repo_id, "revision": revision},
            "resolved": {"revision": revision},
        }
    return {
        "schema_version": 2,
        "scope": "assets",
        "origins": origins_out,
        "files": sorted(files, key=lambda item: str(item["origin"])),
    }


def generate_loom_model_card(
    *,
    tenet_model_id: str,
    loom_repo_id: str,
    upstream_base_model: str,
    upstream_loom_repo: str,
    gguf_repo_id: str,
    preset_name: str,
    summary_bullet: str,
) -> str:
    """Render HF README.md for a Tenet v3 Loom companion repo (single upstream base_model)."""
    short_name = loom_repo_id.split("/")[-1]
    parent_link = (
        f"[`mr-andrey-isachenko/{tenet_model_id}`]"
        f"(https://huggingface.co/mr-andrey-isachenko/{tenet_model_id})"
    )
    gguf_link = f"[`{gguf_repo_id}`](https://huggingface.co/{gguf_repo_id})"
    loom_link = f"[`{upstream_loom_repo}`](https://huggingface.co/{upstream_loom_repo})"
    base_link = f"[`{upstream_base_model}`](https://huggingface.co/{upstream_base_model})"
    lines = [
        "---",
        f"base_model: {upstream_base_model}",
        "license: mit",
        "tags:",
        "- loom",
        "- loom-serve",
        "- gguf",
        "- strix-halo",
        "- speculative-decoding",
        "- tenet-v3",
        "- unslop",
        "- abliterated",
        "---",
        "",
        f'# {short_name} — AMD Loom Package for Ryzen AI Max ("Strix Halo" 128 GB)',
        "",
        build_tenet_badge_line(infer_tenet_collection_version(short_name, default="v3")),
        "",
        (
            "Drop-in [AMD Loom (`hrx-loom`)](https://loom-fun.dev) package "
            "(`.loom` kernel programs + `model.json` / `model.json.lock` SHA-256 "
            "pinned manifest) targeting **128 GB unified-memory AMD Ryzen AI Max+ "
            f'395 ("Strix Halo", `gfx1151`)** systems for {parent_link} via {gguf_link}.'
        ),
        "",
        (
            "- **Surgery & Speculative Decoding Integrity (`Tenet v3` `H21 + H22`):** "
            f"{summary_bullet}"
        ),
        (
            "- **100% Binary Layout Parity:** Every GGUF tensor shape and "
            f"`ggml_type` is verified (`0` diffs) against {loom_link}."
        ),
        "",
        build_tenet_cta_block(short_name).rstrip("\n"),
        "",
        "## Quick Start on Strix Halo (`hrx-loom==0.3.0`)",
        "",
        "```bash",
        'pipx install "hrx-loom[hf]==0.3.0"',
        f"loom-fetch huggingface:{loom_repo_id}:{preset_name} --output={short_name}",
        f"loom-serve --model={short_name} '--device=amdgpu://?completion_spin_ns=4294967295'",
        "```",
        "",
        "## Credits & License",
        "",
        (
            f"- `.loom` kernel programs adapted under the **MIT License** from {loom_link} "
            "by the AMD Loom team."
        ),
        (
            f"- Surgical weights derived from {base_link} via Tenet Lab "
            "`H21` Strata Tier-Aware MoE Lancet & `H22` Coupled MTP/Looped Drafter Sync."
        ),
        "",
    ]
    return "\n".join(lines)
