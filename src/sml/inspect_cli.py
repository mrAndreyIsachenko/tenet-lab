"""CLI parser and runner for `tenet inspect <file.gguf | hf-repo>`.

A fast MoE/Dense GGUF quantization health X-ray. The module deliberately avoids
importing ``torch`` (and anything that imports it at module import time) so the
command stays usable on machines that only need to inspect downloaded weights.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import tempfile
import types
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "tenet.inspect.v1"
EX_CONFIG = 78
RANGE_LIMIT = 16 * 1024 * 1024

ROLE_ORDER = (
    "router",
    "routed_experts",
    "shared_expert",
    "dense_ffn",
    "attention",
    "embeddings_output",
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
        help="Local .gguf file path or Hugging Face repo ID (owner/repo)",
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
    if "token_embd" in name or name == "output.weight":
        return "embeddings_output"
    return "other"


def _quant_label(tensor_type: Any, gguf_mod: Any) -> str:
    try:
        return gguf_mod.GGMLQuantizationType(int(tensor_type)).name
    except (ValueError, TypeError):
        try:
            return f"GGML_TYPE_{int(tensor_type)}"
        except (ValueError, TypeError):
            return str(tensor_type)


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
    bpws = [float(item["bpw"]) for item in tensors]
    quant_types = sorted({str(item["quant_type"]) for item in tensors})
    tensor_bytes = sum(int(item["n_bytes"]) for item in tensors)
    return {
        "tensor_count": len(tensors),
        "tensor_bytes": tensor_bytes,
        "total_gib": round(tensor_bytes / (1024.0**3), 3),
        "avg_bpw": round(sum(bpws) / len(bpws), 3),
        "min_bpw": round(min(bpws), 3),
        "max_bpw": round(max(bpws), 3),
        "quant_types": quant_types,
    }


def _read_gguf(path: Path, gguf_mod: Any) -> Any:
    class _FallbackGGUFReader(gguf_mod.GGUFReader):  # type: ignore[misc]
        def _build_tensors(self, start_offs: int, fields: list[Any]) -> None:
            try:
                super()._build_tensors(start_offs, fields)
                return
            except ValueError as exc:
                if "GGMLQuantizationType" not in str(exc):
                    raise

            parsed: list[tuple[int, str, Any, int, int]] = []
            seen_names: set[str] = set()
            for idx, field in enumerate(fields):
                _nlen, name_data, _ndims, dims, raw_dtype, offset_tensor = field.parts
                tname = str(bytes(name_data), encoding="utf-8")
                if tname in seen_names:
                    raise ValueError(f"Found duplicated tensor with name {tname}")
                seen_names.add(tname)
                parsed.append((idx, tname, dims, int(raw_dtype[0]), int(offset_tensor[0])))

            total_data = max(0, int(len(self.data)) - int(start_offs))
            by_offset = sorted((rel_off, idx) for idx, _n, _d, _dt, rel_off in parsed)
            next_off_by_idx: dict[int, int] = {}
            for pos, (rel_off, idx) in enumerate(by_offset):
                nxt = by_offset[pos + 1][0] if pos + 1 < len(by_offset) else total_data
                next_off_by_idx[idx] = max(rel_off, nxt)

            quant_sizes = getattr(gguf_mod, "GGML_QUANT_SIZES", {})
            tensors: list[Any] = []
            for idx, tname, dims, raw_code, rel_off in parsed:
                n_elems = int(math.prod(int(x) for x in dims)) if len(dims) else 0
                qtype: Any = raw_code
                try:
                    qenum = gguf_mod.GGMLQuantizationType(raw_code)
                    if qenum in quant_sizes:
                        block_size, type_size = quant_sizes[qenum]
                        n_bytes = (n_elems * int(type_size)) // int(block_size)
                        qtype = qenum
                    else:
                        n_bytes = next_off_by_idx[idx] - rel_off
                except ValueError:
                    n_bytes = next_off_by_idx[idx] - rel_off
                tensors.append(
                    types.SimpleNamespace(
                        name=tname,
                        field=fields[idx],
                        tensor_type=qtype,
                        shape=dims,
                        n_elements=n_elems,
                        n_bytes=n_bytes,
                        data_offset=int(start_offs + rel_off),
                    )
                )
            self.tensors = tensors

    return _FallbackGGUFReader(str(path))


def _sibling_value(sibling: Any, key: str, default: Any = None) -> Any:
    if isinstance(sibling, dict):
        return sibling.get(key, default)
    return getattr(sibling, key, default)


def _download_hf_prefix(
    repo_id: str,
    filename: str,
    revision: str | None,
    expected_size: int | None = None,
) -> Path:
    import huggingface_hub

    get_token = getattr(huggingface_hub, "get_token", None)
    token = os.environ.get("HF_TOKEN") or (get_token() if get_token else None)
    url = huggingface_hub.hf_hub_url(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
    )
    request = urllib.request.Request(url)
    request.add_header("Range", f"bytes=0-{RANGE_LIMIT - 1}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request) as response:
        payload = response.read(RANGE_LIMIT)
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


def _resolve_hf(
    target: str,
    filename: str | None,
    revision: str | None,
) -> tuple[Any, Path, str, int | None]:
    import gguf
    import huggingface_hub

    api = huggingface_hub.HfApi()
    info = api.model_info(target, revision=revision, files_metadata=True)
    resolved_name, size = _select_hf_sibling(list(info.siblings or []), filename)
    local_path = _download_hf_prefix(target, resolved_name, revision, expected_size=size)
    return _read_gguf(local_path, gguf), local_path, resolved_name, size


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
    import gguf

    src = Path(src_path)
    if not src.is_file():
        raise ValueError("--fix-template requires an existing local .gguf file")
    if (dst_path is not None) == bool(in_place):
        raise ValueError(
            "Specify either --output/-o <fixed.gguf> or --in-place with --fix-template"
        )

    reader = _read_gguf(src, gguf)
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
    last_field = reader.tensors[-1].field if reader.tensors else list(reader.fields.values())[-1]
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
    return findings


def inspect_gguf_target(
    target: str | Path,
    *,
    filename: str | None = None,
    revision: str | None = None,
    require_tools: bool = False,
) -> dict[str, Any]:
    """Inspect a local GGUF file or a Hugging Face repo and return a report."""
    import gguf

    path = Path(target)
    resolved_file: str
    source_kind: str
    file_size_bytes: int | None = None
    temp_path: Path | None = None

    if path.is_file():
        reader = _read_gguf(path, gguf)
        resolved_file = str(path)
        source_kind = "local_gguf"
        file_size_bytes = path.stat().st_size
    elif isinstance(target, str) and "/" in target and not path.exists():
        reader, temp_path, resolved_file, size = _resolve_hf(target, filename, revision)
        source_kind = "hf_repo"
        file_size_bytes = size
        if file_size_bytes is None:
            file_size_bytes = temp_path.stat().st_size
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
            "quant_type": _quant_label(tensor.tensor_type, gguf),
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
    raw_template = _extract_chat_template(reader)
    chat_template, template_findings = _audit_chat_template(
        raw_template,
        require_tools=require_tools,
    )
    if temp_path is not None:
        temp_path.unlink(missing_ok=True)

    findings = _collect_findings(roles, is_moe, has_mtp_head) + template_findings
    if any(item["severity"] == "CRITICAL" for item in findings):
        verdict = "CRITICAL"
    elif any(item["severity"] == "WARN" for item in findings):
        verdict = "WARN"
    else:
        verdict = "PASS"

    overall_bpw = (float(total_bytes) * 8.0) / max(total_elements, 1)
    return {
        "schema_version": SCHEMA_VERSION,
        "target": str(target),
        "resolved_file": resolved_file,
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
        "roles": roles,
        "chat_template": chat_template,
        "findings": findings,
        "verdict": verdict,
        "file_size_bytes": file_size_bytes,
    }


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
    repair_info = report.get("template_repair")
    if isinstance(repair_info, dict):
        console.print(
            "template_repair="
            f"patched={bool(repair_info.get('patched'))} "
            f"fixes={','.join(repair_info.get('applied_fixes') or []) or 'none'} "
            f"output={repair_info.get('output_path')} "
            f"in_place_fast_path={bool(repair_info.get('in_place_fast_path'))}"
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
    try:
        repair_info = None
        inspect_target: str | Path = args.target
        if args.fix_template:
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
        )
        if repair_info is not None:
            report["template_repair"] = repair_info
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
