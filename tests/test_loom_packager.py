"""Unit tests for AMD Loom GGUF header parity & lockfile packaging."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from sml.hub.loom_packager import (
    build_loom_lockfile,
    build_loom_tensor_type_args,
    generate_loom_model_card,
    parse_gguf_header_bytes,
    sha256_and_size,
    verify_gguf_layout_parity,
)


def _make_minimal_gguf(tensors: list[tuple[str, list[int], int]]) -> bytes:
    """Construct a valid minimal GGUF v3 header for testing."""
    kv_key = b"general.architecture"
    kv_val = b"qwen35moe"
    parts = [
        struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 1),
        struct.pack("<Q", len(kv_key)),
        kv_key,
        struct.pack("<I", 8),
        struct.pack("<Q", len(kv_val)),
        kv_val,
    ]
    offset = 0
    for name, dims, ttype in tensors:
        nb = name.encode("utf-8")
        parts.append(struct.pack("<Q", len(nb)) + nb)
        parts.append(struct.pack("<I", len(dims)))
        parts.append(struct.pack(f"<{len(dims)}Q", *dims))
        parts.append(struct.pack("<IQ", ttype, offset))
        offset += 64
    return b"".join(parts)


def test_parse_and_verify_gguf_layout_parity(tmp_path: Path) -> None:
    raw = _make_minimal_gguf(
        [
            ("token_embd.weight", [2048, 248320], 8),  # Q8_0
            ("blk.0.ffn_down_exps.weight", [512, 2048, 64], 40),  # NVFP4
            ("blk.0.attn_norm.weight", [2048], 0),  # F32
        ]
    )
    kv, parsed = parse_gguf_header_bytes(raw)
    assert kv["general.architecture"] == "qwen35moe"
    assert parsed["blk.0.ffn_down_exps.weight"] == ([512, 2048, 64], "NVFP4")

    gguf_file = tmp_path / "sample.gguf"
    gguf_file.write_bytes(raw)
    res = verify_gguf_layout_parity([gguf_file], parsed)
    assert res == {"ok": True, "tensor_count": 3}

    bad_expected = dict(parsed)
    bad_expected["token_embd.weight"] = ([2048, 248320], "Q4_K")
    with pytest.raises(ValueError, match="Loom GGUF layout mismatch"):
        verify_gguf_layout_parity([gguf_file], bad_expected)


def test_build_loom_tensor_type_args_pins_nvfp4_and_skips_1d() -> None:
    target = {
        "token_embd.weight": ([2048, 248320], "Q8_0"),
        "output.weight": ([2048, 248320], "Q6_K"),
        "blk.0.ffn_down_exps.weight": ([512, 2048, 64], "NVFP4"),
        "blk.0.ssm_alpha.weight": ([2048, 32], "Q8_0"),
        "blk.0.attn_norm.weight": ([2048], "F32"),
    }
    args = build_loom_tensor_type_args(target)
    assert "--token-embedding-type" in args
    assert "--output-tensor-type" in args
    assert "^blk\\.0\\.ssm_alpha\\.weight$=Q8_0" in args
    assert "^blk\\.0\\.ffn_down_exps\\.weight$=NVFP4" in args
    assert not any("attn_norm" in a for a in args)


def test_lockfile_and_model_card_single_upstream_base_model(tmp_path: Path) -> None:
    dummy = tmp_path / "mtp.gguf"
    dummy.write_bytes(b"hello-loom")
    digest, size = sha256_and_size(dummy)
    assert size == 10
    lock = build_loom_lockfile(
        {"quantized": ("mr-andrey-isachenko/Tenet-Qwen3.8-GGUF", "abc1234")},
        [{"origin": "@quantized/mtp.gguf", "size": size, "sha256": digest}],
    )
    assert lock["schema_version"] == 2
    assert lock["origins"]["quantized"]["resolved"]["revision"] == "abc1234"

    card = generate_loom_model_card(
        tenet_model_id="Tenet-125B-A6B-Qwen3.8-Unslop-v3",
        loom_repo_id="mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Unslop-v3-loom",
        upstream_base_model="Qwen/Qwen3.8-Flash-Next",
        upstream_loom_repo="loom-fun/unsloth-Qwen3.8-Flash-Next-loom",
        gguf_repo_id="mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF",
        preset_name="vision-mtp",
        summary_bullet="90.16% untouched experts, H22 MTP KL -57.49%",
    )
    assert "base_model: Qwen/Qwen3.8-Flash-Next\n" in card
    assert "loom-fetch huggingface:mr-andrey-isachenko/" in card


def test_gguf_model_card_and_modelfile_for_v3_moes() -> None:
    from sml.hub.model_card import TENET_V2_GGUF_REPOS, generate_tenet_gguf_model_card
    from sml.hub.release import render_ollama_modelfile

    base_map = {
        "Tenet-26B-A3B-Inkling2-Unslop-v3": "thinkingmachines/Inkling-2-Mini",
        "Tenet-125B-A6B-Qwen3.8-Unslop-v3": "Qwen/Qwen3.8-Flash-Next",
    }
    for mid, base_model in base_map.items():
        gguf_repo_name = TENET_V2_GGUF_REPOS[mid]
        stem = gguf_repo_name.removesuffix("-GGUF")
        qfiles = {
            "UD-Q4_K_XL": {
                "path": f"{stem}-UD-Q4_K_XL.gguf",
                "size_bytes": 17_629_760_736,
                "size": "17.63 GB",
            }
        }
        mf = render_ollama_modelfile(gguf_repo_name, {}, gguf_filename=qfiles["UD-Q4_K_XL"]["path"])
        assert "FROM " in mf
        md = generate_tenet_gguf_model_card(
            mid,
            base_model,
            gguf_repo_name=gguf_repo_name,
            hf_namespace="mr-andrey-isachenko",
            quant_files=qfiles,
            cka_recipe={},
            is_moe=True,
        )
        assert f"base_model: {base_model}" in md
