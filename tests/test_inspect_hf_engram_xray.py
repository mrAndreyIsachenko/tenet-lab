"""Offline tests for tenet inspect engram/PLE X-ray, HF URI handling, shard merging.

Builds tiny synthetic GGUF files with ``gguf.GGUFWriter`` (same approach as
``tests/test_cli_v039_dx.py``) and mocks ``HfApi.model_info`` /
``_download_hf_prefix`` for ``hf://`` and ``https://huggingface.co/...``
multi-shard repos.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from sml.inspect_cli import (  # noqa: E402
    SECONDARY_RANGE_LIMIT,
    _shard_group_filenames,
    inspect_gguf_target,
    normalize_hf_target,
    render_inspect_report,
    run_inspect_cli,
)

_QTYPE = gguf.GGMLQuantizationType
_QUANT_SIZES = getattr(gguf, "GGML_QUANT_SIZES", {})


def _layout(qtype: object) -> tuple[int, int]:
    block, nbytes = _QUANT_SIZES[qtype]
    return int(block), int(nbytes)


def _bpw(qtype: object) -> float:
    block, nbytes = _layout(qtype)
    return nbytes * 8.0 / block


def _add_raw(writer: object, name: str, qtype: object, n_elems: int) -> None:
    block, block_bytes = _layout(qtype)
    assert n_elems % block == 0, f"{name}: {n_elems} not a multiple of {block}"
    n_bytes = (n_elems // block) * block_bytes
    payload = np.frombuffer(bytes(n_bytes), dtype=np.uint8)
    writer.add_tensor(name, payload, raw_shape=(n_bytes,), raw_dtype=qtype)


def _write_gguf(
    path: Path,
    *,
    tensors: list[tuple[str, object, int]],
    template: str | None = None,
) -> Path:
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_uint32("llama.block_count", 1)
    writer.add_uint32("llama.context_length", 4096)
    writer.add_string("general.architecture", "llama")
    if template is not None:
        writer.add_string("tokenizer.chat_template", template)
    for name, qtype, n_elems in tensors:
        if qtype in (np.float32,):
            writer.add_tensor(name, np.zeros((n_elems,), dtype=np.float32))
        else:
            _add_raw(writer, name, qtype, n_elems)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


# Keep tensor byte volumes large enough that GiB rounding (3 decimals) is
# nonzero — tiny synthetic tensors round to 0.0 GiB otherwise.
_NELEM_BACKBONE = 512 * 1024  # per backbone tensor
_NELEM_ENGRAM = 1024 * 1024  # per engram tensor


def _two_shard_paths(
    tmp_path: Path,
    *,
    engram_qtype: object,
    stem: str = "model",
) -> list[Path]:
    shard1 = _write_gguf(
        tmp_path / f"{stem}-00001-of-00002.gguf",
        tensors=[
            ("blk.0.attn_q.weight", _QTYPE.Q8_0, _NELEM_BACKBONE),
            ("token_embd.weight", np.float32, _NELEM_BACKBONE),
        ],
        template="{% for m in messages %}{{ m.content }}{% endfor %}",
    )
    shard2 = _write_gguf(
        tmp_path / f"{stem}-00002-of-00002.gguf",
        tensors=[
            ("per_layer_token_embd.weight", engram_qtype, _NELEM_ENGRAM),
        ],
    )
    return [shard1, shard2]


# ---------------------------------------------------------------------------
# normalize_hf_target
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("hf://unsloth/Qwen3-30B-GGUF", ("unsloth/Qwen3-30B-GGUF", None, None)),
        ("hf://o/r@main", ("o/r", None, "main")),
        ("hf://o/r/f.gguf", ("o/r", "f.gguf", None)),
        ("hf://o/r@rev/sub/dir/f.gguf", ("o/r", "sub/dir/f.gguf", "rev")),
        ("https://huggingface.co/o/r", ("o/r", None, None)),
        ("https://huggingface.co/o/r/tree/main", ("o/r", None, "main")),
        ("https://huggingface.co/o/r/tree/main/sub", ("o/r", "sub", "main")),
        ("https://huggingface.co/o/r/blob/main/f.gguf", ("o/r", "f.gguf", "main")),
        ("https://huggingface.co/o/r/resolve/main/f.gguf", ("o/r", "f.gguf", "main")),
        ("owner/repo", ("owner/repo", None, None)),
        ("./local", None),
        ("single", None),
        ("a/b/c", None),
    ],
)
def test_normalize_hf_target(target: str, expected: tuple | None) -> None:
    assert normalize_hf_target(target) == expected


def test_normalize_hf_target_explicit_args_win() -> None:
    assert normalize_hf_target("hf://o/r@main/f.gguf", filename="g.gguf", revision="dev") == (
        "o/r",
        "g.gguf",
        "dev",
    )
    assert normalize_hf_target("hf://o/r/f.gguf", revision="nightly") == (
        "o/r",
        "f.gguf",
        "nightly",
    )


# ---------------------------------------------------------------------------
# _shard_group_filenames
# ---------------------------------------------------------------------------


def test_shard_group_filenames_sorts_and_isolates_group() -> None:
    candidates = [
        "Qwen-00002-of-00002.gguf",
        "other-00001-of-00003.gguf",
        "Qwen-00001-of-00002.gguf",
        "Qwen-readme.gguf",
    ]
    assert _shard_group_filenames("Qwen-00001-of-00002.gguf", candidates) == [
        "Qwen-00001-of-00002.gguf",
        "Qwen-00002-of-00002.gguf",
    ]
    assert _shard_group_filenames("Qwen-readme.gguf", candidates) == ["Qwen-readme.gguf"]
    assert _shard_group_filenames("Qwen-00001-of-00002.gguf", ["Qwen-00001-of-00002.gguf"]) == [
        "Qwen-00001-of-00002.gguf"
    ]


# ---------------------------------------------------------------------------
# Role classification
# ---------------------------------------------------------------------------


def test_classify_engram_ple_role() -> None:
    from sml.inspect_cli import _classify_role

    for name in (
        "per_layer_token_embd.weight",
        "blk.3.engram_key.weight",
        "ngram_cache.weight",
        "ple.ple_1.weight",
        "blk.0.ple_gate.weight",
    ):
        assert _classify_role(name) == "engram_ple", name


def test_classify_token_embedding_remains_embeddings_output() -> None:
    from sml.inspect_cli import _classify_role

    assert _classify_role("token_embd.weight") == "embeddings_output"
    assert _classify_role("output.weight") == "embeddings_output"


# ---------------------------------------------------------------------------
# Local multi-shard merge
# ---------------------------------------------------------------------------


def test_local_two_shard_merge_warns_sub_q8_engram(tmp_path: Path) -> None:
    shard_paths = _two_shard_paths(tmp_path, engram_qtype=_QTYPE.IQ4_NL)
    report = inspect_gguf_target(shard_paths[0])
    assert report["source_kind"] == "local_gguf"
    assert report["shard_count"] == 2
    assert report["has_engram_ple"] is True
    assert report["resolved_files"][0].endswith("-00001-of-00002.gguf")
    assert report["resolved_files"][1].endswith("-00002-of-00002.gguf")
    assert report["resolved_file"] == report["resolved_files"][0]
    assert report["file_size_bytes"] == sum(p.stat().st_size for p in shard_paths)
    engram = report["roles"]["engram_ple"]
    assert engram["tensor_count"] == 1
    assert engram["quant_types"] == ["IQ4_NL"]
    assert engram["total_gib"] > 0
    assert report["memory_fit"]["cpu_offloadable_engram_gib"] > 0
    assert report["memory_fit"]["gpu_backbone_gib"] > 0
    codes = [f["code"] for f in report["findings"]]
    assert "engram_ple_sub_q8" in codes
    assert "engram_ple_overquantized" not in codes
    assert report["verdict"] == "WARN"


def test_local_two_shard_merge_critical_overquantized_engram(tmp_path: Path) -> None:
    shard_paths = _two_shard_paths(tmp_path, engram_qtype=_QTYPE.Q2_K)
    report = inspect_gguf_target(shard_paths[0])
    engram = report["roles"]["engram_ple"]
    assert engram["quant_types"] == ["Q2_K"]
    assert float(engram["min_bpw"]) < 4.25
    codes = [f["code"] for f in report["findings"]]
    assert "engram_ple_overquantized" in codes
    assert report["verdict"] == "CRITICAL"


def test_local_single_file_unchanged(tmp_path: Path) -> None:
    single = _write_gguf(
        tmp_path / "plain.gguf",
        tensors=[("blk.0.attn_q.weight", _QTYPE.Q8_0, _NELEM_BACKBONE)],
    )
    report = inspect_gguf_target(single)
    assert report["shard_count"] == 1
    assert report["has_engram_ple"] is False
    assert report["memory_fit"]["recommended_ot_flag"] is None


# ---------------------------------------------------------------------------
# filename_quant_mismatch
# ---------------------------------------------------------------------------


def test_filename_quant_mismatch_warns_for_q8_k_name_without_q8_k_tensors(
    tmp_path: Path,
) -> None:
    target = _write_gguf(
        tmp_path / "Model-UD-Q8_K_XL.gguf",
        tensors=[
            ("blk.0.attn_q.weight", _QTYPE.Q8_0, _NELEM_BACKBONE),
            ("token_embd.weight", np.float32, _NELEM_BACKBONE),
        ],
    )
    report = inspect_gguf_target(target)
    codes = [f["code"] for f in report["findings"]]
    assert "filename_quant_mismatch" in codes
    assert "engram_ple_sub_q8" not in codes
    mismatch = next(f for f in report["findings"] if f["code"] == "filename_quant_mismatch")
    assert mismatch["severity"] == "WARN"
    assert report["verdict"] == "WARN"


def test_no_filename_mismatch_when_q8_k_tensors_present(tmp_path: Path) -> None:
    if _QTYPE.Q8_K not in _QUANT_SIZES:
        pytest.skip("gguf package lacks Q8_K")
    target = _write_gguf(
        tmp_path / "Model-UD-Q8_K_XL.gguf",
        tensors=[("blk.0.attn_q.weight", _QTYPE.Q8_K, _NELEM_BACKBONE)],
    )
    report = inspect_gguf_target(target)
    codes = [f["code"] for f in report["findings"]]
    assert "filename_quant_mismatch" not in codes


# ---------------------------------------------------------------------------
# HF URI multi-shard with mocked HfApi + downloads
# ---------------------------------------------------------------------------


def _install_hf_fakes(
    monkeypatch: pytest.MonkeyPatch,
    repo_files: list[str],
) -> None:
    siblings = [SimpleNamespace(rfilename=name, size=1024 * 1024) for name in repo_files]
    info = SimpleNamespace(siblings=siblings)

    def fake_model_info(self, repo_id, revision=None, files_metadata=False, **kw):
        assert repo_id == "o/r"
        return info

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", fake_model_info)


def test_hf_uri_multi_shard_merge_with_mocked_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_dir = tmp_path / "hf"
    local_dir.mkdir()
    _write_gguf(
        local_dir / "M-00001-of-00002.gguf",
        tensors=[
            ("blk.0.attn_q.weight", _QTYPE.Q8_0, _NELEM_BACKBONE),
            ("token_embd.weight", np.float32, _NELEM_BACKBONE),
        ],
        template="{% for m in messages %}{{ m.content }}{% endfor %}",
    )
    _write_gguf(
        local_dir / "M-00002-of-00002.gguf",
        tensors=[("per_layer_token_embd.weight", _QTYPE.IQ4_NL, _NELEM_ENGRAM)],
    )
    _install_hf_fakes(
        monkeypatch,
        ["M-00001-of-00002.gguf", "M-00002-of-00002.gguf"],
    )

    # Serve the local shard bytes through the "network" prefix download.
    def local_copy(repo_id, filename, revision, expected_size=None, range_limit=16 * 1024 * 1024):
        return _read_to_temp(local_dir / filename, range_limit)

    monkeypatch.setattr("sml.inspect_cli._download_hf_prefix", local_copy)

    for uri in (
        "hf://o/r@main",
        "https://huggingface.co/o/r/blob/main/M-00001-of-00002.gguf",
    ):
        report = inspect_gguf_target(uri)
        assert report["source_kind"] == "hf_repo"
        assert report["shard_count"] == 2
        assert report["resolved_files"] == [
            "M-00001-of-00002.gguf",
            "M-00002-of-00002.gguf",
        ]
        assert report["resolved_file"] == "M-00001-of-00002.gguf"
        assert report["has_engram_ple"] is True
        assert report["architecture"] == "llama"
        assert report["chat_template"]["present"] is True
        assert report["file_size_bytes"] == 2 * 1024 * 1024
        codes = [f["code"] for f in report["findings"]]
        assert "engram_ple_sub_q8" in codes
        assert report["verdict"] == "WARN"


def _read_to_temp(src: Path, range_limit: int) -> Path:
    import tempfile

    payload = src.read_bytes()[:range_limit]
    fd, name = tempfile.mkstemp(suffix=".gguf")
    import os as _os

    with _os.fdopen(fd, "wb") as fh:
        fh.write(payload)
    return Path(name)


def test_secondary_shard_uses_smaller_range_then_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_dir = tmp_path / "hf2"
    local_dir.mkdir()
    _write_gguf(
        local_dir / "S-00001-of-00002.gguf",
        tensors=[("blk.0.attn_q.weight", _QTYPE.Q8_0, _NELEM_BACKBONE)],
        template="{% for m in messages %}{{ m.content }}{% endfor %}",
    )
    _write_gguf(
        local_dir / "S-00002-of-00002.gguf",
        tensors=[("per_layer_token_embd.weight", _QTYPE.IQ4_NL, _NELEM_ENGRAM)],
    )
    _install_hf_fakes(monkeypatch, ["S-00001-of-00002.gguf", "S-00002-of-00002.gguf"])

    limits: list[int] = []

    def local_copy(repo_id, filename, revision, expected_size=None, range_limit=16 * 1024 * 1024):
        limits.append(range_limit)
        return _read_to_temp(local_dir / filename, range_limit)

    monkeypatch.setattr("sml.inspect_cli._download_hf_prefix", local_copy)
    report = inspect_gguf_target("hf://o/r")
    assert report["shard_count"] == 2
    # Primary shard uses the default 16 MiB limit.
    assert limits[0] == 16 * 1024 * 1024
    # Secondary shard starts at the smaller 4 MiB limit.
    assert SECONDARY_RANGE_LIMIT == 4 * 1024 * 1024
    assert SECONDARY_RANGE_LIMIT in limits
    assert report["has_engram_ple"] is True


# ---------------------------------------------------------------------------
# Memory fit / --vram-gib
# ---------------------------------------------------------------------------


def test_memory_fit_with_vram_gib_cli(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    shard_paths = _two_shard_paths(tmp_path, engram_qtype=_QTYPE.IQ4_NL)
    base_report = inspect_gguf_target(shard_paths[0])
    # Pick a tight VRAM budget between (gpu_backbone + 1.5) and (total_weights + 1.5)
    tight_vram = round(
        1.5
        + (
            base_report["memory_fit"]["gpu_backbone_gib"]
            + base_report["memory_fit"]["total_weights_gib"]
        )
        / 2.0,
        4,
    )
    report = inspect_gguf_target(shard_paths[0], vram_gib=tight_vram)
    mf = report["memory_fit"]
    assert mf["vram_budget_gib"] == tight_vram
    assert mf["kv_overhead_gib"] == 1.5
    assert mf["fits_full_gpu"] is False
    assert mf["fits_with_engram_cpu_offload"] is True
    assert mf["recommended_ot_flag"] == '-ot "per_layer_token_embd\\.weight=CPU"'
    assert mf["cpu_offloadable_engram_gib"] > 0
    assert (
        abs(mf["total_weights_gib"] - (mf["gpu_backbone_gib"] + mf["cpu_offloadable_engram_gib"]))
        < 0.01
    )

    # Full CLI round trip: --vram-gib <tight_vram> --json.
    rc = run_inspect_cli(
        [
            str(shard_paths[0]),
            "--vram-gib",
            str(tight_vram),
            "--json",
            "--fail-on",
            "none",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["memory_fit"]["vram_budget_gib"] == tight_vram
    assert payload["memory_fit"]["fits_full_gpu"] is False
    assert payload["memory_fit"]["fits_with_engram_cpu_offload"] is True


def test_render_memory_fit_line(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from rich.console import Console

    shard_paths = _two_shard_paths(tmp_path, engram_qtype=_QTYPE.IQ4_NL)
    report = inspect_gguf_target(shard_paths[0], vram_gib=16.0)
    console = Console(force_terminal=False, width=200)
    render_inspect_report(report, console)
    out = capsys.readouterr().out
    assert "memory_fit=" in out
    assert "fits_with_engram_cpu_offload=True" in out
    assert "ot=" in out


# ---------------------------------------------------------------------------
# Zero-numpy streaming GGUF reader
# ---------------------------------------------------------------------------


def test_streaming_gguf_reader_skips_large_bpe_arrays_without_gguf_or_numpy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import struct
    import sys
    import tracemalloc

    from sml.inspect_cli import BUG_BOOL, patch_gguf_chat_template

    path = tmp_path / "streaming-engram.gguf"
    n_tokens = 50_000
    tokens = [f"tok{i}".encode() for i in range(n_tokens)]
    merges = [b"a b" for _ in range(n_tokens)]
    template = "{{ " + BUG_BOOL + " }}"

    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", 1)  # n_tensors
    out += struct.pack("<Q", 7)  # n_kv

    def add_key(key: str) -> None:
        kb = key.encode()
        out.extend(struct.pack("<Q", len(kb)) + kb)

    def add_u32(key: str, value: int) -> None:
        add_key(key)
        out.extend(struct.pack("<II", 4, value))

    def add_str(key: str, value: str) -> None:
        add_key(key)
        vb = value.encode()
        out.extend(struct.pack("<IQ", 8, len(vb)) + vb)

    def add_str_array(key: str, values: list[bytes]) -> None:
        add_key(key)
        out.extend(struct.pack("<IIQ", 9, 8, len(values)))
        for item in values:
            out.extend(struct.pack("<Q", len(item)) + item)

    def add_f32_array(key: str, count: int) -> None:
        add_key(key)
        out.extend(struct.pack("<IIQ", 9, 6, count))
        out.extend(b"\x00" * (count * 4))

    add_str("general.architecture", "llama")
    add_u32("llama.block_count", 1)
    add_u32("llama.context_length", 4096)
    add_str_array("tokenizer.ggml.tokens", tokens)
    add_str_array("tokenizer.ggml.merges", merges)
    add_f32_array("tokenizer.ggml.scores", n_tokens)
    add_str("tokenizer.chat_template", template)

    tname = b"per_layer_token_embd.weight"
    out.extend(struct.pack("<Q", len(tname)) + tname)
    out.extend(struct.pack("<I", 1))
    out.extend(struct.pack("<Q", 1024))
    out.extend(struct.pack("<I", 20))  # IQ4_NL
    out.extend(struct.pack("<Q", 0))
    pad = (-len(out)) % 32
    out.extend(b"\x00" * pad)
    out.extend(b"\x00" * ((1024 * 18) // 32))
    path.write_bytes(out)

    monkeypatch.setitem(sys.modules, "gguf", None)
    monkeypatch.setitem(sys.modules, "numpy", None)

    tracemalloc.start()
    try:
        report = inspect_gguf_target(path)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 5 * 1024 * 1024
    codes = [finding["code"] for finding in report["findings"]]
    assert "engram_ple_sub_q8" in codes
    assert "chat_template_python_bool_null_args" in codes

    patch_result = patch_gguf_chat_template(path, in_place=True)
    assert patch_result["patched"] is True
    assert "chat_template_python_bool_null_args" in patch_result["applied_fixes"]

    repaired = inspect_gguf_target(path)
    template_findings = [
        finding for finding in repaired["findings"] if finding["code"].startswith("chat_template")
    ]
    assert template_findings == []
