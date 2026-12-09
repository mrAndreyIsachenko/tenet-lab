"""CPU regression tests for the Qwen-4 Compact-v4 surgery wave."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from sml.surgery.compact import compact_moe_checkpoint_streaming  # noqa: E402
from sml.surgery.fit_planner import plan_hardware_fit  # noqa: E402
from sml.surgery.gguf_ple_split import split_gguf_ple_engram  # noqa: E402
from sml.surgery.qwen4_compact import (  # noqa: E402
    distill_qwen4_kl_subspace_safe,
    export_calibrated_qwen4_checkpoint,
    offload_qwen4_ple_to_cpu,
    profile_qwen4_reap_and_teacher_logits,
    select_qwen4_keep_indices,
    slice_qwen4_experts_inplace,
)

_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_FMT = {2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 10: "<Q", 11: "<q", 12: "<d"}


def _sraw(value: str) -> bytes:
    payload = value.encode("utf-8")
    return struct.pack("<Q", len(payload)) + payload


def _kv_str(key: str, value: str) -> bytes:
    return _sraw(key) + struct.pack("<I", 8) + _sraw(value)


def _kv_u32(key: str, value: int) -> bytes:
    return _sraw(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def _kv_str_array(key: str, values: list[str]) -> bytes:
    items = b"".join(_sraw(v) for v in values)
    return (
        _sraw(key)
        + struct.pack("<I", 9)
        + struct.pack("<I", 8)
        + struct.pack("<Q", len(values))
        + items
    )


def _build_gguf(path: Path, tensors, kvs) -> None:
    descs, rel = b"", 0
    for name, dims, gtype, payload in tensors:
        descs += _sraw(name)
        descs += struct.pack("<I", len(dims))
        descs += b"".join(struct.pack("<Q", d) for d in dims)
        descs += struct.pack("<I", gtype) + struct.pack("<Q", rel)
        rel += len(payload)
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)) + b"".join(kvs) + descs
    pad = (-len(header)) % 32
    path.write_bytes(header + b"\x00" * pad + b"".join(t[3] for t in tensors))


def _parse_gguf(path: Path):
    data, pos = path.read_bytes(), 24
    magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", data[:24])
    assert magic == b"GGUF" and version == 3

    def read_str() -> str:
        nonlocal pos
        (size,) = struct.unpack("<Q", data[pos : pos + 8])
        pos += 8
        text = data[pos : pos + size].decode("utf-8")
        pos += size
        return text

    def read_val(vtype: int):
        nonlocal pos
        if vtype in _FIXED:
            size = _FIXED[vtype]
            raw = data[pos : pos + size]
            pos += size
            return struct.unpack(_FMT[vtype], raw)[0] if vtype in _FMT else raw
        if vtype == 8:
            return read_str()
        if vtype == 9:
            (etype,) = struct.unpack("<I", data[pos : pos + 4])
            (count,) = struct.unpack("<Q", data[pos + 4 : pos + 12])
            pos += 12
            return [read_val(etype) for _ in range(count)]
        raise AssertionError(f"unsupported gguf type {vtype}")

    kvs = {}
    for _ in range(n_kv):
        key = read_str()
        (vtype,) = struct.unpack("<I", data[pos : pos + 4])
        pos += 4
        kvs[key] = read_val(vtype)
    descs = []
    for _ in range(n_tensors):
        name = read_str()
        (ndims,) = struct.unpack("<I", data[pos : pos + 4])
        pos += 4
        dims = [struct.unpack("<Q", data[pos + 8 * i : pos + 8 * i + 8])[0] for i in range(ndims)]
        pos += 8 * ndims
        (gtype,) = struct.unpack("<I", data[pos : pos + 4])
        pos += 4
        (rel,) = struct.unpack("<Q", data[pos : pos + 8])
        pos += 8
        descs.append({"name": name, "dims": dims, "gtype": gtype, "rel": rel})
    alignment = 32
    data_start = (pos + alignment - 1) // alignment * alignment
    order = sorted(range(len(descs)), key=lambda i: descs[i]["rel"])
    payloads = {}
    for rank, index in enumerate(order):
        start = data_start + descs[index]["rel"]
        end = data_start + descs[order[rank + 1]]["rel"] if rank + 1 < len(order) else len(data)
        payloads[descs[index]["name"]] = data[start:end]
    return kvs, descs, payloads


def test_split_gguf_ple_engram_roundtrip(tmp_path: Path) -> None:
    backbone = ("blk.0.attn_output.weight", "output.weight")
    payloads = {
        "blk.0.attn_output.weight": b"A" * 32,
        "per_layer_token_embd.weight": b"P" * 32,
        "output.weight": b"Z" * 32,
    }
    tensors = [
        (name, [8], 0, payloads[name])
        for name in ("blk.0.attn_output.weight", "per_layer_token_embd.weight", "output.weight")
    ]
    kvs = [
        _kv_str("general.architecture", "qwen4"),
        _kv_u32("general.alignment", 32),
        _kv_str_array("tokenizer.ggml.tokens", ["<s>", "</s>"]),
    ]
    src = tmp_path / "src.gguf"
    _build_gguf(src, tensors, kvs)
    result = split_gguf_ple_engram(
        src, tmp_path / "shard", engram_out_path=tmp_path / "engram.gguf"
    )

    shard1 = Path(result["shard1_path"])
    shard2 = Path(result["shard2_path"])
    engram = Path(result["engram_path"])
    kvs1, descs1, pay1 = _parse_gguf(shard1)
    kvs2, descs2, pay2 = _parse_gguf(shard2)
    kvse, descse, paye = _parse_gguf(engram)

    assert len(descs1) == 2
    assert (kvs1["split.no"], kvs1["split.count"], kvs1["split.tensors.count"]) == (0, 2, 3)
    assert kvs1["general.architecture"] == "qwen4"
    assert kvs1["general.alignment"] == 32
    assert kvs1["tokenizer.ggml.tokens"] == ["<s>", "</s>"]
    assert {d["name"] for d in descs1} == set(backbone)
    for name in backbone:
        assert pay1[name] == payloads[name]

    assert len(descs2) == 1 and descs2[0]["name"] == "per_layer_token_embd.weight"
    assert (kvs2["split.no"], kvs2["split.count"], kvs2["split.tensors.count"]) == (1, 2, 3)
    assert pay2["per_layer_token_embd.weight"] == payloads["per_layer_token_embd.weight"]

    assert (kvse["split.no"], kvse["split.count"], kvse["split.tensors.count"]) == (0, 1, 3)
    assert len(descse) == 1 and descse[0]["name"] == "per_layer_token_embd.weight"
    assert paye["per_layer_token_embd.weight"] == payloads["per_layer_token_embd.weight"]

    bare = tmp_path / "backbone-only.gguf"
    _build_gguf(bare, [tensors[0], tensors[2]], kvs)
    with pytest.raises(ValueError):
        split_gguf_ple_engram(bare, tmp_path / "bad")


def test_compact_pinned_experts_and_tokenizer_compat_subdir(tmp_path: Path) -> None:
    from safetensors.torch import load_file, save_file

    torch.manual_seed(11)
    hidden, inter, experts, keep = 4, 3, 8, 4
    gate = torch.randn(experts, hidden)
    gate[:3] *= 0.01
    src = tmp_path / "src"
    src.mkdir()
    save_file(
        {
            "model.language_model.layers.0.mlp.gate.weight": gate,
            "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(
                experts, 2 * inter, hidden
            ),
            "model.language_model.layers.0.mlp.experts.down_proj": torch.randn(
                experts, hidden, inter
            ),
        },
        str(src / "model.safetensors"),
    )
    (src / "config.json").write_text(
        json.dumps(
            {
                "num_experts": experts,
                "text_config": {"num_experts": experts, "num_experts_per_tok": 2},
            }
        ),
        encoding="utf-8",
    )
    compat = src / "tokenizer-compat"
    compat.mkdir()
    (compat / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")

    out = tmp_path / "out"
    report = compact_moe_checkpoint_streaming(
        src, out, target_experts=keep, pinned_experts=(0, 1, 2)
    )
    layers = report["layers"]
    assert set(layers) == {"0"}
    assert set(range(3)) <= set(layers["0"]["keep_indices"])
    assert len(layers["0"]["keep_indices"]) == keep
    saved = load_file(str(out / "model.safetensors"))
    assert saved["model.language_model.layers.0.mlp.gate.weight"].shape[0] == keep
    assert (out / "tokenizer-compat" / "tokenizer.json").is_file()


def test_fit_planner_recognizes_qwen4_mtp_num_hidden_layers(tmp_path: Path) -> None:
    hidden, n_layers, moe_inter, vocab, heads, head_dim, experts, mtp = (
        256,
        4,
        64,
        1000,
        8,
        32,
        16,
        1,
    )
    cfg = {
        "hidden_size": hidden,
        "num_hidden_layers": n_layers,
        "num_attention_heads": heads,
        "num_key_value_heads": heads,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "tie_word_embeddings": True,
        "num_experts": experts,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": moe_inter,
        "intermediate_size": moe_inter,
        "mtp_num_hidden_layers": mtp,
    }
    model_dir = tmp_path / "qwen4"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    plan = plan_hardware_fit(model_dir, vram_gib=24.0, backend="cuda")
    attn = 2 * hidden * hidden + 2 * hidden * heads * head_dim
    blocks = n_layers + mtp
    non_routed = vocab * hidden + blocks * attn
    per_expert = blocks * (3 * hidden * moe_inter + hidden)
    expected = round((non_routed + experts * per_expert) / 1e9, 2)
    four_blocks = round(
        (vocab * hidden + n_layers * attn + experts * n_layers * (3 * hidden * moe_inter + hidden))
        / 1e9,
        2,
    )
    assert plan["is_moe"] is True
    assert plan["num_mtp_layers"] == mtp
    assert plan["params_before_b"] == expected
    assert expected != four_blocks


HIDDEN, INTER, N_EXP, TOP_K, VOCAB = 8, 6, 8, 2, 16


class _Experts(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(N_EXP, 2 * INTER, HIDDEN) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(N_EXP, HIDDEN, INTER) * 0.1)
        self.act_fn = nn.GELU()


class _Shared(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, INTER)
        self.up_proj = nn.Linear(HIDDEN, INTER)
        self.down_proj = nn.Linear(INTER, HIDDEN)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))


class _Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Linear(HIDDEN, N_EXP)
        self.experts = _Experts()
        self.shared_expert = _Shared()


class _Layer(nn.Module):
    def __init__(self, with_ple: bool = False) -> None:
        super().__init__()
        self.mlp = _Mlp()
        self.ple = nn.Module()
        if with_ple:
            self.ple.ple_embedding = nn.Embedding(VOCAB, HIDDEN)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.mlp.gate(x)
        n_experts = self.mlp.experts.gate_up_proj.shape[0]
        top_k = min(TOP_K, n_experts)
        top_w, top_i = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)
        top_w = top_w / top_w.sum(-1, keepdim=True).clamp_min(1e-8)
        flat = x.reshape(-1, HIDDEN)
        out = self.mlp.shared_expert(flat)
        top_i, top_w = top_i.reshape(-1, top_k), top_w.reshape(-1, top_k)
        for expert in range(n_experts):
            pos = (top_i == expert).nonzero(as_tuple=False)
            if pos.numel() == 0:
                continue
            rows, cols = pos[:, 0], pos[:, 1]
            gate, up = F.linear(flat[rows], self.mlp.experts.gate_up_proj[expert]).chunk(2, -1)
            mid = F.gelu(gate) * up
            contrib = F.linear(mid, self.mlp.experts.down_proj[expert]) * top_w[rows, cols, None]
            out = out.index_add(0, rows, contrib)
        return out.reshape(x.shape)


class _Qwen4(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_experts=N_EXP,
            top_k_experts=TOP_K,
            text_config=SimpleNamespace(num_experts=N_EXP, top_k_experts=TOP_K),
        )
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([_Layer(), _Layer(with_ple=True)])
        self.embed = nn.Embedding(VOCAB, HIDDEN)
        self.head = nn.Linear(HIDDEN, VOCAB)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        x = self.embed(input_ids)
        for layer in self.model.language_model.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.head(x))


def test_qwen4_compact_ple_offload_and_mtp_distinct_export(tmp_path: Path) -> None:
    from safetensors.torch import load_file, save_file

    torch.manual_seed(5)
    model = _Qwen4()
    layers = model.model.language_model.layers
    assert offload_qwen4_ple_to_cpu(model) == 1
    ids = torch.randint(0, VOCAB, (6, 5))
    reap, freq, tea_idx, tea_logp = profile_qwen4_reap_and_teacher_logits(
        model, ids, topk_distill=8, top_k_experts=TOP_K, batch_size=2
    )
    assert set(reap) == {0, 1}
    keep = {
        i: select_qwen4_keep_indices(
            reap[i], layers[i].mlp.gate.weight.detach(), 4, penalty=0.03, pinned_experts=(0, 1, 2)
        )
        for i in range(2)
    }
    assert all(len(v) == 4 and set(range(3)) <= set(v) for v in keep.values())
    slice_qwen4_experts_inplace(model, keep, 4)
    basis = {i: torch.eye(HIDDEN)[:2].clone() for i in range(2)}
    distill_qwen4_kl_subspace_safe(model, ids, tea_idx, tea_logp, basis, steps=2, grad_accum=1)

    src = tmp_path / "src"
    src.mkdir()
    marker = 5.0
    src_tensors = {}
    for name in ("gate.weight", "experts.gate_up_proj", "experts.down_proj"):
        src_tensors[f"model.language_model.layers.0.mlp.{name}"] = torch.randn(
            N_EXP,
            *(
                (HIDDEN,)
                if name == "gate.weight"
                else (2 * INTER, HIDDEN)
                if "gate_up" in name
                else (HIDDEN, INTER)
            ),
        )
        src_tensors[f"mtp.layers.0.mlp.{name}"] = (
            src_tensors[f"model.language_model.layers.0.mlp.{name}"] + marker
        )
    src_tensors["model.language_model.layers.1.ple.ple_embedding.weight"] = torch.randn(
        VOCAB, HIDDEN
    )
    save_file(src_tensors, str(src / "model.safetensors"))
    (src / "config.json").write_text(
        json.dumps(
            {"num_experts": N_EXP, "text_config": {"num_experts": N_EXP, "top_k_experts": TOP_K}}
        ),
        encoding="utf-8",
    )
    compat = src / "tokenizer-compat"
    compat.mkdir()
    (compat / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")

    out = tmp_path / "out"
    report = export_calibrated_qwen4_checkpoint(src, out, model, keep, reap, freq, 4)
    assert report["ple_engram_params"] > 0
    assert report["backbone_params_after"] > 0
    saved = load_file(str(out / "model.safetensors"))
    for name in ("gate.weight", "experts.gate_up_proj", "experts.down_proj"):
        mtp_key, base_key = f"mtp.layers.0.mlp.{name}", f"model.language_model.layers.0.mlp.{name}"
        assert saved[mtp_key].shape[0] == 4
        assert not torch.equal(saved[mtp_key], saved[base_key])
    assert (out / "tokenizer-compat" / "merges.txt").is_file()
    assert json.loads((out / "compact_report.json").read_text())["ple_engram_params"] > 0


def test_qwen4_v4_wave_runner_readme_and_stage2_cli(tmp_path: Path) -> None:
    from scripts.run_qwen4_v4_wave import (
        REPO_16B,
        WAVE_16B,
        _move_non_ple_to_device,
        _readme,
        _stage2_command,
    )
    from scripts.run_tenet_v4_stage2 import build_parser as build_stage2_parser

    card = _readme(
        REPO_16B,
        WAVE_16B,
        {
            "shard1_gib": 9.91,
            "shard2_gib": 10.73,
            "gsm8k_acc": 0.9167,
            "humaneval_acc": 0.9,
            "ppl": 8.9,
        },
        20.64,
        compact=True,
    )
    assert card.startswith("---\n")
    assert "\n---\n\n# " in card
    assert "base_model: Qwen/Qwen4-35B-A3B" in card
    assert "per_layer_token_embd=CPU" in card
    assert "9.91 GiB" in card

    argv = _stage2_command(
        tmp_path / "m", "Qwen/Qwen4-35B-A3B", tmp_path / "b", tmp_path / "o", smoke=True
    )
    parsed = build_stage2_parser().parse_args(argv[2:])
    assert parsed.dpo_limit == 4
    assert parsed.limit == 2
    assert parsed.include_mlp_gate_up is True

    model = _Qwen4()
    assert offload_qwen4_ple_to_cpu(model) == 1
    _move_non_ple_to_device(model, "meta")
    assert all(p.is_leaf for p in model.parameters())
    assert (
        next(model.model.language_model.layers[1].ple.ple_embedding.parameters()).device.type
        == "cpu"
    )
    assert next(model.model.language_model.layers[0].parameters()).device.type == "meta"
    ple_out = model.model.language_model.layers[1].ple.ple_embedding(torch.tensor([[1, 2]]))
    assert ple_out.device.type == "meta"


def test_sanitize_imatrix_gguf_strips_conv1d(tmp_path: Path) -> None:
    from sml.surgery.gguf_ple_split import sanitize_imatrix_gguf

    imat = tmp_path / "imatrix.dat"
    _build_gguf(
        imat,
        [
            ("blk.0.attn_output.weight.in_sum2", [8], 0, b"A" * 32),
            ("blk.1.ple_conv1d.weight.in_sum2", [8], 0, b"B" * 32),
            ("blk.1.ple_conv1d.weight.counts", [8], 0, b"C" * 32),
            ("blk.1.ple_key.weight.in_sum2", [8], 0, b"D" * 32),
        ],
        [_kv_u32("general.alignment", 32)],
    )
    assert sanitize_imatrix_gguf(imat) == 2
    assert sanitize_imatrix_gguf(imat) == 0
    _kvs, descs, pay = _parse_gguf(imat)
    assert [d["name"] for d in descs] == [
        "blk.0.attn_output.weight.in_sum2",
        "blk.1.ple_key.weight.in_sum2",
    ]
    assert pay["blk.1.ple_key.weight.in_sum2"] == b"D" * 32


def test_humaneval_and_gsm8k_extractors_handle_think_prose_and_typing_imports() -> None:
    import subprocess
    import sys

    from scripts.run_qwen4_v4_wave import _assemble_humaneval_program, _extract_gsm8k_number

    assert _extract_gsm8k_number("<think>999</think>\nTotal is $18.00.\n#### 18.00") == 18.0
    assert _extract_gsm8k_number("Step 1: 5+7=12. \\boxed{1,200}") == 1200.0

    prompt = (
        "from typing import List\n\n\n"
        "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
        '    """Docstring"""\n'
    )
    test_code = (
        "def check(candidate):\n"
        "    assert candidate([1.0, 2.0, 3.0], 0.5) is False\n"
        "    assert candidate([1.0, 2.8, 3.0], 0.3) is True\n"
    )
    reply_with_think_and_prose = (
        "<think>Compare sorted pairs.</think>\nHere is the solution:\n"
        "```python\n"
        "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
        "    s = sorted(numbers)\n"
        "    return any(b - a < threshold for a, b in zip(s, s[1:]))\n"
        "```\nHope this helps!"
    )
    prog1 = _assemble_humaneval_program(
        prompt, reply_with_think_and_prose, "has_close_elements", test_code
    )
    assert subprocess.run([sys.executable, "-c", prog1], check=False).returncode == 0

    reply_body_only = "s = sorted(numbers)\nreturn any(b - a < threshold for a, b in zip(s, s[1:]))"
    prog2 = _assemble_humaneval_program(prompt, reply_body_only, "has_close_elements", test_code)
    assert subprocess.run([sys.executable, "-c", prog2], check=False).returncode == 0
