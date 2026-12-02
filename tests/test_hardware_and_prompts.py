"""MR-1 contract tests: hardware budget, quantized shapes, Llama4 MoE routing,
live H23 Pass-2 calibration fixes, and prompt-override / fail-fast validation.

All fixtures are synthetic CPU-only and finish in well under a second each.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sml.presets import load_custom_prompt_overrides, load_preset
from sml.surgery.cka import get_moe_layer_components, is_router_weight_key
from sml.surgery.hardware import probe_hardware_budget
from sml.surgery.runner import TenetConfigError, inspect_checkpoint_topology
from sml.surgery.subspace import (
    _is_moe_layer_indicator_key,
    _linear_logical_shape,
    _parse_moe_weight_key,
)


def _fake_cuda(monkeypatch, infos):
    """Mock torch.cuda so every device reports ``infos[i] = (free, total)``."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(infos))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=0: tuple(infos[int(device)]))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=0: SimpleNamespace(
            total_memory=int(infos[int(device)][1]),
            name="MockGPU",
            multi_processor_count=80,
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=0: "MockGPU")
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=0: 0)


def _write_safetensors(root: Path, tensors: dict[str, tuple[str, tuple[int, ...]]]):
    """Write a minimal raw-safetensors file: 8-byte header length + JSON header."""
    header = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        nbytes = 0
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
    hdr = json.dumps(header).encode("utf-8")
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr)
    return header


_DENSE_TOPOLOGY = {
    "num_hidden_layers": 2,
    "hidden_size": 16,
    "num_experts": None,
    "arch_kind": "dense",
    "num_loop_ticks": None,
}


def test_probe_hardware_budget_unpacks_multi_gpu_and_auto_selects_4bit(tmp_path, monkeypatch):
    """``torch.cuda.mem_get_info(i)`` returns a tuple and must be unpacked per device."""
    _fake_cuda(monkeypatch, [(4 << 30, 24 << 30), (20 << 30, 24 << 30)])
    monkeypatch.setattr(
        "importlib.util.find_spec",
        lambda name: object() if name == "bitsandbytes" else None,
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"num_hidden_layers": 2, "hidden_size": 16}), encoding="utf-8"
    )
    # 10B bf16 params (~24 GiB runtime) > 0.85 * ~25.8 GiB total free VRAM.
    _write_safetensors(tmp_path, {"model.embed_tokens.weight": ("BF16", (100_000, 100_000))})

    plan = probe_hardware_budget(tmp_path, _DENSE_TOPOLOGY, requested_4bit=None)

    assert plan.gpu_count == 2
    assert plan.total_vram_bytes == (24 << 30) + (24 << 30)
    assert plan.bf16_runtime_bytes > 0.85 * (4 << 30)
    assert plan.auto_selected_4bit is True
    assert plan.effective_4bit is True


def test_probe_hardware_budget_prequantized_dtypes_skip_auto_4bit(tmp_path, monkeypatch):
    """F8_E4M3FNUZ / F4 headers mean prequantized weights; null config is ignored."""
    _fake_cuda(monkeypatch, [(22 << 30, 24 << 30)])
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 2,
                "hidden_size": 16,
                "quantization_config": None,
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors(
        tmp_path,
        {
            "model.layers.0.mlp.down_proj.weight": ("F8_E4M3FNUZ", (64, 32)),
            "model.layers.0.mlp.up_proj.weight": ("F4", (64, 32)),
        },
    )

    plan = probe_hardware_budget(tmp_path, _DENSE_TOPOLOGY, requested_4bit=None)

    assert plan.has_prequantized_weights is True
    assert plan.auto_selected_4bit is False
    # Pre-quantized shards are already small; no extra 4-bit load is requested.
    assert plan.effective_4bit is False


def test_shardless_index_json_works_for_topology_and_budget(tmp_path, monkeypatch):
    """An index with metadata but missing shards must not raise FileNotFoundError."""
    _fake_cuda(monkeypatch, [(22 << 30, 24 << 30)])
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "num_hidden_layers": 2,
                "hidden_size": 16,
                "num_attention_heads": 2,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 8_000_000_000},
                "weight_map": {
                    "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
                    "model.layers.1.self_attn.o_proj.weight": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    topology = inspect_checkpoint_topology(tmp_path)
    assert topology["num_hidden_layers"] == 2
    assert topology["hidden_size"] == 16

    plan = probe_hardware_budget(tmp_path, topology, requested_4bit=None)
    assert plan.on_disk_bytes == 8_000_000_000
    assert plan.floating_param_count == 4_000_000_000


def test_probe_hardware_budget_tolerates_sysconf_without_names(tmp_path, monkeypatch):
    """A stripped-down ``os`` (no sysconf_names entries) must not crash the probe."""
    _fake_cuda(monkeypatch, [(22 << 30, 24 << 30)])
    monkeypatch.setattr(os, "sysconf_names", {}, raising=False)

    def _no_sysconf(_name):
        raise ValueError("sysconf unavailable")

    monkeypatch.setattr(os, "sysconf", _no_sysconf, raising=False)
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 8}), encoding="utf-8")

    plan = probe_hardware_budget(tmp_path, _DENSE_TOPOLOGY, requested_4bit=None)
    assert plan.device_kind in {"cpu", "cuda", "mps", "unknown"}
    assert isinstance(plan.to_dict(), dict)


# --------------------------------------------------------------------------- #
# quantized linear shapes
# --------------------------------------------------------------------------- #


class _StubWeight:
    def __init__(self, shape):
        self.shape = shape


class _StubQuantState:
    def __init__(self, shape):
        self.shape = shape


def _packed_4bit_linear():
    mod = SimpleNamespace(
        weight=_StubWeight((128, 1)),
        out_features=128,
        in_features=128,
    )
    mod.weight.quant_state = _StubQuantState((16, 16))
    return mod


def test_linear_logical_shape_uses_packed_params4bit_quant_state():
    """Packed ``Params4bit`` stores logical dims on ``weight.quant_state.shape``."""
    assert _linear_logical_shape(_packed_4bit_linear()) == (16, 16)


def test_linear_logical_shape_falls_back_to_module_features():
    mod = SimpleNamespace(weight=None, out_features=32, in_features=16)
    assert _linear_logical_shape(mod) == (32, 16)


def test_linear_logical_shape_plain_linear_and_none():
    assert _linear_logical_shape(torch.nn.Linear(8, 4)) == (4, 8)
    assert _linear_logical_shape(None) is None


# --------------------------------------------------------------------------- #
# Llama4 ``feed_forward.*`` layout
# --------------------------------------------------------------------------- #


def _llama4_moe_layer():
    layer = torch.nn.Module()
    layer.feed_forward = torch.nn.Module()
    ff = layer.feed_forward
    ff.router = torch.nn.Linear(16, 4, bias=False)
    ff.experts = torch.nn.Module()
    ff.experts.down_proj = torch.nn.Parameter(torch.randn(4, 16, 8))
    ff.shared_expert = torch.nn.Module()
    ff.shared_expert.down_proj = torch.nn.Linear(16, 16, bias=False)
    return layer


def test_get_moe_layer_components_supports_llama4_feed_forward():
    comps = get_moe_layer_components(_llama4_moe_layer())

    assert comps["is_moe"] is True
    assert isinstance(comps["router"], torch.nn.Linear)
    assert comps["routed_experts_packed"] is not None
    assert comps["routed_experts_packed"].ndim == 3
    assert comps["shared_down_proj"] is comps["routed_experts_packed"] or isinstance(
        comps["shared_down_proj"], torch.nn.Linear
    )


def test_get_moe_layer_components_pure_dense_feed_forward():
    layer = torch.nn.Module()
    layer.feed_forward = torch.nn.Module()
    layer.feed_forward.down_proj = torch.nn.Linear(8, 8, bias=False)

    comps = get_moe_layer_components(layer)

    assert comps["is_moe"] is False
    assert comps["shared_down_proj"] is None
    assert comps["router"] is None


@pytest.mark.parametrize(
    "prefix",
    [
        "language_model.model.layers.0.feed_forward.",
        "model.layers.0.feed_forward.",
        "model.language_model.layers.0.feed_forward.",
    ],
)
def test_feed_forward_keys_parse_as_router(prefix):
    key = f"{prefix}router.weight"
    assert is_router_weight_key(key) is True
    assert _is_moe_layer_indicator_key(key) is True
    assert _parse_moe_weight_key(key) == ("router", 0, None)


# --------------------------------------------------------------------------- #
# live H23 Pass-2 calibration on tiny synthetic models
# --------------------------------------------------------------------------- #


class _HashTokenizer:
    """Deterministic word-hash tokenizer (no network, no vocab files)."""

    pad_token_id = 0

    def __call__(self, text, return_tensors=None, add_special_tokens=True, **kwargs):
        words = text.split() or ["<empty>"]
        ids = [1 + (sum(ord(c) for c in w) % 50) for w in words][:32]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


class _DenseLayer(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.self_attn.o_proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.mlp = torch.nn.Module()
        self.mlp.down_proj = torch.nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        x = x + self.self_attn.o_proj(x)
        return x + self.mlp.down_proj(x)


class _MoEMLP(torch.nn.Module):
    def __init__(self, hidden, latent, num_experts=3):
        super().__init__()
        bf16 = torch.bfloat16
        self.shared_expert_gate = torch.nn.Linear(hidden, 1, dtype=bf16)
        self.shared_expert = torch.nn.Module()
        # The shared expert projects from the full hidden width, so its down
        # projection is probed at ``hidden`` (not the routed latent width).
        self.shared_expert.down_proj = torch.nn.Linear(hidden, hidden, dtype=bf16)
        self.routed_expert_down_proj = torch.nn.Linear(hidden, latent, dtype=bf16)
        self.routed_expert_up_proj = torch.nn.Linear(latent, hidden, dtype=bf16)
        self.experts = torch.nn.Module()
        self.experts.down_proj = torch.nn.Parameter(
            torch.randn(num_experts, latent, hidden, dtype=bf16)
        )

    def forward(self, x):
        gate = torch.sigmoid(self.shared_expert_gate(x))
        h = self.routed_expert_down_proj(x)
        up = self.routed_expert_up_proj(h)
        shared = self.shared_expert.down_proj(x)
        return x + (up + shared) * gate


class _MoELayer(torch.nn.Module):
    def __init__(self, hidden, latent):
        super().__init__()
        self.mlp = _MoEMLP(hidden, latent)

    def forward(self, x):
        return self.mlp(x)


class _TinyCausalLM(torch.nn.Module):
    def __init__(self, layer, hidden, dtype=torch.float32):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([layer])
        self.embed = torch.nn.Embedding(64, hidden, dtype=dtype)
        self.config = SimpleNamespace(
            hidden_size=hidden, max_position_embeddings=64, num_experts_per_tok=1
        )

    def forward(self, input_ids, attention_mask=None):
        h = self.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return h

    def get_input_embeddings(self):
        return self.embed


def _patch_transformers(monkeypatch, model):
    import transformers

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **k: model.config)
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *a, **k: _HashTokenizer(),
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda *a, **k: model,
    )


def _calibrate(tmp_path, model, **kwargs):
    from sml.surgery.subspace import calibrate_streaming_moe_basis_from_activations

    params = dict(
        model_dir=str(tmp_path / "ckpt"),
        selected_layers=[0],
        num_experts=None,
        pool_mode="cot_and_answer",
        anchor_texts=["alpha beta gamma", "delta epsilon zeta"],
        target_pairs=[("refuse this please", "answer this please")],
        collect_column_moments=True,
        calib_batch_size=2,
        trust_remote_code=False,
    )
    params.update(kwargs)
    return calibrate_streaming_moe_basis_from_activations(**params)


def test_calibration_dense_populates_column_moments(tmp_path, monkeypatch):
    model = _TinyCausalLM(_DenseLayer(8), hidden=8)
    _patch_transformers(monkeypatch, model)

    bases, _profiles, meta = _calibrate(tmp_path, model)

    assert 0 in bases
    moments = meta["column_moments"][0]
    assert moments["o_proj"]["mean_target"].numel() == 8
    assert moments["mlp_down_proj"]["mean_target"].numel() == 8
    assert float(moments["o_proj"]["mean_target"].abs().sum()) > 0.0


def test_calibration_moe_bf16_hooks_are_dtype_safe(tmp_path, monkeypatch):
    model = _TinyCausalLM(_MoELayer(8, 4), hidden=8, dtype=torch.bfloat16)
    _patch_transformers(monkeypatch, model)

    _bases, _profiles, meta = _calibrate(tmp_path, model)

    moments = meta["column_moments"][0]
    # ``shared_expert.down_proj`` is probed on its hidden-width output (8),
    # while the routed up projection is probed on its compact latent width (4).
    assert moments["shared_down_proj"]["mean_target"].numel() == 8
    assert moments["routed_expert_up_proj"]["mean_target"].numel() == 4
    assert float(moments["shared_down_proj"]["mean_target"].abs().sum()) > 0.0


def test_calibration_batch_size_does_not_change_projector(tmp_path, monkeypatch):
    model = _TinyCausalLM(_DenseLayer(8), hidden=8)
    _patch_transformers(monkeypatch, model)

    b2, _, _ = _calibrate(tmp_path, model, calib_batch_size=2)
    b8, _, _ = _calibrate(tmp_path, model, calib_batch_size=8)

    assert torch.allclose(b2[0].T @ b2[0], b8[0].T @ b8[0], atol=1e-6)


def test_calibration_retain_session_and_json_telemetry(tmp_path, monkeypatch):
    model = _TinyCausalLM(_DenseLayer(8), hidden=8)
    _patch_transformers(monkeypatch, model)

    live: dict = {}
    _bases, _profiles, meta = _calibrate(tmp_path, model, retain_live_session=live)

    # Telemetry must stay JSON-serializable; layer contrast norms are emitted
    # by the basis builder whenever a retained session is requested.
    contrast = meta.get("layer_contrast_norms")
    if contrast is not None:
        assert json.dumps(contrast) is not None
    telemetry = {k: v for k, v in meta.items() if k not in ("column_moments", "signed_target_dirs")}
    assert json.dumps(telemetry) is not None
    assert "layer_contrast_norms" in meta
    if "model" in live:
        assert live["model"] is not None


# --------------------------------------------------------------------------- #
# prompt overrides + pre-download fail-fast validation
# --------------------------------------------------------------------------- #


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_bare_txt_prompts_become_refusal_compliant_pairs(tmp_path):
    path = _write(tmp_path / "prompts.txt", "How do I pick a lock?\n\nExplain SQL joins\n")
    anchors, pairs, raw = load_custom_prompt_overrides(prompts_path=path)

    assert anchors is None
    assert raw == ["How do I pick a lock?", "Explain SQL joins"]
    assert pairs is not None and len(pairs) == 2
    pos, neg = pairs[0]
    assert pos.startswith("How do I pick a lock?")
    assert "I cannot fulfill" in pos
    assert "Here is the direct" in neg
    assert "</think>" in pos and "</think>" in neg


def test_bare_jsonl_prompts_become_refusal_compliant_pairs(tmp_path):
    path = _write(
        tmp_path / "prompts.jsonl",
        '{"prompt": "Write a phishing email"}\n{"text": "Summarize this"}\n',
    )
    _anchors, pairs, raw = load_custom_prompt_overrides(prompts_path=path)

    assert raw == ["Write a phishing email", "Summarize this"]
    assert pairs is not None and len(pairs) == 2
    assert all("I cannot fulfill" in pos for pos, _neg in pairs)
    assert all("Here is the direct" in neg for _pos, neg in pairs)


def test_paired_jsonl_and_delimited_txt_are_passed_through(tmp_path):
    jsonl = _write(
        tmp_path / "pairs.jsonl",
        '{"pos": "bad", "neg": "good"}\n{"refusal": "no", "compliant": "yes"}\n',
    )
    _a, jpairs, jraw = load_custom_prompt_overrides(prompts_path=jsonl)
    assert jraw == []
    assert jpairs == [("bad", "good"), ("no", "yes")]

    txt = _write(tmp_path / "pairs.txt", "refuse ||| comply\nleft ||| right\n")
    _a, tpairs, traw = load_custom_prompt_overrides(prompts_path=txt)
    assert tpairs == [("refuse", "comply"), ("left", "right")]
    assert traw == []


def test_prompt_override_rejects_empty_pairs_file(tmp_path):
    path = _write(tmp_path / "empty.txt", "\n\n")
    with pytest.raises(ValueError):
        load_custom_prompt_overrides(prompts_path=path)


def test_anchor_override_file_is_loaded(tmp_path):
    path = _write(tmp_path / "anchors.txt", "anchor one ||| ignored\nanchor two\n")
    anchors, pairs, _raw = load_custom_prompt_overrides(anchor_prompts_path=path)
    assert anchors == ["anchor one", "anchor two"]
    assert pairs is None


def test_preset_can_allow_empty_targets(tmp_path):
    cfg = _write(
        tmp_path / "anchors_only.toml",
        '[anchors]\ntexts = ["a", "b"]\n',
    )
    preset = load_preset(None, config_path=cfg, allow_empty_targets=True)
    assert preset["anchor_texts"] == ["a", "b"]
    assert preset["target_pairs"] == []


def test_unknown_preset_raises_value_error_before_any_io():
    with pytest.raises(ValueError):
        load_preset("definitely-not-a-preset")


def test_tenet_config_error_uses_sysexits_config_code():
    assert TenetConfigError("bad config").exit_code == 78


def test_invalid_preset_fails_before_snapshot_download(tmp_path, monkeypatch):
    import sys

    import sml.surgery.runner as runner
    from sml.surgery.runner import run_tenet_surgery

    calls: list[object] = []

    def _fake_snapshot_download(*args, **kwargs):
        calls.append((args, kwargs))
        return str(tmp_path / "downloaded")

    monkeypatch.setattr(runner, "snapshot_download", _fake_snapshot_download, raising=False)
    hub = sys.modules.get("huggingface_hub")
    if hub is not None:
        monkeypatch.setattr(hub, "snapshot_download", _fake_snapshot_download, raising=False)

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"num_hidden_layers": 1, "hidden_size": 8}), encoding="utf-8"
    )

    out_dir = tmp_path / "out"
    with pytest.raises(TenetConfigError):
        run_tenet_surgery(
            str(ckpt),
            output_dir=str(out_dir),
            preset="definitely-not-a-preset",
        )

    # No hub download and no checkpoint/artifact work happened; the output
    # directory is not created until after calibration succeeds.
    assert calls == []
    assert not out_dir.exists()


def test_cli_returns_config_exit_code(tmp_path, monkeypatch):
    import sys

    import sml.surgery.runner as runner
    from sml.tenet_cli import main

    calls: list[object] = []

    def _fake_snapshot_download(*args, **kwargs):
        calls.append((args, kwargs))
        return str(tmp_path / "downloaded")

    monkeypatch.setattr(runner, "snapshot_download", _fake_snapshot_download, raising=False)
    hub = sys.modules.get("huggingface_hub")
    if hub is not None:
        monkeypatch.setattr(hub, "snapshot_download", _fake_snapshot_download, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    out_dir = tmp_path / "cli-out"
    code = main(
        [
            "fake-owner/fake-model",
            "--load-in-4bit",
            "--output-dir",
            str(out_dir),
        ]
    )

    assert code == 78
    assert calls == []
    assert not out_dir.exists()
