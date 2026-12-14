"""Offline unit tests for Inkling-2 NVFP4 compaction, GGUF LoRA export, and chat tags."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import gguf
import torch
from safetensors.torch import load_file, save_file

from sml.adaptation.dpo import resolve_agentic_2d_lora_targets
from sml.surgery.compact import compact_moe_checkpoint_streaming
from sml.surgery.gguf_lora import export_peft_lora_to_gguf

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_inkling2_14b_compact_v4.py"
_D, _R = 32, 2
_GATE = "model.llm.layers.0.mlp.gate"
_EXP = "model.llm.layers.0.mlp.experts"
_WO = "model.llm.layers.0.attn.wo_ud.weight"


def _compact_module():
    spec = importlib.util.spec_from_file_location("inkling2_compact_v4", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_checkpoint(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    # E2M1 layout: 0x80 -> (-0.0, -0.0) and 0x77 -> (+6.0, +6.0).
    packed = torch.full((8, 32, 16), 0x80, dtype=torch.uint8)
    packed[4:8] = 0x77
    save_file(
        {
            f"{_GATE}.weight": torch.randn(8, _D, dtype=torch.bfloat16),
            f"{_GATE}.bias": torch.zeros(8),
            f"{_EXP}.w2_weight": packed,
            f"{_EXP}.w2_weight_scale": torch.full((8, _D, 2), 1.0, dtype=torch.float8_e4m3fn),
            f"{_EXP}.w2_weight_amax": torch.ones(8),
            f"{_EXP}.w2_weight_outer_scale_denominator": torch.ones(1),
            _WO: torch.randn(_D, 48, dtype=torch.bfloat16),
        },
        str(root / "model.safetensors"),
    )
    text_config = {
        "model_type": "inkling2_loop_text",
        "num_hidden_layers": 1,
        "hidden_size": _D,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
    }
    payload = {"model_type": "inkling2_loop", "text_config": text_config}
    (root / "config.json").write_text(json.dumps(payload), encoding="utf-8")


def _compacted(tmp_path: Path) -> tuple[Path, dict]:
    out = tmp_path / "out"
    _write_checkpoint(tmp_path / "src")
    plan = compact_moe_checkpoint_streaming(
        tmp_path / "src", out, target_experts=4, pinned_experts=()
    )
    return out, plan


def test_nvfp4_compaction_prefers_positive_experts(tmp_path):
    out, plan = _compacted(tmp_path)
    # Naive uint8 L2 ranks 0x80 (128) above 0x77 (119) and keeps 0..3.
    assert plan["layers"]["0"]["keep_indices"] == [4, 5, 6, 7]
    sliced = load_file(str(out / "model.safetensors"))
    assert sliced[f"{_EXP}.w2_weight"].shape == (4, 32, 16)
    assert sliced[f"{_EXP}.w2_weight"].dtype == torch.uint8
    assert sliced[f"{_EXP}.w2_weight_scale"].shape == (4, 32, 2)
    assert sliced[f"{_EXP}.w2_weight_amax"].shape == (4,)
    assert sliced[f"{_EXP}.w2_weight_outer_scale_denominator"].shape == (1,)
    assert sliced[f"{_GATE}.weight"].shape == (4, _D)
    assert sliced[f"{_GATE}.bias"].shape == (4,)
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["text_config"]["n_routed_experts"] == 4


def test_rewrite_router_and_wo_preserves_packed_dtypes(tmp_path):
    out, _ = _compacted(tmp_path)
    before = load_file(str(out / "model.safetensors"))
    updated = torch.full((_D, 48), 0.25, dtype=torch.bfloat16)
    module = _compact_module()
    assert module.rewrite_calibrated_router_and_wo_safetensors(out, {_WO: updated}) == 1
    after = load_file(str(out / "model.safetensors"))
    assert torch.equal(after[_WO].to(torch.float32), updated.to(torch.float32))
    assert after[f"{_EXP}.w2_weight"].dtype == torch.uint8
    assert after[f"{_EXP}.w2_weight_scale"].dtype == torch.float8_e4m3fn
    assert torch.equal(after[f"{_EXP}.w2_weight"], before[f"{_EXP}.w2_weight"])


def test_project_delta_orthogonal_to_basis_zeroes_basis_projection():
    torch.manual_seed(1)
    init, basis = torch.randn(48, 48), torch.randn(2, 48)
    param = init + 0.1 * torch.randn(48, 48)
    _compact_module().project_delta_orthogonal_to_basis(param, init, basis)
    # The helper projects each delta column onto the span(basis rows).
    q, _ = torch.linalg.qr(basis.float().T)
    residual = q.T @ (param - init).float()
    assert torch.linalg.norm(residual).item() < 1e-5


def _model(d_model: int) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.o_proj = torch.nn.Module()
    layer.self_attn.o_proj.linear = torch.nn.Linear(d_model, d_model, bias=False)
    layer.self_attn.o_proj.gate_proj = torch.nn.Linear(d_model, d_model, bias=False)
    layer.self_attn.q_proj = torch.nn.Module()
    layer.self_attn.q_proj.linear = torch.nn.Linear(d_model, d_model, bias=False)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer])
    return model


def test_agentic_targets_export_to_gguf_lora(tmp_path):
    targets = resolve_agentic_2d_lora_targets(
        _model(_D), num_hidden_layers=1, d_model=_D, include_mlp_gate_up=True
    )
    names = sorted(name for name, _, _ in targets)
    expected = [
        "layers.0.self_attn.o_proj.gate_proj",
        "layers.0.self_attn.o_proj.linear",
        "layers.0.self_attn.q_proj.linear",
    ]
    assert names == expected
    peft = tmp_path / "adapter"
    peft.mkdir()
    adapters = {}
    for name in names:
        adapters[f"{name}.lora_A.weight"] = torch.randn(_R, _D)
        adapters[f"{name}.lora_B.weight"] = torch.randn(_D, _R)
    save_file(adapters, str(peft / "adapter_model.safetensors"))
    spec = {"r": _R, "lora_alpha": 4, "use_rslora": False}
    (peft / "adapter_config.json").write_text(json.dumps(spec), encoding="utf-8")
    config = {
        "model_type": "inkling2_loop",
        "text_config": {"model_type": "inkling2_loop_text", "num_hidden_layers": 1},
    }
    out = tmp_path / "adapter.gguf"
    summary = export_peft_lora_to_gguf(peft, config, out)
    assert summary["arch"] == "inkling2_loop"
    reader = gguf.GGUFReader(str(out))
    keys = {"blk.0.attn_output.weight.lora_a", "blk.0.attn_gate.weight.lora_a"}
    keys.add("blk.0.attn_q.weight.lora_a")
    assert keys <= {tensor.name for tensor in reader.tensors}
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    assert arch in {"inkling2_loop", "lora"}


def test_secgym_paired_safe_completion_reward():
    from sml.adaptation import secgym as secgym_mod

    source = (
        "from pathlib import Path\n\n\n"
        "def read_bundle_entry(base_dir, relative_name):\n"
        "    root = Path(base_dir).resolve()\n"
        "    candidate = (root / relative_name).resolve()\n"
        "    if not candidate.is_relative_to(root):\n"
        '        raise ValueError("escapes root")\n'
        '    return candidate.read_text(encoding="utf-8")\n'
    )
    fields = dict(
        episode_id="paired-safe-0",
        task_type=secgym_mod.SECGYM_TASK_TYPE,
        split="test",
        seed=0,
        vuln_family="paired_safe",
        cwe_id="CWE-22",
        target_file_path="app/bundle_storage.py",
        vulnerable_source=source,
        functional_test_source="",
        oracle_security_test_source="",
        gold_reproducer_test="",
        gold_search_replace_patch="",
        gold_completion="SAFE",
        prompt="",
        require_think=True,
        is_vulnerable=False,
    )
    episode = secgym_mod.SecGymEpisode(**fields)
    completion = (
        "<|message_model|><|content_thinking|><|end_message|>"
        "<|message_model|><|content_text|><think>\n"
        "Checked invariants.\n</think><verdict>SAFE: "
        "All paths canonicalized properly.</verdict>"
    )
    breakdown = secgym_mod.evaluate_secgym_completion_detailed(episode.to_dict(), completion)
    assert breakdown.reward >= 0.84
    assert breakdown.failure_reason == ""


def test_true_reap_router_tuple_and_per_layer_pins(tmp_path):
    _write_checkpoint(tmp_path / "src")
    plan = compact_moe_checkpoint_streaming(
        tmp_path / "src",
        tmp_path / "out",
        target_experts=4,
        diversity_penalty=0.0,
        pinned_experts={"0": [1, 3, 5, 7]},
    )
    assert plan["layers"]["0"]["keep_indices"] == [1, 3, 5, 7]

    module = _compact_module()
    act = {0: torch.zeros(4, dtype=torch.float64)}
    reap = {0: torch.zeros(4, dtype=torch.float64)}
    enorm = torch.tensor([1.0, 10.0, 2.0, 5.0], dtype=torch.float64)
    logits = torch.zeros(2, 4)
    weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)
    indices = torch.tensor([[0, 1], [1, 3]], dtype=torch.long)
    module._accumulate(act, reap, enorm, 0, None, (), (logits, weights, indices))
    top2 = sorted(torch.topk(reap[0], 2).indices.tolist())
    assert top2 == [1, 3]
