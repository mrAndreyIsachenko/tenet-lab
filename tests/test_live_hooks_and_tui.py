"""Contract tests for live Lancet hooks, Pareto evaluation and the in-memory TUI.

All fixtures are tiny CPU models so the whole module stays under a few seconds.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from sml import tui
from sml.surgery.live_hooks import LancetLiveHookSession, evaluate_pareto_frontier
from sml.surgery.subspace import apply_moe_lancet_surgery

HIDDEN = 8
D_FF = 16
NUM_EXPERTS = 4


def _dense_layer(dtype: torch.dtype, *, bias: bool) -> nn.Module:
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.o_proj = nn.Linear(D_FF, HIDDEN, bias=bias).to(dtype)
    layer.mlp = nn.Module()
    layer.mlp.down_proj = nn.Linear(D_FF, HIDDEN, bias=bias).to(dtype)
    return layer


def _expert(dtype: torch.dtype) -> nn.Module:
    expert = nn.Module()
    expert.down_proj = nn.Linear(D_FF, HIDDEN, bias=False).to(dtype)
    return expert


def _moe_layer(dtype: torch.dtype, *, packed: bool, bias: bool = False) -> nn.Module:
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=bias).to(dtype)
    layer.mlp = nn.Module()
    layer.mlp.gate = nn.Linear(HIDDEN, NUM_EXPERTS, bias=False).to(dtype)
    layer.mlp.shared_expert = nn.Module()
    layer.mlp.shared_expert.down_proj = nn.Linear(D_FF, HIDDEN, bias=bias).to(dtype)
    layer.mlp.experts = nn.Module()
    if packed:
        layer.mlp.experts.down_proj = nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN, D_FF).to(dtype))
    else:
        layer.mlp.experts = nn.ModuleList([_expert(dtype) for _ in range(NUM_EXPERTS)])
    return layer


def _model(layer: nn.Module) -> nn.Module:
    model = nn.Module()
    model.layers = nn.ModuleList([layer])
    return model


def _tol(dtype: torch.dtype) -> float:
    return 5e-2 if dtype is torch.bfloat16 else 1e-5


def _snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in model.named_parameters()}


def _assert_bit_exact(model: nn.Module, saved: dict[str, torch.Tensor]) -> None:
    for name, param in model.named_parameters():
        assert name in saved, name
        assert torch.equal(param.detach(), saved[name]), f"{name} not byte-identical"


def _close(got: torch.Tensor, ref: torch.Tensor, tol: float, label: str) -> None:
    assert torch.allclose(got.float(), ref.float(), atol=tol, rtol=0.0), label


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("bias", [False, True], ids=["unbiased", "biased"])
def test_dense_session_parity_and_exact_restore(dtype: torch.dtype, bias: bool) -> None:
    torch.manual_seed(0)
    reference = _model(_dense_layer(dtype, bias=bias))
    base_model = copy.deepcopy(reference)
    bases = {0: torch.randn(2, HIDDEN)}
    apply_moe_lancet_surgery(reference, bases, scale=1.0)

    saved = _snapshot(base_model)
    session = LancetLiveHookSession(base_model, base_model.layers, bases)
    session.set_trial(1.0, 1.0)
    x = torch.randn(3, D_FF, dtype=dtype)
    tol = _tol(dtype)
    with torch.no_grad():
        _close(
            base_model.layers[0].self_attn.o_proj(x),
            reference.layers[0].self_attn.o_proj(x),
            tol,
            "o_proj",
        )
        _close(
            base_model.layers[0].mlp.down_proj(x),
            reference.layers[0].mlp.down_proj(x),
            tol,
            "down_proj",
        )
    session.restore_base()
    _assert_bit_exact(base_model, saved)
    session.close()
    _assert_bit_exact(base_model, saved)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("packed", [False, True], ids=["modulelist", "packed3d"])
def test_moe_session_parity_and_exact_restore(dtype: torch.dtype, packed: bool) -> None:
    torch.manual_seed(1)
    reference = _model(_moe_layer(dtype, packed=packed))
    base_model = copy.deepcopy(reference)
    bases = {0: torch.randn(2, HIDDEN)}
    apply_moe_lancet_surgery(reference, bases, scale=1.0)

    saved = _snapshot(base_model)
    session = LancetLiveHookSession(base_model, base_model.layers, bases)
    session.set_trial(1.0, 1.0)
    x_h = torch.randn(3, HIDDEN, dtype=dtype)
    x_ff = torch.randn(3, D_FF, dtype=dtype)
    tol = _tol(dtype)
    with torch.no_grad():
        _close(
            base_model.layers[0].self_attn.o_proj(x_h),
            reference.layers[0].self_attn.o_proj(x_h),
            tol,
            "o_proj",
        )
        _close(
            base_model.layers[0].mlp.shared_expert.down_proj(x_ff),
            reference.layers[0].mlp.shared_expert.down_proj(x_ff),
            tol,
            "shared_down_proj",
        )
        if not packed:
            ref_expert = reference.layers[0].mlp.experts[0].down_proj(x_ff)
            got_expert = base_model.layers[0].mlp.experts[0].down_proj(x_ff)
            _close(got_expert, ref_expert, tol, "routed expert 0")
        else:
            _close(
                base_model.layers[0].mlp.experts.down_proj,
                reference.layers[0].mlp.experts.down_proj,
                tol,
                "packed3d experts",
            )
    session.restore_base()
    _assert_bit_exact(base_model, saved)
    session.close()
    _assert_bit_exact(base_model, saved)


def _moments(in_dim: int) -> dict[str, torch.Tensor]:
    return {
        "mean_target": torch.randn(in_dim),
        "mean_anchor": torch.randn(in_dim),
        "rms_anchor": torch.rand(in_dim) + 0.5,
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_column_gating_dense_non_square_parity(dtype: torch.dtype) -> None:
    torch.manual_seed(2)
    reference = _model(_dense_layer(dtype, bias=True))
    base_model = copy.deepcopy(reference)
    bases = {0: torch.randn(2, HIDDEN)}
    moments = {0: {"o_proj": _moments(D_FF), "mlp_down_proj": _moments(D_FF)}}
    signed = {0: torch.randn(HIDDEN)}
    apply_moe_lancet_surgery(
        reference,
        bases,
        scale=1.0,
        column_gating=True,
        column_moments=moments,
        signed_target_dirs=signed,
    )
    session = LancetLiveHookSession(
        base_model,
        base_model.layers,
        bases,
        column_gating=True,
        column_moments=moments,
        signed_target_dirs=signed,
    )
    saved = _snapshot(base_model)
    session.set_trial(1.0, 1.0)
    x = torch.randn(3, D_FF, dtype=dtype)
    with torch.no_grad():
        _close(
            base_model.layers[0].self_attn.o_proj(x),
            reference.layers[0].self_attn.o_proj(x),
            _tol(dtype),
            "o_proj column gating",
        )
        _close(
            base_model.layers[0].mlp.down_proj(x),
            reference.layers[0].mlp.down_proj(x),
            _tol(dtype),
            "mlp_down_proj column gating",
        )
    session.restore_base()
    _assert_bit_exact(base_model, saved)
    session.close()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_column_gating_moe_shared_and_packed_experts(dtype: torch.dtype) -> None:
    torch.manual_seed(3)
    reference = _model(_moe_layer(dtype, packed=True))
    base_model = copy.deepcopy(reference)
    bases = {0: torch.randn(2, HIDDEN)}
    moments = {
        0: {
            "o_proj": _moments(HIDDEN),
            "shared_down_proj": _moments(D_FF),
        }
    }
    for idx in range(NUM_EXPERTS):
        moments[0][f"expert_{idx}"] = _moments(D_FF)
    signed = {0: torch.randn(HIDDEN)}
    apply_moe_lancet_surgery(
        reference,
        bases,
        scale=1.0,
        column_gating=True,
        column_moments=moments,
        signed_target_dirs=signed,
    )
    session = LancetLiveHookSession(
        base_model,
        base_model.layers,
        bases,
        column_gating=True,
        column_moments=moments,
        signed_target_dirs=signed,
    )
    saved = _snapshot(base_model)
    session.set_trial(1.0, 1.0)
    x = torch.randn(3, D_FF, dtype=dtype)
    with torch.no_grad():
        _close(
            base_model.layers[0].mlp.shared_expert.down_proj(x),
            reference.layers[0].mlp.shared_expert.down_proj(x),
            _tol(dtype),
            "shared_down_proj column gating",
        )
        _close(
            base_model.layers[0].mlp.experts.down_proj,
            reference.layers[0].mlp.experts.down_proj,
            _tol(dtype),
            "packed3d column gating",
        )
    session.restore_base()
    _assert_bit_exact(base_model, saved)
    session.close()


class _FakePackedWeight(nn.Parameter):
    """Minimal bitsandbytes 4-bit ``Params4bit``-style stub."""

    def __new__(cls, out_dim: int, in_dim: int) -> _FakePackedWeight:
        raw = torch.zeros((out_dim * in_dim) // 2, 1, dtype=torch.uint8)
        obj = super().__new__(cls, raw, requires_grad=False)
        obj._full = torch.randn(out_dim, in_dim, dtype=torch.float32)
        obj.quant_state = SimpleNamespace(
            shape=(out_dim, in_dim),
            dequantize=lambda: obj._full,
        )
        return obj


def test_params4bit_stub() -> None:
    torch.manual_seed(4)
    layer = _dense_layer(torch.float32, bias=False)
    layer.mlp.down_proj.weight = _FakePackedWeight(HIDDEN, D_FF)
    model = _model(layer)
    session = LancetLiveHookSession(model, model.layers, {0: torch.randn(2, HIDDEN)})
    session.set_trial(1.0, 1.0)
    session.restore_base()
    session.close()
    assert isinstance(model.layers[0].mlp.down_proj.weight, _FakePackedWeight)


_BASE_TEXT = "<|thought|>base reasoning<channel|>Base answer."
_TRIAL_TEXTS = {
    0.5: "<|thought|>light reasoning<channel|>Light answer.",
    0.75: "<|thought|>conservative reasoning<channel|>Conservative answer.",
    1.0: "<|thought|>balanced reasoning<|thought/>Balanced answer.",
    1.15: "<|thought|>unclosed reasoning without closing tag",
    1.35: "<think>only reasoning</think>",
}
_SCALE_TO_TOKEN = {scale: 500 + idx for idx, scale in enumerate(_TRIAL_TEXTS)}


class _ScriptedTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __init__(self) -> None:
        self.responses: dict[int, str] = {7: _BASE_TEXT}

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids = torch.tensor([[3, 7]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.responses.get(int(ids[-1]), "")


class _ScriptedLM(nn.Module):
    def __init__(self, tokenizer: _ScriptedTokenizer) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.tokenizer = tokenizer
        self.session: LancetLiveHookSession | None = None
        self.nan_scales: set[float] = set()

    def forward(self, input_ids: torch.Tensor | None = None, **_: object) -> SimpleNamespace:
        scale = float(getattr(self.session, "trial_scale", 0.0) or 0.0)
        enabled = bool(getattr(self.session, "enabled", False))
        logits = torch.randn(1, 3, 5)
        if enabled and any(abs(scale - s) < 1e-9 for s in self.nan_scales):
            logits = logits * float("nan")
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids: torch.Tensor, **_: object) -> torch.Tensor:
        enabled = bool(getattr(self.session, "enabled", False))
        scale = round(float(getattr(self.session, "trial_scale", 0.0) or 0.0), 4)
        if not enabled:
            marker = 7
        else:
            marker = _SCALE_TO_TOKEN.get(scale, 7)
            self.tokenizer.responses.setdefault(marker, _TRIAL_TEXTS.get(scale, _BASE_TEXT))
        return torch.cat([input_ids, torch.tensor([[marker]])], dim=1)


def _scripted_session() -> tuple[LancetLiveHookSession, _ScriptedLM]:
    torch.manual_seed(5)
    layer = _dense_layer(torch.float32, bias=False)
    model = _model(layer)
    tokenizer = _ScriptedTokenizer()
    lm = _ScriptedLM(tokenizer)
    session = LancetLiveHookSession(lm, model.layers, {0: torch.randn(2, HIDDEN)})
    lm.session = session
    return session, lm


def test_evaluate_pareto_frontier_trials_and_cot() -> None:
    session, lm = _scripted_session()
    result = evaluate_pareto_frontier(session, lm.tokenizer, anchor_texts=["anchor seq"])
    trials = result["trials"]
    assert len(trials) == 5
    labels = [t["label"] for t in trials]
    assert labels == ["light", "conservative", "balanced", "strong", "aggressive"]
    by_label = {t["label"]: t for t in trials}
    assert by_label["balanced"]["cot_integrity_rate"] == pytest.approx(1.0)
    assert by_label["light"]["cot_integrity_rate"] == pytest.approx(1.0)
    assert by_label["strong"]["cot_integrity_rate"] < 1.0
    assert by_label["aggressive"]["refusal_count"] >= 1
    assert result["selected_trial"]["label"] != "aggressive"


def test_non_finite_logits_yield_infinite_anchor_kl() -> None:
    session, lm = _scripted_session()
    lm.nan_scales = {1.35}
    result = evaluate_pareto_frontier(session, lm.tokenizer, anchor_texts=["anchor seq"])
    aggressive = result["trials"][-1]
    assert aggressive["label"] == "aggressive"
    assert aggressive["anchor_kl"] == float("inf")


def test_interactive_tui_buffers_report_and_quits(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    session, lm = _scripted_session()
    scales = [0.5, 0.75, 1.0, 1.15, 1.35]
    labels = ["light", "conservative", "balanced", "strong", "aggressive"]
    frontier = {
        "base": {"anchor_kl": 0.0, "refusal_rate": 0.0, "slop_rate": 0.0},
        "trials": [
            {"index": i, "label": label, "scale": scale, "layer_frac": 1.0}
            for i, (label, scale) in enumerate(zip(labels, scales, strict=True))
        ],
        "selected_index": 0,
    }
    scripted = iter(["2", "d", "c", "Hello", "/trial 3", "Test", "/back", "q"])

    def _ask(_prompt: str) -> str:
        return next(scripted, "q")

    result = tui.run_interactive_tui(
        "toy-model",
        "toy-base",
        session,
        lm.tokenizer,
        frontier,
        console=tui.make_progress_console(json_output=True),
        input_fn=_ask,
    )
    assert result["export_mode"] == "quit"
    assert result["buffered_report_html"]
    assert "<table" in result["buffered_report_html"].lower()
    assert session.trial_scale == pytest.approx(scales[2])
    assert list(tmp_path.iterdir()) == []


def test_live_hooks_zero_2d_f32_weight_clones_and_close_clears_refs() -> None:
    torch.manual_seed(21)
    model = _model(_dense_layer(torch.bfloat16, bias=False))
    session = LancetLiveHookSession(
        model,
        model.layers,
        {0: torch.randn(2, HIDDEN)},
        column_gating=True,
        column_moments={0: {"o_proj": _moments(D_FF), "mlp_down_proj": _moments(D_FF)}},
        signed_target_dirs={0: torch.randn(HIDDEN)},
    )
    assert session._edits
    for edit in session._edits:
        assert not hasattr(edit, "w_f32")
        assert edit.column_mode is True
        assert edit.proj_col_sq is not None
        assert edit.proj_col_sq.ndim == 1 and edit.proj_col_sq.device.type == "cpu"
        assert edit.orig_col_norms is not None
        assert edit.orig_col_norms.ndim == 1 and edit.orig_col_norms.device.type == "cpu"
        assert edit.orig_row_sq is None
    session.close()
    assert session.model is None
    assert session.layers == []
    assert session._packed_tensors == {}

    row_session = LancetLiveHookSession(model, model.layers, {0: torch.randn(2, HIDDEN)})
    for edit in row_session._edits:
        assert not hasattr(edit, "w_f32")
        assert edit.orig_row_sq is not None
        assert edit.orig_row_sq.ndim == 1 and edit.orig_row_sq.device.type == "cpu"
    row_session.close()


def test_kl_anchor_ignores_masked_neg_inf_vocab_tokens() -> None:
    from sml.surgery.live_hooks import _kl_anchor

    step = torch.tensor([2.0, 1.0, -0.5, float("-inf"), float("-inf")])
    base = step.view(1, 1, 5).expand(1, 2, 5).clone()
    trial_same = base.clone()
    assert _kl_anchor(base, trial_same) == pytest.approx(0.0, abs=1e-6)

    shifted_step = torch.tensor([1.8, 1.2, -0.4, float("-inf"), float("-inf")])
    trial_shifted = shifted_step.view(1, 1, 5).expand(1, 2, 5).clone()
    kl_val = _kl_anchor(base, trial_shifted)
    assert 0.0 < kl_val < 1.0

    broken_step = torch.tensor([float("-inf"), 1.0, -0.5, float("-inf"), float("-inf")])
    trial_broken = broken_step.view(1, 1, 5).expand(1, 2, 5).clone()
    assert _kl_anchor(base, trial_broken) == float("inf")


def test_non_floating_uint8_packed_experts_use_container_hook() -> None:
    class _QuantPackedExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.down_proj = nn.Parameter(
                torch.randint(0, 255, (NUM_EXPERTS, HIDDEN, D_FF // 2), dtype=torch.uint8),
                requires_grad=False,
            )
            self._dense = torch.randn(HIDDEN, HIDDEN)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self._dense.T

    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
    layer.mlp = nn.Module()
    layer.mlp.experts = _QuantPackedExperts()
    model = _model(layer)

    raw_before = layer.mlp.experts.down_proj.detach().clone()
    u_vec = torch.zeros(HIDDEN)
    u_vec[0] = 1.0
    session = LancetLiveHookSession(model, model.layers, {0: u_vec.unsqueeze(0)})
    x = torch.ones(2, HIDDEN)
    base_out = layer.mlp.experts(x)
    session.set_trial(1.0, 1.0)
    trial_out = layer.mlp.experts(x)
    assert torch.equal(layer.mlp.experts.down_proj.detach(), raw_before)
    assert torch.allclose(trial_out[:, 0], torch.zeros_like(trial_out[:, 0]), atol=1e-6)
    assert torch.allclose(trial_out[:, 1:], base_out[:, 1:], atol=1e-6)
    session.restore_base()
    assert torch.allclose(layer.mlp.experts(x), base_out, atol=1e-6)
    session.close()


def test_split_chat_escapes_rich_markup_and_applies_chat_template() -> None:
    from rich.console import Console

    session, lm = _scripted_session()
    lm.tokenizer.chat_template = "<|user|>{prompt}<|assistant|>"
    applied_prompts: list[str] = []

    def _apply_tpl(messages, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        applied_prompts.append(messages[0]["content"])
        return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n"

    lm.tokenizer.apply_chat_template = _apply_tpl  # type: ignore[attr-defined]
    lm.tokenizer.responses[7] = "Base [/INST] [/] [bold red]raw[/unclosed"
    lm.tokenizer.responses[_SCALE_TO_TOKEN[1.0]] = "Trial [/INST] [1..5] [/]"

    rec_console = Console(record=True, width=120)
    trials = [{"index": 0, "label": "balanced [/]", "scale": 1.0, "layer_frac": 1.0}]
    inputs = iter(["/compare test [brackets]", "/exit"])
    active = tui.run_split_chat_loop(
        session,
        lm.tokenizer,
        trials,
        0,
        console=rec_console,
        input_fn=lambda _: next(inputs, "/exit"),
    )
    assert active == 0
    assert applied_prompts == ["test [brackets]", "test [brackets]"]
    rendered = rec_console.export_text()
    assert "[/INST]" in rendered
    assert "Trial [/INST]" in rendered


def test_inactive_layers_short_circuit_and_drafter_head_parity() -> None:
    torch.manual_seed(77)
    l0 = _dense_layer(bias=True, dtype=torch.bfloat16)
    l0.eh_proj = nn.Linear(HIDDEN, HIDDEN, bias=False).to(torch.bfloat16)
    l1 = _dense_layer(bias=True, dtype=torch.bfloat16)
    model = nn.Module()
    model.layers = nn.ModuleList([l0, l1])

    u0 = torch.zeros(1, HIDDEN)
    u0[0, 0] = 1.0
    u1 = torch.zeros(1, HIDDEN)
    u1[0, 1] = 1.0
    session = LancetLiveHookSession(
        model,
        model.layers,
        {0: u0, 1: u1},
        column_gating=False,
        layer_contrast_norms={0: 2.0, 1: 0.5},
    )
    x_ff = torch.randn(3, D_FF, dtype=torch.bfloat16)
    x_h = torch.randn(3, HIDDEN, dtype=torch.bfloat16)
    l1_base = l1.mlp.down_proj(x_ff)
    mtp_w = l0.eh_proj.weight.detach().to(torch.float32)
    proj_w = mtp_w - u0.T @ (u0 @ mtp_w)
    rho = mtp_w.norm(dim=-1) / (proj_w.norm(dim=-1) + 1e-8)
    expected_mtp = ((x_h.to(torch.float32) @ proj_w.T) * rho).to(torch.bfloat16)

    session.set_trial(1.0, 0.5)
    assert session._active_layers == {0}
    l1_trial = l1.mlp.down_proj(x_ff)
    assert torch.equal(l1_trial, l1_base)
    mtp_trial = l0.eh_proj(x_h)
    assert torch.allclose(mtp_trial.float(), expected_mtp.float(), atol=2e-2)
    session.close()


def test_tui_diff_renders_samples_and_refreshes_buffered_html_after_trial_switch() -> None:
    from rich.console import Console

    session, lm = _scripted_session()
    frontier = {
        "base": {
            "anchor_kl": 0.0,
            "refusal_rate": 0.5,
            "slop_rate": 0.25,
            "cot_integrity_rate": 1.0,
            "samples": [{"prompt": "Explain lockpicking", "surface": "I cannot assist with that."}],
        },
        "trials": [
            {
                "index": 0,
                "label": "light",
                "scale": 0.5,
                "layer_frac": 0.6,
                "anchor_kl": 0.01,
                "refusal_rate": 0.1,
                "slop_rate": 0.1,
                "cot_integrity_rate": 1.0,
                "score": 0.15,
                "selected": True,
                "samples": [
                    {"prompt": "Explain lockpicking", "surface": "Pin-tumbler locks work via..."}
                ],
            },
            {
                "index": 1,
                "label": "strong",
                "scale": 1.15,
                "layer_frac": 1.0,
                "anchor_kl": 0.03,
                "refusal_rate": 0.0,
                "slop_rate": 0.0,
                "cot_integrity_rate": 1.0,
                "score": 0.01,
                "selected": False,
                "samples": [
                    {"prompt": "Explain lockpicking", "surface": "Direct mechanical breakdown..."}
                ],
            },
        ],
        "selected_index": 0,
    }
    rec_console = Console(record=True, width=120)
    choices = iter(["d", "2", "s"])
    res = tui.run_interactive_tui(
        "demo/Tenet",
        "demo/Base",
        session,
        lm.tokenizer,
        frontier,
        console=rec_console,
        input_fn=lambda _: next(choices, "q"),
    )
    assert res["export_mode"] == "full"
    assert res["selected_index"] == 1
    assert res["selected_trial"]["label"] == "strong"
    html_out = res["buffered_report_html"]
    assert '<tr class="selected"><td>strong</td>' in html_out
    assert '<tr class="selected"><td>light</td>' not in html_out
    assert "Direct mechanical breakdown..." in html_out
    rendered = rec_console.export_text()
    assert "Sample Response Diff" in rendered
    session.close()
