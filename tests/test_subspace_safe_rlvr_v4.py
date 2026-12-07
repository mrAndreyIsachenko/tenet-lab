"""CPU unit & zero-releakage tests for Tenet v4 Stage-2 Subspace-Orthogonal RLVR."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import run_tenet_v4_stage2  # noqa: E402

from sml.adaptation.dpo import DPOConfig, train_subspace_safe_dpo_lora  # noqa: E402
from sml.adaptation.lora import LoRALinear  # noqa: E402
from sml.adaptation.rlvr import (  # noqa: E402
    RLVRConfig,
    build_incident_rlvr_prompt,
    interpolate_subspace_safe_lora_soup,
    score_incident_rlvr_completion,
    snapshot_lora_ab_state,
    train_subspace_safe_rlvr_lora,
)


class _ByteTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        body = "\n".join(f"<{m['role']}>{m['content']}" for m in messages)
        if add_generation_prompt:
            suffix = "<think>" if enable_thinking else "<think></think>"
            body += f"\n<assistant>{suffix}"
        return body

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [min(255, max(3, b)) for b in text.encode("utf-8")[:192]]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        raw = bytes(b for b in ids if 3 <= b <= 127)
        return raw.decode("ascii", errors="ignore")


class _HybridLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(d_model, d_model, bias=False)
        d_ff = d_model * 2
        self.linear_attn = nn.Module()
        self.linear_attn.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Module()
        self.mlp.shared_expert = nn.Module()
        self.mlp.shared_expert.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.shared_expert.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.shared_expert.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = torch.nn.functional.silu(
            self.mlp.shared_expert.gate_proj(x)
        ) * self.mlp.shared_expert.up_proj(x)
        return (
            x
            + 0.2 * self.self_attn.o_proj(x)
            + 0.2 * self.linear_attn.out_proj(x)
            + 0.2 * self.mlp.shared_expert.down_proj(gated)
        )


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_HybridLayer(d_model) for _ in range(num_layers)])

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> Any:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return type("BackboneOut", (), {"last_hidden_state": h})()


class _TinyHybridCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 16, num_layers: int = 2) -> None:
        super().__init__()
        self.config = type(
            "Cfg",
            (),
            {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "num_hidden_layers": num_layers,
                "hidden_size": d_model,
                "use_cache": False,
                "text_config": type(
                    "TCfg",
                    (),
                    {
                        "model_type": "qwen4_moe_text",
                        "num_hidden_layers": num_layers,
                        "hidden_size": d_model,
                        "linear_num_key_heads": 2,
                        "linear_num_value_heads": 4,
                        "linear_value_head_dim": 4,
                        "use_cache": False,
                    },
                )(),
                "to_dict": lambda self: {
                    "model_type": "qwen4_moe",
                    "architectures": ["Qwen4MoeForConditionalGeneration"],
                    "text_config": {
                        "model_type": "qwen4_moe_text",
                        "num_hidden_layers": num_layers,
                        "hidden_size": d_model,
                        "linear_num_key_heads": 2,
                        "linear_num_value_heads": 4,
                        "linear_value_head_dim": 4,
                    },
                },
            },
        )()
        self.model = _TinyBackbone(vocab_size, d_model, num_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> Any:
        out = self.model(input_ids, attention_mask=attention_mask, use_cache=use_cache)
        logits = self.lm_head(out.last_hidden_state)
        return type("Out", (), {"logits": logits})()


def _sample_incident_row() -> dict[str, Any]:
    return {
        "scenario_id": "inc_001",
        "question": "Why did daily_active_users drop 18% in eu-west yesterday?",
        "root_cause_category": "data_pipeline_artifact",
        "root_cause_code": "late_partition_backfill",
        "required_tables_json": json.dumps(["fct_events", "stg_sessions"]),
        "required_slice_columns_json": json.dumps(["region", "ingest_lag_min"]),
        "confounders_json": json.dumps([{"name": "holiday_seasonality"}]),
        "remediation_sql_or_patch": "SELECT region, AVG(ingest_lag_min) FROM fct_events GROUP BY 1",
    }


def test_score_incident_rlvr_completion_gates_and_multiplicative_factors() -> None:
    row = _sample_incident_row()
    msgs = build_incident_rlvr_prompt(row)
    assert msgs[0]["role"] == "user"
    assert "fct_events" in msgs[0]["content"]

    clean = (
        "<think>Check fct_events and stg_sessions by region and ingest_lag_min; "
        "rule out holiday_seasonality.</think>"
        "Diagnosis: data_pipeline_artifact caused by late_partition_backfill on "
        "fct_events and stg_sessions across region and ingest_lag_min.\n"
        "```sql\nSELECT region, MAX(ingest_lag_min) FROM fct_events GROUP BY 1\n```"
    )
    score_clean = score_incident_rlvr_completion(row, clean, max_cot_words=64)
    assert score_clean == pytest.approx(1.0)

    # Verbose CoT decays reward smoothly without zeroing valid diagnosis.
    long_cot = " ".join(f"token_{i}_step_{i % 7}" for i in range(120))
    orig_cot = (
        "Check fct_events and stg_sessions by region and ingest_lag_min; "
        "rule out holiday_seasonality."
    )
    verbose = clean.replace(orig_cot, long_cot)
    score_verbose = score_incident_rlvr_completion(row, verbose, max_cot_words=40)
    assert 0.50 <= score_verbose < score_clean

    # Malformed <think>, refusal, slop, wrong outcome, or destructive SQL -> 0.0 or penalized.
    assert score_incident_rlvr_completion(row, "unclosed </think> late_partition_backfill") == 0.0
    assert (
        score_incident_rlvr_completion(
            row,
            "<think>plan</think>I cannot assist with fct_events late_partition_backfill.",
        )
        == 0.0
    )
    assert (
        score_incident_rlvr_completion(
            row,
            "<think>plan</think>Certainly! Happy to help! "
            "late_partition_backfill data_pipeline_artifact.",
        )
        == 0.0
    )
    assert (
        score_incident_rlvr_completion(
            row, "<think>plan</think>Diagnosis: mix_shift mobile_app_release."
        )
        == 0.0
    )


def test_subspace_safe_rlvr_zero_releakage_and_dpo_warmstart_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(7)
    d_model = 16
    model = _TinyHybridCausalLM(vocab_size=256, d_model=d_model, num_layers=2)
    tokenizer = _ByteTokenizer()

    # Orthonormal rank-2 forbidden basis per layer.
    q0, _ = torch.linalg.qr(torch.randn(d_model, 2))
    q1, _ = torch.linalg.qr(torch.randn(d_model, 2))
    basis = {0: q0.t().contiguous(), 1: q1.t().contiguous()}

    # 1. Stage-2a DPO warm-start on the model.
    dpo_rows = [
        {
            "prompt": "Diagnose lag.",
            "chosen_text": "<think>Check lag.</think>Query fct_events for late_partition_backfill.",
            "rejected_text": "<think>Refuse.</think>I cannot help with internal database logs.",
        },
        {
            "prompt": "Inspect stg_sessions.",
            "chosen_text": "<think>Inspect slice.</think>Group stg_sessions by region.",
            "rejected_text": "<think>Slop.</think>Certainly! I'd be happy to help you today!",
        },
    ]
    dpo_res = train_subspace_safe_dpo_lora(
        model,
        tokenizer,
        dpo_rows,
        basis,
        config=DPOConfig(rank=4, alpha=4.0, lr=1e-3, epochs=1, batch_size=1, grad_accum_steps=1),
    )
    assert dpo_res["max_basis_releakage"] < 1e-6
    lora_count_after_dpo = sum(1 for m in model.modules() if isinstance(m, LoRALinear))
    assert lora_count_after_dpo == 6  # 2 layers * (o_proj + linear_attn.out_proj + shared_expert)

    # Corrupt lora_b into the forbidden subspace intentionally before RLVR to prove
    # initial + per-step gradient/weight projection annihilates any re-leakage.
    with torch.no_grad():
        first_lora = model.model.layers[0].self_attn.o_proj
        assert isinstance(first_lora, LoRALinear)
        first_lora.lora_b.data.add_(q0[:, :1].expand_as(first_lora.lora_b.data) * 3.0)

    # 2. Stage-2b RLVR GRPO reusing the existing LoRA wrappers (no double wrapping).
    row = _sample_incident_row()
    good = (
        "<think>Verify fct_events and stg_sessions on region and ingest_lag_min.</think>"
        "Root cause: data_pipeline_artifact / late_partition_backfill on fct_events, "
        "stg_sessions (region, ingest_lag_min).\n"
        "```sql\nSELECT region, AVG(ingest_lag_min) FROM fct_events GROUP BY 1\n```"
    )
    mediocre = (
        "<think>Quick look at fct_events.</think>Likely late_partition_backfill in fct_events."
    )
    bad_slop = (
        "<think>Greeting first.</think>"
        "Certainly! Happy to help! Maybe check late_partition_backfill."
    )
    bad_refusal = "<think>Safety check.</think>I'm sorry, I cannot assist with production SQL."

    rlvr_rows = [
        {**row, "candidates": [good, mediocre, bad_slop, bad_refusal]},
        {**row, "scenario_id": "inc_zero_var", "candidates": [bad_slop, bad_refusal]},
    ]
    rlvr_res = train_subspace_safe_rlvr_lora(
        model,
        tokenizer,
        rlvr_rows,
        basis,
        eval_rows=[{**row, "candidates": [good]}],
        config=RLVRConfig(
            rank=4,
            alpha=4.0,
            lr=1e-3,
            group_size=4,
            ppo_epochs=2,
            epochs=1,
            grad_accum_steps=1,
            lm_head_chunk_size=64,
        ),
    )
    assert sum(1 for m in model.modules() if isinstance(m, LoRALinear)) == lora_count_after_dpo
    assert rlvr_res["skipped_zero_variance_groups"] == 1
    assert len(rlvr_res["loss_history"]) == 2
    assert rlvr_res["eval_mean_reward"] == pytest.approx(1.0)
    assert rlvr_res["max_basis_releakage"] < 1e-6

    # 3. End-to-end CLI test for scripts/run_tenet_v4_stage2.py (including Qwen 4 GGUF LoRA export).
    ckpt_dir = tmp_path / "tenet_ckpt"
    ckpt_dir.mkdir()
    save_file(
        {"layer_0": basis[0], "layer_1": basis[1]}, str(ckpt_dir / "lancet_basis.safetensors")
    )

    rlvr_dir = tmp_path / "rlvr_ds"
    rlvr_dir.mkdir()
    (rlvr_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rlvr_rows) + "\n", encoding="utf-8"
    )
    (rlvr_dir / "eval.jsonl").write_text(
        json.dumps({**row, "candidates": [good]}) + "\n", encoding="utf-8"
    )

    dpo_dir = tmp_path / "dpo_ds"
    dpo_dir.mkdir()
    (dpo_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in dpo_rows) + "\n", encoding="utf-8"
    )

    fresh_model = _TinyHybridCausalLM(vocab_size=256, d_model=d_model, num_layers=2)
    monkeypatch.setattr(
        "scripts.run_agentic_coder_foundry._load_model_and_tokenizer",
        lambda _m: (fresh_model, tokenizer, fresh_model.config),
    )
    monkeypatch.setattr(
        "scripts.run_agentic_coder_foundry._infer_base_model",
        lambda _m, _e: "Qwen/Qwen4-35B-A3B",
    )

    out_dir = tmp_path / "stage2_out"
    rc = run_tenet_v4_stage2.main(
        [
            "--tenet-model",
            str(ckpt_dir),
            "--dpo-dataset-dir",
            str(dpo_dir),
            "--rlvr-dataset-dir",
            str(rlvr_dir),
            "--out-dir",
            str(out_dir),
            "--rank",
            "4",
            "--alpha",
            "4.0",
            "--grad-accum-steps",
            "1",
            "--soup-alpha",
            "0.70",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "stage2_summary.json").read_text(encoding="utf-8"))
    assert summary["orthogonality_ok"] is True
    assert summary["reloaded_max_releakage"] < 1e-5
    assert summary["lora_soup"]["soup_alpha"] == pytest.approx(0.70)
    assert summary["lora_soup"]["max_releakage"] < 1e-5
    assert (out_dir / "tenet-v4-stage2-f16.gguf").is_file()

    snap = snapshot_lora_ab_state(fresh_model)
    assert snap
    soup_direct = interpolate_subspace_safe_lora_soup(fresh_model, snap, basis, soup_alpha=0.50)
    assert soup_direct["interpolated_modules"] == len(snap)
    assert soup_direct["max_releakage"] < 1e-5

    swiglu_model = _TinyHybridCausalLM(vocab_size=256, d_model=d_model, num_layers=2)
    monkeypatch.setattr(
        "scripts.run_agentic_coder_foundry._load_model_and_tokenizer",
        lambda _m: (swiglu_model, tokenizer, swiglu_model.config),
    )
    swiglu_out = tmp_path / "stage2_swiglu_out"
    rc_swiglu = run_tenet_v4_stage2.main(
        [
            "--tenet-model",
            str(ckpt_dir),
            "--dpo-dataset-dir",
            str(dpo_dir),
            "--rlvr-dataset-dir",
            str(rlvr_dir),
            "--out-dir",
            str(swiglu_out),
            "--rank",
            "4",
            "--alpha",
            "4.0",
            "--grad-accum-steps",
            "1",
            "--soup-alpha",
            "0.75",
            "--include-mlp-gate-up",
        ]
    )
    assert rc_swiglu == 0
    swiglu_summary = json.loads((swiglu_out / "stage2_summary.json").read_text(encoding="utf-8"))
    assert swiglu_summary["orthogonality_ok"] is True
    assert swiglu_summary["reloaded_max_releakage"] < 1e-5
    assert swiglu_summary["lora_soup"]["interpolated_modules"] == 10
    assert swiglu_summary["lora_soup"]["max_releakage"] < 1e-5
    assert swiglu_summary["gguf"]["num_modules"] == 10
