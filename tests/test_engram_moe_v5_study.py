"""Deterministic offline tests for the Engram-MoE v5 (H24-H26) study orchestrator."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

STUDY_PATH = REPO_ROOT / "scripts" / "eval" / "run_engram_moe_v5_study.py"


def _load_study_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_engram_moe_v5_study", STUDY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STUDY = _load_study_module()


# ---------------------------------------------------------------------------
# 1. Bits-per-byte
# ---------------------------------------------------------------------------


def test_bits_per_byte_closed_form() -> None:
    assert STUDY.compute_bits_per_byte(2.0, 4000, 1000) == pytest.approx(4.0)
    expected = (4000 / (1000 * math.log(2.0))) * math.log(8.0)
    assert STUDY.compute_bits_per_byte(8.0, 4000, 1000) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("ppl", "num_tokens", "num_utf8_bytes"),
    [(0.0, 10, 10), (-1.0, 10, 10), (2.0, 0, 10), (2.0, 10, 0)],
)
def test_bits_per_byte_rejects_non_positive(
    ppl: float, num_tokens: int, num_utf8_bytes: int
) -> None:
    with pytest.raises(ValueError):
        STUDY.compute_bits_per_byte(ppl, num_tokens, num_utf8_bytes)


# ---------------------------------------------------------------------------
# 2. Pareto knee shift
# ---------------------------------------------------------------------------


def test_select_pareto_knee_leftward_shift() -> None:
    qwen4 = {64: 1.30, 80: 1.15, 96: 1.10, 112: 1.05, 144: 1.01, 256: 1.00}
    qwen36 = {64: 1.40, 80: 1.30, 96: 1.25, 112: 1.18, 144: 1.10, 256: 1.00}
    assert STUDY.select_pareto_knee(qwen4, 1.00, epsilon=0.20) == 80
    assert STUDY.select_pareto_knee(qwen36, 1.00, epsilon=0.20) == 112


def test_select_pareto_knee_returns_none_when_all_exceed() -> None:
    bpb = {64: 1.50, 80: 1.40, 112: 1.30}
    assert STUDY.select_pareto_knee(bpb, 1.00, epsilon=0.20) is None


@pytest.mark.parametrize(
    ("baseline", "epsilon"),
    [(0.0, 0.20), (-0.5, 0.20), (1.0, -0.01)],
)
def test_select_pareto_knee_rejects_invalid(baseline: float, epsilon: float) -> None:
    with pytest.raises(ValueError):
        STUDY.select_pareto_knee({64: 1.1}, baseline, epsilon=epsilon)


# ---------------------------------------------------------------------------
# 3. Double dissociation
# ---------------------------------------------------------------------------


def test_double_dissociation_crossover() -> None:
    result = STUDY.compute_double_dissociation(
        base_mem=1.0,
        base_comp=1.0,
        route_ablation_mem=0.95,
        route_ablation_comp=0.60,
        ple_ablation_mem=0.60,
        ple_ablation_comp=0.95,
    )
    assert result["route_gap"] == pytest.approx(0.35)
    assert result["ple_gap"] == pytest.approx(0.35)
    assert result["delta_dd"] == pytest.approx(0.70)
    assert result["delta_dd"] > 0.10


def test_double_dissociation_symmetric_degradation() -> None:
    result = STUDY.compute_double_dissociation(
        base_mem=2.0,
        base_comp=2.0,
        route_ablation_mem=1.8,
        route_ablation_comp=1.8,
        ple_ablation_mem=1.8,
        ple_ablation_comp=1.8,
    )
    assert result["delta_dd"] == pytest.approx(0.0)
    assert result["delta_dd"] <= 0.0


@pytest.mark.parametrize("base_mem,base_comp", [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0)])
def test_double_dissociation_rejects_zero_baseline(base_mem: float, base_comp: float) -> None:
    with pytest.raises(ValueError):
        STUDY.compute_double_dissociation(
            base_mem=base_mem,
            base_comp=base_comp,
            route_ablation_mem=1.0,
            route_ablation_comp=1.0,
            ple_ablation_mem=1.0,
            ple_ablation_comp=1.0,
        )


# ---------------------------------------------------------------------------
# 4. PLE gate zeroing hook
# ---------------------------------------------------------------------------


class _DummyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ple_gate = nn.Linear(4, 4)


class _DummyModel(nn.Module):
    def __init__(self, num_layers: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_DummyLayer() for _ in range(num_layers)])


def _dummy_model() -> _DummyModel:
    torch.manual_seed(0)
    model = _DummyModel()
    for layer in model.layers:
        with torch.no_grad():
            layer.ple_gate.weight.add_(1.0)
            layer.ple_gate.bias.add_(1.0)
    return model


def test_zero_qwen4_ple_gates_zeroes_then_restores() -> None:
    model = _dummy_model()
    x = torch.ones(2, 4)
    baseline = model.layers[0].ple_gate(x).detach().clone()
    assert baseline.abs().sum() > 0

    with STUDY.zero_qwen4_ple_gates(model) as hooked:
        assert hooked == 2
        for layer in model.layers:
            assert torch.count_nonzero(layer.ple_gate(x)) == 0

    restored = model.layers[0].ple_gate(x)
    assert torch.allclose(restored, baseline)


def test_zero_qwen4_ple_gates_restores_after_exception() -> None:
    model = _dummy_model()
    x = torch.ones(2, 4)
    baseline = model.layers[1].ple_gate(x).detach().clone()

    with pytest.raises(RuntimeError, match="boom"), STUDY.zero_qwen4_ple_gates(model) as hooked:
        assert hooked == 2
        assert torch.count_nonzero(model.layers[1].ple_gate(x)) == 0
        raise RuntimeError("boom")

    assert torch.allclose(model.layers[1].ple_gate(x), baseline)


# ---------------------------------------------------------------------------
# 5. smaps_rollup PSS sharing
# ---------------------------------------------------------------------------


def _smaps(pss_file_kib: int, rss_kib: int) -> str:
    return (
        "00400000-7ffffffff000 ---p 00000000 00:00 0\n"
        f"Rss:                {rss_kib} kB\n"
        f"Pss:                {pss_file_kib} kB\n"
        f"Pss_File:           {pss_file_kib} kB\n"
    )


def test_parse_smaps_rollup_kib() -> None:
    parsed = STUDY.parse_smaps_rollup_kib(_smaps(3753902, 4000000))
    assert parsed["pss_file"] == 3753902
    assert parsed["rss"] == 4000000
    assert "00400000-7ffffffff000" not in parsed


def test_evaluate_engram_pss_sharing_shared_mmap() -> None:
    shared_kib = 3753902
    snapshots = [_smaps(shared_kib, 4000000) for _ in range(3)]
    result = STUDY.evaluate_engram_pss_sharing(snapshots, engram_gib=10.73)
    assert result["k"] == 3
    assert result["total_pss_file_gib"] == pytest.approx(10.74, abs=0.01)
    assert result["epsilon_gib"] <= 0.25
    assert result["h26_pss_pass"] is True
    assert result["ram_saved_gib"] > 21.0


def test_evaluate_engram_pss_sharing_unshared_duplicates() -> None:
    per_process_kib = int(10.73 * 1024 * 1024)
    snapshots = [_smaps(per_process_kib, 12000000) for _ in range(3)]
    result = STUDY.evaluate_engram_pss_sharing(snapshots, engram_gib=10.73)
    assert result["epsilon_gib"] > 0.25
    assert result["h26_pss_pass"] is False


def _multi_vma_smaps(ple_pss_kib: int, ple_rss_kib: int) -> str:
    """Realistic multi-VMA ``/proc/<pid>/smaps`` with a shared PLE shard."""
    return (
        "00400000-0048a000 r--p 00000000 08:01 1234567 /usr/lib/x86_64-linux-gnu/libc.so.6\n"
        "Rss:               420000 kB\n"
        "Pss:               210000 kB\n"
        "\n"
        "7f0000000000-7f1400000000 r--s 00000000 08:01 7654321 "
        "/mnt/nvme/gguf_work/qwen4_35b_v4/Q4_K_M/"
        "Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-Q4_K_M-00001-of-00002.gguf\n"
        "Rss:             21600666 kB\n"
        "Pss:             21600666 kB\n"
        "\n"
        "7f2000000000-7f5000000000 r--s 00000000 08:01 7654322 "
        "/mnt/nvme/gguf_work/qwen4_35b_v4/Q4_K_M/"
        "Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-Q4_K_M-00002-of-00002.gguf\n"
        f"Rss:             {ple_rss_kib} kB\n"
        f"Pss:             {ple_pss_kib} kB\n"
    )


def test_extract_file_smaps_rollup_isolates_ple_shard_from_backbone() -> None:
    from sml.evals.engram_v5_gpu import extract_file_smaps_rollup_text

    ple_name = "Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-Q4_K_M-00002-of-00002.gguf"
    snapshots = [
        extract_file_smaps_rollup_text(_multi_vma_smaps(3751253, 11253760), ple_name)
        for _ in range(3)
    ]
    result = STUDY.evaluate_engram_pss_sharing(snapshots, engram_gib=10.73)
    assert result["k"] == 3
    assert result["total_pss_file_gib"] == pytest.approx(10.73, abs=0.02)
    assert result["epsilon_gib"] <= 0.25
    assert result["h26_pss_pass"] is True


# ---------------------------------------------------------------------------
# 6. MTP parsing and hypothesis verdicts
# ---------------------------------------------------------------------------


def test_parse_llama_mtp_metrics_drafted_accepted() -> None:
    metrics = STUDY.parse_llama_mtp_metrics(
        "prompt done; n_drafted=40, n_accept=34; decode 120.5 tok/s"
    )
    assert metrics["drafted"] == 40.0
    assert metrics["accepted"] == 34.0
    assert metrics["alpha_mtp"] == pytest.approx(0.85)
    assert metrics["tok_per_s"] == pytest.approx(120.5)


def test_parse_llama_mtp_metrics_accept_slash_and_rate() -> None:
    slash = STUDY.parse_llama_mtp_metrics("accepted=30/40, 99 tokens per second")
    assert slash["alpha_mtp"] == pytest.approx(0.75)
    assert slash["tok_per_s"] == pytest.approx(99.0)

    rate = STUDY.parse_llama_mtp_metrics("acceptance rate: 0.91 | 77 tok/s")
    assert rate["alpha_mtp"] == pytest.approx(0.91)
    assert rate["tok_per_s"] == pytest.approx(77.0)


def test_evaluate_v5_hypotheses_all_pass() -> None:
    verdict = STUDY.evaluate_v5_hypotheses(
        {
            "qwen4_knee": 80,
            "qwen36_knee": 112,
            "delta_dd": 0.20,
            "alpha_mtp_ratio": 0.90,
            "delta_bpb_32k": 0.01,
            "epsilon_3_gib": 0.10,
            "throughput_drop_pct": 2.0,
        }
    )
    assert verdict["h24_knee_pass"] is True
    assert verdict["h24_dd_pass"] is True
    assert verdict["h25_mtp_pass"] is True
    assert verdict["h25_ctx32k_pass"] is True
    assert verdict["h26_pass"] is True
    assert verdict["all_pass"] is True


def test_evaluate_v5_hypotheses_all_falsified() -> None:
    verdict = STUDY.evaluate_v5_hypotheses(
        {
            "qwen4_knee": 96,
            "qwen36_knee": 112,
            "delta_dd": 0.05,
            "alpha_mtp_ratio": 0.50,
            "delta_bpb_32k": 0.20,
            "epsilon_3_gib": 0.50,
            "throughput_drop_pct": 10.0,
        }
    )
    assert verdict["h24_knee_pass"] is False
    assert verdict["h24_dd_pass"] is False
    assert verdict["h25_mtp_pass"] is False
    assert verdict["h25_ctx32k_pass"] is False
    assert verdict["h26_pass"] is False
    assert verdict["all_pass"] is False


# ---------------------------------------------------------------------------
# 7. CLI dry run
# ---------------------------------------------------------------------------


def test_main_dry_run_writes_manifest(tmp_path: Path) -> None:
    exit_code = STUDY.main(["--output-dir", str(tmp_path), "--dry-run"])
    assert exit_code == 0
    manifest_path = tmp_path / "study_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "dry_run_ready"
    assert manifest["dry_run"] is True
    assert manifest["hypotheses"] == ["H24", "H25", "H26"]


def test_main_live_invokes_gpu_pipeline_and_writes_completed_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sml.evals.engram_v5_gpu as gpu_module

    synthetic_summary = {
        "qwen4_knee": 80,
        "qwen36_knee": 112,
        "delta_dd": 0.24,
        "alpha_mtp_ratio": 0.92,
        "delta_bpb_32k": 0.012,
        "epsilon_3_gib": 0.04,
        "throughput_drop_pct": 3.1,
        "verdict": {"all_pass": True},
    }
    captured: dict[str, object] = {}

    def _fake_pipeline(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return synthetic_summary

    monkeypatch.setattr(gpu_module, "run_engram_v5_gpu_pipeline", _fake_pipeline)

    exit_code = STUDY.main(["--output-dir", str(tmp_path), "--smoke", "--limit", "2"])
    assert exit_code == 0
    assert captured["smoke"] is True
    assert captured["limit"] == 2

    summary_path = tmp_path / "summary.json"
    assert summary_path.is_file()
    assert json.loads(summary_path.read_text(encoding="utf-8")) == synthetic_summary

    manifest = json.loads((tmp_path / "study_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["verdict"] == {"all_pass": True}


def test_qwen36_bpb_parses_compact_16b_eval_schema_and_finds_knee_112() -> None:
    import sml.evals.engram_v5_gpu as gpu_module

    class _FakeTokenizer:
        def __call__(self, text: str, add_special_tokens: bool = False) -> object:
            return type("Enc", (), {"input_ids": text.split()})()

    payload = {
        "arms": {
            "parent_35b_q4_k_m": {"wikitext2_ppl": {"ppl": 6.7195}},
            "compact_q4_k_m": {"wikitext2_ppl": {"ppl": 9.0415}},
        },
        "compaction_recipe": {
            "pareto_sweep": [
                {"k": 96, "val_ppl_pre_kd": 7.7438, "penalty": 0.03},
                {"k": 112, "val_ppl_pre_kd": 7.0735, "penalty": 0.03},
            ]
        },
    }
    bpb_map = gpu_module._qwen36_bpb(payload, "engram token stream " * 200, _FakeTokenizer())
    assert set(bpb_map) == {96, 112, 256}
    assert bpb_map[96] > bpb_map[112] > bpb_map[256]
    assert STUDY.select_pareto_knee(bpb_map, bpb_map[256], 0.20) == 112


def test_engram_v5_gpu_module_has_no_top_level_torch_import() -> None:
    source = (SRC_DIR / "sml" / "evals" / "engram_v5_gpu.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    torch_imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            torch_imports.extend(
                alias.name for alias in node.names if alias.name.split(".")[0] == "torch"
            )
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] == "torch"
        ):
            torch_imports.append(node.module)

    assert torch_imports == []


# ---------------------------------------------------------------------------
# 8. Bootstrap CI, pre-registered limits, H26 stress field, new CLI flags
# ---------------------------------------------------------------------------


def test_bootstrap_binomial_ci95_edge_cases() -> None:
    assert STUDY.bootstrap_binomial_ci95(0, 0) == (0.0, 0.0)
    assert STUDY.bootstrap_binomial_ci95(0, 50) == (0.0, 0.0)
    assert STUDY.bootstrap_binomial_ci95(50, 50) == (1.0, 1.0)


def test_bootstrap_binomial_ci95_nominal_80_of_100() -> None:
    low, high = STUDY.bootstrap_binomial_ci95(80, 100, n_boot=1000, seed=42)
    assert low <= 0.80 <= high
    assert 0.02 < (high - low) < 0.20


def test_resolve_dissociation_eval_limits_full_smoke_and_custom() -> None:
    import sml.evals.engram_v5_gpu as gpu_module

    full = gpu_module.resolve_dissociation_eval_limits(smoke=False, limit=0)
    assert full["mmlu_n"] == 1008
    assert full["gsm_gen_n"] == 1319
    assert full["hum_gen_n"] == 164
    assert full["gsm_tok_n"] == 200
    assert full["hum_tok_n"] == 164
    assert full["max_new_tokens"] == 384

    smoke = gpu_module.resolve_dissociation_eval_limits(smoke=True, limit=0)
    assert smoke["mmlu_n"] == 2
    assert smoke["gsm_gen_n"] == 1
    assert smoke["hum_gen_n"] == 1
    assert smoke["max_new_tokens"] == 96

    custom = gpu_module.resolve_dissociation_eval_limits(smoke=False, limit=50)
    assert custom["mmlu_n"] == 50
    assert custom["gsm_gen_n"] == 50
    assert custom["hum_gen_n"] == 50
    assert custom["gsm_tok_n"] == 50
    assert custom["hum_tok_n"] == 50
    assert custom["max_new_tokens"] == 384


def test_evaluate_engram_pss_sharing_working_set_stressed_field() -> None:
    kib_per_gib = 1024 * 1024
    unshared = STUDY.evaluate_engram_pss_sharing(
        [_smaps(int(1.10 * kib_per_gib), int(1.10 * kib_per_gib))],
        engram_gib=10.73,
    )
    assert unshared["working_set_stressed"] is False
    assert unshared["total_rss_gib"] == pytest.approx(1.10, abs=0.01)

    pss_each_kib = round(10.73 * kib_per_gib / 3)
    rss_each_kib = int(9.0 * kib_per_gib)
    stressed = STUDY.evaluate_engram_pss_sharing(
        [_smaps(pss_each_kib, rss_each_kib) for _ in range(3)],
        engram_gib=10.73,
    )
    assert stressed["working_set_stressed"] is True
    assert stressed["total_rss_gib"] == pytest.approx(27.0, abs=0.01)
    assert stressed["total_pss_file_gib"] == pytest.approx(10.73, abs=0.02)
    assert stressed["epsilon_gib"] <= 0.25


def test_parser_parses_and_forwards_new_bf16_and_unsanitized_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sml.evals.engram_v5_gpu as gpu_module

    parser = STUDY.build_parser()
    parsed = parser.parse_args(
        [
            "--qwen36-bf16-dir",
            "/models/qwen36-bf16",
            "--gemma4-bf16-dir",
            "/models/gemma4-bf16",
            "--unsanitized-compact-gguf",
            "/models/compact.gguf",
        ]
    )
    assert parsed.qwen36_bf16_dir == "/models/qwen36-bf16"
    assert parsed.gemma4_bf16_dir == "/models/gemma4-bf16"
    assert parsed.unsanitized_compact_gguf == "/models/compact.gguf"

    captured: dict[str, object] = {}

    def _fake_pipeline(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"artifacts": {}, "verdict": {"all_pass": True}}

    monkeypatch.setattr(gpu_module, "run_engram_v5_gpu_pipeline", _fake_pipeline)
    exit_code = STUDY.main(
        [
            "--output-dir",
            str(tmp_path),
            "--qwen36-bf16-dir",
            "/models/qwen36-bf16",
            "--gemma4-bf16-dir",
            "/models/gemma4-bf16",
            "--unsanitized-compact-gguf",
            "/models/compact.gguf",
        ]
    )
    assert exit_code == 0
    assert captured["qwen36_bf16_dir"] == "/models/qwen36-bf16"
    assert captured["gemma4_bf16_dir"] == "/models/gemma4-bf16"
    assert captured["unsanitized_compact_gguf"] == "/models/compact.gguf"


def test_sweep_reference_moe_bf16_pareto_sweeps_expert_grid_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import copy

    import torch
    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    import sml.evals.engram_v5_gpu as gpu_module

    model_dir = tmp_path / "qwen36_bf16"
    model_dir.mkdir()
    torch.manual_seed(0)
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
    )
    base_state = Qwen3_5MoeForCausalLM(cfg).state_dict()
    load_calls = 0

    class _ByteTok:
        def __call__(
            self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None
        ) -> object:
            ids = [b % 128 for b in text.encode("utf-8")[:512]] or [1, 2, 3, 4]
            if return_tensors == "pt":
                return type("Enc", (), {"input_ids": torch.tensor([ids], dtype=torch.long)})()
            return type("Enc", (), {"input_ids": ids})()

    def _fake_load_model(_path: Path) -> tuple[object, object]:
        nonlocal load_calls
        load_calls += 1
        m = Qwen3_5MoeForCausalLM(copy.deepcopy(cfg))
        m.load_state_dict(base_state)
        m.eval()
        return _ByteTok(), m

    monkeypatch.setattr(gpu_module, "_load_model", _fake_load_model)
    monkeypatch.setattr(
        gpu_module,
        "_calibration_ids",
        lambda _tok, _smoke: torch.randint(0, 128, (2, 16), dtype=torch.long),
    )
    monkeypatch.setattr(
        gpu_module,
        "_bpb",
        lambda model, _tok, text, _max_win: (
            float(len(text) % 5 + 1.0) + 0.05 * (8 - int(model.config.num_experts))
        ),
    )
    profile_path = tmp_path / "qwen36_reap_teacher_profile.pt"
    steps_seen: list[set[str]] = []
    swept = gpu_module._sweep_reference_moe_bf16_pareto(
        str(model_dir),
        expert_grid=[8, 6, 4],
        mixed="mixed corpus text " * 20,
        wiki="wiki text " * 20,
        code="def f(x): return x + 1\n" * 10,
        smoke=True,
        kd_steps=2,
        profile_path=profile_path,
        on_step=lambda cur: steps_seen.append(set(cur)),
    )
    assert set(swept) == {"8", "6", "4"}
    assert profile_path.is_file()
    assert steps_seen == [{"8"}, {"8", "6"}, {"8", "6", "4"}]
    for entry in swept.values():
        assert set(entry) == {"corpus", "wiki", "code"}
    bpb_map = {int(k): v["corpus"] for k, v in swept.items()}
    assert STUDY.select_pareto_knee(bpb_map, bpb_map[8], epsilon=0.25) == 4

    calls_before_resume = load_calls
    resumed = gpu_module._sweep_reference_moe_bf16_pareto(
        str(model_dir),
        expert_grid=[8, 6, 4],
        mixed="mixed corpus text " * 20,
        wiki="wiki text " * 20,
        code="def f(x): return x + 1\n" * 10,
        smoke=True,
        kd_steps=2,
        profile_path=profile_path,
        existing=swept,
    )
    assert resumed == swept
    assert load_calls == calls_before_resume


def test_load_mixed_corpus_skips_zero_byte_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sml.evals.engram_v5_gpu as gpu_module

    empty_gguf = tmp_path / "gguf_35b"
    empty_gguf.mkdir()
    (empty_gguf / "imatrix_corpus.txt").write_text("", encoding="utf-8")
    empty_repo = tmp_path / "repo"
    (empty_repo / "results/pro_bundles").mkdir(parents=True)
    (empty_repo / "results/pro_bundles/task_matched_imatrix_v4.txt").write_text(
        "   \n", encoding="utf-8"
    )
    monkeypatch.setattr(gpu_module, "REPO_ROOT", empty_repo)
    mixed = gpu_module._load_mixed_corpus({"gguf_35b": empty_gguf}, "WIKI_TEXT", "CODE_TEXT")
    assert mixed == "WIKI_TEXT\n\nCODE_TEXT"


# ---------------------------------------------------------------------------
# 8. Anonymous double-blind build of the v5 paper
# ---------------------------------------------------------------------------

_IFANON_ELSE_RE = re.compile(r"(?<!\\newif)\\ifanon\b(.*?)\\else(.*?)\\fi\b", re.DOTALL)
_IFANON_ONLY_RE = re.compile(r"(?<!\\newif)\\ifanon\b(.*?)\\fi\b", re.DOTALL)


def _resolve_anon_true(text: str) -> str:
    """Resolve ``\\ifanon <A> \\else <B> \\fi`` -> ``<A>`` (and the else-less form)."""
    previous: str | None = None
    while previous != text:
        previous = text
        text = _IFANON_ELSE_RE.sub(lambda m: m.group(1), text)
    previous = None
    while previous != text:
        previous = text
        text = _IFANON_ONLY_RE.sub(lambda m: m.group(1), text)
    return text


def test_engram_v5_anonymous_double_blind_has_no_leaks_and_builds(
    tmp_path: Path,
) -> None:
    import shutil
    import subprocess

    paper_dir = REPO_ROOT / "paper" / "engram_moe_v5"
    tex_path = paper_dir / "main.tex"
    assert tex_path.is_file(), f"missing paper source: {tex_path}"
    raw_tex = tex_path.read_text(encoding="utf-8")

    active_tex = _resolve_anon_true(raw_tex)
    for leak in (
        "Isachenko",
        "Tenet",
        "tenet-lab",
        "24845085",
        "24945467",
        "419b9385",
    ):
        assert leak not in active_tex, (
            f"identity leak {leak!r} survives in the active \\anontrue TeX source"
        )

    tectonic = shutil.which("tectonic")
    if tectonic is None:
        pytest.skip("tectonic not installed; skipping PDF build")

    for tex_file in paper_dir.glob("*.tex"):
        (tmp_path / tex_file.name).write_text(
            tex_file.read_text(encoding="utf-8").replace("\\anonfalse", "\\anontrue"),
            encoding="utf-8",
        )
    proc = subprocess.run(
        [tectonic, "--keep-logs", "main.tex"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        "anonymous (double-blind) build failed: "
        f"{(proc.stderr or proc.stdout).strip().splitlines()[-3:]}"
    )
    out_pdf = tmp_path / "main.pdf"
    assert out_pdf.is_file(), f"tectonic did not produce {out_pdf}"
    assert out_pdf.stat().st_size > 40_000, f"PDF too small: {out_pdf.stat().st_size} bytes"


# ---------------------------------------------------------------------------
# 9. Batched GPU-path invariants on CPU (real PyTorch modules)
# ---------------------------------------------------------------------------


class _TinyBpbTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str = "pt"):
        from types import SimpleNamespace

        ids = [ord(ch) % 31 + 1 for ch in text]
        return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return "".join(chr(96 + int(i)) for i in ids)


class _TinyBpbModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(7)
        self.emb = nn.Embedding(32, 16)
        self.head = nn.Linear(16, 32)

    def forward(self, input_ids, use_cache: bool = False, **kwargs):
        from types import SimpleNamespace

        logits = self.head(self.emb(input_ids))
        return SimpleNamespace(logits=logits)


def test_bpb_batched_matches_single_batch() -> None:
    import sml.evals.engram_v5_gpu as gpu_module

    tokenizer = _TinyBpbTokenizer()
    model = _TinyBpbModel()
    text = "".join(chr(97 + (i % 26)) for i in range(1300))
    bpb_single = gpu_module._bpb(model, tokenizer, text, 32, batch_size=1)
    bpb_batched = gpu_module._bpb(model, tokenizer, text, 32, batch_size=8)
    assert math.isfinite(bpb_single)
    assert abs(bpb_batched - bpb_single) < 1e-5


class _ChatTokenizer:
    eos_token_id = 0
    pad_token_id = None

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
    ) -> str:
        return str(messages[0]["content"])

    def __call__(self, text: str, return_tensors: str = "pt", **kwargs):
        from types import SimpleNamespace

        ids = [ord(ch) - 96 for ch in text]
        return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        out = []
        for i in ids:
            if skip_special_tokens and i == self.eos_token_id:
                continue
            out.append(chr(96 + int(i)))
        return "".join(out)


class _RecordingGenModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(1))
        self.seen: list[tuple[torch.Tensor, torch.Tensor]] = []

    def generate(
        self,
        input_ids,
        attention_mask=None,
        do_sample: bool = False,
        max_new_tokens: int = 4,
        use_cache: bool = True,
        pad_token_id: int | None = None,
    ):
        assert attention_mask is not None
        self.seen.append((input_ids.clone(), attention_mask.clone()))
        last = input_ids[:, -1:]
        return torch.cat([input_ids, last.expand(-1, max_new_tokens)], dim=1)


def test_generate_many_preserves_order_and_eos_left_padding() -> None:
    import sml.evals.engram_v5_gpu as gpu_module

    tokenizer = _ChatTokenizer()
    model = _RecordingGenModel()
    prompts = ["a", "abcd", "ab"]
    outputs = gpu_module._generate_many(model, tokenizer, prompts, max_new_tokens=3, batch_size=4)
    assert outputs == ["aaa", "ddd", "bbb"]
    assert len(model.seen) == 1
    batch_ids, attn_mask = model.seen[0]
    assert batch_ids.tolist() == [
        [0, 0, 0, 1],
        [0, 0, 1, 2],
        [1, 2, 3, 4],
    ]
    assert attn_mask.tolist() == [
        [0, 0, 0, 1],
        [0, 0, 1, 1],
        [1, 1, 1, 1],
    ]
    assert torch.equal(attn_mask == 1, batch_ids != tokenizer.eos_token_id)


class _ShiftIgnoreEosNgram(nn.Module):
    def __init__(self, vocab: int = 16, dim: int = 8) -> None:
        super().__init__()
        torch.manual_seed(11)
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)
        self.eos_token_id = 0

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        from types import SimpleNamespace

        batch, length = input_ids.shape
        carry = torch.zeros(batch, dtype=torch.long, device=input_ids.device)
        prev = torch.zeros_like(input_ids)
        for pos in range(length):
            prev[:, pos] = carry
            cur = input_ids[:, pos]
            carry = torch.where(cur == self.eos_token_id, torch.zeros_like(cur), cur)
        feats = self.emb(input_ids) + self.emb(prev)
        return SimpleNamespace(logits=self.head(feats))


def test_ngram_shift_ignore_eos_left_pad_logits_bit_identical() -> None:
    module = _ShiftIgnoreEosNgram()
    module.eval()
    short = torch.tensor([[1, 2, 3]], dtype=torch.long)
    longer = torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.long)
    padded_short = torch.tensor([[0, 0, 1, 2, 3]], dtype=torch.long)
    wrong_padded = torch.tensor([[7, 7, 1, 2, 3]], dtype=torch.long)
    with torch.no_grad():
        alone = module(short).logits[0, 0]
        paired = module(torch.cat([padded_short, longer], dim=0)).logits[0, 2]
        corrupted = module(torch.cat([wrong_padded, longer], dim=0)).logits[0, 2]
    assert torch.allclose(alone, paired, atol=1e-6)
    assert not torch.allclose(alone, corrupted, atol=1e-3)


class _MiniExpertModule(nn.Module):
    pass


class _MiniMLP(nn.Module):
    def __init__(self, dim: int, n_exp: int) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, n_exp, bias=False)
        self.experts = _MiniExpertModule()
        self.experts.gate_up_proj = nn.Parameter(torch.randn(n_exp, 2 * dim, dim) * 0.1)
        self.experts.down_proj = nn.Parameter(torch.randn(n_exp, dim, dim) * 0.1)
        self.shared_expert = _MiniExpertModule()
        self.shared_expert.gate_proj = nn.Linear(dim, dim, bias=False)
        self.shared_expert.up_proj = nn.Linear(dim, dim, bias=False)
        self.shared_expert.down_proj = nn.Linear(dim, dim, bias=False)
        self.shared_expert_gate = nn.Linear(dim, 1, bias=False)
        self.dim = dim


class _MiniLayer(nn.Module):
    def __init__(self, dim: int, n_exp: int) -> None:
        super().__init__()
        self.mlp = _MiniMLP(dim, n_exp)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F

        mlp = self.mlp
        weights = torch.softmax(mlp.gate(hidden), dim=-1)
        out = torch.zeros_like(hidden)
        for e in range(weights.shape[-1]):
            gu = mlp.experts.gate_up_proj[e]
            g_o = hidden @ gu[: self.mlp.dim].t()
            u_o = hidden @ gu[self.mlp.dim :].t()
            mid = F.silu(g_o) * u_o
            out = out + weights[..., e : e + 1] * (mid @ mlp.experts.down_proj[e].t())
        se = mlp.shared_expert
        dense = se.down_proj(F.silu(se.gate_proj(hidden)) * se.up_proj(hidden))
        out = out + torch.sigmoid(mlp.shared_expert_gate(hidden)) * dense
        return hidden + out


class _MiniMoE(nn.Module):
    def __init__(self, vocab: int = 16, dim: int = 8, n_exp: int = 3) -> None:
        super().__init__()
        torch.manual_seed(3)
        self.emb = nn.Embedding(vocab, dim)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_MiniLayer(dim, n_exp)])
        self.head = nn.Linear(dim, vocab)

    def forward(self, input_ids, use_cache: bool = False, **kwargs):
        from types import SimpleNamespace

        h = self.emb(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.head(h))


def _reference_distill_step(model, cal_ids, tea_idx, tea_logp) -> None:
    import torch.nn.functional as F

    from sml.surgery.qwen4_compact import unwrap_qwen4_layers

    layers = unwrap_qwen4_layers(model)
    for p in model.parameters():
        p.requires_grad_(False)
    router_p, dense_p, expert_p = [], [], []
    for _i, layer in enumerate(layers):
        mlp = layer.mlp
        if isinstance(getattr(mlp.gate, "weight", None), nn.Parameter):
            mlp.gate.weight.requires_grad_(True)
            router_p.append(mlp.gate.weight)
        shared = getattr(mlp, "shared_expert", None)
        for name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(shared, name, None) if shared is not None else None
            if isinstance(mod, nn.Linear):
                mod.weight.requires_grad_(True)
                dense_p.append(mod.weight)
        sgate = getattr(mlp, "shared_expert_gate", None)
        if isinstance(sgate, nn.Linear):
            sgate.weight.requires_grad_(True)
            dense_p.append(sgate.weight)
        if isinstance(getattr(mlp.experts, "down_proj", None), nn.Parameter):
            mlp.experts.down_proj.requires_grad_(True)
            expert_p.append(mlp.experts.down_proj)
    groups = [
        {"params": p, "lr": lr}
        for p, lr in ((router_p, 8e-5), (dense_p, 2e-5), (expert_p, 1e-5))
        if p
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1, eta_min=2e-6)
    trainable = [p for group in groups for p in group["params"]]

    @torch.no_grad()
    def holdout() -> float:
        model.eval()
        vals = []
        n = int(cal_ids.shape[0])
        for j in range(n - min(8, n), n):
            batch = cal_ids[j : j + 1]
            logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            logp = F.log_softmax(logits, dim=-1)
            ti = tea_idx[j : j + 1].long()
            tl = tea_logp[j : j + 1].float()
            vals.append(float((tl.exp() * (tl - torch.gather(logp, 2, ti))).sum(-1).mean()))
        return sum(vals) / max(1, len(vals))

    best = holdout()
    state = [p.detach().cpu().clone() for p in trainable]
    train_n = (
        max(1, int(cal_ids.shape[0]) - 8) if int(cal_ids.shape[0]) > 8 else int(cal_ids.shape[0])
    )
    model.train()
    torch.manual_seed(42)
    perm = torch.randperm(train_n)
    opt.zero_grad(set_to_none=True)
    for cursor in range(2):
        j = int(perm[cursor].item())
        batch = cal_ids[j : j + 1]
        logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
        logp = F.log_softmax(logits, dim=-1)
        ti = tea_idx[j : j + 1].long()
        tl = tea_logp[j : j + 1].float()
        kl = (tl.exp() * (tl - torch.gather(logp, 2, ti))).sum(-1).mean()
        (kl / 2).backward()
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    opt.step()
    sched.step()
    current = holdout()
    if current < best:
        best = current
        state = [p.detach().cpu().clone() for p in trainable]
    with torch.no_grad():
        for param, saved in zip(trainable, state, strict=True):
            param.data.copy_(saved.to(device=param.device, dtype=param.dtype))
    for param in trainable:
        param.requires_grad_(False)
    model.eval()


def test_distill_batched_grad_accum_matches_sequential() -> None:
    from sml.surgery.qwen4_compact import distill_qwen4_kl_subspace_safe

    cal_ids = torch.tensor(
        [[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7, 8], [4, 5, 6, 7, 8, 9]],
        dtype=torch.long,
    )
    torch.manual_seed(5)
    tea_idx = torch.arange(16, dtype=torch.long).view(1, 1, 16).expand(4, 5, 16).clone()
    tea_logp = torch.log_softmax(torch.randn(4, 5, 16), dim=-1)

    model_batched = _MiniMoE()
    model_reference = _MiniMoE()
    model_reference.load_state_dict(model_batched.state_dict())

    torch.manual_seed(42)
    before, best = distill_qwen4_kl_subspace_safe(
        model_batched,
        cal_ids,
        tea_idx,
        tea_logp,
        {},
        steps=1,
        grad_accum=2,
    )
    _reference_distill_step(model_reference, cal_ids, tea_idx, tea_logp)

    assert math.isfinite(before) and math.isfinite(best)
    for (name, p_batched), (_, p_ref) in zip(
        model_batched.named_parameters(),
        model_reference.named_parameters(),
        strict=True,
    ):
        assert torch.allclose(p_batched, p_ref, atol=1e-6), f"mismatch in {name}"


def test_distill_cross_device_cpu_profile_on_accelerator() -> None:
    from sml.surgery.qwen4_compact import distill_qwen4_kl_subspace_safe

    accel = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else (
            torch.device("mps")
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            else torch.device("cpu")
        )
    )
    cal_ids = torch.tensor(
        [[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7, 8], [4, 5, 6, 7, 8, 9]],
        dtype=torch.long,
        device="cpu",
    )
    tea_idx = (
        torch.arange(16, dtype=torch.int32, device="cpu").view(1, 1, 16).expand(4, 5, 16).clone()
    )
    tea_logp = torch.log_softmax(torch.randn(4, 5, 16, device="cpu"), dim=-1).to(torch.float16)
    basis = {0: torch.eye(2, 8, device="cpu")}

    model = _MiniMoE().to(accel)
    before, best = distill_qwen4_kl_subspace_safe(
        model,
        cal_ids,
        tea_idx,
        tea_logp,
        basis,
        steps=2,
        grad_accum=2,
    )
    assert math.isfinite(before) and math.isfinite(best)
