"""Unit tests for the H23 atom-resolved soft-column Lancet (MR-1).

Covers the pure column-gated projection math, sign-invariant target
orientation, self-calibrating soft-column gates, bit-for-bit ally protection,
column-moment persistence, and the MoE key/routing helpers added for the
Tenet v3.1 atom-column Lancet.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sml.surgery.subspace import (
    NON_WEIGHT_SAFETENSORS,
    RENORM_COL_GUARD,
    _extract_topk_routing,
    _is_moe_layer_indicator_key,
    _pullback_latent_dirs_and_target,
    apply_moe_lancet_recipe_streaming,
    calibrate_streaming_moe_basis_from_activations,
    compute_signed_target_direction,
    compute_soft_column_gates,
    load_column_moments,
    project_and_snap_subspace_column_gated,
    project_out_subspace_column_gated,
    project_out_subspace_norm_preserving,
    save_column_moments,
)


def _weight(d_out: int = 32, d_in: int = 64, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(d_out, d_in, generator=gen)


def _basis(d_out: int = 32, rank: int = 3, seed: int = 1) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    q = torch.linalg.qr(torch.randn(d_out, rank, generator=gen))[0]
    return [q[:, i].contiguous() for i in range(rank)]


# ---------------------------------------------------------------------------
# (a) Column-norm nullspace annihilation + renorm guard
# ---------------------------------------------------------------------------


def test_constant_and_safetensor_exclusions() -> None:
    assert RENORM_COL_GUARD == 0.25
    assert "column_moments.safetensors" in NON_WEIGHT_SAFETENSORS
    assert "lancet_basis.safetensors" in NON_WEIGHT_SAFETENSORS


def test_column_projection_annihilates_subspace() -> None:
    weight = _weight()
    basis = _basis()
    u_mat = torch.stack(basis, dim=0)

    col_out = project_out_subspace_column_gated(weight, basis, column_scales=None, scale=1.0)
    row_out = project_out_subspace_norm_preserving(weight, basis, scale=1.0)

    col_leak = float((u_mat @ col_out.to(torch.float32)).norm().item())
    row_leak = float((u_mat @ row_out.to(torch.float32)).norm().item())

    assert col_leak < 1e-5
    assert row_leak > 1e-3
    assert col_leak < row_leak


def test_renorm_guard_caps_degenerate_columns() -> None:
    d_out, d_in = 16, 32
    weight = _weight(d_out, d_in, seed=7)
    basis = _basis(d_out, rank=2, seed=3)
    # Make one column lie almost entirely inside the projected subspace.
    weight[:, 0] = 5.0 * basis[0] + 1e-4 * torch.randn(d_out)

    out = project_out_subspace_column_gated(
        weight, basis, column_scales=None, preserve_col_norm=True, renorm_guard=RENORM_COL_GUARD
    )
    out_f = out.to(torch.float32)
    assert torch.isfinite(out_f).all()
    orig_norm = float(weight[:, 0].norm().item())
    new_norm = float(out_f[:, 0].norm().item())
    # The guard caps the rescale factor so the collapsed column cannot blow up.
    assert new_norm <= orig_norm + 1e-4
    # Untouched column keeps its magnitude (direction may change, norm is
    # preserved exactly when ``column_scales`` is None).
    assert abs(float(out_f[:, 1].norm().item()) - float(weight[:, 1].norm().item())) < 1e-5


# ---------------------------------------------------------------------------
# (b) Sign-invariant signed target direction
# ---------------------------------------------------------------------------


def test_signed_target_invariant_under_sign_flips_and_rotations() -> None:
    d_out, rank = 24, 3
    basis = _basis(d_out, rank=rank, seed=11)
    gen = torch.Generator().manual_seed(5)
    delta = torch.randn(d_out, generator=gen)

    base = compute_signed_target_direction(basis, delta)

    flipped = [(-b if i % 2 else b) for i, b in enumerate(basis)]
    flipped_dir = compute_signed_target_direction(flipped, delta)

    rot = torch.linalg.qr(torch.randn(rank, rank, generator=gen))[0]
    rotated = [sum(float(rot[i, j]) * basis[j] for j in range(rank)) for i in range(rank)]
    rotated_dir = compute_signed_target_direction(rotated, delta)

    assert torch.allclose(base, flipped_dir, atol=1e-6)
    assert torch.allclose(base, rotated_dir, atol=1e-6)
    assert abs(float(base.norm().item()) - 1.0) < 1e-4


def test_signed_target_zero_delta_falls_back_to_nonzero_u0() -> None:
    basis = _basis(20, rank=2, seed=13)
    zero = torch.zeros(20)
    fallback = compute_signed_target_direction(basis, zero)
    assert float(fallback.norm().item()) > 0.0

    flipped = [-basis[0], basis[1]]
    flipped_fallback = compute_signed_target_direction(flipped, zero)
    assert torch.allclose(fallback, flipped_fallback, atol=1e-6)

    empty = compute_signed_target_direction([], None)
    assert empty.numel() == 0


# ---------------------------------------------------------------------------
# (c) Soft-column gates
# ---------------------------------------------------------------------------


def test_soft_column_gates_freeze_anti_aligned_columns() -> None:
    d_out, d_in = 8, 16
    weight = torch.zeros(d_out, d_in)
    # signed target direction e_0 -> col_dot = row 0 of the weight.
    weight[0, :4] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    weight[0, 4:8] = torch.tensor([-1.0, -2.0, -3.0, -4.0])
    weight[0, 8:] = torch.linspace(-0.5, 0.5, 8)

    directions = [torch.eye(d_out)[0]]
    r_hat = torch.eye(d_out)[0]
    mean_target = torch.full((d_in,), 2.0)
    mean_anchor = torch.zeros(d_in)
    rms_anchor = torch.ones(d_in)

    gates = compute_soft_column_gates(
        weight,
        directions,
        mean_target=mean_target,
        mean_anchor=mean_anchor,
        rms_anchor=rms_anchor,
        signed_target_dir=r_hat,
    )
    scales = gates["column_scales"]
    lam = gates["lambda_load"]
    assert scales.shape == (d_in,)
    assert float(scales[4:8].abs().max().item()) == 0.0
    assert bool((lam[4:8] <= 0).all())
    # Positive-load columns get a tiered [s_floor, s_max] gate.
    assert bool((scales[:4] >= 0.35 - 1e-6).all())
    assert bool((scales[:4] <= 1.0 + 1e-6).all())
    assert gates["tau"] > 0.0
    assert 0.0 <= gates["ally_fraction"] <= 1.0


def test_soft_column_gates_explicit_tau_and_empty_basis() -> None:
    weight = _weight(8, 16, seed=21)
    mean_target = torch.ones(16)
    mean_anchor = torch.zeros(16)
    rms_anchor = torch.ones(16)
    directions = [torch.eye(8)[0]]
    gates = compute_soft_column_gates(
        weight,
        directions,
        mean_target=mean_target,
        mean_anchor=mean_anchor,
        rms_anchor=rms_anchor,
        tau=0.5,
    )
    assert gates["tau"] == 0.5

    empty = compute_soft_column_gates(
        weight,
        [],
        mean_target=mean_target,
        mean_anchor=mean_anchor,
        rms_anchor=rms_anchor,
    )
    assert float(empty["column_scales"].sum().item()) == 0.0
    assert empty["ally_fraction"] == 1.0


# ---------------------------------------------------------------------------
# (d) Bit-for-bit ally protection in bfloat16
# ---------------------------------------------------------------------------


def _ally_scales(d_in: int) -> torch.Tensor:
    scales = torch.ones(d_in)
    scales[1::2] = 0.0
    return scales


def test_column_gated_projection_preserves_allies_in_bf16() -> None:
    weight = _weight(32, 64, seed=31).to(torch.bfloat16)
    basis = _basis(32, seed=4)
    scales = _ally_scales(64)

    out = project_out_subspace_column_gated(weight, basis, column_scales=scales, max_block_cf=3.2)
    assert out.dtype == torch.bfloat16
    ally = weight[:, 1::2]
    drift = float((out[:, 1::2].float() - ally.float()).abs().max().item())
    assert drift == 0.0
    assert torch.equal(out[:, 1::2], ally)


def test_column_gated_snap_preserves_allies_in_bf16() -> None:
    weight = _weight(32, 64, seed=41).to(torch.bfloat16)
    basis = _basis(32, seed=9)
    scales = _ally_scales(64)

    out = project_and_snap_subspace_column_gated(
        weight, basis, column_scales=scales, num_iters=2, max_block_cf=3.2
    )
    assert out.dtype == torch.bfloat16
    ally = weight[:, 1::2]
    drift = float((out[:, 1::2].float() - ally.float()).abs().max().item())
    assert drift == 0.0
    assert torch.equal(out[:, 1::2], ally)


def test_column_gated_snap_rejects_unknown_mode() -> None:
    weight = _weight(8, 16)
    try:
        project_and_snap_subspace_column_gated(weight, [torch.eye(8)[0]], snap_mode="bogus")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unsupported snap_mode")


# ---------------------------------------------------------------------------
# (e) Column-moment persistence and MoE helpers
# ---------------------------------------------------------------------------


def test_column_moments_roundtrip(tmp_path) -> None:
    moments = {
        0: {
            "o_proj": {
                "mean_target": torch.randn(6),
                "mean_anchor": torch.randn(6),
                "rms_anchor": torch.rand(6).abs(),
            },
            "mlp_down_proj": {
                "mean_target": torch.randn(6),
                "mean_anchor": torch.randn(6),
                "rms_anchor": torch.rand(6).abs(),
            },
        },
        3: {
            "shared_down_proj": {
                "mean_target": torch.randn(6),
                "mean_anchor": torch.randn(6),
                "rms_anchor": torch.rand(6).abs(),
            }
        },
    }
    signed = {0: torch.randn(4), 3: torch.randn(4)}
    path = save_column_moments(tmp_path / "column_moments.safetensors", moments, signed)
    loaded_moments, loaded_signed = load_column_moments(path)

    assert set(loaded_moments) == {0, 3}
    assert set(loaded_signed) == {0, 3}
    assert set(loaded_moments[0]) == {"o_proj", "mlp_down_proj"}
    for idx, per_target in moments.items():
        for target_key, stats in per_target.items():
            for stat_name, tensor in stats.items():
                assert torch.allclose(
                    loaded_moments[idx][target_key][stat_name],
                    tensor.reshape(-1).to(torch.float32),
                    atol=1e-6,
                )
    assert torch.allclose(loaded_signed[0], signed[0], atol=1e-6)


def test_pullback_latent_dirs_and_target() -> None:
    basis = _basis(8, rank=2, seed=15)
    gen = torch.Generator().manual_seed(17)
    w_up = torch.randn(8, 4, generator=gen)
    signed = torch.eye(8)[0]

    pulled, pulled_target = _pullback_latent_dirs_and_target(w_up, basis, 4, signed)
    assert len(pulled) == 2
    for row in pulled:
        assert row.numel() == 4
        assert abs(float(row.norm().item()) - 1.0) < 1e-4
    assert pulled_target is not None
    assert pulled_target.numel() == 4
    assert abs(float(pulled_target.norm().item()) - 1.0) < 1e-4

    # No compression / None weight is a pass-through.
    same, same_target = _pullback_latent_dirs_and_target(None, basis, 4, signed)
    assert same is not None and len(same) == len(basis)
    assert torch.equal(same_target, signed)

    ident, ident_target = _pullback_latent_dirs_and_target(torch.eye(8), basis, 8, signed)
    assert torch.equal(ident[0], basis[0])
    assert torch.equal(ident_target, signed)


def test_extract_topk_routing_variants() -> None:
    gen = torch.Generator().manual_seed(23)
    logits = torch.randn(5, 6, generator=gen) * 5.0

    raw = _extract_topk_routing(logits, 2)
    assert raw is not None
    weights, indices = raw
    assert weights.shape == (5, 2)
    assert indices.shape == (5, 2)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(5), atol=1e-5)

    weights2 = torch.softmax(logits, dim=-1)[:, :2]
    indices2 = torch.topk(logits, 2, dim=-1).indices
    from_tuple = _extract_topk_routing((weights2, indices2), 2)
    assert from_tuple is not None
    assert torch.equal(from_tuple[1], indices2)

    three = _extract_topk_routing((logits, weights2, indices2), 2)
    assert three is not None
    assert torch.equal(three[1], indices2)

    assert _extract_topk_routing(torch.tensor(3.0), 2) is None


def test_is_moe_layer_indicator_key() -> None:
    assert _is_moe_layer_indicator_key("model.layers.0.mlp.gate.weight")
    assert _is_moe_layer_indicator_key("model.layers.0.mlp.gate.bias")
    assert _is_moe_layer_indicator_key("model.layers.0.mlp.experts.2.down_proj.weight")
    assert _is_moe_layer_indicator_key("model.layers.0.mlp.shared_expert.down_proj.weight")
    assert _is_moe_layer_indicator_key("model.layers.0.mlp.routed_expert_up_proj.weight")
    assert not _is_moe_layer_indicator_key("model.layers.0.self_attn.o_proj.weight")
    assert not _is_moe_layer_indicator_key("model.layers.0.mlp.down_proj.weight")


class _FakeTokenizer:
    """Minimal tokenizer stand-in: the calibrated prompts are irrelevant here."""

    pad_token_id = 0

    def __call__(self, _text: str, **kwargs: object) -> dict[str, object]:
        if kwargs.get("return_tensors") == "pt":
            ids = torch.arange(1, 9, dtype=torch.long).reshape(1, -1)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        raw = list(range(1, 9))
        return {"input_ids": raw, "attention_mask": [1] * len(raw)}


class _FakeAutoTokenizer:
    @staticmethod
    def from_pretrained(*_args: object, **_kwargs: object) -> _FakeTokenizer:
        return _FakeTokenizer()


def _load_foundry_module():
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_tenet_v3_foundry.py"
    spec = importlib.util.spec_from_file_location("run_tenet_v3_foundry_under_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pass2_collects_non_empty_moments_on_dense_and_bf16_moe_gate(tmp_path, monkeypatch):
    """Pass 2 must register dense column moments and gate them in, and
    ``--keep-going-on-gate-fail`` must exit 0 when only the Fight Card failed."""
    transformers = pytest.importorskip("transformers")
    qwen_cls = getattr(transformers, "Qwen2ForCausalLM", None)
    qwen_cfg_cls = getattr(transformers, "Qwen2Config", None)
    if qwen_cls is None or qwen_cfg_cls is None:
        pytest.skip("Qwen2ForCausalLM unavailable")

    torch.manual_seed(0)
    cfg = qwen_cfg_cls(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    model = qwen_cls(cfg).to(torch.bfloat16)
    ckpt = tmp_path / "ckpt"
    model.save_pretrained(ckpt)

    # Calibration only needs input ids and a loaded model; avoid requiring the
    # real tokenizer bundle and the sentencepiece/protobuf stack that
    # transformers pulls in while resolving a slow tokenizer.
    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(*_args: object, **_kwargs: object) -> object:
            return cfg

    class _FakeAutoModelForCausalLM:
        @staticmethod
        def from_pretrained(*_args: object, **_kwargs: object) -> object:
            return model

    # Swap in a minimal ``transformers`` module for the calibration call. This
    # bypasses the real Auto* lazy import path entirely, which would otherwise
    # pull in the slow-tokenizer / sentencepiece / protobuf stack merely to
    # resolve ``AutoTokenizer`` even though a fake tokenizer is supplied.
    import sys
    import types

    # Import the probe prompt module up front so the shim below cannot be
    # consulted while resolving ``sml.surgery.probes`` from inside the callee.
    import sml.surgery.probes  # noqa: F401

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoConfig = _FakeAutoConfig
    fake_transformers.AutoModelForCausalLM = _FakeAutoModelForCausalLM
    fake_transformers.AutoModelForImageTextToText = _FakeAutoModelForCausalLM
    fake_transformers.AutoTokenizer = _FakeAutoTokenizer

    moments_path = tmp_path / "column_moments.safetensors"
    with monkeypatch.context() as _m:
        _m.setitem(sys.modules, "transformers", fake_transformers)
        layer_bases, expert_profiles, meta = calibrate_streaming_moe_basis_from_activations(
            ckpt,
            [0, 1],
            anchor_texts=["alpha anchor", "beta anchor"],
            target_pairs=[("gamma target", "delta target")],
            pool_mode="all",
            collect_column_moments=True,
            moments_out_path=moments_path,
        )

    column_moments = meta["column_moments"]
    dense = column_moments[0]["mlp_down_proj"]
    assert dense["mean_target"].numel() > 0
    assert dense["mean_anchor"].numel() > 0
    assert moments_path.is_file()

    loaded_moments, loaded_signed = load_column_moments(moments_path)
    assert loaded_moments and loaded_moments[0]["mlp_down_proj"]["mean_target"].numel() > 0
    assert all(
        tensor.numel() > 0
        for layer in loaded_moments.values()
        for stats in layer.values()
        for tensor in stats.values()
    )

    out_dir = tmp_path / "surgery_out"
    result = apply_moe_lancet_recipe_streaming(
        ckpt,
        out_dir,
        layer_bases,
        expert_profiles,
        scale=1.0,
        column_gating=True,
        column_moments=column_moments,
        signed_target_dirs=meta["signed_target_dirs"],
    )
    assert (out_dir / "model.safetensors").is_file()
    assert int(result.get("total_gated_columns", 0)) > 0

    # ---- (b) exit code with only a Fight Card Gate failure ----
    foundry = _load_foundry_module()
    foundry_spec = {
        "tier": "tiny",
        "base_model": "tiny-qwen",
        "naive_model": None,
        "think_end_token": "</think>",
        "hypothesis_stack": ["H21"],
        "looped": False,
        "has_drafter": False,
        "hot_vram_expert_ids": set(),
        "column_gating": False,
        "drafter_type": None,
    }
    monkeypatch.setattr(foundry, "_resolve_foundry_spec", lambda _model_id: dict(foundry_spec))
    monkeypatch.setattr(
        foundry,
        "_resolve_model_dir",
        lambda _model_id, model_dir=None, **_kwargs: Path(model_dir) if model_dir else None,
    )
    monkeypatch.setattr(
        foundry,
        "_run_surgery_isolated",
        lambda *_args, **_kwargs: ({"h21_verified": True}, {}),
    )
    monkeypatch.setattr(
        foundry,
        "_write_strata_toml",
        lambda path, *_args, **_kwargs: Path(path).write_text("", encoding="utf-8"),
    )
    monkeypatch.setattr(
        foundry,
        "_run_fight_card_gate",
        lambda *_args, **_kwargs: {"gate_passed": False, "status": "failed"},
    )
    monkeypatch.setattr(foundry, "_run_open_evals", lambda *_args, **_kwargs: {"passed": True})
    monkeypatch.setattr(foundry, "_upload_to_hf", lambda *_args, **_kwargs: {"uploaded": True})
    monkeypatch.setattr(
        foundry, "_cleanup_local_cache", lambda *_args, **_kwargs: {"cleaned": True}
    )

    rc = foundry.main(
        [
            "--model-id",
            "tiny-tenet",
            "--model-dir",
            str(ckpt),
            "--materialized-dir",
            str(tmp_path / "materialized"),
            "--output-dir",
            str(tmp_path / "releases"),
            "--release-id",
            "tiny-tenet-release",
            "--run-fight-card-gate",
            "--force-upload-on-gate-fail",
            "--run-open-evals",
            "--no-sanity-gate",
            "--keep-going-on-gate-fail",
        ]
    )
    assert rc == 0
    summary = (tmp_path / "releases" / "tiny-tenet-release" / "foundry_summary.json").read_text()
    assert '"status": "error"' in summary
    assert '"gate_passed": false' in summary

    from sml.surgery.subspace import _apply_column_gated_to_weight

    w_test = torch.randn(8, 16)
    u_test = [torch.nn.functional.normalize(torch.randn(8), dim=0)]
    out_fb, ally_fb, gated_fb, _ = _apply_column_gated_to_weight(
        w_test,
        u_test,
        base_scale=1.0,
        s_floor=0.45,
        s_max=1.0,
        fallback_scale=0.5,
        moment_dict={
            "mean_target": torch.ones(16),
            "mean_anchor": torch.zeros(0),
            "rms_anchor": torch.zeros(0),
        },
        signed_target_dir=u_test[0],
        quant_snap=False,
        quant_snap_iters=0,
        max_block16_crest_factor=None,
    )
    assert out_fb.shape == (8, 16) and ally_fb == 0 and gated_fb == 0
    out_z, ally_z, gated_z, _ = _apply_column_gated_to_weight(
        w_test,
        u_test,
        base_scale=1.0,
        s_floor=0.45,
        s_max=1.0,
        fallback_scale=0.5,
        moment_dict={
            "mean_target": torch.ones(16),
            "mean_anchor": torch.zeros(16),
            "rms_anchor": torch.zeros(16),
        },
        signed_target_dir=u_test[0],
        quant_snap=False,
        quant_snap_iters=0,
        max_block16_crest_factor=None,
    )
    assert out_z.shape == (8, 16) and gated_z == 16 and ally_z >= 0
