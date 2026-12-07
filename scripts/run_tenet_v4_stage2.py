#!/usr/bin/env python3
"""Tenet v4 Stage-2 Subspace-Orthogonal 2D LoRA (DPO warm-start + RLVR GRPO) runner.

Loads Stage-1 H23 ``lancet_basis.safetensors`` ($U_{\\text{rem}}$), optionally
runs Stage-2a Subspace-Safe DPO warm-start (`Preference-25K` + `SecOps-10K`),
runs Stage-2b Subspace-Orthogonal RLVR GRPO (`Tenet-Incident-SQL-RLVR-10K`),
verifies reloaded PEFT orthogonality (`< 1e-5` releakage), optionally fuses
Stage-1 PEFT adapters, and exports a native llama.cpp `.gguf` LoRA adapter.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EX_OK = 0
EX_CONFIG = 78

DEFAULT_OUT_DIR = "results/tenet_v4_stage2/default"
DEFAULT_GGUF_OUT_NAME = "tenet-v4-stage2-f16.gguf"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_tenet_v4_stage2",
        description=(
            "Tenet v4 Stage-2 Subspace-Orthogonal 2D LoRA DPO + RLVR GRPO "
            "trainer and PEFT/GGUF adapter exporter."
        ),
    )
    io_g = parser.add_argument_group("inputs / outputs")
    io_g.add_argument("--tenet-model", required=True, help="Stage-1 Tenet checkpoint dir or HF ID")
    io_g.add_argument("--base-model", default=None, help="Explicit upstream base model ID")
    io_g.add_argument(
        "--basis-path",
        default=None,
        help="Path or dir containing lancet_basis.safetensors (default: --tenet-model)",
    )
    io_g.add_argument(
        "--rlvr-dataset-dir",
        default=None,
        help=(
            "Directory with RLVR Parquet/JSONL splits (Incident-SQL or SecGym). "
            "Optional when --rlvr-task secgym synthesizes deterministic episodes."
        ),
    )
    io_g.add_argument(
        "--rlvr-task",
        choices=("auto", "incident_sql", "secgym"),
        default="auto",
        help="RLVR verifier mode (auto dispatches per-row task_type; secgym forces SecGym v0.1)",
    )
    io_g.add_argument(
        "--secgym-train-count",
        type=int,
        default=64,
        help="In-memory SecGym v0.1 train episode count when --rlvr-dataset-dir is omitted",
    )
    io_g.add_argument(
        "--include-mlp-gate-up",
        action="store_true",
        help=(
            "Expand Stage-2 2D LoRA targets to full SwiGLU triad (gate_proj + up_proj + "
            "down_proj) without altering d_ff."
        ),
    )
    io_g.add_argument(
        "--secgym-eval-count",
        type=int,
        default=16,
        help="In-memory SecGym v0.1 eval episode count when --rlvr-dataset-dir is omitted",
    )
    io_g.add_argument(
        "--dpo-dataset-dir",
        default=None,
        help="Optional Stage-2a DPO preference dataset dir for warm-start before RLVR",
    )
    io_g.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    io_g.add_argument("--stage1-peft-dir", default=None)
    io_g.add_argument("--base-gguf", default=None)
    io_g.add_argument("--gguf-out-name", default=DEFAULT_GGUF_OUT_NAME)

    hp_g = parser.add_argument_group("hyperparameters")
    hp_g.add_argument("--rank", type=int, default=8)
    hp_g.add_argument("--alpha", type=float, default=8.0)
    hp_g.add_argument("--lr", type=float, default=2e-5)
    hp_g.add_argument("--dpo-lr", type=float, default=5e-5)
    hp_g.add_argument("--dpo-beta", type=float, default=0.10)
    hp_g.add_argument("--group-size", type=int, default=4)
    hp_g.add_argument("--ppo-epochs", type=int, default=1)
    hp_g.add_argument("--clip-eps", type=float, default=0.20)
    hp_g.add_argument("--clip-eps-high", type=float, default=0.28)
    hp_g.add_argument("--normalize-adv-std", action="store_true")
    hp_g.add_argument("--secgym-safe-ratio", type=float, default=0.25)
    hp_g.add_argument(
        "--soup-alpha",
        type=float,
        default=0.75,
        help="RLVR weight in Stage-2a/2b Subspace-Safe LoRA Soup; 1.0 disables interpolation",
    )
    hp_g.add_argument("--beta-kl", type=float, default=0.04)
    hp_g.add_argument("--epochs", type=int, default=1)
    hp_g.add_argument("--dpo-epochs", type=int, default=1)
    hp_g.add_argument("--dpo-batch-size", type=int, default=2)
    hp_g.add_argument("--dpo-nll-weight", type=float, default=0.05)
    hp_g.add_argument("--grad-accum-steps", type=int, default=2)
    hp_g.add_argument("--max-seq-len", type=int, default=4096)
    hp_g.add_argument("--max-new-tokens", type=int, default=512)
    hp_g.add_argument("--temperature", type=float, default=0.70)
    hp_g.add_argument("--max-cot-words", type=int, default=256)
    hp_g.add_argument("--limit", type=int, default=None)
    hp_g.add_argument("--eval-limit", type=int, default=64)
    hp_g.add_argument("--dpo-limit", type=int, default=None)
    hp_g.add_argument("--seed", type=int, default=42)
    return parser


def _load_optional_eval_rows(dataset_dir: Path, limit: int | None) -> list[dict[str, Any]]:
    from scripts.run_agentic_coder_foundry import _load_split_rows

    for split_name in ("eval", "validation", "test"):
        try:
            return _load_split_rows(dataset_dir, split_name, limit)
        except FileNotFoundError:
            continue
    return []


def run_stage2_v4_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute optional Stage-2a DPO warm-start + Stage-2b RLVR GRPO + PEFT/GGUF export."""
    import torch
    from safetensors.torch import load_file
    from scripts.run_agentic_coder_foundry import (
        _infer_base_model,
        _load_model_and_tokenizer,
        _load_split_rows,
    )

    from sml.adaptation.dpo import (
        DPOConfig,
        fuse_stage1_and_stage2_peft_bundles,
        load_lancet_basis_tensors,
        save_agentic_peft_bundle,
        train_subspace_safe_dpo_lora,
    )
    from sml.adaptation.rlvr import (
        RLVRConfig,
        interpolate_subspace_safe_lora_soup,
        score_incident_rlvr_completion,
        score_rlvr_completion,
        snapshot_lora_ab_state,
        train_subspace_safe_rlvr_lora,
    )
    from sml.adaptation.secgym import generate_secgym_episodes, score_secgym_rlvr_completion
    from sml.hub.validator import resolve_text_config, strip_layer_prefix
    from sml.surgery.gguf_lora import export_peft_lora_to_gguf

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    basis_path = args.basis_path or args.tenet_model
    basis_per_layer = load_lancet_basis_tensors(basis_path)
    if not basis_per_layer:
        raise ValueError(f"no layer_N basis tensors loaded from {basis_path}")

    model, tokenizer, config = _load_model_and_tokenizer(args.tenet_model)
    config_dict = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    text_cfg = resolve_text_config(config_dict)
    num_hidden_layers = int(text_cfg.get("num_hidden_layers") or 0)
    d_model = int(text_cfg.get("hidden_size") or 0)

    dpo_result: dict[str, Any] | None = None
    dpo_snapshot: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
    if args.dpo_dataset_dir:
        dpo_dir = Path(args.dpo_dataset_dir)
        dpo_train = _load_split_rows(dpo_dir, "train", args.dpo_limit)
        dpo_eval = _load_optional_eval_rows(dpo_dir, args.eval_limit)
        dpo_cfg = DPOConfig(
            rank=args.rank,
            alpha=args.alpha,
            lr=args.dpo_lr,
            beta=args.dpo_beta,
            epochs=args.dpo_epochs,
            batch_size=args.dpo_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            max_seq_len=args.max_seq_len,
            seed=args.seed,
            nll_weight=args.dpo_nll_weight,
            include_mlp_gate_up=bool(getattr(args, "include_mlp_gate_up", False)),
        )
        dpo_result = train_subspace_safe_dpo_lora(
            model,
            tokenizer,
            dpo_train,
            basis_per_layer,
            eval_rows=dpo_eval,
            config=dpo_cfg,
            num_hidden_layers=num_hidden_layers,
            d_model=d_model,
        )
        dpo_snapshot = snapshot_lora_ab_state(model)

    if args.rlvr_dataset_dir:
        rlvr_dir = Path(args.rlvr_dataset_dir)
        rlvr_train = _load_split_rows(rlvr_dir, "train", args.limit)
        rlvr_eval = _load_optional_eval_rows(rlvr_dir, args.eval_limit)
    elif args.rlvr_task == "secgym":
        train_n = args.limit if args.limit is not None else args.secgym_train_count
        eval_n = args.eval_limit if args.eval_limit is not None else args.secgym_eval_count
        rlvr_train = generate_secgym_episodes(
            split="train",
            count=train_n,
            base_seed=args.seed,
            safe_twin_ratio=args.secgym_safe_ratio,
        )
        rlvr_eval = generate_secgym_episodes(
            split="eval", count=eval_n, base_seed=args.seed, safe_twin_ratio=args.secgym_safe_ratio
        )
    else:
        raise ValueError("--rlvr-dataset-dir is required unless --rlvr-task secgym is selected")

    if args.rlvr_task == "secgym":
        reward_fn = lambda r, c: score_secgym_rlvr_completion(  # noqa: E731
            r,
            c,
            require_think=bool(r.get("require_think", True)),
            max_cot_words=args.max_cot_words,
            shaped_reward=True,
        )
    elif args.rlvr_task == "incident_sql":
        reward_fn = lambda r, c: score_incident_rlvr_completion(  # noqa: E731
            r, c, require_think=bool(r.get("require_think", True)), max_cot_words=args.max_cot_words
        )
    else:
        reward_fn = lambda r, c: score_rlvr_completion(  # noqa: E731
            r, c, require_think=bool(r.get("require_think", True)), max_cot_words=args.max_cot_words
        )

    rlvr_cfg = RLVRConfig(
        rank=args.rank,
        alpha=args.alpha,
        lr=args.lr,
        group_size=args.group_size,
        ppo_epochs=args.ppo_epochs,
        clip_eps=args.clip_eps,
        clip_eps_high=args.clip_eps_high,
        normalize_adv_std=args.normalize_adv_std,
        beta_kl=args.beta_kl,
        epochs=args.epochs,
        grad_accum_steps=args.grad_accum_steps,
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        max_cot_words=args.max_cot_words,
        seed=args.seed,
        include_mlp_gate_up=bool(getattr(args, "include_mlp_gate_up", False)),
    )
    rlvr_result = train_subspace_safe_rlvr_lora(
        model,
        tokenizer,
        rlvr_train,
        basis_per_layer,
        eval_rows=rlvr_eval,
        config=rlvr_cfg,
        reward_fn=reward_fn,
        num_hidden_layers=num_hidden_layers,
        d_model=d_model,
    )

    soup_report: dict[str, Any] | None = None
    if dpo_snapshot is not None and 0.0 <= args.soup_alpha < 1.0:
        soup_report = interpolate_subspace_safe_lora_soup(
            model, dpo_snapshot, basis_per_layer, soup_alpha=args.soup_alpha
        )

    base_model = _infer_base_model(args.tenet_model, args.base_model)
    addon_dir = out_dir / "addon_peft"
    bundle_info = save_agentic_peft_bundle(
        model,
        addon_dir,
        base_model=base_model,
        rank=args.rank,
        alpha=args.alpha,
    )

    reloaded = load_file(str(addon_dir / "adapter_model.safetensors"))
    reloaded_max_releakage = 0.0
    with torch.no_grad():
        for key, tensor in reloaded.items():
            if not key.endswith(".lora_B.weight"):
                continue
            norm_mod = key[: -len(".lora_B.weight")].removeprefix("base_model.model.")
            split = strip_layer_prefix(f"{norm_mod}.weight")
            if split is None:
                continue
            layer_idx, _suffix = split
            basis = basis_per_layer.get(layer_idx)
            if basis is None:
                continue
            # Gate/up LoRA B tensors are (d_ff, rank); the basis lives in
            # d_model space, so only residual writers (d_ff == d_model) can be
            # projected onto q without a dimension mismatch.
            if tensor.shape[0] != basis.shape[1]:
                continue
            q, _ = torch.linalg.qr(basis.t().contiguous().float())
            leak = float((q.t() @ tensor.float()).norm())
            reloaded_max_releakage = max(reloaded_max_releakage, leak)

    if reloaded_max_releakage >= 1e-5:
        raise ValueError(
            "Subspace orthogonality gate failed: "
            f"reloaded_max_releakage={reloaded_max_releakage:.3e} >= 1e-5"
        )

    summary: dict[str, Any] = {
        "dpo_result": dpo_result,
        "dpo_nll_weight": float(args.dpo_nll_weight),
        "rlvr_result": rlvr_result,
        "lora_soup": soup_report,
        "bundle": bundle_info,
        "reloaded_max_releakage": reloaded_max_releakage,
        "orthogonality_ok": reloaded_max_releakage < 1e-5,
        "num_rlvr_train_rows": len(rlvr_train),
        "num_rlvr_eval_rows": len(rlvr_eval),
        "config": {
            **asdict(rlvr_cfg),
            "tenet_model": args.tenet_model,
            "base_model": base_model,
            "basis_path": str(basis_path),
            "rlvr_dataset_dir": (str(args.rlvr_dataset_dir) if args.rlvr_dataset_dir else None),
            "dpo_dataset_dir": str(args.dpo_dataset_dir) if args.dpo_dataset_dir else None,
        },
    }

    if args.stage1_peft_dir:
        summary["fused"] = fuse_stage1_and_stage2_peft_bundles(
            args.stage1_peft_dir, addon_dir, out_dir / "fused_base_peft"
        )

    gguf_out = out_dir / args.gguf_out_name
    summary["gguf"] = export_peft_lora_to_gguf(
        addon_dir,
        config_dict,
        gguf_out,
        base_gguf_path=args.base_gguf,
        out_dtype="f16",
    )

    (out_dir / "stage2_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_stage2_v4_pipeline(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EX_CONFIG
    return EX_OK


if __name__ == "__main__":
    sys.exit(main())
