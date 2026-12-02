#!/usr/bin/env python3
"""Stage-2 Subspace-Safe 2D LoRA DPO + PEFT/GGUF export CLI runner.

Loads the Stage-1 Lancet basis, trains a subspace-safe 2D LoRA with DPO on
the Tenet-Agentic-Coder preference pairs, saves a PEFT bundle, verifies the
reloaded adapter's orthogonality against the basis, optionally fuses the
Stage-1 PEFT bundle, and exports a llama.cpp GGUF adapter.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

EX_OK = 0
EX_CONFIG = 78

DEFAULT_OUT_DIR = "results/pro_bundles/default"
DEFAULT_GGUF_OUT_NAME = "tenet-agentic-coder-pro-f16.gguf"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_agentic_coder_foundry",
        description=(
            "Stage-2 subspace-safe 2D LoRA DPO training plus PEFT/GGUF "
            "adapter export for the agentic-coder Tenet foundry."
        ),
    )
    io_g = parser.add_argument_group("inputs / outputs")
    io_g.add_argument(
        "--tenet-model",
        required=True,
        help=(
            "Path or HF repo ID of the Stage-1 Tenet v3/v3.1 checkpoint "
            "containing lancet_basis.safetensors (or pass --basis-path)."
        ),
    )
    io_g.add_argument(
        "--base-model",
        default=None,
        help=(
            "Explicit base model path/HF ID written into adapter_config.json "
            "(default: inferred from the tenet model config)."
        ),
    )
    io_g.add_argument(
        "--basis-path",
        default=None,
        help="Directory or file holding lancet_basis.safetensors (default: --tenet-model).",
    )
    io_g.add_argument(
        "--dataset-dir",
        required=True,
        help="Directory with data/train-*.parquet (or JSONL) preference pairs.",
    )
    io_g.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    io_g.add_argument(
        "--stage1-peft-dir",
        default=None,
        help="Optional Stage-1 PEFT bundle dir; produces fused_base_peft/ when set.",
    )
    io_g.add_argument(
        "--base-gguf",
        default=None,
        help="Optional base .gguf (single file or first shard) for GGUF export.",
    )
    io_g.add_argument("--gguf-out-name", default=DEFAULT_GGUF_OUT_NAME)

    hp_g = parser.add_argument_group("hyperparameters")
    hp_g.add_argument("--rank", type=int, default=8)
    hp_g.add_argument("--alpha", type=float, default=8.0)
    hp_g.add_argument("--lr", type=float, default=5e-5)
    hp_g.add_argument("--beta", type=float, default=0.10)
    hp_g.add_argument("--nll-weight", type=float, default=0.05)
    hp_g.add_argument("--epochs", type=int, default=1)
    hp_g.add_argument("--batch-size", type=int, default=2)
    hp_g.add_argument("--grad-accum-steps", type=int, default=4)
    hp_g.add_argument("--max-seq-len", type=int, default=4096)
    hp_g.add_argument(
        "--balance-strata",
        action="store_true",
        help="Balance train rows 1:1:1 across strata (sub-stratified by artifact kind).",
    )
    hp_g.add_argument("--limit", type=int, default=None, help="Cap train rows.")
    hp_g.add_argument("--eval-limit", type=int, default=None, help="Cap eval rows.")
    hp_g.add_argument("--seed", type=int, default=42)

    gate_g = parser.add_argument_group("sanity gate")
    gate_g.add_argument(
        "--sanity-gate",
        action="store_true",
        help="Exit with EX_CONFIG (78) when the gate fails.",
    )
    gate_g.add_argument(
        "--min-reward-acc",
        type=float,
        default=0.78,
        help="Minimum eval reward accuracy when --sanity-gate is set.",
    )
    return parser


def _infer_row_artifact_kind(row: dict[str, Any]) -> str:
    explicit = row.get("artifact_type")
    if isinstance(explicit, str) and explicit:
        return explicit
    chosen = str(row.get("chosen_text") or "")
    if "<tool_call>" in chosen:
        return "mcp_tool_call"
    if "<<<<<<< SEARCH" in chosen or "\n@@ -" in chosen or chosen.startswith("@@ -"):
        return "search_replace_diff"
    return "none"


def balance_strata_rows(rows: list[dict[str, Any]], *, seed: int = 42) -> list[dict[str, Any]]:
    """Balance preference rows 1:1:1 across strata while sub-stratifying artifact kinds."""
    if not rows:
        return []
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_stratum[str(row.get("stratum") or "default")].append(row)
    if len(by_stratum) <= 1:
        return list(rows)

    rng = random.Random(seed)
    counts = sorted(len(group) for group in by_stratum.values())
    target = max(1, counts[len(counts) // 2])

    balanced: list[dict[str, Any]] = []
    for stratum in sorted(by_stratum):
        sub_buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in by_stratum[stratum]:
            key = (_infer_row_artifact_kind(row), str(row.get("lang") or "en"))
            sub_buckets[key].append(row)
        ordered_keys = sorted(sub_buckets)
        for key in ordered_keys:
            rng.shuffle(sub_buckets[key])
        interleaved: list[dict[str, Any]] = []
        max_bucket = max(len(sub_buckets[k]) for k in ordered_keys)
        for idx in range(max_bucket):
            for key in ordered_keys:
                bucket = sub_buckets[key]
                if idx < len(bucket):
                    interleaved.append(bucket[idx])
        if len(interleaved) >= target:
            balanced.extend(interleaved[:target])
        else:
            balanced.extend(interleaved)
            for idx in range(target - len(interleaved)):
                balanced.append(interleaved[idx % len(interleaved)])

    rng.shuffle(balanced)
    return balanced


def _load_split_rows(
    dataset_dir: Path, split: str, limit: int | None = None
) -> list[dict[str, Any]]:
    """Load ``data/{split}-*.parquet`` (pyarrow) or ``{split}.jsonl`` rows."""
    data_dir = dataset_dir / "data"

    # Parquet first.
    if data_dir.is_dir():
        parquet_files = sorted(data_dir.glob(f"{split}-*.parquet"))
        if parquet_files:
            import pyarrow.parquet as pq

            rows: list[dict[str, Any]] = []
            for pf in parquet_files:
                table = pq.read_table(str(pf))
                rows.extend(table.to_pylist())
                if limit is not None and len(rows) >= limit:
                    break
            return rows[:limit] if limit is not None else rows

    jsonl = dataset_dir / f"{split}.jsonl"
    if not jsonl.exists():
        jsonl = data_dir / f"{split}.jsonl" if data_dir.is_dir() else jsonl
    if jsonl.exists():
        rows = []
        with jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
        return rows

    raise FileNotFoundError(
        f"No {split} split found under {dataset_dir} "
        f"(looked for data/{split}-*.parquet and {split}.jsonl)"
    )


def _infer_base_model(tenet_model: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(tenet_model, trust_remote_code=True)
    for attr in ("_name_or_path", "name_or_path"):
        val = getattr(cfg, attr, None)
        if isinstance(val, str) and val:
            return val
    return tenet_model


def _load_model_and_tokenizer(tenet_model: str):
    import torch
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    tokenizer = AutoTokenizer.from_pretrained(tenet_model, trust_remote_code=True)
    config = AutoConfig.from_pretrained(tenet_model, trust_remote_code=True)

    is_vlm = getattr(config, "vision_config", None) is not None
    kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
    }
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    if is_vlm:
        model = AutoModelForImageTextToText.from_pretrained(tenet_model, **kwargs)
        return model, tokenizer, config

    try:
        model = AutoModelForCausalLM.from_pretrained(tenet_model, **kwargs)
    except Exception:
        model = AutoModelForImageTextToText.from_pretrained(tenet_model, **kwargs)
    return model, tokenizer, config


def run_stage2_dpo_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Run the full Stage-2 pipeline; returns a summary dict."""
    import torch
    from safetensors.torch import load_file

    from sml.adaptation.dpo import (
        DPOConfig,
        fuse_stage1_and_stage2_peft_bundles,
        load_lancet_basis_tensors,
        save_agentic_peft_bundle,
        train_subspace_safe_dpo_lora,
    )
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

    dataset_dir = Path(args.dataset_dir)
    if getattr(args, "balance_strata", False):
        raw_train_rows = _load_split_rows(dataset_dir, "train", None)
        train_rows = balance_strata_rows(raw_train_rows, seed=args.seed)
        if args.limit is not None:
            train_rows = train_rows[: args.limit]
    else:
        train_rows = _load_split_rows(dataset_dir, "train", args.limit)
    try:
        eval_rows = _load_split_rows(dataset_dir, "eval", args.eval_limit)
    except FileNotFoundError:
        try:
            eval_rows = _load_split_rows(dataset_dir, "validation", args.eval_limit)
        except FileNotFoundError:
            eval_rows = []

    dpo_config = DPOConfig(
        rank=args.rank,
        alpha=args.alpha,
        lr=args.lr,
        beta=args.beta,
        nll_weight=args.nll_weight,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )

    result = train_subspace_safe_dpo_lora(
        model,
        tokenizer,
        train_rows,
        basis_per_layer,
        eval_rows=eval_rows,
        config=dpo_config,
        num_hidden_layers=num_hidden_layers,
        d_model=d_model,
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

    # Verify orthogonality of the reloaded adapter against the basis.
    reloaded = load_file(str(addon_dir / "adapter_model.safetensors"))
    reloaded_max_releakage = 0.0
    with torch.no_grad():
        for key, tensor in reloaded.items():
            if not key.endswith(".lora_B.weight"):
                continue
            norm_mod = key[: -len(".lora_B.weight")]
            if norm_mod.startswith("base_model.model."):
                norm_mod = norm_mod[len("base_model.model.") :]
            split = strip_layer_prefix(f"{norm_mod}.weight")
            if split is None:
                continue
            layer_idx, _suffix = split
            basis = basis_per_layer.get(layer_idx)
            if basis is None:
                continue
            q, _ = torch.linalg.qr(basis.t().contiguous().float())
            leak = float((q.t() @ tensor.float()).norm())
            reloaded_max_releakage = max(reloaded_max_releakage, leak)

    summary: dict[str, Any] = {
        "dpo_result": result,
        "bundle": bundle_info,
        "reloaded_max_releakage": reloaded_max_releakage,
        "orthogonality_ok": reloaded_max_releakage < 1e-5,
        "num_train_rows": len(train_rows),
        "num_eval_rows": len(eval_rows),
        "config": {
            **{k: v for k, v in asdict(dpo_config).items()},
            "tenet_model": args.tenet_model,
            "base_model": base_model,
            "basis_path": str(basis_path),
            "dataset_dir": str(dataset_dir),
        },
    }

    if args.stage1_peft_dir:
        fused_dir = out_dir / "fused_base_peft"
        summary["fused"] = fuse_stage1_and_stage2_peft_bundles(
            args.stage1_peft_dir, addon_dir, fused_dir
        )

    gguf_out = out_dir / args.gguf_out_name
    summary["gguf"] = export_peft_lora_to_gguf(
        addon_dir,
        config_dict,
        gguf_out,
        base_gguf_path=args.base_gguf,
        out_dtype="f16",
    )

    (out_dir / "dpo_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.basis_path and not args.tenet_model:
        parser.error("--tenet-model is required unless --basis-path is given")

    summary = run_stage2_dpo_pipeline(args)

    print(
        json.dumps(
            {
                "out_dir": str(Path(args.out_dir)),
                "final_loss": summary["dpo_result"]["final_loss"],
                "train_reward_accuracy": summary["dpo_result"]["train_reward_accuracy"],
                "eval_reward_accuracy": summary["dpo_result"]["eval_reward_accuracy"],
                "max_basis_releakage": summary["dpo_result"]["max_basis_releakage"],
                "reloaded_max_releakage": summary["reloaded_max_releakage"],
            },
            indent=2,
        )
    )

    if args.sanity_gate:
        eval_rows_exist = summary["num_eval_rows"] > 0
        if not summary["orthogonality_ok"]:
            print(
                f"sanity gate FAILED: reloaded max basis re-leakage "
                f"{summary['reloaded_max_releakage']:.3e} >= 1e-5",
                file=sys.stderr,
            )
            return EX_CONFIG
        if eval_rows_exist and summary["dpo_result"]["eval_reward_accuracy"] < args.min_reward_acc:
            print(
                "sanity gate FAILED: eval reward accuracy "
                f"{summary['dpo_result']['eval_reward_accuracy']:.4f} < "
                f"{args.min_reward_acc:.4f}",
                file=sys.stderr,
            )
            return EX_CONFIG

    return EX_OK


if __name__ == "__main__":
    sys.exit(main())
