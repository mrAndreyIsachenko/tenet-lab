"""Command-line entry point for Tenet subspace surgery."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from sml.surgery.quantization import build_tensor_type_args
from sml.surgery.runner import TenetConfigError, run_tenet_surgery


def _build_print_gguf_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tenet print-gguf-args")
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--target-quant", default="Q4_K_M")
    parser.add_argument("--moe", action="store_true")
    return parser


def _build_main_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tenet",
        description="Run Tenet subspace surgery on a dense or MoE checkpoint.",
    )
    parser.add_argument("model_id_or_path", help="HF repo id or local checkpoint directory")
    parser.add_argument("--output-dir", default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preset", default=None)
    group.add_argument("--config", default=None)
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--column-gating", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--push-to-hub", default=None)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``tenet`` argument parser (subcommand-aware)."""
    if sys.argv[1:2] == ["print-gguf-args"]:
        return _build_print_gguf_parser()
    return _build_main_parser()


def _run_print_gguf_args(argv: Sequence[str]) -> int:
    args = _build_print_gguf_parser().parse_args(list(argv))
    recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    is_moe = bool(args.moe or recipe.get("is_moe"))
    tensor_args = build_tensor_type_args(recipe, args.target_quant, is_moe=is_moe)
    for arg in tensor_args:
        print(arg)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry: ``tenet <model> ...`` or ``tenet print-gguf-args ...``."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "print-gguf-args":
        return _run_print_gguf_args(args_list[1:])

    args = _build_main_parser().parse_args(args_list)
    try:
        result = run_tenet_surgery(
            args.model_id_or_path,
            output_dir=args.output_dir,
            preset=args.preset if args.config is None else None,
            config_path=args.config,
            scale=args.scale,
            column_gating=args.column_gating,
            load_in_4bit=args.load_in_4bit,
            trust_remote_code=args.trust_remote_code,
            push_to_hub=args.push_to_hub,
            public=args.public,
        )
    except TenetConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return exc.exit_code
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"Tenet surgery complete: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
