"""Command-line entry point for Tenet subspace surgery."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rich.console import Console

from sml.sator_square import (
    SATOR_ECOSYSTEM,
    _resolve_version,
    play_sator_square,
    should_animate_tty,
)

EX_CONFIG = 78


def _build_lint_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tenet lint",
        description="Deterministically lint a JSONL SFT/DPO dataset (zero-torch CPU gate).",
    )
    parser.add_argument("path", help="Path to JSONL dataset file")
    parser.add_argument("--require-think", action="store_true")
    parser.add_argument("--artifact-type", default="none")
    parser.add_argument("--max-cot-words", type=int, default=None)
    parser.add_argument(
        "--fail-below",
        type=float,
        default=None,
        help="Exit non-zero (code 1) if clean row rate r_clean < threshold (0.0..1.0)",
    )
    parser.add_argument("--json", action="store_true")
    return parser


def _build_print_gguf_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tenet print-gguf-args")
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--target-quant", default="Q4_K_M")
    parser.add_argument("--moe", action="store_true")
    return parser


def _build_quant_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tenet quant",
        description=(
            "Build or execute CKA-GGUF (--tensor-type) & Strata-MLX (quant_predicate) quantization."
        ),
    )
    parser.add_argument(
        "path_or_recipe",
        help="Checkpoint directory, cka_quant_recipe.json, or strata.toml",
    )
    parser.add_argument("--backend", choices=("gguf", "mlx"), default="gguf")
    parser.add_argument("--target-quant", default="Q4_K_M", help="Target GGUF quant (e.g. Q4_K_M)")
    parser.add_argument("--bits", type=int, choices=(4, 6, 8), default=4, help="Default MLX bits")
    parser.add_argument("--group-size", type=int, default=64, help="MLX quantization group size")
    parser.add_argument(
        "--input-gguf", default=None, help="Source F16/BF16 GGUF path for --backend gguf"
    )
    parser.add_argument("--output", "-o", default=None, help="Output GGUF file or MLX directory")
    parser.add_argument("--imatrix", default=None, help="Optional llama.cpp imatrix file")
    parser.add_argument(
        "--ple-split",
        action="store_true",
        help=("Split quantized Qwen4 GGUF into 00001 (GPU MoE) + 00002 (CPU PLE) shards"),
    )
    parser.add_argument(
        "--sanitize-imatrix",
        action="store_true",
        help="Strip incompatible 1D conv1d imatrix descriptors (llama.cpp #34062)",
    )
    parser.add_argument(
        "--loop-safe",
        action="store_true",
        help="Protect recurrent loop_*/ssm_alpha/ssm_beta gates (Q8_0) and GDP projections (Q5_K)",
    )
    parser.add_argument("--quantize-bin", default="llama-quantize", help="llama-quantize binary")
    parser.add_argument("--moe", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--vlm", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--export-manifest",
        default=None,
        help="Write declarative Strata-MLX quant_predicate JSON manifest to this path",
    )
    parser.add_argument(
        "--raw-args",
        action="store_true",
        help="Print newline-delimited --tensor-type flags only (GGUF mode)",
    )
    parser.add_argument("--execute", action="store_true", help="Execute quantization immediately")
    parser.add_argument(
        "--modelfile",
        action="store_true",
        help="Write an Ollama Modelfile next to the quantized output",
    )
    parser.add_argument("--ollama", default=None, help="Create a local Ollama model with this tag")
    parser.add_argument(
        "--terse",
        action="store_true",
        help="Include concise anti-slop SYSTEM prompt in the Ollama Modelfile",
    )
    parser.add_argument(
        "--ctx-size", type=int, default=16384, help="Context window for the Modelfile"
    )
    parser.add_argument("--json", action="store_true")
    return parser


def _build_llama_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tenet llama-args",
        description="Compute Strata hybrid VRAM/RAM --override-tensor args for llama.cpp / MLX.",
    )
    parser.add_argument(
        "model_or_path",
        nargs="?",
        default=None,
        help="Model slug, release dir, strata.toml, or .gguf file",
    )
    parser.add_argument("--strata", default=None, help="Explicit path to strata.toml")
    parser.add_argument("--gguf", default=None, help="Explicit path to .gguf model file")
    parser.add_argument("--lora", default=None, help="Optional .gguf LoRA adapter path")
    parser.add_argument("--vram", type=float, default=None, help="VRAM / unified memory in GiB")
    parser.add_argument(
        "--ram",
        "--ram-gib",
        dest="ram",
        type=float,
        default=None,
        help="Total host system RAM in GiB (default: auto-detect)",
    )
    parser.add_argument("--ctx-size", type=int, default=None, help="Context window size")
    parser.add_argument("--quant", default="Q4_K_M", help="Target GGUF quantization (e.g. Q4_K_M)")
    parser.add_argument("--kv-quant", choices=("auto", "f16", "q8_0", "q4_0"), default="auto")
    parser.add_argument(
        "--ple-quant",
        default="auto",
        help="PLE/Engram shard precision (e.g. auto, BF16, Q8_0, IQ4_NL)",
    )
    parser.add_argument(
        "--moe-cache",
        choices=("auto", "dynamic", "strata", "off"),
        default="auto",
        help="MoE expert VRAM cache policy (--moe-cache-mib)",
    )
    parser.add_argument(
        "--binary",
        choices=("llama-server", "llama-cli", "ik_llama", "raw-args"),
        default="llama-server",
    )
    parser.add_argument(
        "--backend", choices=("auto", "cuda", "metal", "vulkan", "mlx"), default="auto"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--concurrency",
        "--slots",
        dest="concurrency",
        type=int,
        default=1,
        help="Parallel request/agent slots (-np N --kv-unified in llama-server; default: 1)",
    )
    parser.add_argument(
        "--agent",
        choices=("none", "opencode", "claude-code", "cline"),
        default="none",
        help=(
            "Tune llama-server flags (--jinja, safe MTP, unified KV slots) for local coding agents"
        ),
    )
    parser.add_argument(
        "--mtp",
        choices=("auto", "off", "safe", "on"),
        default="auto",
        help=(
            "NextN MTP speculative decoding mode: auto (detect draft head), off, "
            "safe (depth 1, avoiding llama.cpp #33673 CUDA crash), on (depth 3)"
        ),
    )
    parser.add_argument(
        "--draft-max",
        "--spec-draft-n-max",
        dest="draft_max",
        type=int,
        default=None,
        help="Optional explicit speculative/MTP draft depth (--spec-draft-n-max)",
    )
    parser.add_argument("--json", action="store_true")
    return parser


_MAIN_EPILOG = """\
subcommands:
  fit          Zero-download VRAM & MoE expert sizer (no weights downloaded)
  compact      Stream-prune MoE experts; optional CKA-GGUF & Ollama Modelfile
  build        Declarative 3-stage model compiler (compact -> surgery -> verify)
  advisory     Sync 90-day PVR GHSA receipts into SSOT citation manifests
  quant        CKA-GGUF (--tensor-type) & Strata-MLX quantization
  llama-args   Auto-VRAM Strata hybrid VRAM/RAM offload flags
  audit        Zero-torch 6-language AST security scanner & offline SecGym verifier
  inspect      Zero-PyTorch GGUF/Ollama X-ray & <5 ms in-place template repair
  doctor       Diagnose the local tenet environment
  upgrade      Check for and install a newer tenet release
  completions  Emit shell completion scripts (bash/zsh/fish)
  lint         Deterministic JSONL SFT/DPO dataset lint
  about        Print the Weights, Agents & Metal sator square

examples:
  tenet fit Qwen/Qwen3.6-35B-A3B --vram 12
  tenet compact Qwen/Qwen3.6-35B-A3B --fit-vram 12 --output-dir ./compact-16b
  tenet compact Qwen/Qwen3.6-35B-A3B --fit-vram 12 --ollama tenet-qwen36
  tenet llama-args ./model.gguf
"""


def _build_main_parser() -> argparse.ArgumentParser:
    parser = _build_main_parser_inner()
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = _MAIN_EPILOG
    return parser


def _build_main_parser_inner() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tenet",
        description="Run Tenet subspace surgery on a dense or MoE checkpoint.",
    )
    parser.add_argument(
        "model_id_or_path",
        nargs="?",
        default=None,
        help="HF repo id or local checkpoint directory (optional when --reproduce is set)",
    )
    parser.add_argument(
        "--reproduce",
        default=None,
        help="Reproduce a surgical build from a tenet_report.json (tenet.inspector.v1) manifest",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Pinned git commit SHA or branch revision on Hugging Face Hub",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run zero-weight-download hardware, disk, and topology preflight check",
    )
    parser.add_argument("--output-dir", default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preset", default=None)
    group.add_argument("--config", default=None)
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--column-gating", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--fused-kernel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use fused Kernel Hub / Metal / Triton 3D-MoE projection kernel when eligible "
            "(default: enabled)"
        ),
    )
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--push-to-hub", default=None)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--json", action="store_true")

    export_group = parser.add_mutually_exclusive_group()
    export_group.add_argument("--export-mode", choices=("full", "lora", "both"), default=None)
    export_group.add_argument("--export-lora", action="store_true")
    parser.add_argument("--lora-dir", default=None)
    parser.add_argument("--lora-hub-id", default=None)

    lora_format_group = parser.add_mutually_exclusive_group()
    lora_format_group.add_argument(
        "--lora-format", choices=("peft", "vllm", "2d-only", "gguf"), default=None
    )
    lora_format_group.add_argument("--lora-2d-only", action="store_true")

    parser.add_argument("--prompts", default=None)
    parser.add_argument("--append-prompts", action="store_true")
    parser.add_argument("--anchor-prompts", default=None)
    parser.add_argument("--pareto", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--yes", "-y", action="store_true")
    parser.add_argument("--non-interactive", action="store_true")
    parser.add_argument("--no-banner", action="store_true", help="Skip TTY Sator square intro")
    parser.add_argument("--report-html", default=None)
    parser.add_argument("--calib-batch-size", type=int, default=None)
    parser.add_argument(
        "--version",
        "-V",
        action="version",
        version=f"tenet-lab {_resolve_version()}",
    )
    return parser


def _build_about_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tenet about",
        description=(
            "Display the symmetric 5x5 Sator square (RETEM · EDERE · TENET · EREME · METER)."
        ),
    )
    parser.add_argument("--tool", default="tenet", help="Active tool row/col to highlight")
    parser.add_argument("--no-animate", action="store_true", help="Render static frame immediately")
    parser.add_argument("--json", action="store_true")
    return parser


def build_parser() -> argparse.ArgumentParser:
    if sys.argv[1:2] == ["fit"]:
        from sml.surgery.fit_planner import build_fit_parser

        return build_fit_parser()
    """Build the top-level ``tenet`` argument parser (subcommand-aware)."""
    if sys.argv[1:2] == ["audit"]:
        from sml.audit_cli import build_audit_parser

        return build_audit_parser()
    if sys.argv[1:2] == ["compact"]:
        from sml.surgery.compact import build_compact_parser

        return build_compact_parser()
    if sys.argv[1:2] == ["build"]:
        from sml.build_cli import build_build_parser

        return build_build_parser()
    if sys.argv[1:2] == ["lint"]:
        return _build_lint_parser()
    if sys.argv[1:2] == ["quant"]:
        return _build_quant_parser()
    if sys.argv[1:2] == ["print-gguf-args"]:
        return _build_print_gguf_parser()
    if sys.argv[1:2] == ["llama-args"]:
        return _build_llama_args_parser()
    if sys.argv[1:2] in (["about"], ["square"]):
        return _build_about_parser()
    if sys.argv[1:2] == ["inspect"]:
        from sml.inspect_cli import build_inspect_parser

        return build_inspect_parser()
    if sys.argv[1:2] == ["doctor"]:
        from sml.doctor_cli import build_doctor_parser

        return build_doctor_parser()
    if sys.argv[1:2] == ["upgrade"]:
        from sml.doctor_cli import build_upgrade_parser

        return build_upgrade_parser()
    if sys.argv[1:2] == ["completions"]:
        from sml.doctor_cli import build_completions_parser

        return build_completions_parser()
    return _build_main_parser()


def _run_lint(argv: Sequence[str]) -> int:
    from sml.data.contrastive_gate import lint_dataset_jsonl

    args = _build_lint_parser().parse_args(list(argv))
    try:
        report = lint_dataset_jsonl(
            Path(args.path),
            require_think=args.require_think,
            artifact_type=args.artifact_type,
            max_cot_words=args.max_cot_words,
        )
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EX_CONFIG

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        pct = report["r_clean"] * 100.0
        print(
            f"rows={report['row_count']}  clean={report['clean_count']} ({pct:.1f}%)  "
            f"cot_p50={report['cot_words_p50']}  cot_p95={report['cot_words_p95']}  "
            f"sha256={report['dataset_sha256'][:16]}"
        )
        if report["defect_counts"]:
            defects_str = ", ".join(f"{k}={v}" for k, v in report["defect_counts"].items())
            print(f"defects: {defects_str}")

    if args.fail_below is not None and float(report["r_clean"]) < float(args.fail_below):
        return 1
    return 0


def _run_about(argv: Sequence[str]) -> int:
    args = _build_about_parser().parse_args(list(argv))
    if args.json:
        payload = {
            "brand": "Weights, Agents & Metal",
            "version": _resolve_version(),
            "square": [
                {
                    "index": e.index,
                    "word": e.word,
                    "package": e.package,
                    "binary": e.binary,
                    "summary": e.summary,
                }
                for e in SATOR_ECOSYSTEM
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0
    console = Console()
    animate = False if args.no_animate else None
    play_sator_square(console, tool=args.tool, compact=False, animate=animate)
    return 0


def _run_print_gguf_args(argv: Sequence[str]) -> int:
    from sml.quant_cli import build_tensor_type_args

    args = _build_print_gguf_parser().parse_args(list(argv))
    recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    is_moe = bool(args.moe or recipe.get("is_moe"))
    tensor_args = build_tensor_type_args(recipe, args.target_quant, is_moe=is_moe)
    for arg in tensor_args:
        print(arg)
    return 0


def _run_quant(argv: Sequence[str]) -> int:
    from sml.quant_cli import (
        build_mlx_quant_manifest,
        build_quant_plan,
        execute_quant_plan,
        resolve_quant_bundle,
    )

    args = _build_quant_parser().parse_args(list(argv))
    ple_split_info: dict[str, Any] | None = None
    imatrix_removed: int | None = None
    try:
        plan = build_quant_plan(
            args.path_or_recipe,
            backend=args.backend,
            target_quant=args.target_quant,
            bits=args.bits,
            group_size=args.group_size,
            input_gguf=args.input_gguf,
            output_path=args.output,
            imatrix_path=args.imatrix,
            moe_override=args.moe,
            vlm_override=args.vlm,
            quantize_bin=args.quantize_bin,
            loop_safe=bool(getattr(args, "loop_safe", False)),
        )
        if args.export_manifest is not None:
            manifest_payload = plan.mlx_manifest
            if manifest_payload is None:
                bundle = resolve_quant_bundle(args.path_or_recipe)
                manifest_payload = build_mlx_quant_manifest(
                    bundle["cka_recipe"],
                    bundle["strata_config"],
                    default_bits=args.bits,
                    group_size=args.group_size,
                    is_moe=plan.is_moe,
                    is_vlm=plan.is_vlm,
                )
            out_manifest = Path(args.export_manifest).expanduser()
            out_manifest.parent.mkdir(parents=True, exist_ok=True)
            out_manifest.write_text(
                json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        if args.execute:
            if args.backend == "gguf" and args.imatrix and args.sanitize_imatrix:
                from sml.surgery.gguf_ple_split import sanitize_imatrix_gguf

                imatrix_removed = sanitize_imatrix_gguf(args.imatrix)
            execute_quant_plan(plan)
            if args.backend == "gguf" and args.ple_split:
                from sml.surgery.gguf_ple_split import split_gguf_ple_engram

                out_gguf = Path(plan.output_path)
                out_prefix = out_gguf.with_suffix("")
                ple_split_info = split_gguf_ple_engram(out_gguf, out_prefix)
        mf_path = None
        if args.modelfile or args.ollama:
            from sml.surgery.ollama_export import run_ollama_create, write_ollama_modelfile

            mf_dir = Path(plan.output_path).expanduser().parent
            mf_path = write_ollama_modelfile(
                mf_dir / "Modelfile",
                plan.output_path,
                model_dir=Path(args.path_or_recipe).expanduser(),
                terse=args.terse,
                ctx_size=args.ctx_size,
            )
            if args.ollama and args.execute:
                run_ollama_create(args.ollama, mf_path)
    except (
        FileNotFoundError,
        ValueError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EX_CONFIG

    if args.json:
        payload = plan.to_dict()
        if mf_path is not None:
            payload["modelfile_path"] = str(mf_path)
            if args.ollama:
                payload["ollama_tag"] = args.ollama
        if ple_split_info is not None:
            payload["ple_split"] = ple_split_info
        if imatrix_removed is not None:
            payload["imatrix_sanitized_dropped"] = imatrix_removed
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    if args.raw_args:
        for tok in plan.tensor_type_args:
            print(tok)
        return 0
    print(plan.shell_command)
    return 0


def _run_llama_args(argv: Sequence[str]) -> int:
    from sml.surgery.llama_args import build_llama_offload_plan, render_llama_plan_table
    from sml.tui import make_progress_console

    args = _build_llama_args_parser().parse_args(list(argv))
    try:
        plan = build_llama_offload_plan(
            args.model_or_path,
            strata_path=args.strata,
            gguf_path=args.gguf,
            lora_path=args.lora,
            vram_gib=args.vram,
            ram_gib=args.ram,
            ctx_size=args.ctx_size,
            quant=args.quant,
            kv_quant=args.kv_quant,
            ple_quant=args.ple_quant,
            moe_cache=args.moe_cache,
            binary=args.binary,
            backend=args.backend,
            host=args.host,
            port=args.port,
            concurrency=args.concurrency,
            agent=args.agent,
            mtp=args.mtp,
            draft_max=args.draft_max,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EX_CONFIG
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2, sort_keys=True))
        return 0
    if args.binary == "raw-args":
        for tok in plan.server_argv[1:]:
            print(tok)
        return 0
    console = make_progress_console(json_output=False)
    render_llama_plan_table(plan, console)
    print(plan.shell_command)
    return 0


def _run_audit(argv: Sequence[str]) -> int:
    from sml.audit_cli import run_audit_cli

    return run_audit_cli(argv)


def _run_fit(argv: Sequence[str]) -> int:
    from sml.surgery.fit_planner import (
        build_fit_parser,
        plan_hardware_fit,
        render_fit_plan_table,
    )
    from sml.tui import make_progress_console

    args = build_fit_parser().parse_args(list(argv))
    try:
        plan = plan_hardware_fit(
            args.model_or_path,
            vram_gib=args.vram,
            backend=args.backend,
            quant=args.quant,
            ctx_size=args.ctx_size,
            kv_quant=args.kv_quant,
            concurrency=args.concurrency,
            revision=args.revision,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EX_CONFIG
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    render_fit_plan_table(plan, make_progress_console(json_output=False))
    return 0


def _run_compact(argv: Sequence[str]) -> int:
    import json
    from pathlib import Path

    from sml.surgery.compact import (
        build_compact_parser,
        compact_moe_checkpoint_streaming,
        plan_moe_compaction,
    )

    args = build_compact_parser().parse_args(list(argv))
    if getattr(args, "verify_ple", False) and args.target_experts is None and args.fit_vram is None:
        from sml.surgery.ple_verify import verify_ple_and_mtp_artifact

        try:
            v_res = verify_ple_and_mtp_artifact(args.model_dir)
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"tenet compact --verify-ple error: {exc}", file=sys.stderr)
            return 78
        if args.json:
            print(json.dumps(v_res, indent=2, sort_keys=True))
        else:
            status = "PASS" if v_res["passed"] else "FAIL"
            print(
                f"tenet compact --verify-ple: {status} target={v_res['target']} "
                f"ple_tensors={v_res['ple_tensor_count']} quants={v_res['ple_quants']} "
                f"mmap_ok={v_res['mmap_alignment_ok']} mtp_ok={v_res['mtp_expert_parity_ok']} "
                f"findings={v_res['findings']}"
            )
        return 0 if v_res["passed"] else 1
    verification_failed = False
    try:
        if args.target_experts is None and args.fit_vram is None:
            raise ValueError(
                "either --target-experts or --fit-vram (e.g. --fit-vram 12 or "
                "--fit-vram auto) is required"
            )
        fit_plan = None
        if args.fit_vram is not None:
            from sml.surgery.fit_planner import plan_hardware_fit

            vram_arg = (
                None if str(args.fit_vram).strip().lower() == "auto" else float(args.fit_vram)
            )
            fit_plan = plan_hardware_fit(
                args.model_dir,
                vram_gib=vram_arg,
                quant=args.quant,
                ctx_size=args.ctx_size,
                revision=args.revision,
            )
            if not fit_plan["is_moe"]:
                raise ValueError(
                    f"{fit_plan['model_label']} is dense (not MoE); "
                    "use 'tenet fit' or 'tenet quant'"
                )
            target_experts = (
                int(args.target_experts)
                if args.target_experts is not None
                else int(fit_plan["recommended_experts"])
            )
        else:
            target_experts = int(args.target_experts)
        if args.dry_run and fit_plan is None and not Path(args.model_dir).expanduser().exists():
            try:
                plan_moe_compaction(
                    args.model_dir, target_experts=target_experts, revision=args.revision
                )
            except FileNotFoundError:
                from sml.surgery.fit_planner import plan_hardware_fit

                fit_plan = plan_hardware_fit(
                    args.model_dir,
                    quant=args.quant,
                    ctx_size=args.ctx_size,
                    revision=args.revision,
                )
                payload = dict(fit_plan)
                payload["target_experts"] = target_experts
                if args.json:
                    print(json.dumps(payload, indent=2, sort_keys=True))
                else:
                    print(
                        f"tenet compact (dry-run fit): {fit_plan['num_experts']} -> "
                        f"{target_experts} experts ({fit_plan['params_after_b']:.2f}B / "
                        f"{fit_plan['params_before_b']:.2f}B params) for "
                        f"{fit_plan['vram_gib']:.2f} GiB VRAM"
                    )
                return 0
        if args.dry_run and fit_plan is not None and not Path(args.model_dir).expanduser().exists():
            if args.json:
                print(json.dumps(fit_plan, indent=2, sort_keys=True))
            else:
                print(
                    f"tenet compact (dry-run fit): {fit_plan['num_experts']} -> "
                    f"{target_experts} experts ({fit_plan['params_after_b']:.2f}B / "
                    f"{fit_plan['params_before_b']:.2f}B params) for "
                    f"{fit_plan['vram_gib']:.2f} GiB VRAM"
                )
            return 0
        profile = None
        if args.profile_json:
            profile = json.loads(Path(args.profile_json).expanduser().read_text(encoding="utf-8"))
        if args.dry_run:
            result = plan_moe_compaction(
                args.model_dir,
                target_experts=target_experts,
                diversity_penalty=args.diversity_penalty,
                activity_profile=profile,
                revision=args.revision,
            )
        else:
            if not args.output_dir:
                raise ValueError("--output-dir is required unless --dry-run is set")
            result = compact_moe_checkpoint_streaming(
                args.model_dir,
                args.output_dir,
                target_experts=target_experts,
                diversity_penalty=args.diversity_penalty,
                activity_profile=profile,
                revision=args.revision,
            )
        if fit_plan is not None:
            result["fit_plan"] = fit_plan
        if not args.dry_run:
            if args.imatrix and args.sanitize_imatrix:
                from sml.surgery.gguf_ple_split import sanitize_imatrix_gguf

                result["imatrix_sanitized_dropped"] = sanitize_imatrix_gguf(args.imatrix)
            if args.export_gguf is not None or args.ollama is not None:
                from sml.surgery.ollama_export import export_checkpoint_to_gguf_and_ollama

                eff_quant = args.quant if args.export_gguf in (None, "AUTO") else args.export_gguf
                result["ollama_export"] = export_checkpoint_to_gguf_and_ollama(
                    args.output_dir,
                    target_quant=eff_quant,
                    convert_script=args.convert_script,
                    quantize_bin=args.quantize_bin,
                    imatrix=args.imatrix,
                    ollama_tag=args.ollama,
                    terse=args.terse,
                    ctx_size=args.ctx_size,
                    execute=True,
                )
            elif args.modelfile:
                from sml.surgery.ollama_export import write_ollama_modelfile

                result["modelfile_path"] = str(
                    write_ollama_modelfile(
                        Path(args.output_dir) / "Modelfile",
                        Path(args.output_dir),
                        model_dir=args.output_dir,
                        terse=args.terse,
                        ctx_size=args.ctx_size,
                    )
                )
            if args.ple_split and "ollama_export" in result:
                from sml.surgery.gguf_ple_split import split_gguf_ple_engram

                export = result["ollama_export"]
                gguf_candidate = (
                    export.get("quantized_gguf")
                    or export.get("gguf_path")
                    or export.get("output_gguf")
                )
                if gguf_candidate and Path(gguf_candidate).is_file():
                    out_gguf = Path(gguf_candidate)
                    result["ple_split"] = split_gguf_ple_engram(out_gguf, out_gguf.with_suffix(""))
        if getattr(args, "verify_ple", False):
            from sml.surgery.ple_verify import verify_ple_and_mtp_artifact

            verify_target = None
            if "ollama_export" in result:
                export_info = result["ollama_export"]
                for key in ("quantized_gguf", "gguf_path", "output_gguf"):
                    value = export_info.get(key) if isinstance(export_info, dict) else None
                    if value and Path(str(value)).is_file():
                        verify_target = Path(str(value))
                        break
            if verify_target is None and isinstance(result.get("ple_split"), dict):
                split_info = result["ple_split"]
                for key in (
                    "backbone_gguf",
                    "engram_gguf",
                    "output_backbone",
                    "output_engram",
                    "backbone_path",
                    "engram_path",
                ):
                    value = split_info.get(key)
                    if value and Path(str(value)).is_file():
                        verify_target = Path(str(value))
                        break
                if verify_target is None:
                    for value in split_info.values():
                        if (
                            isinstance(value, str)
                            and value.endswith(".gguf")
                            and Path(value).is_file()
                        ):
                            verify_target = Path(value)
                            break
            if verify_target is None:
                if args.output_dir and Path(args.output_dir).exists():
                    verify_target = Path(args.output_dir)
                elif Path(args.model_dir).expanduser().exists():
                    verify_target = Path(args.model_dir).expanduser()
            if verify_target is not None:
                v_res = verify_ple_and_mtp_artifact(verify_target)
                result["ple_verification"] = v_res
                verification_failed = not v_res["passed"]
    except (
        FileNotFoundError,
        ValueError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"tenet compact error: {exc}", file=sys.stderr)
        return 78
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"tenet compact: {result['num_experts']} -> {result['target_experts']} "
            f"experts across {len(result['layers'])} MoE layers "
            f"({result['params_after'] / 1e9:.2f}B / {result['params_before'] / 1e9:.2f}B params)"
        )
    return 1 if verification_failed else 0


def _run_advisory(argv: Sequence[str]) -> int:
    from sml.advisory_cli import run_advisory_cli

    return run_advisory_cli(list(argv))


def _run_inspect(argv: Sequence[str]) -> int:
    from sml.inspect_cli import run_inspect_cli

    return run_inspect_cli(list(argv))


def _run_build(argv: Sequence[str]) -> int:
    from sml.build_cli import run_build_cli

    return run_build_cli(list(argv))


def _run_doctor(argv: Sequence[str]) -> int:
    from sml.doctor_cli import run_doctor_cli

    return run_doctor_cli(list(argv))


def _run_upgrade(argv: Sequence[str]) -> int:
    from sml.doctor_cli import run_upgrade_cli

    return run_upgrade_cli(list(argv))


def _run_completions(argv: Sequence[str]) -> int:
    from sml.doctor_cli import run_completions_cli

    return run_completions_cli(list(argv))


def _dispatch_main(args_list: list[str]) -> int:
    """Dispatch a ``tenet`` argv list to its subcommand implementation."""
    if not args_list:
        from sml.local_scan import run_local_scan_cli

        return run_local_scan_cli()
    if args_list[0] == "advisory":
        return _run_advisory(args_list[1:])
    if args_list[0] == "inspect":
        return _run_inspect(args_list[1:])
    if args_list[0] == "doctor":
        return _run_doctor(args_list[1:])
    if args_list[0] == "upgrade":
        return _run_upgrade(args_list[1:])
    if args_list[0] == "completions":
        return _run_completions(args_list[1:])
    if args_list[0] == "audit":
        return _run_audit(args_list[1:])
    if args_list[0] == "fit":
        return _run_fit(args_list[1:])
    if args_list[0] == "compact":
        return _run_compact(args_list[1:])
    if args_list[0] == "build":
        return _run_build(args_list[1:])
    if args_list[0] == "lint":
        return _run_lint(args_list[1:])
    if args_list[0] in ("about", "square"):
        return _run_about(args_list[1:])
    if args_list[0] == "quant":
        return _run_quant(args_list[1:])
    if args_list[0] == "print-gguf-args":
        return _run_print_gguf_args(args_list[1:])
    if args_list[0] == "llama-args":
        return _run_llama_args(args_list[1:])

    parser = _build_main_parser()
    args = parser.parse_args(args_list)
    if args.model_id_or_path is None and args.reproduce is None:
        parser.error("the following arguments are required: model_id_or_path (or --reproduce)")

    from sml.hub.report_schema import ReportValidationError, extract_reproduce_kwargs

    repro: dict[str, object] = {}
    if args.reproduce is not None:
        try:
            repro = extract_reproduce_kwargs(args.reproduce)
        except (OSError, ValueError, ReportValidationError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return EX_CONFIG

    try:
        from sml.surgery.runner import TenetConfigError, run_tenet_surgery
        from sml.tui import make_progress_console
    except ImportError as exc:
        print(
            f"Error: PyTorch/surgery dependencies unavailable ({exc}). "
            "Install with: pip install 'tenet-lab[gpu]'",
            file=sys.stderr,
        )
        return EX_CONFIG

    resolved_model = args.model_id_or_path or str(repro["model_id_or_path"])
    resolved_revision = args.revision if args.revision is not None else repro.get("revision")
    resolved_preset = (
        (args.preset if args.config is None else None)
        if (args.preset is not None or args.config is not None)
        else repro.get("preset")
    )
    resolved_scale = args.scale if args.scale is not None else repro.get("scale")
    resolved_cg = (
        args.column_gating if args.column_gating is not None else repro.get("column_gating")
    )
    resolved_export_mode = (
        args.export_mode
        if args.export_mode is not None
        else (None if args.export_lora else repro.get("export_mode"))
    )
    resolved_lora_format = (
        args.lora_format
        if args.lora_format is not None
        else (None if args.lora_2d_only else repro.get("lora_format"))
    )

    if not args.no_banner:
        banner_console = make_progress_console(json_output=args.json)
        if should_animate_tty(
            banner_console,
            json_output=args.json,
            non_interactive=args.non_interactive,
        ):
            play_sator_square(
                banner_console,
                tool="tenet",
                compact=True,
                animate=True,
                duration_sec=0.72,
            )
    try:
        result = run_tenet_surgery(
            resolved_model,
            output_dir=args.output_dir,
            preset=resolved_preset if args.config is None else None,
            config_path=args.config,
            scale=resolved_scale,
            selected_layers=repro.get("selected_layers"),
            column_gating=resolved_cg,
            use_fused_kernel=bool(args.fused_kernel),
            load_in_4bit=args.load_in_4bit,
            prompts_path=args.prompts,
            append_prompts=args.append_prompts,
            anchor_prompts_path=args.anchor_prompts,
            calib_batch_size=args.calib_batch_size,
            trust_remote_code=args.trust_remote_code,
            push_to_hub=args.push_to_hub,
            public=args.public,
            export_mode=resolved_export_mode,
            export_lora=args.export_lora,
            lora_dir=args.lora_dir,
            lora_hub_id=args.lora_hub_id,
            lora_format=resolved_lora_format,
            lora_2d_only=args.lora_2d_only,
            pareto=args.pareto,
            non_interactive=args.non_interactive,
            yes=args.yes,
            json_output=args.json,
            report_html=args.report_html,
            revision=resolved_revision,
            dry_run=args.dry_run,
        )
    except TenetConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return exc.exit_code
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    elif result.get("dry_run"):
        print(f"Preflight READY for {result['preflight']['base_model']} ({result['export_mode']}).")
    elif result.get("aborted"):
        print("Tenet surgery aborted (no files written).")
    elif result.get("export_mode") == "both":
        print(f"Tenet surgery complete: {result['output_dir']} (LoRA: {result['lora_output_dir']})")
    else:
        print(f"Tenet surgery complete: {result['output_dir']}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry for ``tenet``; dispatches, then optionally reports PyPI updates."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    rc = _dispatch_main(args_list)
    from sml.update_check import maybe_notify_pypi_update

    maybe_notify_pypi_update(args_list)
    return rc


if __name__ == "__main__":
    sys.exit(main())
