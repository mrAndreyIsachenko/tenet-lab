"""``tenet build`` — declarative 3-stage model compiler (zero torch at import)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

RECIPE_SCHEMA_VERSION = "tenet.recipe.v1"
BUILD_SCHEMA_VERSION = "tenet.build.v1"
EX_CONFIG = 78
STARTER_TEMPLATES = ("compact-moe", "terse-lora", "secgym-lora")
BUILD_KERNELS = ["tenet-lab/compact-moe", "tenet-lab/quant-snap-lancet"]

_TEMPLATES: dict[str, dict[str, Any]] = {
    "compact-moe": {
        "model": "Qwen/Qwen4-35B-A3B",
        "output_dir": "./compact-moe-out",
        "compact": {
            "enabled": True,
            "fit_vram_gib": 12.0,
            "quant": "Q4_K_M",
            "ctx_size": 16384,
            "verify_ple": True,
        },
        "surgery": {
            "enabled": True,
            "preset": "terse-think",
            "export_mode": "lora",
            "lora_format": "gguf",
        },
        "verify": {"provider_readiness": True, "paired_safe_gate": True, "max_cot_words": 120},
    },
    "terse-lora": {
        "model": "Qwen/Qwen3.5-4B",
        "output_dir": "./terse-lora-out",
        "compact": {"enabled": False},
        "surgery": {"enabled": True, "preset": "terse-think"},
        "verify": {"provider_readiness": True, "paired_safe_gate": True},
    },
    "secgym-lora": {
        "model": "Qwen/Qwen3.6-35B-A3B",
        "output_dir": "./secgym-lora-out",
        "compact": {"enabled": True, "fit_vram_gib": 12.0},
        "surgery": {"enabled": True, "preset": "terse-think"},
        "verify": {"provider_readiness": True, "paired_safe_gate": True},
    },
}
_COMPACT_DEFAULTS = {
    "enabled": False,
    "fit_vram_gib": None,
    "target_experts": None,
    "quant": "Q4_K_M",
    "ctx_size": 16384,
    "ple_split": False,
    "verify_ple": False,
}
_SURGERY_DEFAULTS = {
    "enabled": False,
    "preset": "terse-think",
    "config": None,
    "scale": 1.0,
    "column_gating": True,
    "load_in_4bit": False,
    "fused_kernel": True,
    "export_mode": "lora",
    "lora_format": "gguf",
    "pareto": False,
}
_VERIFY_DEFAULTS = {
    "provider_readiness": True,
    "paired_safe_gate": True,
    "eval_jsonl": None,
    "max_cot_words": 120,
    "min_clean_rate": 0.95,
    "fail_on_regression": True,
}


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return json.dumps(value) if isinstance(value, str) else str(value)


def render_starter_recipe(template: str = "compact-moe") -> str:
    """Return a clean self-documented TOML starter recipe."""
    if template not in _TEMPLATES:
        raise ValueError(f"unknown template {template!r}; use {STARTER_TEMPLATES}")
    spec = _TEMPLATES[template]
    lines = [
        f"# Tenet starter recipe ({template})",
        f"schema_version = {_toml_value(RECIPE_SCHEMA_VERSION)}",
        f"model = {_toml_value(spec['model'])}",
        f"output_dir = {_toml_value(spec['output_dir'])}",
    ]
    for section in ("compact", "surgery", "verify"):
        lines.append(f"\n[{section}]")
        lines += [f"{k} = {_toml_value(v)}" for k, v in spec[section].items()]
    return "\n".join(lines) + "\n"


def _as_dict(raw: Any, name: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"recipe section {name!r} must be a mapping")
    return raw


def load_build_recipe(
    path: str | Path,
    *,
    vram_override: float | None = None,
    output_dir_override: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Load and validate a TOML/YAML recipe; return ``(recipe, raw_text)``."""
    p = Path(path).expanduser()
    raw_text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()
    if suffix == ".toml":
        import tomllib

        raw: Any = tomllib.loads(raw_text)
    elif suffix in (".yml", ".yaml"):
        import yaml

        raw = yaml.safe_load(raw_text)
    else:
        raise ValueError(f"unsupported recipe extension {suffix!r}")
    if not isinstance(raw, dict):
        raise ValueError("recipe must be a mapping")
    model = raw.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("recipe 'model' must be a non-empty string")
    compact = {**_COMPACT_DEFAULTS, **_as_dict(raw.get("compact"), "compact")}
    surgery = {**_SURGERY_DEFAULTS, **_as_dict(raw.get("surgery"), "surgery")}
    verify = {**_VERIFY_DEFAULTS, **_as_dict(raw.get("verify"), "verify")}
    if compact["target_experts"] is not None:
        compact["target_experts"] = int(compact["target_experts"])
    if vram_override is not None:
        compact["fit_vram_gib"] = float(vram_override)
    elif compact["fit_vram_gib"] is not None:
        compact["fit_vram_gib"] = float(compact["fit_vram_gib"])
    for key in ("enabled", "ple_split", "verify_ple"):
        compact[key] = bool(compact[key])
    compact["ctx_size"] = int(compact["ctx_size"])
    compact["quant"] = str(compact["quant"])
    for key in ("enabled", "pareto", "load_in_4bit", "fused_kernel", "column_gating"):
        surgery[key] = bool(surgery[key])
    surgery["scale"] = float(surgery["scale"])
    for key in ("preset", "export_mode", "lora_format"):
        surgery[key] = str(surgery[key])
    surgery["config"] = str(surgery["config"]) if surgery["config"] is not None else None
    for key in ("provider_readiness", "paired_safe_gate", "fail_on_regression"):
        verify[key] = bool(verify[key])
    verify["max_cot_words"] = int(verify["max_cot_words"])
    verify["min_clean_rate"] = float(verify["min_clean_rate"])
    verify["eval_jsonl"] = str(verify["eval_jsonl"]) if verify["eval_jsonl"] else None
    if compact["enabled"] and compact["fit_vram_gib"] is None and compact["target_experts"] is None:
        raise ValueError("compact requires fit_vram_gib or target_experts")
    if not compact["enabled"] and not surgery["enabled"]:
        raise ValueError("recipe must enable compact or surgery")
    revision = raw.get("revision")
    recipe = {
        "schema_version": str(raw.get("schema_version", RECIPE_SCHEMA_VERSION)),
        "model": model.strip(),
        "revision": str(revision) if revision is not None else None,
        "output_dir": str(output_dir_override or raw.get("output_dir") or "./tenet-build-out"),
        "compact": compact,
        "surgery": surgery,
        "verify": verify,
    }
    return recipe, raw_text


def plan_build_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    """Compute a zero-weight-download dry-run build plan."""
    compact = dict(recipe["compact"])
    compact["plan"] = None
    if compact["enabled"]:
        target_experts = compact["target_experts"]
        if Path(recipe["model"]).expanduser().is_dir() and target_experts is not None:
            from sml.surgery.compact import plan_moe_compaction

            compact["plan"] = plan_moe_compaction(
                recipe["model"], target_experts=int(target_experts), revision=recipe["revision"]
            )
        else:
            from sml.surgery.fit_planner import plan_hardware_fit

            fit_plan = plan_hardware_fit(
                recipe["model"],
                vram_gib=compact["fit_vram_gib"],
                quant=compact["quant"],
                ctx_size=compact["ctx_size"],
                revision=recipe["revision"],
            )
            compact["plan"] = fit_plan
            target_experts = target_experts or fit_plan.get("recommended_experts")
        compact["target_experts"] = target_experts
    return {
        "schema_version": BUILD_SCHEMA_VERSION,
        "mode": "dry_run",
        "model": recipe["model"],
        "output_dir": recipe["output_dir"],
        "kernels": list(BUILD_KERNELS),
        "stages": {
            "compact": compact,
            "surgery": dict(recipe["surgery"]),
            "verify": dict(recipe["verify"]),
        },
    }


def _embed_recipe(path: Path, raw_text: str) -> None:
    block = f"## Reproducible Recipe (`tenet.toml`)\n\n```toml\n{raw_text.rstrip()}\n```\n"
    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if "## Reproducible Recipe (`tenet.toml`)" in existing:
            return
        text = existing.rstrip() + "\n\n" + block
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = f"# Tenet build output\n\n{block}"
    path.write_text(text, encoding="utf-8")


def _paired_safe_gate(verify: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    from sml.data.contrastive_gate import inspect_response_defects, lint_dataset_jsonl

    if verify.get("eval_jsonl"):
        lint = lint_dataset_jsonl(Path(verify["eval_jsonl"]), max_cot_words=verify["max_cot_words"])
        ok = float(lint["r_clean"]) >= float(verify["min_clean_rate"])
        return ok, {"mode": "eval_jsonl", "r_clean": lint["r_clean"], "ok": ok}
    clean = list(
        inspect_response_defects(
            "<think>Verify query parameterization and boundary guards.</think>\n"
            "SAFE: parameterized query binds user inputs via driver placeholders "
            "with strict schema validation and zero untrusted SQL interpolation.",
            require_think=True,
            max_cot_words=verify["max_cot_words"],
            artifact_type="none",
        )
    )
    unclosed = list(
        inspect_response_defects(
            "<think>unterminated reasoning loop",
            require_think=True,
            max_cot_words=verify["max_cot_words"],
            artifact_type="none",
        )
    )
    ok = not clean and bool(unclosed)
    return ok, {"mode": "contract", "clean_defects": clean, "unclosed_defects": unclosed, "ok": ok}


def execute_build_recipe(recipe: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Execute compact -> surgery -> verify and write manifest/README artifacts."""
    out_dir = Path(recipe["output_dir"]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    compact, surgery, verify = recipe["compact"], recipe["surgery"], recipe["verify"]
    compact_enabled = bool(compact["enabled"])
    stage1_dir = out_dir
    if surgery["enabled"] and surgery["export_mode"] != "lora":
        stage1_dir = out_dir / "compacted"
    compact_stage: dict[str, Any] = {"enabled": compact_enabled}
    if compact_enabled:
        target_experts = compact["target_experts"]
        if target_experts is None:
            from sml.surgery.fit_planner import plan_hardware_fit

            fit = plan_hardware_fit(
                recipe["model"],
                vram_gib=compact["fit_vram_gib"],
                quant=compact["quant"],
                ctx_size=compact["ctx_size"],
                revision=recipe["revision"],
            )
            target_experts = fit.get("recommended_experts")
        if target_experts is None:
            raise ValueError("could not resolve compact target_experts")
        from sml.surgery.compact import compact_moe_checkpoint_streaming

        report = compact_moe_checkpoint_streaming(
            recipe["model"],
            stage1_dir,
            target_experts=int(target_experts),
            revision=recipe["revision"],
        )
        compact_stage.update(
            target_experts=int(target_experts),
            output_dir=str(stage1_dir),
            num_experts=report.get("num_experts"),
        )
        if compact["verify_ple"]:
            from sml.surgery.ple_verify import verify_ple_and_mtp_artifact

            compact_stage["ple_passed"] = bool(
                verify_ple_and_mtp_artifact(stage1_dir).get("passed")
            )
    surgery_stage: dict[str, Any] = {"enabled": bool(surgery["enabled"])}
    if surgery["enabled"]:
        from sml.surgery.runner import run_tenet_surgery

        export_mode = surgery["export_mode"]
        lora_dir = str(out_dir / "lora") if export_mode in ("lora", "both") else None
        source = str(stage1_dir) if compact_enabled else recipe["model"]
        run_tenet_surgery(
            source,
            output_dir=str(out_dir),
            lora_dir=lora_dir,
            preset=surgery["preset"] if surgery["config"] is None else None,
            config_path=surgery["config"],
            scale=surgery["scale"],
            column_gating=surgery["column_gating"],
            use_fused_kernel=surgery["fused_kernel"],
            load_in_4bit=surgery["load_in_4bit"],
            export_mode=export_mode,
            lora_format=surgery["lora_format"],
            pareto=surgery["pareto"],
            non_interactive=True,
            yes=True,
            json_output=True,
            revision=None if compact_enabled else recipe["revision"],
        )
        surgery_stage.update(
            source=source, output_dir=str(out_dir), lora_dir=lora_dir, preset=surgery["preset"]
        )
    passed = True
    verify_stage: dict[str, Any] = {"provider_readiness": None, "paired_safe_gate": None}
    if verify["provider_readiness"]:
        ckpt = None
        if (out_dir / "config.json").is_file():
            ckpt = out_dir
        elif compact_enabled and (stage1_dir / "config.json").is_file():
            ckpt = stage1_dir
        if ckpt is not None:
            from sml.hub.validator import verify_provider_readiness

            res = verify_provider_readiness(ckpt)
            ready = bool(res.get("ready"))
            verify_stage["provider_readiness"] = {
                "ready": ready,
                "errors": list(res.get("errors") or []),
            }
            passed = passed and ready
    if verify["paired_safe_gate"]:
        ok, detail = _paired_safe_gate(verify)
        verify_stage["paired_safe_gate"] = detail
        passed = passed and ok
    (out_dir / "tenet.toml").write_text(raw_text, encoding="utf-8")
    _embed_recipe(out_dir / "README.md", raw_text)
    lora_readme = out_dir / "lora" / "README.md"
    if lora_readme.parent.is_dir():
        _embed_recipe(lora_readme, raw_text)
    manifest = {
        "schema_version": BUILD_SCHEMA_VERSION,
        "mode": "execute",
        "model": recipe["model"],
        "output_dir": str(out_dir),
        "kernels": list(BUILD_KERNELS),
        "stages": {"compact": compact_stage, "surgery": surgery_stage, "verify": verify_stage},
        "passed": passed,
    }
    (out_dir / "build_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def build_build_parser() -> argparse.ArgumentParser:
    """Build the ``tenet build`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="tenet build", description="Declarative 3-stage Tenet model compiler."
    )
    parser.add_argument("recipe", nargs="?", default=None, help="TOML/YAML recipe path")
    parser.add_argument(
        "--init", choices=STARTER_TEMPLATES, default=None, help="Write a starter recipe"
    )
    parser.add_argument("-o", "--output", default=None, help="Destination for --init")
    parser.add_argument("--dry-run", action="store_true", help="Plan only")
    parser.add_argument("--output-dir", default=None, help="Override output_dir")
    parser.add_argument("--vram", type=float, default=None, help="Override VRAM budget")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    return parser


def _render_table(payload: dict[str, Any], console: Console) -> None:
    table = Table(title="tenet build")
    for col in ("Stage", "Status", "Details"):
        table.add_column(col)
    stages = payload.get("stages", {})
    for name in ("compact", "surgery", "verify"):
        stage = stages.get(name, {})
        enabled = stage.get("enabled", True)
        if name == "compact":
            detail = f"target_experts={stage.get('target_experts')}" if enabled else "-"
        elif name == "surgery":
            detail = f"preset={stage.get('preset', '')}" if enabled else "-"
        else:
            detail = (
                f"provider={stage.get('provider_readiness')} "
                f"paired_safe={stage.get('paired_safe_gate')}"
            )
        state = "enabled" if enabled else "skipped"
        if "passed" in payload:
            state = "passed" if payload["passed"] else "failed"
        table.add_row(name, state, detail)
    console.print(table)


def run_build_cli(argv: list[str] | None = None) -> int:
    """Entry point for ``tenet build``."""
    args = build_build_parser().parse_args(list(argv) if argv is not None else None)
    console = Console()
    if args.init:
        try:
            text = render_starter_recipe(args.init)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return EX_CONFIG
        if args.output:
            out_path = Path(args.output).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text, encoding="utf-8")
            if args.json:
                print(json.dumps({"template": args.init, "path": str(out_path)}))
            else:
                console.print(f"Wrote {args.init} recipe to {out_path}")
        else:
            print(text, end="")
        return 0
    if not args.recipe:
        print("Error: recipe path or --init TEMPLATE required", file=sys.stderr)
        return EX_CONFIG
    try:
        recipe, raw_text = load_build_recipe(
            args.recipe, vram_override=args.vram, output_dir_override=args.output_dir
        )
        if args.dry_run:
            payload = plan_build_recipe(recipe)
            if args.json:
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                _render_table(payload, console)
            return 0
        manifest = execute_build_recipe(recipe, raw_text)
    except (FileNotFoundError, ValueError, OSError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EX_CONFIG
    if args.json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        _render_table(manifest, console)
    return 1 if not manifest["passed"] and recipe["verify"]["fail_on_regression"] else 0
