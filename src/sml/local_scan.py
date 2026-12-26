"""Zero-argument local Ollama & Hugging Face GGUF cache X-ray and Hybrid-MoE launcher."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from sml.inspect_cli import (
    _is_auxiliary_gguf,
    _is_secondary_shard,
    inspect_gguf_target,
)
from sml.sator_square import _resolve_version

SCHEMA_VERSION = "tenet.local_scan.v1"
DEFAULT_FALLBACK_SLUGS = ("gemma-4-14b-a4b", "qwen4-16b-a3b", "qwen4-35b-a3b")


def _ollama_root(ollama_dir: str | Path | None) -> Path:
    if ollama_dir is not None:
        return Path(ollama_dir).expanduser()
    env_dir = os.environ.get("OLLAMA_MODELS")
    return Path(env_dir or "~/.ollama/models").expanduser()


def discover_ollama_tags(ollama_dir: str | Path | None = None) -> list[tuple[str, float]]:
    """Scan an Ollama models directory and return ``(tag, mtime)`` candidates."""
    root = _ollama_root(ollama_dir)
    manifests = root / "manifests"
    if not manifests.is_dir():
        return []
    found: list[tuple[str, float]] = []
    for dirpath, dirnames, filenames in os.walk(manifests):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        current = Path(dirpath)
        for filename in filenames:
            if filename.startswith("."):
                continue
            full = current / filename
            try:
                mtime = full.stat().st_mtime
            except OSError:
                continue
            parts = full.relative_to(manifests).parts
            if len(parts) < 2:
                continue
            if parts[0] == "registry.ollama.ai":
                if len(parts) == 4 and parts[1] == "library":
                    tag = f"{parts[2]}:{parts[3]}"
                elif len(parts) >= 4:
                    tag = f"{'/'.join(parts[1:-1])}:{parts[-1]}"
                else:
                    continue
            elif len(parts) >= 3:
                tag = f"{'/'.join(parts[:-1])}:{parts[-1]}"
            else:
                continue
            found.append((tag, float(mtime)))
    found.sort(key=lambda item: (-item[1], item[0]))
    return found


def _hf_root(hf_cache_dir: str | Path | None) -> Path:
    if hf_cache_dir is not None:
        return Path(hf_cache_dir).expanduser()
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        return Path(hub_cache).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path("~/.cache/huggingface/hub").expanduser()


def discover_hf_ggufs(
    hf_cache_dir: str | Path | None = None,
) -> list[tuple[str, Path, float]]:
    """Scan Hugging Face cache snapshots for primary GGUF files."""
    root = _hf_root(hf_cache_dir)
    if not root.is_dir():
        return []
    seen: set[Path] = set()
    found: list[tuple[str, Path, float]] = []
    try:
        model_dirs = sorted(root.glob("models--*"))
    except OSError:
        return []
    for model_dir in model_dirs:
        if not model_dir.is_dir():
            continue
        parts = model_dir.name.split("--")
        if len(parts) < 3:
            continue
        owner = parts[1]
        repo = "--".join(parts[2:])
        snapshots = model_dir / "snapshots"
        if not snapshots.is_dir():
            continue
        try:
            candidates = sorted(snapshots.glob("*/*.gguf"))
            candidates += sorted(snapshots.glob("*/*/*.gguf"))
        except OSError:
            continue
        for path in candidates:
            if not path.is_file():
                continue
            rel = path.name
            if _is_auxiliary_gguf(rel) or _is_auxiliary_gguf(str(path.name)):
                continue
            if _is_secondary_shard(rel):
                continue
            try:
                resolved = path.resolve()
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            found.append((f"{owner}/{repo}/{path.name}", path, float(mtime)))
    found.sort(key=lambda item: (-item[2], item[0]))
    return found


def scan_local_environment(
    *,
    ollama_dir: str | Path | None = None,
    hf_cache_dir: str | Path | None = None,
    vram_gib: float | None = None,
    ram_gib: float | None = None,
    backend: str = "auto",
    require_tools: bool = True,
    max_models: int = 12,
) -> dict[str, Any]:
    """Scan local Ollama & HF caches and assemble a zero-argument X-ray report."""
    from sml.surgery.llama_args import (
        build_llama_offload_plan,
        detect_local_ram_gib,
        detect_local_vram_gib,
    )

    auto_vram, resolved_backend = detect_local_vram_gib(backend)
    auto_ram = detect_local_ram_gib()
    eff_vram = float(vram_gib) if vram_gib is not None else float(auto_vram)
    eff_ram = float(ram_gib) if ram_gib is not None else float(auto_ram)
    plan_backend = (
        resolved_backend if resolved_backend in {"cuda", "metal", "vulkan", "mlx"} else "auto"
    )

    raw_candidates: list[tuple[str, str, str, float]] = []
    for tag, mtime in discover_ollama_tags(ollama_dir):
        raw_candidates.append(("ollama", tag, f"ollama:{tag}", mtime))
    for label, path, mtime in discover_hf_ggufs(hf_cache_dir):
        raw_candidates.append(("hf_cache", label, str(path), mtime))
    raw_candidates.sort(key=lambda item: (-item[3], item[1]))
    raw_candidates = raw_candidates[: max(1, int(max_models))]

    models: list[dict[str, Any]] = []
    for source, label, target, mtime in raw_candidates:
        try:
            rep = inspect_gguf_target(
                target,
                require_tools=require_tools,
                ollama_dir=ollama_dir,
                vram_gib=eff_vram,
            )
        except (FileNotFoundError, ValueError, OSError):
            continue
        finding_codes = [str(f.get("code", "")) for f in (rep.get("findings") or [])]
        tpl = rep.get("chat_template") or {}
        supports_tools = bool(tpl.get("supports_tools")) if tpl.get("present") else False
        verdict = str(rep.get("verdict", "PASS"))
        if source == "ollama" and any(c.startswith("ollama_") for c in finding_codes):
            fix_command: str | None = f"tenet inspect {label} --fix-ollama --in-place"
        elif source == "ollama" and any(c.startswith("chat_template_") for c in finding_codes):
            fix_command = f"tenet inspect {label} --fix-ollama --fix-template --in-place"
        elif source == "hf_cache" and any(c.startswith("chat_template_") for c in finding_codes):
            fix_command = f"tenet inspect {target} --fix-template --in-place"
        else:
            fix_command = None
        if source == "ollama":
            gguf_blob = (rep.get("ollama") or {}).get("model_blob")
        else:
            gguf_blob = rep.get("resolved_file")
        models.append(
            {
                "source": source,
                "label": label,
                "target": target,
                "mtime": mtime,
                "size_gib": round(float(rep.get("total_gib", 0.0) or 0.0), 2),
                "supports_tools": supports_tools,
                "verdict": verdict,
                "finding_codes": finding_codes,
                "finding_count": len(finding_codes),
                "fix_command": fix_command,
                "gguf_blob": gguf_blob,
            }
        )

    _rank = {"PASS": 0, "WARN": 1, "CRITICAL": 2}
    launch_command: str | None = None
    hf_models = sorted(
        [m for m in models if m.get("source") == "hf_cache"],
        key=lambda m: _rank.get(str(m.get("verdict")), 3),
    )
    for model in hf_models:
        gguf_blob = model.get("gguf_blob")
        if not gguf_blob:
            continue
        try:
            if not Path(str(gguf_blob)).is_file():
                continue
        except OSError:
            continue
        try:
            plan = build_llama_offload_plan(
                gguf_path=gguf_blob,
                vram_gib=eff_vram,
                ram_gib=eff_ram,
                backend=plan_backend,
                agent="opencode",
            )
            launch_command = plan.shell_command
        except Exception:
            launch_command = None
        break
    if launch_command is None:
        ollama_models = sorted(
            [m for m in models if m.get("source") == "ollama"],
            key=lambda m: _rank.get(str(m.get("verdict")), 3),
        )
        if ollama_models:
            launch_command = f"ollama run {ollama_models[0]['label']}"

    recommendations: list[dict[str, Any]] = []
    for slug in DEFAULT_FALLBACK_SLUGS:
        plan = build_llama_offload_plan(
            slug,
            vram_gib=eff_vram,
            ram_gib=eff_ram,
            backend=plan_backend,
            agent="opencode",
        )
        data = plan.to_dict()
        recommendations.append(
            {
                "slug": slug,
                "model": plan.model_label,
                "quant": plan.quant,
                "estimated_vram_gib": data["estimated_vram_gib"],
                "cold_experts_ram_gib": data["cold_experts_ram_gib"],
                "ple_ram_gib": data["ple_ram_gib"],
                "fits_vram": bool(plan.gpu_layers >= plan.num_layers and not plan.cold_moe_layers),
                "command": plan.shell_command,
            }
        )

    recommended_command: str | None = None
    if launch_command is None and recommendations:
        fitting = [r for r in recommendations if r["fits_vram"]]
        chosen = fitting[-1] if fitting else recommendations[0]
        recommended_command = chosen["command"]
    else:
        recommended_command = launch_command

    if any(m["verdict"] == "CRITICAL" for m in models):
        overall_verdict = "CRITICAL"
    elif any(m["verdict"] == "WARN" for m in models):
        overall_verdict = "WARN"
    else:
        overall_verdict = "PASS"
    fix_commands = [m["fix_command"] for m in models if m["fix_command"]]

    return {
        "schema_version": SCHEMA_VERSION,
        "version": _resolve_version(),
        "hardware": {
            "backend": resolved_backend,
            "vram_gib": round(eff_vram, 2),
            "ram_gib": round(eff_ram, 2),
        },
        "scanned_count": len(models),
        "verdict": overall_verdict,
        "models": models,
        "fix_commands": fix_commands,
        "launch_command": launch_command,
        "recommended_command": recommended_command,
        "recommendations": recommendations,
    }


def render_local_scan(report: dict[str, Any], console: Any) -> None:
    """Render the local scan report with Rich."""
    from rich.table import Table

    version = str(report.get("version", ""))
    hardware = report.get("hardware") or {}
    backend = str(hardware.get("backend", "auto"))
    vram = float(hardware.get("vram_gib", 0.0) or 0.0)
    ram = float(hardware.get("ram_gib", 0.0) or 0.0)
    console.print(
        f"tenet-lab v{version}  ·  {backend.upper()} {vram:.1f} GiB VRAM / {ram:.1f} GiB RAM"
    )

    models = report.get("models") or []
    if models:
        table = Table(title=f"Local GGUF & Ollama X-Ray ({len(models)} scanned)")
        for column in ("Model", "Source", "GiB", "Tools", "Verdict", "Findings"):
            table.add_column(column)
        for model in models:
            codes = list(model.get("finding_codes") or [])
            findings_summary = ", ".join(codes[:2]) if codes else "clean"
            if len(codes) > 2:
                findings_summary += f" (+{len(codes) - 2})"
            table.add_row(
                str(model.get("label", "")),
                str(model.get("source", "")),
                f"{float(model.get('size_gib', 0.0) or 0.0):.2f}",
                "yes" if model.get("supports_tools") else "no",
                str(model.get("verdict", "")),
                findings_summary,
            )
        console.print(table)
        for command in (report.get("fix_commands") or [])[:3]:
            console.print(f"Fix: {command}")
        launch_command = report.get("launch_command")
        if launch_command:
            console.print(f"Run: {launch_command}")
        return

    table = Table(title=f"Zero-Download Hybrid-MoE Fit ({backend.upper()} {vram:.1f} GiB VRAM)")
    for column in ("Model", "Quant", "Active VRAM", "Host RAM (Cold/PLE)", "Fit"):
        table.add_column(column)
    recommendations = report.get("recommendations") or []
    for rec in recommendations:
        table.add_row(
            str(rec.get("model", "")),
            str(rec.get("quant", "")),
            f"{float(rec.get('estimated_vram_gib', 0.0) or 0.0):.2f} GiB",
            f"{float(rec.get('cold_experts_ram_gib', 0.0) or 0.0):.2f} / "
            f"{float(rec.get('ple_ram_gib', 0.0) or 0.0):.2f} GiB",
            "yes" if rec.get("fits_vram") else "no",
        )
    console.print(table)
    best_command = report.get("recommended_command") or report.get("launch_command")
    if best_command:
        console.print(f"Run: {best_command}")
    console.print(
        "X-Ray remote GGUF (0 GB download): "
        "tenet inspect hf://unsloth/Qwen4-35B-A3B-GGUF --require-tools"
    )
    console.print("More: tenet build --init compact-moe  ·  tenet about  ·  tenet --help")


def run_local_scan_cli(
    *,
    json_output: bool = False,
    ollama_dir: str | Path | None = None,
    hf_cache_dir: str | Path | None = None,
    vram_gib: float | None = None,
    backend: str = "auto",
    require_tools: bool = True,
    fail_on: str = "none",
    max_models: int = 12,
) -> int:
    """Entry point for zero-argument ``tenet`` / ``tenet inspect`` local scan."""
    report = scan_local_environment(
        ollama_dir=ollama_dir,
        hf_cache_dir=hf_cache_dir,
        vram_gib=vram_gib,
        backend=backend,
        require_tools=require_tools,
        max_models=max_models,
    )
    if json_output:
        print(json.dumps(report, sort_keys=True, indent=2))
    else:
        from sml.tui import make_progress_console

        render_local_scan(report, make_progress_console(json_output=False))
    verdict = str(report.get("verdict", "PASS"))
    if fail_on == "critical" and verdict == "CRITICAL":
        return 1
    if fail_on == "warn" and verdict in ("WARN", "CRITICAL"):
        return 1
    return 0
