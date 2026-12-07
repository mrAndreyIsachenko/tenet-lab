"""Ollama Modelfile & GGUF last-mile export helpers (pure stdlib, zero torch)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

__all__ = [
    "TERSE_SYSTEM_PROMPT",
    "detect_chat_stops",
    "discover_convert_hf_to_gguf",
    "export_checkpoint_to_gguf_and_ollama",
    "render_ollama_modelfile",
    "run_ollama_create",
    "write_ollama_modelfile",
]

TERSE_SYSTEM_PROMPT = (
    "Respond directly and concisely. Omit conversational filler, throat-clearing preambles, "
    "and closing summaries unless asked."
)

DEFAULT_STOPS: tuple[str, ...] = ("<|im_end|>",)

_NL = "\n"

_STOP_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("<|im_end|>", ("<|im_end|>", "chatml", "qwen")),
    ("<|eot_id|>", ("<|eot_id|>", "llama-3", "llama3")),
    ("<end_of_turn>", ("<end_of_turn>", "gemma")),
    ("<|end\u2581of\u2581sentence|>", ("end\u2581of\u2581sentence", "deepseek")),
    ("</s>", ("</s>", "mistral")),
)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _eos_from_tokenizer(tokenizer_config: dict[str, Any]) -> str | None:
    eos = tokenizer_config.get("eos_token")
    if isinstance(eos, str):
        return eos or None
    if isinstance(eos, dict):
        content = eos.get("content")
        if isinstance(content, str) and content:
            return content
    return None


def detect_chat_stops(model_dir: Path | str | None) -> list[str]:
    """Return ordered, de-duplicated turn-terminator stop tokens for a checkpoint."""
    stops: list[str] = []
    haystack = ""
    if model_dir is not None:
        root = Path(model_dir).expanduser()
        if root.is_dir():
            tokenizer_config = _load_json(root / "tokenizer_config.json")
            config = _load_json(root / "config.json")
            eos = _eos_from_tokenizer(tokenizer_config)
            if eos:
                stops.append(eos)
            haystack = _NL.join(
                [
                    json.dumps(tokenizer_config, ensure_ascii=False),
                    json.dumps(config, ensure_ascii=False),
                ]
            )
    lowered = haystack.lower()
    for token, needles in _STOP_CANDIDATES:
        if any(needle in haystack or needle in lowered for needle in needles):
            stops.append(token)
    ordered: list[str] = []
    for token in stops:
        if token not in ordered:
            ordered.append(token)
    return ordered or list(DEFAULT_STOPS)


def render_ollama_modelfile(
    gguf_or_dir: Path | str,
    *,
    model_dir: Path | str | None = None,
    system_prompt: str | None = None,
    terse: bool = False,
    ctx_size: int = 16384,
) -> str:
    """Render an Ollama Modelfile body for a GGUF file or checkpoint directory."""
    target = Path(gguf_or_dir).expanduser()
    from_target = str(target.resolve())
    stops_dir = Path(model_dir).expanduser() if model_dir is not None else None
    if stops_dir is None:
        stops_dir = target if target.is_dir() else target.parent
    stops = detect_chat_stops(stops_dir)
    lines = [f"FROM {from_target}", f"PARAMETER num_ctx {ctx_size}"]
    lines.extend(f'PARAMETER stop "{token}"' for token in stops)
    if system_prompt is not None or terse:
        eff_sys = system_prompt if system_prompt is not None else TERSE_SYSTEM_PROMPT
        lines.append(f'SYSTEM """{eff_sys}"""')
    return _NL.join(lines) + _NL


def write_ollama_modelfile(
    output_path: Path | str,
    gguf_or_dir: Path | str,
    *,
    model_dir: Path | str | None = None,
    system_prompt: str | None = None,
    terse: bool = False,
    ctx_size: int = 16384,
) -> Path:
    """Write a rendered Modelfile, treating a directory target as ``<dir>/Modelfile``."""
    out = Path(output_path).expanduser()
    if out.exists() and out.is_dir():
        out = out / "Modelfile"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        render_ollama_modelfile(
            gguf_or_dir,
            model_dir=model_dir,
            system_prompt=system_prompt,
            terse=terse,
            ctx_size=ctx_size,
        ),
        encoding="utf-8",
    )
    return out


def discover_convert_hf_to_gguf(explicit_path: str | None = None) -> list[str] | None:
    """Locate a ``convert_hf_to_gguf`` converter, returning argv prefix or ``None``."""
    if explicit_path:
        cand = Path(explicit_path).expanduser()
        if cand.is_file():
            if cand.suffix == ".py":
                return [sys.executable, str(cand)]
            return [str(cand)]
        found = shutil.which(explicit_path)
        if found:
            return [found]
        raise FileNotFoundError(f"convert_hf_to_gguf script not found: {explicit_path}")
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        script = Path(env_dir).expanduser() / "convert_hf_to_gguf.py"
        if script.is_file():
            return [sys.executable, str(script)]
    found = shutil.which("convert_hf_to_gguf.py")
    if found:
        return [sys.executable, found] if found.endswith(".py") else [found]
    found = shutil.which("convert-hf-to-gguf")
    if found:
        return [found]
    return None


def run_ollama_create(
    ollama_tag: str,
    modelfile_path: Path | str,
    *,
    ollama_bin: str = "ollama",
) -> list[str]:
    """Run ``ollama create <tag> -f <modelfile>`` and return the executed argv."""
    resolved = ollama_bin if Path(ollama_bin).expanduser().is_file() else shutil.which(ollama_bin)
    if not resolved:
        raise FileNotFoundError(
            f"ollama binary not found: {ollama_bin!r} (install from https://ollama.com)"
        )
    argv = [ollama_bin, "create", ollama_tag, "-f", str(modelfile_path)]
    subprocess.run(argv, check=True)
    return argv


def export_checkpoint_to_gguf_and_ollama(
    checkpoint_dir: Path | str,
    *,
    target_quant: str = "Q4_K_M",
    output_gguf: Path | str | None = None,
    convert_script: str | None = None,
    quantize_bin: str = "llama-quantize",
    imatrix: Path | str | None = None,
    ollama_tag: str | None = None,
    terse: bool = False,
    system_prompt: str | None = None,
    ctx_size: int = 16384,
    ollama_bin: str = "ollama",
    execute: bool = True,
) -> dict[str, Any]:
    """Convert a HF checkpoint to GGUF, quantize it, and optionally import into Ollama."""
    from sml.quant_cli import build_quant_plan, execute_quant_plan

    ckpt = Path(checkpoint_dir).expanduser()
    if not ckpt.is_dir():
        raise FileNotFoundError(f"checkpoint directory not found: {ckpt}")
    norm_quant = target_quant.strip().upper()
    bf16_gguf = ckpt / f"{ckpt.name}-bf16.gguf"
    final_gguf = (
        Path(output_gguf).expanduser() if output_gguf else ckpt / f"{ckpt.name}-{norm_quant}.gguf"
    )
    quant_plan = build_quant_plan(
        ckpt,
        backend="gguf",
        target_quant=norm_quant,
        input_gguf=bf16_gguf,
        output_path=final_gguf,
        imatrix_path=imatrix,
        quantize_bin=quantize_bin,
    )
    if execute:
        converter = discover_convert_hf_to_gguf(convert_script)
        if converter is None:
            raise FileNotFoundError(
                "convert_hf_to_gguf.py not found; set LLAMA_CPP_DIR or pass "
                "--convert-script /path/to/convert_hf_to_gguf.py"
            )
        subprocess.run(
            [*converter, str(ckpt), "--outfile", str(bf16_gguf), "--outtype", "bf16"],
            check=True,
        )
        execute_quant_plan(quant_plan)
        if bf16_gguf != final_gguf and bf16_gguf.is_file() and final_gguf.is_file():
            bf16_gguf.unlink()
    modelfile_path = write_ollama_modelfile(
        ckpt / "Modelfile",
        final_gguf,
        model_dir=ckpt,
        system_prompt=system_prompt,
        terse=terse,
        ctx_size=ctx_size,
    )
    if ollama_tag and execute:
        run_ollama_create(ollama_tag, modelfile_path, ollama_bin=ollama_bin)
    return {
        "gguf_path": str(final_gguf),
        "modelfile_path": str(modelfile_path),
        "ollama_tag": ollama_tag,
        "target_quant": norm_quant,
        "tensor_type_args": list(quant_plan.tensor_type_args),
        "quant_command": quant_plan.shell_command,
    }
