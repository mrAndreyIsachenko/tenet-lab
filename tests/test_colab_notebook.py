from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

from sml.tenet_cli import _build_lint_parser, _build_llama_args_parser, build_parser

COLAB_NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "tenet_1click_colab_t4.ipynb"
COLAB_BADGE_URL = (
    "https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/"
    "blob/main/notebooks/tenet_1click_colab_t4.ipynb"
)


def test_colab_notebook_structure_and_ast() -> None:
    assert COLAB_NOTEBOOK.is_file(), f"Missing {COLAB_NOTEBOOK}"
    nb = json.loads(COLAB_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"].get("accelerator") == "GPU"
    assert nb["metadata"].get("colab", {}).get("gpuType") == "T4"

    cells = nb["cells"]
    assert len(cells) >= 5
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    for cell in code_cells:
        src = "".join(cell["source"])
        ast.parse(src, filename=f"{COLAB_NOTEBOOK.name}:{cell.get('id', 'cell')}")

    markdown = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    assert "0.3.5" not in markdown
    assert "heretic" not in markdown
    assert "huggingface.co/tenet-lab" in markdown
    assert "build" in markdown


def test_build_parser_parses_recipe_dry_run(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["tenet", "build"])
    parsed = build_parser().parse_args(["recipes/qwen4_16b_compact.toml", "--dry-run"])
    assert parsed.recipe == "recipes/qwen4_16b_compact.toml"
    assert parsed.dry_run is True


def test_colab_notebook_cli_flags_match_parsers() -> None:
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "Qwen/Qwen3-4B",
            "--preset",
            "default",
            "--scale",
            "1.0",
            "--export-mode",
            "lora",
            "--output-dir",
            "/tmp/out",
            "--non-interactive",
            "--no-banner",
            "--report-html",
            "/tmp/report.html",
            "--lora-dir",
            "/tmp/lora",
            "--lora-format",
            "gguf",
            "--load-in-4bit",
            "--column-gating",
            "--pareto",
            "--push-to-hub",
            "demo/repo",
            "--public",
        ]
    )
    assert parsed.export_mode == "lora"
    assert parsed.lora_format == "gguf"
    assert parsed.load_in_4bit is True

    llama_args = _build_llama_args_parser().parse_args(
        [
            "Qwen/Qwen3-4B",
            "--vram",
            "16",
            "--ctx-size",
            "32768",
            "--quant",
            "Q4_K_M",
            "--lora",
            "/tmp/adapter.gguf",
        ]
    )
    assert llama_args.vram == 16.0

    lint_args = _build_lint_parser().parse_args(
        [
            "/tmp/sample.jsonl",
            "--artifact-type",
            "mcp_tool_call",
            "--max-cot-words",
            "120",
        ]
    )
    assert lint_args.max_cot_words == 120
