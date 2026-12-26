"""Symmetric 5x5 Sator square (G = G^T) terminal renderer and TTY animation.

Parameterized across all five tools of the *Weights, Agents & Metal* ecosystem:
  0: RETEM -> retem-wire  (L7 guard proxy, worktree sandbox & FinOps)
  1: EDERE -> edere-eval  (AST patch verifier & DPO/SFT outcome grader)
  2: TENET -> tenet-lab   (Subspace weight surgery, LoRA & GGUF/FP8 foundry)
  3: EREME -> ereme-box   (Ephemeral git worktree & Seatbelt runner)
  4: METER -> meter-scan  (Agent web readiness scanner)
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.table import Table
from rich.text import Text

# Filmic Tenet palette: Soft Terracotta (#DF7C59) x Soft Frost (#88C0DD) on neutral Zinc.
GOLD = "#DF7C59"
FROST = "#88C0DD"
PIVOT_CREAM = "#FDE2D6"
INK_BRIGHT = "#F4F4F5"
ZINC_LIGHT = "#A1A1AA"
ZINC_MID = "#8E8E98"
ZINC_CELL = "#52525B"
ZINC_DOT = "#3F3F46"


@dataclass(frozen=True)
class SquareEntry:
    index: int
    word: str
    package: str
    binary: str
    summary: str


SATOR_ECOSYSTEM: tuple[SquareEntry, ...] = (
    SquareEntry(0, "RETEM", "retem-wire", "retem", "L7 agent guard proxy, worktree & FinOps"),
    SquareEntry(1, "EDERE", "edere-eval", "edere", "AST patch verifier & DPO/SFT outcome grader"),
    SquareEntry(2, "TENET", "tenet-lab", "tenet", "Subspace weight surgery, LoRA & GGUF/FP8"),
    SquareEntry(3, "EREME", "ereme-box", "ereme", "Ephemeral git worktree & Seatbelt sandbox"),
    SquareEntry(4, "METER", "meter-scan", "meter", "Agent web readiness & DOM protocol scanner"),
)

SQUARE_GRID: tuple[tuple[str, ...], ...] = tuple(tuple(e.word) for e in SATOR_ECOSYSTEM)


def _resolve_version(package: str = "tenet-lab") -> str:
    try:
        return pkg_version(package)
    except PackageNotFoundError:
        return "0.4.3"


def probe_sator_companions() -> list[dict[str, object]]:
    """Probe installed versions of the five Sator ecosystem companion packages."""
    companions: list[dict[str, object]] = []
    for entry in SATOR_ECOSYSTEM:
        try:
            installed = True
            version: str | None = pkg_version(entry.package)
        except PackageNotFoundError:
            installed = False
            version = None
        companions.append(
            {
                "word": entry.word,
                "package": entry.package,
                "binary": entry.binary,
                "installed": installed,
                "version": version,
            }
        )
    return companions


def resolve_active_index(tool: str = "tenet") -> int:
    key = tool.strip().lower()
    for entry in SATOR_ECOSYSTEM:
        if key in (entry.binary, entry.package, entry.word.lower()):
            return entry.index
    return 2


def should_animate_tty(
    console: Console,
    *,
    json_output: bool = False,
    non_interactive: bool = False,
) -> bool:
    if json_output or non_interactive:
        return False
    if os.environ.get("NO_COLOR") is not None or os.environ.get("TENET_NO_BANNER") == "1":
        return False
    if os.environ.get("CI", "").lower() in ("1", "true", "yes"):
        return False
    return bool(console.is_terminal)


def render_square_frame(
    *,
    active_index: int = 2,
    phase: int = 12,
    compact: bool = False,
    version: str | None = None,
) -> RenderableType:
    """Build a single Rich renderable frame for phase 0..12 (12 = final locked state)."""
    ver = version or _resolve_version(SATOR_ECOSYSTEM[active_index].package)
    active_entry = SATOR_ECOSYSTEM[active_index]

    grid = Table.grid(padding=(0, 1))
    grid.add_column(justify="left", no_wrap=True)
    grid.add_column(justify="left", no_wrap=True)

    for r, entry in enumerate(SATOR_ECOSYSTEM):
        cell_line = Text()
        is_active_row = r == active_index and phase >= 9
        prefix = "▸ " if is_active_row else "  "
        cell_line.append(prefix, style=f"bold {GOLD}" if is_active_row else f"{ZINC_CELL}")

        for c, ch in enumerate(SQUARE_GRID[r]):
            dist = abs(r - c)
            visible = (
                (phase <= 4 and r == c and r <= phase)
                or (5 <= phase <= 8 and dist <= (phase - 4))
                or phase >= 9
            )
            if not visible:
                cell_line.append("·", style=ZINC_DOT)
            elif phase >= 9:
                is_pivot = r == active_index and c == active_index
                if is_pivot:
                    cell_line.append(ch, style=f"bold underline {PIVOT_CREAM}")
                elif r == active_index:
                    cell_line.append(ch, style=f"bold {GOLD}")
                elif c == active_index:
                    cell_line.append(ch, style=f"bold {FROST}")
                elif r == c:
                    cell_line.append(ch, style=ZINC_LIGHT)
                else:
                    cell_line.append(ch, style=ZINC_CELL)
            elif r == c:
                cell_line.append(ch, style=f"bold {GOLD}")
            else:
                style = f"bold {FROST}" if dist == (phase - 4) else ZINC_LIGHT
                cell_line.append(ch, style=style)

            if c < 4:
                cell_line.append(" ")

        cell_line.append(" ◂" if is_active_row else "  ", style=f"bold {GOLD}")

        meta = Text()
        if phase >= 9:
            if r == active_index:
                meta.append(f"  {entry.package} v{ver}", style=f"bold {INK_BRIGHT}")
                meta.append("  ·  ", style=ZINC_CELL)
                meta.append(entry.summary, style=GOLD)
            elif not compact:
                meta.append(f"  {entry.package:<16}", style=ZINC_LIGHT)
                meta.append("  ·  ", style=ZINC_CELL)
                meta.append(entry.summary, style=ZINC_MID)
        elif r == 2:
            meta.append("  G = Gᵀ  ·  Weights, Agents & Metal", style=f"italic {ZINC_MID}")

        grid.add_row(cell_line, meta)

    if compact:
        return grid

    header = Text()
    header.append("WEIGHTS, AGENTS & METAL", style=f"bold {ZINC_LIGHT}")
    header.append("  ·  Symmetric 5×5 Tooling Square (G = Gᵀ)", style=ZINC_MID)

    if phase < 12:
        return Group(header, Text(""), grid)

    quick = Table.grid(padding=(0, 3))
    quick.add_column(no_wrap=True)
    quick.add_column(style=ZINC_MID)
    if active_entry.binary == "tenet":
        rows = (
            (
                "fit <hf-repo> [--vram 12]",
                "Zero-download VRAM & MoE expert sizer for Ollama / GGUF",
            ),
            (
                "compact <hf-repo> --fit-vram 12 --ollama <tag>",
                "Stream-prune MoE experts, CKA-GGUF & Ollama Modelfile",
            ),
            (
                "quant <dir-or-recipe> --execute --modelfile",
                "CKA-GGUF (--tensor-type) & Strata-MLX quantization",
            ),
            ("llama-args <model-or-gguf>", "Auto-VRAM Strata hybrid VRAM/RAM offload flags"),
            (
                "<hf-repo-or-dir> [--export-lora]",
                "1-command router-selective & <think>-safe surgery",
            ),
            ("--help", "Show all subcommands, presets, LoRA & Ollama/GGUF flags"),
        )
        for flags, desc in rows:
            cmd_txt = Text("  ")
            cmd_txt.append("tenet ", style=f"bold {INK_BRIGHT}")
            cmd_txt.append(flags, style=FROST)
            quick.add_row(cmd_txt, desc)
    return Group(header, Text(""), grid, Text(""), quick)


def play_sator_square(
    console: Console | None = None,
    *,
    tool: str = "tenet",
    compact: bool = False,
    animate: bool | None = None,
    duration_sec: float = 0.78,
) -> None:
    """Render the Sator square (with optional sub-second TTY transpose animation)."""
    target = console or Console(stderr=compact)
    active_idx = resolve_active_index(tool)
    do_anim = should_animate_tty(target) if animate is None else bool(animate)

    if not do_anim:
        target.print(render_square_frame(active_index=active_idx, phase=12, compact=compact))
        return

    phases = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12)
    step_sleep = max(duration_sec / len(phases), 0.02)
    with Live(
        render_square_frame(active_index=active_idx, phase=0, compact=compact),
        console=target,
        refresh_per_second=30,
        transient=False,
    ) as live:
        for idx, p in enumerate(phases):
            live.update(render_square_frame(active_index=active_idx, phase=p, compact=compact))
            if idx < len(phases) - 1:
                time.sleep(step_sleep)


def main_cli_preview(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    tool = args[0] if args else "tenet"
    play_sator_square(Console(), tool=tool, compact=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli_preview())
