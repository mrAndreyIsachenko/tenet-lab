#!/usr/bin/env python3
# ruff: noqa: E501
"""Render anti-slop terminal animations (SVG + GIF + PNG) and paper-grade charts.

Palette: Soft Terracotta (#DF7C59) + Soft Nord Frost (#88C0DD) on neutral Charcoal (#1E1F22).
Uses Python 3.12 stdlib + headless Google Chrome + ImageMagick (`magick`).
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

GOLD = "#DF7C59"
FROST = "#88C0DD"
PIVOT = "#FDE2D6"
INK = "#F4F4F5"
ZINC_LIGHT = "#A1A1AA"
ZINC_MID = "#8E8E98"
ZINC_CELL = "#52525B"
ZINC_DOT = "#3A3C42"
BG_OUTER = "#141518"
BG_TERM = "#1E1F22"
BG_BAR = "#25272C"
BORDER_TERM = "#32343B"

CHROME_CANDIDATES: tuple[str, ...] = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    "google-chrome",
    "chromium",
)

ECOSYSTEM: list[dict[str, str]] = [
    {
        "word": "RETEM",
        "pkg": "retem-wire",
        "bin": "retem",
        "summary": "L7 agent guard proxy, worktree & FinOps",
    },
    {
        "word": "EDERE",
        "pkg": "edere-eval",
        "bin": "edere",
        "summary": "AST patch verifier & DPO/SFT outcome grader",
    },
    {
        "word": "TENET",
        "pkg": "tenet-lab",
        "bin": "tenet",
        "summary": "Subspace weight surgery, LoRA & GGUF/FP8",
    },
    {
        "word": "EREME",
        "pkg": "ereme-box",
        "bin": "ereme",
        "summary": "Ephemeral git worktree & Seatbelt sandbox",
    },
    {
        "word": "METER",
        "pkg": "meter-scan",
        "bin": "meter",
        "summary": "Agent web readiness & DOM protocol scanner",
    },
]

DEFAULT_TERMINAL_SCENES: dict[str, dict[str, Any]] = {
    "tenet": {
        "title": "zsh — tenet-lab v0.3.1 (Apple M-Series / CUDA)",
        "cmd_bin": "tenet",
        "cmd_args": "Qwen/Qwen3.6-35B-A3B --export-lora --lora-format gguf --pareto",
        "lines": [
            (
                ZINC_MID,
                "[1/2] Post-</think> Tri-Anchor router scan: 256 experts × 40 layers (4-bit stream)",
            ),
            (
                GOLD,
                "  ✓ Cold math/code experts untouched : 90.14% at exact 0.0 bit drift (router F16)",
            ),
            (
                FROST,
                "  ✓ Pareto winner [balanced s=0.88]  : MMLU-Pro 74.60% (+10.71 vs uniform) | KL 0.019",
            ),
            (
                INK,
                "  ✓ Exported 42 MB native GGUF LoRA  : ./Qwen3.6-35B-A3B-Tenet.gguf (llama-server --lora)",
            ),
        ],
    },
    "retem": {
        "title": "zsh — retem-wire v0.2.0 · OpenRouter L7 Guard",
        "cmd_bin": "retem",
        "cmd_args": "doctor --slo",
        "lines": [
            (ZINC_MID, "[retem] Audited 3,328 supervised coding runs · worktree isolation active"),
            (
                FROST,
                "  ✓ Tier-1 deepseek-v4.1-flash : p50 41 tok/s · $0.018/task · slow-drip guard <8 tok/s",
            ),
            (GOLD, "  ✓ Tier-2 glm-5.3 escalation  : auto-promoted on AST/pytest gate failure"),
            (INK, "  ✓ Zero unmerged main writes  : 100% git worktree + diff verified"),
        ],
    },
    "edere": {
        "title": "zsh — edere-eval v0.1.0 · Outcome Verifier",
        "cmd_bin": "edere",
        "cmd_args": "grade ./runs --export-dpo chosen_rejected.jsonl",
        "lines": [
            (
                ZINC_MID,
                "[edere] Verifying AST invariants + pytest outcome gates across 142 trajectories",
            ),
            (GOLD, "  ✓ Contrastive pairs mined    : 89 verified (AST clean + 0 regressions)"),
            (INK, "  ✓ Exported DPO shard         : ./chosen_rejected.jsonl -> ready for tenet"),
        ],
    },
    "ereme": {
        "title": "zsh — ereme-box v0.1.0 · Ephemeral Sandbox",
        "cmd_bin": "ereme",
        "cmd_args": "run -- pytest -q",
        "lines": [
            (
                ZINC_MID,
                "[ereme] Mounted ephemeral git worktree + macOS Seatbelt profile (net=deny)",
            ),
            (GOLD, "  ✓ 48 passed in 1.12s · host workspace untouched (0 dirty files)"),
        ],
    },
    "meter": {
        "title": "zsh — meter-scan v0.1.0 · Agent Web Readiness",
        "cmd_bin": "meter",
        "cmd_args": "https://docs.stripe.com",
        "lines": [
            (
                ZINC_MID,
                "[meter] Audited robots.txt, llms.txt, ARIA landmarks & interactive controls in 78ms",
            ),
            (GOLD, "  ✓ Score 94/100 (Grade A) · 0 ambiguous form targets · llms.txt discovered"),
        ],
    },
}


def resolve_tool_idx(tool: str) -> int:
    key = tool.strip().lower()
    for idx, item in enumerate(ECOSYSTEM):
        if key in (item["bin"], item["pkg"], item["word"].lower()):
            return idx
    return 2


def find_chrome() -> str:
    for cand in CHROME_CANDIDATES:
        if Path(cand).exists():
            return cand
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("Headless Chrome/Chromium not found for PNG/GIF frame rendering.")


def build_terminal_frame_html(
    *,
    active_idx: int,
    step: int,
    scene: dict[str, Any],
    width: int = 1200,
    height: int = 510,
) -> str:
    """Render deterministic terminal state at animation step 0..9."""
    rows_html: list[str] = []
    for r, entry in enumerate(ECOSYSTEM):
        word = entry["word"]
        is_row = r == active_idx and step >= 4
        left_arrow = (
            f'<span style="color:{GOLD};font-weight:700">▸ </span>'
            if is_row
            else f'<span style="color:{ZINC_CELL}">  </span>'
        )
        cells: list[str] = []
        for c, ch in enumerate(word):
            dist = abs(r - c)
            visible = (
                (step == 0 and r == c and r <= 2)
                or (step == 1 and r == c)
                or (step == 2 and dist <= 1)
                or (step == 3 and dist <= 3)
                or step >= 4
            )
            if not visible:
                cells.append(f'<span style="color:{ZINC_DOT}">·</span>')
            elif step >= 4:
                if r == active_idx and c == active_idx:
                    cells.append(
                        f'<span style="color:{PIVOT};font-weight:800;'
                        f'text-decoration:underline;text-underline-offset:4px">{ch}</span>'
                    )
                elif r == active_idx:
                    cells.append(f'<span style="color:{GOLD};font-weight:800">{ch}</span>')
                elif c == active_idx:
                    cells.append(f'<span style="color:{FROST};font-weight:700">{ch}</span>')
                elif r == c:
                    cells.append(f'<span style="color:{ZINC_LIGHT}">{ch}</span>')
                else:
                    cells.append(f'<span style="color:{ZINC_CELL}">{ch}</span>')
            elif r == c:
                cells.append(f'<span style="color:{GOLD};font-weight:700">{ch}</span>')
            else:
                cells.append(f'<span style="color:{FROST};font-weight:600">{ch}</span>')

        right_arrow = (
            f'<span style="color:{GOLD};font-weight:700"> ◂</span>' if is_row else "<span>  </span>"
        )
        if step >= 4:
            if r == active_idx:
                meta = (
                    f'   <span style="color:{INK};font-weight:700">{entry["pkg"]:<11}</span>'
                    f' <span style="color:{ZINC_CELL}">·</span>'
                    f' <span style="color:{GOLD}">{html.escape(entry["summary"])}</span>'
                )
            else:
                meta = (
                    f'   <span style="color:{ZINC_LIGHT}">{entry["pkg"]:<11}</span>'
                    f' <span style="color:{ZINC_CELL}">·</span>'
                    f' <span style="color:{ZINC_MID}">{html.escape(entry["summary"])}</span>'
                )
        elif r == 2:
            meta = f'   <span style="color:{ZINC_MID}">G = Gᵀ  ·  symmetric 5×5 transpose</span>'
        else:
            meta = ""
        rows_html.append(left_arrow + " ".join(cells) + right_arrow + meta)

    square_block = "\n".join(rows_html)

    cmd_bin = scene["cmd_bin"]
    cmd_args = scene["cmd_args"]
    full_cmd = f"{cmd_bin} {cmd_args}"
    cmd_html = ""
    if step == 5:
        half_args = cmd_args[: max(8, len(cmd_args) // 2)]
        cmd_html = (
            f'<span style="color:{GOLD};font-weight:700">❯</span> '
            f'<span style="color:{INK};font-weight:700">{html.escape(cmd_bin)}</span> '
            f'<span style="color:{FROST}">{html.escape(half_args)}</span>'
            f'<span style="background:{FROST};color:{BG_TERM}"> </span>'
        )
    elif step >= 6:
        if "cmd" in scene:
            cmd_html = (
                f'<span style="color:{GOLD};font-weight:700">❯</span> '
                f'<span style="color:{INK};font-weight:600">{html.escape(full_cmd)}</span>'
            )
        else:
            cmd_html = (
                f'<span style="color:{GOLD};font-weight:700">❯</span> '
                f'<span style="color:{INK};font-weight:700">{html.escape(cmd_bin)}</span> '
                f'<span style="color:{FROST}">{html.escape(cmd_args)}</span>'
            )

    out_lines: list[str] = []
    if step >= 7:
        visible_count = 1 if step == 7 else (3 if step == 8 else len(scene["lines"]))
        for color, text in scene["lines"][:visible_count]:
            out_lines.append(f'<span style="color:{color}">{html.escape(text)}</span>')

    cmd_section = ""
    if cmd_html:
        joined_out = "\n".join(out_lines)
        cmd_section = "\n\n" + cmd_html + ("\n" + joined_out if joined_out else "")

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  html, body {{
    width: {width}px; height: {height}px; overflow: hidden;
    background: {BG_OUTER};
    display: flex; align-items: center; justify-content: center;
    font-family: 'SF Mono', 'JetBrains Mono', Menlo, Consolas, monospace;
  }}
  .win {{
    width: {width - 44}px; height: {height - 44}px;
    background: {BG_TERM};
    border: 1px solid {BORDER_TERM};
    border-radius: 12px;
    box-shadow: 0 20px 48px rgba(0,0,0,0.55);
    display: flex; flex-direction: column;
    overflow: hidden;
  }}
  .bar {{
    height: 38px; background: {BG_BAR};
    border-bottom: 1px solid {BORDER_TERM};
    display: flex; align-items: center; padding: 0 16px; position: relative;
  }}
  .dots {{ display: flex; gap: 8px; }}
  .dot {{ width: 12px; height: 12px; border-radius: 50%; }}
  .title {{
    position: absolute; left: 0; right: 0; text-align: center;
    color: {ZINC_LIGHT}; font-size: 13.5px; font-weight: 500;
  }}
  .term {{
    padding: 24px 32px;
    font-size: 18.5px; line-height: 1.56;
    color: {INK}; white-space: pre;
  }}
  .hdr {{ color: {ZINC_MID}; font-size: 14.5px; margin-bottom: 12px; letter-spacing: 0.3px; }}
</style>
</head>
<body>
  <div class="win">
    <div class="bar">
      <div class="dots">
        <div class="dot" style="background:#E06C75"></div>
        <div class="dot" style="background:{GOLD}"></div>
        <div class="dot" style="background:#98C379"></div>
      </div>
      <div class="title">{html.escape(scene["title"])}</div>
    </div>
    <div class="term"><div class="hdr"><span style="color:{ZINC_LIGHT};font-weight:700">WEIGHTS, AGENTS &amp; METAL</span>  ·  Symmetric 5×5 Tooling Square (G = Gᵀ)</div>{square_block}{cmd_section}</div>
  </div>
</body>
</html>"""


def write_animated_svg(
    svg_path: Path,
    *,
    active_idx: int,
    scene: dict[str, Any],
) -> None:
    """Write lightweight vector animated SVG (<25 KB) for GitHub READMEs."""
    svg_rows: list[str] = []
    base_y = 104
    row_h = 30

    for r, entry in enumerate(ECOSYSTEM):
        y = base_y + r * row_h
        word = entry["word"]
        is_active = r == active_idx
        if is_active:
            svg_rows.append(
                f'  <text x="34" y="{y}" fill="{GOLD}" font-weight="700" class="lock">▸</text>'
            )
            svg_rows.append(
                f'  <text x="192" y="{y}" fill="{GOLD}" font-weight="700" class="lock">◂</text>'
            )
        for c, ch in enumerate(word):
            x = 58 + c * 26
            dist = abs(r - c)
            cls = f"d{dist}"
            if r == active_idx and c == active_idx:
                svg_rows.append(
                    f'  <text x="{x}" y="{y}" fill="{PIVOT}" font-weight="800" '
                    f'text-decoration="underline" class="lock">{ch}</text>'
                )
            else:
                color = (
                    GOLD
                    if r == active_idx
                    else (FROST if c == active_idx else (ZINC_LIGHT if r == c else ZINC_CELL))
                )
                weight = "800" if (r == active_idx or c == active_idx) else "500"
                svg_rows.append(
                    f'  <text x="{x}" y="{y}" fill="{color}" font-weight="{weight}" class="{cls}">{ch}</text>'
                )

        pkg_color = INK if is_active else ZINC_LIGHT
        sum_color = GOLD if is_active else ZINC_MID
        pkg_weight = "700" if is_active else "400"
        svg_rows.append(
            f'  <text x="224" y="{y}" fill="{pkg_color}" font-weight="{pkg_weight}" class="lock">'
            f"{html.escape(entry['pkg'])}</text>"
        )
        svg_rows.append(
            f'  <text x="348" y="{y}" fill="{sum_color}" class="lock">'
            f"· {html.escape(entry['summary'])}</text>"
        )

    cmd_y = base_y + 5 * row_h + 26
    out_svg: list[str] = [
        f'  <text x="34" y="{cmd_y}" fill="{GOLD}" font-weight="700" class="cmd">❯ '
        f'<tspan fill="{INK}">{html.escape(scene["cmd_bin"])} </tspan>'
        f'<tspan fill="{FROST}" font-weight="500">{html.escape(scene["cmd_args"])}</tspan></text>'
    ]
    for i, (col, line_txt) in enumerate(scene["lines"]):
        ly = cmd_y + 28 + i * 25
        out_svg.append(
            f'  <text x="34" y="{ly}" fill="{col}" class="out{min(i, 3)}">'
            f"{html.escape(line_txt)}</text>"
        )

    height = cmd_y + 28 + len(scene["lines"]) * 25 + 26
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 {height}" width="920" height="{height}">
  <style>
    text {{ font-family: 'SF Mono', 'JetBrains Mono', Menlo, Consolas, monospace; font-size: 15px; }}
    .d0 {{ opacity: 0; animation: fade 9s infinite; animation-delay: 0.08s; }}
    .d1 {{ opacity: 0; animation: fade 9s infinite; animation-delay: 0.24s; }}
    .d2 {{ opacity: 0; animation: fade 9s infinite; animation-delay: 0.40s; }}
    .d3 {{ opacity: 0; animation: fade 9s infinite; animation-delay: 0.54s; }}
    .d4 {{ opacity: 0; animation: fade 9s infinite; animation-delay: 0.68s; }}
    .lock {{ opacity: 0; animation: fade 9s infinite; animation-delay: 0.82s; }}
    .cmd {{ opacity: 0; animation: fade 9s infinite; animation-delay: 1.35s; }}
    .out0 {{ opacity: 0; animation: fade 9s infinite; animation-delay: 1.85s; }}
    .out1 {{ opacity: 0; animation: fade 9s infinite; animation-delay: 2.25s; }}
    .out2 {{ opacity: 0; animation: fade 9s infinite; animation-delay: 2.60s; }}
    .out3 {{ opacity: 0; animation: fade 9s infinite; animation-delay: 2.95s; }}
    @keyframes fade {{
      0% {{ opacity: 0; }}
      6% {{ opacity: 1; }}
      92% {{ opacity: 1; }}
      98% {{ opacity: 0; }}
      100% {{ opacity: 0; }}
    }}
  </style>
  <rect width="920" height="{height}" rx="12" fill="{BG_TERM}" stroke="{BORDER_TERM}" stroke-width="1.5"/>
  <rect width="920" height="38" rx="12" fill="{BG_BAR}"/>
  <rect y="26" width="920" height="12" fill="{BG_BAR}"/>
  <line x1="0" y1="38" x2="920" y2="38" stroke="{BORDER_TERM}" stroke-width="1"/>
  <circle cx="22" cy="19" r="5.5" fill="#E06C75"/>
  <circle cx="40" cy="19" r="5.5" fill="{GOLD}"/>
  <circle cx="58" cy="19" r="5.5" fill="#98C379"/>
  <text x="460" y="24" fill="{ZINC_LIGHT}" font-size="13" text-anchor="middle">{html.escape(scene["title"])}</text>
  <text x="34" y="70" fill="{ZINC_MID}" font-size="13"><tspan fill="{ZINC_LIGHT}" font-weight="700">WEIGHTS, AGENTS &amp; METAL</tspan>  ·  Symmetric 5×5 Tooling Square (G = Gᵀ)</text>
{chr(10).join(svg_rows)}
{chr(10).join(out_svg)}
</svg>
"""
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg, encoding="utf-8")


def render_html_to_png(
    chrome_bin: str, html_str: str, png_path: Path, width: int, height: int
) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html_str)
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            [
                chrome_bin,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                f"--window-size={width},{height}",
                f"--screenshot={png_path}",
                f"file://{tmp_path}",
            ],
            check=True,
            capture_output=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def render_sator_gif_and_png(
    *,
    active_idx: int,
    scene: dict[str, Any],
    gif_out: Path | None,
    png_out: Path | None,
    width: int = 1200,
    height: int = 510,
) -> None:
    chrome_bin = find_chrome()
    if png_out is not None and gif_out is None:
        final_html = build_terminal_frame_html(
            active_idx=active_idx, step=9, scene=scene, width=width, height=height
        )
        render_html_to_png(chrome_bin, final_html, png_out, width, height)
        return

    magick_bin = shutil.which("magick")
    if not magick_bin:
        raise RuntimeError("ImageMagick (`magick`) is required to assemble animated GIFs.")

    schedule: list[tuple[int, int]] = [
        (0, 14),
        (1, 14),
        (2, 14),
        (3, 14),
        (4, 38),
        (5, 22),
        (6, 28),
        (7, 32),
        (8, 36),
        (9, 340),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cmd: list[str] = [magick_bin, "-loop", "0"]
        last_png: Path | None = None
        for idx, (step, delay_cs) in enumerate(schedule):
            frame_png = tmp / f"frame_{idx:02d}.png"
            html_doc = build_terminal_frame_html(
                active_idx=active_idx, step=step, scene=scene, width=width, height=height
            )
            render_html_to_png(chrome_bin, html_doc, frame_png, width, height)
            cmd.extend(["-delay", str(delay_cs), str(frame_png)])
            last_png = frame_png

        if png_out is not None and last_png is not None:
            png_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(last_png, png_out)

        if gif_out is not None:
            gif_out.parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(["-layers", "OptimizePlus", "-colors", "128", str(gif_out)])
            subprocess.run(cmd, check=True, capture_output=True)


def _resolve_tone_color(tone: Any) -> str:
    if tone is None:
        return INK
    raw = str(tone).strip()
    key = raw.lower()
    if key in ("gold", "warn"):
        return GOLD
    if key in ("frost", "info", "ok"):
        return FROST
    if key in ("muted", "dim"):
        return ZINC_MID
    if key in ("ink", ""):
        return INK
    if len(raw) == 7 and raw.startswith("#"):
        return raw
    return INK


def _normalize_raw_lines(raw_lines: list[Any]) -> list[tuple[str, str]]:
    normalized: list[tuple[str, str]] = []
    for item in raw_lines:
        if isinstance(item, dict):
            color = _resolve_tone_color(item.get("tone"))
            text = str(item.get("text", ""))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            color = _resolve_tone_color(item[0])
            text = str(item[1])
        else:
            color = INK
            text = str(item)
        normalized.append((color, text))
    return normalized


def _extract_raw_blocks(spec: dict[str, Any]) -> list[tuple[str, list[tuple[str, str]]]]:
    blocks_raw = spec.get("blocks")
    if blocks_raw is None:
        cmd = spec.get("cmd")
        if not cmd:
            cmd_bin = spec.get("cmd_bin")
            cmd_args = spec.get("cmd_args")
            cmd = f"{cmd_bin} {cmd_args or ''}".strip() if cmd_bin else ""
        blocks_raw = [{"cmd": cmd, "lines": spec.get("lines", [])}]
    blocks: list[tuple[str, list[tuple[str, str]]]] = []
    for block in blocks_raw:
        cmd = str(block.get("cmd", ""))
        lines = _normalize_raw_lines(list(block.get("lines", [])))
        blocks.append((cmd, lines))
    return blocks


def render_raw_terminal(
    spec: dict[str, Any],
    png_out: Path,
    width: int = 1600,
    height: int = 900,
) -> None:
    """Render an authentic macOS/Ghostty terminal card with zero Sator 5x5 matrix."""
    blocks = _extract_raw_blocks(spec)
    total_lines = sum((1 if cmd else 0) + len(lines) for cmd, lines in blocks)
    if total_lines > 12:
        raise ValueError("raw-terminal spec exceeds 12 lines mobile legibility cap")

    title = str(spec.get("title", "zsh — tenet-lab (Zero PyTorch)"))
    chrome_bin = find_chrome()
    compact = width == 1280 and height == 640
    outer_padding = "64px 96px" if compact else "64px 76px"
    font_px = 21 if compact else 24

    rows: list[str] = []
    for cmd, lines in blocks:
        blk: list[str] = []
        if cmd:
            blk.append(
                '<div class="tl"><span class="prompt">$</span> '
                f'<span style="color:{INK}">{html.escape(cmd)}</span></div>'
            )
        for color, text in lines:
            blk.append(f'<div class="tl" style="color:{color}">{html.escape(text)}</div>')
        rows.append(f'<div class="tblk">{"".join(blk)}</div>')

    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  html {{ width:{width}px; height:{height}px; background:{BG_OUTER}; }}
  body {{
    width:{width}px; height:{height}px; background:{BG_OUTER};
    padding:{outer_padding}; overflow:hidden;
  }}
  .term {{
    width:100%; height:100%; background:{BG_TERM}; border:1px solid {BORDER_TERM};
    border-radius:12px; overflow:hidden; display:flex; flex-direction:column;
  }}
  .tbar {{
    height:52px; background:{BG_BAR}; display:flex; align-items:center; gap:10px;
    padding:0 22px; border-bottom:1px solid {BORDER_TERM}; flex-shrink:0;
  }}
  .dot {{ width:13px; height:13px; border-radius:50%; flex-shrink:0; }}
  .ttl {{
    font-family:'SF Mono', Menlo, monospace; font-size:18px; color:{ZINC_LIGHT};
    margin-left:10px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
  }}
  .tbody {{
    flex:1; padding:26px 34px; font-family:'SF Mono', Menlo, monospace;
    font-size:{font_px}px; line-height:1.58; overflow:hidden;
    display:flex; flex-direction:column; justify-content:center; gap:18px;
  }}
  .tl {{ white-space:pre-wrap; word-break:break-word; }}
  .prompt {{ color:{GOLD}; font-weight:700; }}
</style></head><body>
  <div class="term">
    <div class="tbar">
      <span class="dot" style="background:#FF5F56"></span>
      <span class="dot" style="background:#FFBD2E"></span>
      <span class="dot" style="background:#27C93F"></span>
      <span class="ttl">{html.escape(title)}</span>
    </div>
    <div class="tbody">
      {"".join(rows)}
    </div>
  </div>
</body></html>"""
    render_html_to_png(chrome_bin, doc, png_out, width, height)


def render_paper_chart(spec: dict[str, Any], png_out: Path) -> None:
    """Render a clean warm-ivory (#FCFCFA) Tufte/ICML horizontal benchmark comparison."""
    chrome_bin = find_chrome()
    title = html.escape(str(spec["title"]))
    subtitle = html.escape(str(spec.get("subtitle", "")))
    footer = html.escape(str(spec.get("footer", "")))
    rows_html: list[str] = []
    for group in spec["groups"]:
        g_label = html.escape(str(group["metric"]))
        unit = html.escape(str(group.get("unit", "%")))
        fmt = str(group.get("fmt", ".2f"))
        bars: list[str] = []
        for item in group["bars"]:
            name = html.escape(str(item["label"]))
            val = float(item["value"])
            max_val = float(group.get("max", 100.0))
            pct = max(2.0, min(100.0, (val / max_val) * 100.0))
            tone = item.get("tone", "neutral")
            tone_palette = {
                "highlight": GOLD,
                "control": "#4A7FB0",
                "warn": "#C2410C",
                "neutral": "#64748B",
            }
            bar_col = str(item.get("color") or tone_palette.get(tone, "#64748B"))
            note = html.escape(str(item.get("note", "")))
            weight = "700" if tone == "highlight" else "500"
            val_txt = f"{val:{fmt}}{unit}"
            bars.append(
                f"""<div class="brow">
                  <div class="blabel" style="font-weight:{weight}">{name}</div>
                  <div class="btrack"><div class="bfill" style="width:{pct:.1f}%;background:{bar_col}"></div></div>
                  <div class="bval" style="font-weight:{weight}"><span class="bpct">{val_txt}</span><span class="bnote">{note}</span></div>
                </div>"""
            )
        rows_html.append(
            f'<div class="grp"><div class="gtitle">{g_label}</div>{"".join(bars)}</div>'
        )

    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  html {{ width:1600px; height:900px; background:#FCFCFA; }}
  body {{
    width:1600px; height:900px; background:#FCFCFA; color:#16181D;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif;
    padding: 52px 80px; display:flex; flex-direction:column; overflow:hidden;
  }}
  h1 {{ font-family: Georgia, serif; font-size: 38px; letter-spacing: -0.01em; font-weight: 700; margin-bottom: 8px; }}
  .sub {{ font-size: 21px; color: #525866; margin-bottom: 34px; border-bottom: 1.5px solid #E2E4E9; padding-bottom: 18px; }}
  .grp {{ margin-bottom: 32px; }}
  .gtitle {{ font-size: 22px; font-weight: 700; margin-bottom: 14px; color: #1A365D; }}
  .brow {{ display:flex; align-items:center; margin-bottom: 14px; gap: 18px; }}
  .blabel {{ width: 448px; flex-shrink:0; font-family: 'SF Mono', Menlo, monospace; font-size: 19px; color:#1E293B; white-space:nowrap; }}
  .btrack {{ flex:1; height: 28px; background:#EEF2F7; border-radius: 3px; overflow:hidden; }}
  .bfill {{ height:100%; }}
  .bval {{ width: 456px; flex-shrink:0; display:flex; align-items:baseline; gap: 10px; font-family: 'SF Mono', Menlo, monospace; font-size: 20px; text-align:left; white-space:nowrap; }}
  .bpct {{ min-width: 112px; flex-shrink:0; text-align:right; font-variant-numeric: tabular-nums; }}
  .bnote {{ font-size: 16px; color:#525866; font-weight:400; }}
  .ftr {{ margin-top:auto; font-family:'SF Mono', Menlo, monospace; font-size: 17px; color:#525866; border-top:1px solid #E2E4E9; padding-top:14px; }}
</style></head><body>
  <h1>{title}</h1>
  <div class="sub">{subtitle}</div>
  {"".join(rows_html)}
  <div class="ftr">{footer}</div>
</body></html>"""
    render_html_to_png(chrome_bin, doc, png_out, 1600, 900)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render anti-slop engineering visuals.")
    sub = parser.add_subparsers(dest="mode", required=True)

    sator_p = sub.add_parser(
        "sator-terminal", help="Render G=G^T Sator Square terminal SVG/GIF/PNG"
    )
    sator_p.add_argument("--tool", default="tenet", help="retem | edere | tenet | ereme | meter")
    sator_p.add_argument("--spec", default=None, help="Optional JSON overriding cmd/lines/title")
    sator_p.add_argument("--svg-out", default=None)
    sator_p.add_argument("--gif-out", default=None)
    sator_p.add_argument("--png-out", default=None)
    sator_p.add_argument("--width", type=int, default=1200)
    sator_p.add_argument("--height", type=int, default=510)

    raw_p = sub.add_parser(
        "raw-terminal", help="Render authentic terminal social card (no Sator 5x5 matrix)"
    )
    raw_p.add_argument("--spec", required=True, help="Path to raw-terminal JSON spec")
    raw_p.add_argument("--png-out", required=True)
    raw_p.add_argument("--width", type=int, default=1600)
    raw_p.add_argument("--height", type=int, default=900)

    chart_p = sub.add_parser("paper-chart", help="Render 1600x900 Tufte benchmark figure")
    chart_p.add_argument("--spec", required=True, help="Path to chart JSON spec")
    chart_p.add_argument("--png-out", required=True)

    args = parser.parse_args()
    if args.mode == "sator-terminal":
        idx = resolve_tool_idx(args.tool)
        bin_name = ECOSYSTEM[idx]["bin"]
        scene = dict(DEFAULT_TERMINAL_SCENES[bin_name])
        if args.spec:
            scene.update(json.loads(Path(args.spec).read_text(encoding="utf-8")))
        if args.svg_out:
            write_animated_svg(Path(args.svg_out), active_idx=idx, scene=scene)
        if args.gif_out or args.png_out:
            render_sator_gif_and_png(
                active_idx=idx,
                scene=scene,
                gif_out=Path(args.gif_out) if args.gif_out else None,
                png_out=Path(args.png_out) if args.png_out else None,
                width=args.width,
                height=args.height,
            )
        return 0

    if args.mode == "raw-terminal":
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        render_raw_terminal(
            spec,
            Path(args.png_out),
            width=args.width,
            height=args.height,
        )
        return 0

    if args.mode == "paper-chart":
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        render_paper_chart(spec, Path(args.png_out))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
