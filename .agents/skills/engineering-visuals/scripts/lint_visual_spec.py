#!/usr/bin/env python3
"""Deterministic linter for engineering visual assets (SVG, GIF, PNG, HTML specs).

Enforces file size budgets and blocks dark SaaS Bento marketing patterns.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

BANNED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Bento SaaS subbox class", re.compile(r"\.subbox-title|\.eyebrow\b", re.IGNORECASE)),
    (
        "Marketing hype headline",
        re.compile(
            r"BUILT FOR 202\d ARCHITECTURES|STANDALONE APACHE-2\.0 CLI|REVOLUTIONARY|NEXT-GEN",
            re.IGNORECASE,
        ),
    ),
)

SOCIAL_CARD_BANNED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sator 5-repo matrix banned on social/og:image cards (use raw-terminal or paper-chart)",
        re.compile(
            r"WEIGHTS,\s*AGENTS\s*&\s*METAL|Symmetric\s+5x5|retem-wire|edere-eval|ereme-box|meter-scan",
            re.IGNORECASE,
        ),
    ),
)

FONT_SIZE_RE = re.compile(r'font-size\s*[:=]\s*["\']?(\d+(?:\.\d+)?)(?:px)?')

MAX_SVG_BYTES = 90_000
MAX_GIF_BYTES = 3_800_000


def lint_path(path: Path, *, social_card: bool = False) -> list[str]:
    errors: list[str] = []
    if not path.exists():
        return [f"{path}: file does not exist"]
    size = path.stat().st_size
    if size == 0:
        return [f"{path}: empty file (0 bytes)"]

    suffix = path.suffix.lower()
    if social_card and suffix in (".svg", ".html", ".json"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, pat in SOCIAL_CARD_BANNED_PATTERNS:
            if pat.search(text):
                errors.append(f"{path}: {label}")
                break
        if suffix in (".svg", ".html"):
            for match in FONT_SIZE_RE.finditer(text):
                size_txt = match.group(1)
                if float(size_txt) < 18:
                    errors.append(f"{path}: font-size {size_txt}px < 18px mobile legibility floor")
    if suffix == ".svg":
        if size > MAX_SVG_BYTES:
            errors.append(f"{path}: SVG too heavy ({size} B > {MAX_SVG_BYTES} B)")
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, pat in BANNED_PATTERNS:
            if pat.search(text):
                errors.append(f"{path}: banned pattern '{label}'")
    elif suffix == ".gif":
        if size > MAX_GIF_BYTES:
            errors.append(f"{path}: GIF exceeds 3.8 MB mobile budget ({size} B)")
        header = path.read_bytes()[:6]
        if header not in (b"GIF87a", b"GIF89a"):
            errors.append(f"{path}: invalid GIF magic header {header!r}")
    elif suffix == ".png":
        header = path.read_bytes()[:8]
        if header != b"\x89PNG\r\n\x1a\n":
            errors.append(f"{path}: invalid PNG magic header")
        elif shutil.which("magick"):
            dim_out = subprocess.check_output(
                ["magick", "identify", "-format", "%w %h", str(path)], text=True
            ).strip()
            bbox_out = subprocess.check_output(
                ["magick", str(path), "-fuzz", "3%", "-format", "%@", "info:"], text=True
            ).strip()
            w_str, h_str = dim_out.split()
            w, h = int(w_str), int(h_str)
            m = re.match(r"^(\d+)x(\d+)\+(\d+)\+(\d+)$", bbox_out)
            if m:
                bw, bh, bx, by = (int(m.group(i)) for i in range(1, 5))
                l_pad, t_pad = bx, by
                r_pad, b_pad = w - (bx + bw), h - (by + bh)
                min_x = 56 if w >= 1500 else 16
                min_y = 28 if w >= 1500 else 16
                if l_pad < min_x or r_pad < min_x or t_pad < min_y or b_pad < min_y:
                    errors.append(
                        f"{path}: content clipped/flush to edge "
                        f"(pads L={l_pad} R={r_pad} T={t_pad} B={b_pad}px; "
                        f"need x>={min_x}, y>={min_y})"
                    )
    elif suffix in (".html", ".json"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, pat in BANNED_PATTERNS:
            if pat.search(text):
                errors.append(f"{path}: banned pattern '{label}'")
    return errors


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Lint engineering visual assets against anti-Bento and budget gates."
    )
    parser.add_argument(
        "--social-card",
        action="store_true",
        help="Enforce social/og:image rules (no Sator 5-repo matrix, font-size >= 18px).",
    )
    parser.add_argument("assets", nargs="*", help="Asset files to lint")
    args = parser.parse_args(argv)
    if not args.assets:
        print(
            "Usage: lint_visual_spec.py [--social-card] <asset1> [asset2 ...]",
            file=sys.stderr,
        )
        return 2
    all_errors: list[str] = []
    for raw in args.assets:
        all_errors.extend(lint_path(Path(raw), social_card=args.social_card))
    if all_errors:
        for err in all_errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print(f"OK: {len(args.assets)} visual asset(s) passed anti-Bento & budget checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
