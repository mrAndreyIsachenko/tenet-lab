#!/usr/bin/env python3
"""Deterministic linter for engineering visual assets (SVG, GIF, PNG, HTML specs).

Enforces file size budgets and blocks dark SaaS Bento marketing patterns.
"""

from __future__ import annotations

import re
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

MAX_SVG_BYTES = 90_000
MAX_GIF_BYTES = 3_800_000


def lint_path(path: Path) -> list[str]:
    errors: list[str] = []
    if not path.exists():
        return [f"{path}: file does not exist"]
    size = path.stat().st_size
    if size == 0:
        return [f"{path}: empty file (0 bytes)"]

    suffix = path.suffix.lower()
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
    elif suffix in (".html", ".json"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, pat in BANNED_PATTERNS:
            if pat.search(text):
                errors.append(f"{path}: banned pattern '{label}'")
    return errors


def main(argv: list[str]) -> int:
    if not argv:
        print("Usage: lint_visual_spec.py <asset1> [asset2 ...]", file=sys.stderr)
        return 2
    all_errors: list[str] = []
    for raw in argv:
        all_errors.extend(lint_path(Path(raw)))
    if all_errors:
        for err in all_errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print(f"OK: {len(argv)} visual asset(s) passed anti-Bento & budget checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
