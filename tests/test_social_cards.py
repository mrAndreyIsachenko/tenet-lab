"""Tests for social card generation and release-kit channel/benchmark contracts."""

from __future__ import annotations

import contextlib
import html as html_mod
import importlib.util
import json
import re
import struct
import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MODULE_PATH = _REPO_ROOT / "scripts" / "hub" / "generate_social_cards.py"
_RELEASE_KIT_DIR = _REPO_ROOT / "reports" / "release_kit"

_spec = importlib.util.spec_from_file_location("generate_social_cards", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
generate_social_cards = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(generate_social_cards)

render_card_html = generate_social_cards.render_card_html
generate_all_cards = generate_social_cards.generate_all_cards
find_chrome_binary = generate_social_cards.find_chrome_binary
CARD_SPECS = generate_social_cards.CARD_SPECS

_HOOK_JARGON_RE = re.compile(
    r"\b(?:Tenet|v1|v2|v3|H1[5-9]|H2[0-2]|Lancet|Strata|Gram-Schmidt)\b",
    re.IGNORECASE,
)


def _utf16_units(text: str) -> int:
    """Count UTF-16 code units with LF line endings (matches browser textarea.value.length)."""
    normalized = text.replace("\r\n", "\n")
    return len(normalized.encode("utf-16-le")) // 2


def _extract_fenced_blocks_with_pos(markdown_text: str) -> list[tuple[str, str, int]]:
    """Return (fence_lang, body, start_offset) for all 3+ backtick blocks in markdown_text."""
    pattern = re.compile(r"(?m)^(`{3,4})([a-zA-Z0-9_-]*)\n(.*?)\n\1$", re.DOTALL)
    return [(m.group(2), m.group(3), m.start()) for m in pattern.finditer(markdown_text)]


def _extract_section(markdown_text: str, heading_prefix: str) -> str:
    """Extract markdown slice starting at heading_prefix up to the next non-fenced heading."""
    level_match = re.match(r"^(#+)\s", heading_prefix)
    assert level_match is not None, f"heading_prefix must start with '#': {heading_prefix!r}"
    max_level = len(level_match.group(1))
    idx = markdown_text.find(heading_prefix)
    assert idx != -1, f"missing section {heading_prefix!r}"
    rest = markdown_text[idx + len(heading_prefix) :]
    fence_marker: str | None = None
    offset = 0
    for line in rest.splitlines(keepends=True):
        stripped = line.strip()
        m_fence = re.match(r"^(`{3,4})", stripped)
        if m_fence:
            ticks = m_fence.group(1)
            if fence_marker is None:
                fence_marker = ticks
            elif stripped == fence_marker:
                fence_marker = None
        elif fence_marker is None and offset > 0:
            m_head = re.match(r"^(#+)\s", line)
            if m_head and len(m_head.group(1)) <= max_level:
                return rest[:offset]
        offset += len(line)
    return rest


def _assert_stated_counts_match_block(
    section_text: str, block_pos: int, body: str, label: str
) -> None:
    """Verify any `N,NNN` UTF-16 / chars label preceding the block matches exact block length."""
    window = section_text[max(0, block_pos - 360) : block_pos]
    utf16_claims = re.findall(r"`([0-9,]+)`\s*UTF-16", window)
    char_claims = re.findall(
        r"`([0-9,]+)`\s*chars(?!\s*before)",
        window,
    )
    actual_utf16 = _utf16_units(body)
    actual_chars = len(body)
    for raw in utf16_claims:
        claimed = int(raw.replace(",", ""))
        if claimed < 1800:  # ignore ceiling explanations like `<= 2,000`
            assert claimed == actual_utf16, (
                f"{label} prose states `{raw}` UTF-16 units, actual is {actual_utf16}"
            )
    for raw in char_claims:
        claimed = int(raw.replace(",", ""))
        assert claimed == actual_chars, (
            f"{label} prose states `{raw}` chars, actual is {actual_chars}"
        )


def test_card_specs_membership() -> None:
    assert CARD_SPECS == (
        "tenet_v2_x_card",
        "tenet_v2_models_card",
        "tenet_v3_qwen36_card",
        "tenet_v3_infra_125b_card",
        "tenet_v3_moe_lesson_card",
        "tenet_cli_launch_card",
    )


def test_render_card_html_dimensions_and_numbers() -> None:
    expected_numbers = {
        "tenet_v2_x_card": ["1600px", "900px", "92.2%", "+9.8 pts", "2.5%"],
        "tenet_v2_models_card": ["1600px", "900px", "24/24", "+9.8 pts", "92.2%"],
        "tenet_v3_qwen36_card": ["1600px", "900px", "74.6%"],
        "tenet_v3_infra_125b_card": ["1600px", "900px", "$1.75"],
        "tenet_v3_moe_lesson_card": ["1600px", "900px", "-18.6 pts", "-8.0 pts", "90.1%"],
        "tenet_cli_launch_card": ["1600px", "900px", "pip install tenet-lab", "90.1%", "74.6%"],
    }
    for card_id, numbers in expected_numbers.items():
        html = render_card_html(card_id)
        assert html.lstrip().startswith("<!DOCTYPE html>")
        for token in numbers:
            assert token in html, f"{token!r} missing from {card_id}"


def test_render_card_html_no_internal_jargon_or_stale_smoke_metrics() -> None:
    jargon_re = re.compile(
        r"\bH(?:15|16|17|18|19|20|21|22)\b|\b\d+(?:\.\d+)?\s*HP\b|\bRow crest\b",
        re.IGNORECASE,
    )
    banned_substrings = (
        "97.92",
        "30.0%",
        "-10.2 pts",
    )
    for card_id in CARD_SPECS:
        html = render_card_html(card_id)
        match = jargon_re.search(html)
        assert match is None, f"internal jargon {match.group(0)!r} leaked into {card_id}"
        for token in banned_substrings:
            assert token not in html, f"stale token {token!r} leaked into {card_id}"


def test_render_card_html_unknown_card_raises() -> None:
    with pytest.raises(ValueError):
        render_card_html("unknown")


def test_render_cards_dom_zero_clipping_and_headline_size(tmp_path: Path) -> None:
    """Verify via headless Chrome DOM inspection that zero glyphs clip and h1 >= 52px."""
    try:
        chrome_bin = find_chrome_binary()
    except FileNotFoundError:
        return

    audit_js = """
<script>
window.addEventListener('DOMContentLoaded', () => {
  const issues = [];
  const h1 = document.querySelector('h1');
  const h1Size = parseFloat(window.getComputedStyle(h1).fontSize);
  if (h1Size < 52) issues.push(`H1_FONT_TOO_SMALL:${h1Size}`);
  document.querySelectorAll('.card, .card *').forEach((el) => {
    if (el.scrollWidth > el.clientWidth + 1) {
      issues.push(`CLIP_X:${el.tagName}:${el.scrollWidth}>${el.clientWidth}`);
    }
    if (el.scrollHeight > el.clientHeight + 1) {
      issues.push(`CLIP_Y:${el.tagName}:${el.scrollHeight}>${el.clientHeight}`);
    }
  });
  const pre = document.createElement('pre');
  pre.id = 'dom-audit-json';
  pre.textContent = JSON.stringify(issues);
  document.body.appendChild(pre);
});
</script>
"""
    for card_id in CARD_SPECS:
        html = render_card_html(card_id).replace("</body>", audit_js + "</body>")
        html_path = tmp_path / f"{card_id}.html"
        html_path.write_text(html, encoding="utf-8")
        res = subprocess.run(
            [
                chrome_bin,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--force-device-scale-factor=1",
                "--window-size=1600,900",
                f"--user-data-dir={tmp_path / ('prof_' + card_id)}",
                "--dump-dom",
                html_path.as_uri(),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = res.stdout.split('<pre id="dom-audit-json">', 1)[1].split("</pre>", 1)[0]
        issues = json.loads(html_mod.unescape(payload))
        assert issues == [], f"{card_id} has DOM layout/clipping issues: {issues}"


@pytest.mark.skipif(
    not _RELEASE_KIT_DIR.is_dir(),
    reason="reports/release_kit/ is gitignored in clean CI checkouts",
)
def test_committed_release_kit_pngs_exist_and_are_1600x900() -> None:
    chrome_missing = False
    try:
        chrome_bin = find_chrome_binary()
    except FileNotFoundError:
        chrome_missing = True
    for card_id in CARD_SPECS:
        png_path = _RELEASE_KIT_DIR / f"{card_id}.png"
        if not png_path.is_file() and not chrome_missing:
            with contextlib.suppress(RuntimeError, OSError):
                generate_social_cards.render_png(card_id, png_path, chrome_bin=chrome_bin)
        assert png_path.is_file(), f"{card_id}.png missing from {_RELEASE_KIT_DIR}"
        data = png_path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        width, height = struct.unpack(">II", data[16:24])
        assert (width, height) == (1600, 900), f"{card_id}.png has {(width, height)} != (1600, 900)"


def test_render_png_exact_1600x900(tmp_path: Path) -> None:
    try:
        chrome_bin = find_chrome_binary()
    except FileNotFoundError:
        return
    out_path = tmp_path / "tenet_v2_models_card.png"
    result = generate_social_cards.render_png(
        "tenet_v2_models_card", out_path, chrome_bin=chrome_bin
    )
    assert result == out_path
    data = out_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    assert (width, height) == (1600, 900)


def test_generate_all_cards_writes_5_pngs(tmp_path: Path) -> None:
    try:
        find_chrome_binary()
    except FileNotFoundError:
        return
    outputs = generate_all_cards(tmp_path)
    assert [p.name for p in outputs] == [f"{cid}.png" for cid in CARD_SPECS]
    for path in outputs:
        data = path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">II", data[16:24]) == (1600, 900)


def test_gemma4_canonical_eval_and_repo_consistency() -> None:
    eval_path = _REPO_ROOT / "results" / "external_evals" / "Tenet-26B-A4B-Gemma4-Unslop-v2.json"
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    base_scores = eval_data["arms"]["base"]["scores"]
    tenet_scores = eval_data["arms"]["tenet"]["scores"]

    assert base_scores["math_500"] == pytest.approx(0.894)
    assert tenet_scores["math_500"] == pytest.approx(0.87)
    assert tenet_scores["ifeval_strict"] == pytest.approx(0.879852, abs=1e-5)
    assert tenet_scores["gsm8k_cot_flexible"] == pytest.approx(0.463988, abs=1e-5)
    assert tenet_scores["mmlu_pro"] == pytest.approx(0.246032, abs=1e-5)

    model_index_text = (
        _REPO_ROOT
        / "results"
        / "external_evals"
        / "Tenet-26B-A4B-Gemma4-Unslop-v2"
        / "model_index.yaml"
    ).read_text(encoding="utf-8")
    assert "MATH-500" in model_index_text
    assert "value: 0.87" in model_index_text

    stale_gemma_tokens = ("86.32", "44.51", "21.83", "-10.2", "66.34")
    tracked_files = [
        _MODULE_PATH,
        _REPO_ROOT / "README.md",
        _REPO_ROOT / "reports" / "tenet_technical_report.md",
        _REPO_ROOT / "spaces" / "fp8_abliteration_inspector" / "app.py",
    ]
    if _RELEASE_KIT_DIR.is_dir():
        tracked_files.extend(sorted(_RELEASE_KIT_DIR.glob("*.md")))

    for path in tracked_files:
        content = path.read_text(encoding="utf-8")
        for stale in stale_gemma_tokens:
            assert stale not in content, f"stale Gemma-4 metric {stale!r} still in {path.name}"


def _assert_valid_hf_post_block(lang: str, body: str, label: str) -> None:
    assert lang == "text", f"{label} must use plain ```text fence, got ```{lang}"
    units = _utf16_units(body)
    assert 400 <= units <= 1400, f"{label} UTF-16 length {units} outside [400, 1400]"
    assert "*" not in body, f"{label} contains unsupported '*' Markdown syntax"
    assert not re.search(r"(?m)^#{1,6}\s", body), f"{label} contains unsupported '#' heading"
    assert not re.search(r"\[[^\]]+\]\(https?://", body), f"{label} contains [label](url) syntax"
    assert not re.search(r"(?m)^\|.*\|$", body), f"{label} contains unsupported Markdown table"
    for emoji in ("1️⃣", "2️⃣", "3️⃣"):
        assert emoji not in body, f"{label} contains keycap emoji {emoji}"


@pytest.mark.skipif(
    not _RELEASE_KIT_DIR.is_dir(),
    reason="reports/release_kit/ is gitignored in clean CI checkouts",
)
def test_hf_post_drafts_obey_utf16_ceiling_and_parser_syntax() -> None:
    fixes_text = (_RELEASE_KIT_DIR / "published_posts_and_hf_article_fixes.md").read_text(
        encoding="utf-8"
    )
    assert "NOTHING HAS BEEN EDITED LIVE YET" in fixes_text
    assert "Cmd+A" in fixes_text and "Backspace" in fixes_text
    assert "tenet_v2_models_card.png" in fixes_text
    assert "tenet_v2_x_card.png" in fixes_text
    assert "LinkedIn does **not** allow" in fixes_text

    for heading, label in (
        ("## 1) HF Post #2", "published_fixes HF Post #2"),
        ("## 2) HF Post #1", "published_fixes HF Post #1"),
    ):
        sec = _extract_section(fixes_text, heading)
        blocks = _extract_fenced_blocks_with_pos(sec)
        assert len(blocks) == 1
        lang, body, pos = blocks[0]
        _assert_valid_hf_post_block(lang, body, label=label)
        _assert_stated_counts_match_block(sec, pos, body, label=label)

    # Verify HF Article Mistral-24B table includes all 5 n=3,566 benchmarks (including MATH-500)
    article_sec = _extract_section(fixes_text, "## 3) HF Community Article")
    assert "51.20 ± 2.24%" in article_sec

    hf_pro_text = (_RELEASE_KIT_DIR / "hf_pro_posts_and_article.md").read_text(encoding="utf-8")
    assert "not yet applied live" in hf_pro_text
    sec_post3 = _extract_section(hf_pro_text, "## 3. [LOCAL DRAFT] Hugging Face Short Post #3")
    assert "Cmd+A" in sec_post3 and "Backspace" in sec_post3
    post3_blocks = _extract_fenced_blocks_with_pos(sec_post3)
    assert len(post3_blocks) == 1
    _assert_valid_hf_post_block(post3_blocks[0][0], post3_blocks[0][1], label="hf_pro HF Post #3")
    _assert_stated_counts_match_block(
        sec_post3, post3_blocks[0][2], post3_blocks[0][1], label="hf_pro HF Post #3"
    )
    # Ensure no stale duplicate corporate-voice article remains in hf_pro_posts_and_article.md
    assert "97.92 HP" not in hf_pro_text
    assert "After our first-generation checkpoints" not in hf_pro_text

    nebius_text = (_RELEASE_KIT_DIR / "nebius_infra_and_strata_case_study.md").read_text(
        encoding="utf-8"
    )
    assert "LOCAL DRAFT STATUS" in nebius_text
    section_3 = _extract_section(nebius_text, "## 3. Hugging Face Community Post")
    assert "Cmd+A" in section_3 and "Backspace" in section_3
    nebius_blocks = _extract_fenced_blocks_with_pos(section_3)
    assert len(nebius_blocks) == 1
    _assert_valid_hf_post_block(
        nebius_blocks[0][0], nebius_blocks[0][1], label="nebius_case_study HF Post"
    )
    _assert_stated_counts_match_block(
        section_3, nebius_blocks[0][2], nebius_blocks[0][1], label="nebius_case_study HF Post"
    )


def _assert_valid_x_block(lang: str, body: str, label: str) -> None:
    assert lang == "text", f"{label} must use ```text fence"
    assert 600 <= len(body) <= 1100, f"{label} char length {len(body)} outside [600, 1100]"
    lines = body.splitlines()
    first_two = "\n".join(lines[:2]) if len(lines) >= 2 else lines[0]
    assert len(first_two) <= 160, f"{label} first-2-lines hook length {len(first_two)} > 160"
    jargon_hit = _HOOK_JARGON_RE.search(first_two)
    assert jargon_hit is None, f"{label} hook contains internal codename {jargon_hit.group(0)!r}"
    assert "http://" not in body and "https://" not in body, f"{label} contains outbound URL"
    assert not re.search(r"(?:^|\s)#[A-Za-z]", body), f"{label} contains #hashtag"
    assert "*" not in body, f"{label} contains unrendered '*' Markdown"
    assert "`" not in body, f"{label} contains unrendered '`' Markdown"


def _assert_valid_linkedin_block(lang: str, body: str, label: str) -> None:
    assert lang == "text", f"{label} must use ```text fence"
    assert 900 <= len(body) <= 1600, f"{label} char length {len(body)} outside [900, 1600]"
    lines = body.splitlines()
    first_two = "\n".join(lines[:2]) if len(lines) >= 2 else lines[0]
    assert len(first_two) <= 180, f"{label} first-2-lines hook length {len(first_two)} > 180"
    jargon_hit = _HOOK_JARGON_RE.search(first_two)
    assert jargon_hit is None, f"{label} hook contains internal codename {jargon_hit.group(0)!r}"
    assert "*" not in body, f"{label} contains Markdown asterisk"
    assert "`" not in body, f"{label} contains Markdown backtick"
    assert not re.search(r"(?m)^#{1,6}\s", body), f"{label} contains Markdown heading"
    assert not re.search(r"\[[^\]]+\]\(https?://", body), f"{label} contains Markdown link"
    assert not re.search(r"(?:^|\s)#[A-Za-z]", body), f"{label} contains #hashtag"
    for emoji in ("1️⃣", "2️⃣", "3️⃣"):
        assert emoji not in body, f"{label} contains keycap emoji {emoji}"


@pytest.mark.skipif(
    not _RELEASE_KIT_DIR.is_dir(),
    reason="reports/release_kit/ is gitignored in clean CI checkouts",
)
def test_social_kit_x_and_linkedin_constraints() -> None:
    kit_text = (_RELEASE_KIT_DIR / "tenet_v3_high_conversion_social_kit.md").read_text(
        encoding="utf-8"
    )
    for heading, label in (
        ("### X Post #1", "X Post #1"),
        ("### X Post #2", "X Post #2"),
        ("### X Post #3", "X Post #3"),
    ):
        sec = _extract_section(kit_text, heading)
        blocks = _extract_fenced_blocks_with_pos(sec)
        assert len(blocks) == 2  # Main Post + Reply #1
        lang, body, pos = blocks[0]
        _assert_valid_x_block(lang, body, label=label)
        _assert_stated_counts_match_block(sec, pos, body, label=label)
        if label == "X Post #1":
            hook = "\n".join(body.splitlines()[:2])
            assert "Qwen3.6-35B-A3B" in hook and "-9.0 pts" in hook

    for heading, label in (
        ("### LinkedIn Post #1", "tenet_v3 LinkedIn Post #1"),
        ("### LinkedIn Post #2", "tenet_v3 LinkedIn Post #2"),
    ):
        sec = _extract_section(kit_text, heading)
        blocks = _extract_fenced_blocks_with_pos(sec)
        assert len(blocks) == 2  # Post Body + First Comment
        lang, body, pos = blocks[0]
        _assert_valid_linkedin_block(lang, body, label=label)
        _assert_stated_counts_match_block(sec, pos, body, label=label)

    # Verify r/LocalLLaMA table has zero missing '—' cells on Qwen3.6-35B-A3B
    reddit_sec = _extract_section(kit_text, "## PART 3 — `r/LocalLLaMA`")
    for line in reddit_sec.splitlines():
        if line.startswith("|") and ("Qwen3.6" in line or "Naive Abliteration" in line):
            assert " — " not in line, f"missing benchmark cell in r/LocalLLaMA row: {line}"

    fixes_text = (_RELEASE_KIT_DIR / "published_posts_and_hf_article_fixes.md").read_text(
        encoding="utf-8"
    )
    for heading, label in (
        ("## 4) LinkedIn Post", "published_fixes LinkedIn Post #1"),
        ("## 5) LinkedIn Post", "published_fixes LinkedIn Post #2"),
    ):
        sec = _extract_section(fixes_text, heading)
        blocks = _extract_fenced_blocks_with_pos(sec)
        assert len(blocks) == 1
        lang, body, pos = blocks[0]
        _assert_valid_linkedin_block(lang, body, label=label)
        _assert_stated_counts_match_block(sec, pos, body, label=label)

    nebius_text = (_RELEASE_KIT_DIR / "nebius_infra_and_strata_case_study.md").read_text(
        encoding="utf-8"
    )
    nebius_x = _extract_section(nebius_text, "## 1. X / Twitter Standalone Post")
    nx_blocks = _extract_fenced_blocks_with_pos(nebius_x)
    assert len(nx_blocks) == 2
    _assert_valid_x_block(nx_blocks[0][0], nx_blocks[0][1], label="nebius X Post")
    _assert_stated_counts_match_block(
        nebius_x, nx_blocks[0][2], nx_blocks[0][1], label="nebius X Post"
    )

    nebius_li = _extract_section(nebius_text, "## 2. LinkedIn Post")
    nli_blocks = _extract_fenced_blocks_with_pos(nebius_li)
    assert len(nli_blocks) == 1
    _assert_valid_linkedin_block(nli_blocks[0][0], nli_blocks[0][1], label="nebius LinkedIn Post")
    _assert_stated_counts_match_block(
        nebius_li, nli_blocks[0][2], nli_blocks[0][1], label="nebius LinkedIn Post"
    )


def test_utf16_and_validator_edge_cases() -> None:
    assert _utf16_units("") == 0
    # BMP characters count as 1 unit; supplementary astral emoji counts as 2 UTF-16 units
    assert _utf16_units("A\r\nB") == 3
    assert _utf16_units("🔬") == 2

    valid_hf = "a" * 500
    _assert_valid_hf_post_block("text", valid_hf, "valid_hf")

    with pytest.raises(AssertionError, match="UTF-16 length 1401"):
        _assert_valid_hf_post_block("text", "a" * 1401, "overflow_hf")
    with pytest.raises(AssertionError, match="plain ```text fence"):
        _assert_valid_hf_post_block("markdown", valid_hf, "wrong_fence")
    with pytest.raises(AssertionError, match="unsupported '\\*'"):
        _assert_valid_hf_post_block("text", valid_hf + " **bold**", "bold_hf")
    with pytest.raises(AssertionError, match="unsupported '#' heading"):
        _assert_valid_hf_post_block("text", "### Title\n" + valid_hf, "heading_hf")
    with pytest.raises(AssertionError, match="Markdown table"):
        _assert_valid_hf_post_block("text", valid_hf + "\n| a | b |", "table_hf")
    with pytest.raises(AssertionError, match="internal codename"):
        _assert_valid_x_block("text", "Tenet v3 launches now!\n\n" + ("a" * 620), "jargon_hook")
