"""Tests for the social-distribution anti-stylometry linter skill."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_SCRIPT = (
    REPO_ROOT / ".agents" / "skills" / "social-distribution" / "scripts" / "lint_social_draft.py"
)
EXAMPLES_MD = (
    REPO_ROOT / ".agents" / "skills" / "social-distribution" / "examples" / "before_after.md"
)
RELEASE_KIT = REPO_ROOT / "reports" / "release_kit" / "tenet_v3_high_conversion_social_kit.md"

_spec = importlib.util.spec_from_file_location("lint_social_draft", SKILL_SCRIPT)
lint_mod = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("lint_social_draft", lint_mod)
_spec.loader.exec_module(lint_mod)

lint_draft = lint_mod.lint_draft
main = lint_mod.main


def _extract_example(md_text: str, heading_prefix: str, fence_index: int) -> str:
    start = md_text.index(heading_prefix)
    end = md_text.find("\n## ", start + 1)
    if end == -1:
        end = len(md_text)
    section = md_text[start:end]
    fences = []
    lines = section.splitlines()
    open_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith("```") and open_idx is None:
            open_idx = i
        elif line.strip() == "```" and open_idx is not None:
            fences.append("\n".join(lines[open_idx + 1 : i]))
            open_idx = None
    return fences[fence_index]


def _has(violations: list[str], needle: str) -> bool:
    return any(needle in v for v in violations)


# reddit-comment BAD / GOOD


def test_reddit_comment_bad_example_fails() -> None:
    bad = _extract_example(EXAMPLES_MD.read_text(encoding="utf-8"), "### BAD", 0)
    violations = lint_draft(bad, "reddit-comment")
    assert violations, "BAD reddit-comment example must be rejected"
    assert _has(violations, "inline backtick")
    assert _has(violations, "colon-titled list")
    assert _has(violations, "em-dash")
    assert _has(violations, "llm template phrase")


def test_reddit_comment_good_example_passes() -> None:
    good = _extract_example(EXAMPLES_MD.read_text(encoding="utf-8"), "### GOOD", 0)
    assert lint_draft(good, "reddit-comment") == []


# reddit-post BAD / GOOD


def test_reddit_post_bad_example_fails() -> None:
    bad = _extract_example(EXAMPLES_MD.read_text(encoding="utf-8"), "### BAD (Triggers", 0)
    violations = lint_draft(bad, "reddit-post")
    assert violations, "BAD reddit-post example must be rejected"
    assert _has(violations, "markdown heading")
    assert _has(violations, "bold-titled list")
    assert _has(violations, "inline backtick")
    assert _has(violations, "em-dash")
    assert _has(violations, "llm sign-off")


def test_reddit_post_good_example_passes() -> None:
    good = _extract_example(
        EXAMPLES_MD.read_text(encoding="utf-8"),
        "### GOOD (Passes `lint_social_draft.py --channel reddit-post`",
        0,
    )
    assert lint_draft(good, "reddit-post") == []


# reddit-comment targeted rules


def test_reddit_comment_url_requires_allow_links() -> None:
    text = "weights are up on the hub now, q4 runs fine on 24 gb"
    assert lint_draft(text, "reddit-comment") == []
    with_url = text + " https://huggingface.co/example"
    assert lint_draft(with_url, "reddit-comment")
    assert lint_draft(with_url, "reddit-comment", allow_links=True) == []


def test_reddit_comment_word_count_cap() -> None:
    text = " ".join(["word"] * 96)
    assert "word count 96 > 95" in lint_draft(text, "reddit-comment")
    assert lint_draft(text, "reddit-comment", allow_long=True) == []


def test_reddit_comment_empty_rejected() -> None:
    assert lint_draft("", "reddit-comment") == ["empty draft"]
    assert lint_draft("   \n\t ", "reddit-comment") == ["empty draft"]


def test_reddit_comment_spaced_double_hyphen_fails() -> None:
    assert _has(lint_draft("kind of a mess -- but it works", "reddit-comment"), "em-dash")


def test_reddit_comment_smooth_llm_connector_fails() -> None:
    text = "the weights are fine though in practice the router gates drift a bit"
    assert _has(lint_draft(text, "reddit-comment"), "smooth llm connector")


# reddit-post GitHub-first star conversion


def test_reddit_post_rejects_commercial_links() -> None:
    buy = "tenet fit writes args https://github.com/mrAndreyIsachenko/tenet-lab?buy=1"
    assert _has(lint_draft(buy, "reddit-post"), "commercial/tracking url")
    tracking = "tenet fit writes args https://github.com/mrAndreyIsachenko/tenet-lab?utm_source=x"
    assert _has(lint_draft(tracking, "reddit-post"), "commercial/tracking url")
    pricing = (
        "tenet fit writes args https://github.com/mrAndreyIsachenko/tenet-lab "
        "https://example.com/#pricing"
    )
    assert _has(lint_draft(pricing, "reddit-post"), "commercial/tracking url")


def test_reddit_post_rejects_hf_first_url_order() -> None:
    text = (
        "tenet fit writes args https://huggingface.co/example "
        "https://github.com/mrAndreyIsachenko/tenet-lab"
    )
    assert _has(lint_draft(text, "reddit-post"), "must be the first url")


def test_reddit_post_rejects_link_bloat() -> None:
    text = (
        "tenet fit writes args https://github.com/mrAndreyIsachenko/tenet-lab "
        "https://huggingface.co/a https://huggingface.co/b https://huggingface.co/c"
    )
    assert _has(lint_draft(text, "reddit-post"), "link bloat")


def test_reddit_post_requires_tenet_cli_when_linked() -> None:
    text = "weights at https://github.com/mrAndreyIsachenko/tenet-lab"
    assert _has(lint_draft(text, "reddit-post"), "missing tenet CLI command")


def test_reddit_post_github_first_launch_comment_passes() -> None:
    text = (
        "tenet fit writes the llama-server args for your card. weights are at "
        "https://github.com/mrAndreyIsachenko/tenet-lab and the GGUFs are at "
        "https://huggingface.co/example."
    )
    assert lint_draft(text, "reddit-post") == []


# x


X_VALID = (
    "Community abliterated Qwen3.6-35B-A3B loses 9.0 pts on MMLU-Pro and 5.0 pts on"
    " MATH-500 across 3,566 vLLM prompts.\n\n"
    "Standard refusal removal subtracts one global direction from every expert, so cold"
    " math and code experts get corrupted even when they never fired on a refusal template.\n\n"
    "For v3 I logged router firing rates after thinking tokens on refusals versus math,"
    " code, and SQL prompts, then edited only the experts that disproportionately fire on"
    " refusals.\n\n"
    "That leaves 90.1% of experts untouched at zero bit changes, keeps every router gate in"
    " FP16 across the GGUF ladder, and lands at 74.6% MMLU-Pro plus 82.4% MATH-500 on a"
    " single 24GB GPU."
)


def test_x_valid_post_passes() -> None:
    assert lint_draft(X_VALID, "x") == []


def test_x_post_too_short_fails() -> None:
    assert _has(lint_draft("short post", "x"), "post utf16 length")


def test_x_post_outbound_url_hashtag_and_asterisk_fail() -> None:
    text = X_VALID + "\n\nhttps://example.com #tag *bold* `code` 1\u20e3"
    violations = lint_draft(text, "x")
    assert _has(violations, "outbound url")
    assert _has(violations, "hashtag")
    assert _has(violations, "asterisk")
    assert _has(violations, "backtick")
    assert _has(violations, "keycap emoji")


def test_x_reply_mode_allows_short() -> None:
    assert lint_draft("short reply", "x", is_reply=True) == []
    assert _has(lint_draft("x" * 300, "x", is_reply=True), "reply utf16 length")


def test_x_hook_length_and_internal_jargon() -> None:
    jargon = "Tenet v3 " + "a" * 700
    assert _has(lint_draft(jargon, "x"), "internal jargon in hook")
    long_hook = "b" * 200 + "\n\n" + "c" * 700
    assert _has(lint_draft(long_hook, "x"), "hook length")


# x-links (Reply #1 link block)


def test_x_links_valid_reply_passes() -> None:
    text = "tenet fit https://github.com/mrAndreyIsachenko/tenet-lab"
    assert lint_draft(text, "x-links") == []


def test_x_links_length_bounds() -> None:
    too_long = "x" * 250 + " https://github.com/mrAndreyIsachenko/tenet-lab"
    assert _has(lint_draft(too_long, "x-links"), "utf16 length")
    assert _has(lint_draft("tenet fit is live", "x-links"), "must include at least one url")


def test_x_links_requires_github_first() -> None:
    text = "https://huggingface.co/example https://github.com/mrAndreyIsachenko/tenet-lab"
    assert _has(lint_draft(text, "x-links"), "must be the first url")


def test_x_links_rejects_commercial_urls() -> None:
    text = "https://github.com/mrAndreyIsachenko/tenet-lab?utm_source=x"
    assert _has(lint_draft(text, "x-links"), "commercial/tracking url")


# show-hn


SHOW_HN_VALID = (
    "Show HN: Tenet router selective abliteration for local MoE models\n\n"
    "tenet fit writes llama-server args for your GPU, and the weights plus CLI "
    "are at https://github.com/mrAndreyIsachenko/tenet-lab"
)


def test_show_hn_valid_launch_passes() -> None:
    assert lint_draft(SHOW_HN_VALID, "show-hn") == []


def test_show_hn_title_prefix_and_length() -> None:
    assert _has(lint_draft("Tenet launch\n\n" + SHOW_HN_VALID, "show-hn"), "Show HN title")
    long_title = "Show HN: " + "a" * 80 + "\n\n" + SHOW_HN_VALID
    assert _has(lint_draft(long_title, "show-hn"), "Show HN title")


def test_show_hn_limits_urls_and_requires_github_first() -> None:
    bloat = SHOW_HN_VALID + " https://huggingface.co/a https://huggingface.co/b"
    assert _has(lint_draft(bloat, "show-hn"), "link bloat")
    hf_first = (
        "Show HN: Tenet local launch\n\n"
        "tenet fit writes args https://huggingface.co/a "
        "https://github.com/mrAndreyIsachenko/tenet-lab"
    )
    assert _has(lint_draft(hf_first, "show-hn"), "must be the first url")


def test_show_hn_requires_tenet_cli_and_clean_prose() -> None:
    no_cli = "Show HN: Tenet local launch\n\nhttps://github.com/mrAndreyIsachenko/tenet-lab"
    assert _has(lint_draft(no_cli, "show-hn"), "missing tenet CLI command")
    dirty = SHOW_HN_VALID + "\n\n### heading\n*bold* `code` \u2014 done"
    violations = lint_draft(dirty, "show-hn")
    assert _has(violations, "markdown heading")
    assert _has(violations, "asterisk")
    assert _has(violations, "inline backtick")
    assert _has(violations, "em-dash")


# linkedin


LI_VALID = (
    "Running an independent lab solo taught me one cloud rule: idle GPUs burn budgets,"
    " not hourly rates.\n\n"
    "Without a compute grant, the real money pit is keeping big GPU nodes alive while"
    " scripts download weights, rewrite hundreds of gigabytes of shards, or sit idle after"
    " a benchmark finishes at 3 AM.\n\n"
    "While shipping a five model release across 335 GiB and 147 shards, I built around"
    " three boundaries. I capture activations inside a short VRAM window, unload the GPU"
    " before touching disk, and let a scoped service account stop the machine the second"
    " evaluations and uploads finish.\n\n"
    "Right sizing matters too. A single H200 handles the smaller models, while preemptible"
    " eight GPU nodes spin up only for the large checkpoints and parallel benchmarks, then"
    " disappear.\n\n"
    "Total idle billing across 28 repos and 32,600 downloads stayed at zero, and that is"
    " the whole trick: decouple capture from disk surgery and never leave a machine"
    " running unattended overnight."
)


def test_linkedin_valid_post_passes() -> None:
    assert lint_draft(LI_VALID, "linkedin") == []


def test_linkedin_char_count_bounds() -> None:
    assert _has(lint_draft("x" * 100, "linkedin"), "char count")
    assert _has(lint_draft("word " * 400, "linkedin"), "char count")


def test_linkedin_hook_length() -> None:
    text = "h" * 200 + "\n\n" + "a" * 800
    assert _has(lint_draft(text, "linkedin"), "hook length")


def test_linkedin_markdown_artifacts_fail() -> None:
    text = LI_VALID + "\n\n**bold** `code` [x](https://e.co) #tag 1\u20e3\n### Head"
    violations = lint_draft(text, "linkedin")
    assert _has(violations, "asterisk")
    assert _has(violations, "backtick")
    assert _has(violations, "markdown link")
    assert _has(violations, "hashtag")
    assert _has(violations, "markdown heading")
    assert _has(violations, "keycap emoji")


# hf-post


HF_VALID = (
    "Tenet v3 ships five router selective MoE checkpoints from 26B to 125B under"
    " Apache-2.0, with GGUFs from IQ4_XS to Q8_0, FP16 router gates, and full vLLM eval"
    " JSONs. Router selective edits leave 90% or more of cold experts at zero bit changes,"
    " which keeps math and coding scores close to base while refusals drop to near zero."
)


def test_hf_post_valid_passes() -> None:
    assert lint_draft(HF_VALID, "hf-post") == []


def test_hf_post_length_and_markdown_fail() -> None:
    assert _has(lint_draft("word " * 400, "hf-post"), "utf16 length")
    violations = lint_draft(HF_VALID + "\n\n*bold*\n### Head\n| a | b |", "hf-post")
    assert _has(violations, "asterisk")
    assert _has(violations, "markdown heading")
    assert _has(violations, "markdown table")


# CLI


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = tmp_path / "good.txt"
    good.write_text("weights are up on the hub now, q4 runs fine on 24 gb", encoding="utf-8")
    bad = tmp_path / "bad.txt"
    bad.write_text("### heading\n`code`", encoding="utf-8")

    assert main(["--channel", "reddit-comment", "--file", str(good)]) == 0
    assert "OK (reddit-comment)" in capsys.readouterr().out
    assert main(["--channel", "reddit-comment", "--file", str(bad)]) == 1
    assert capsys.readouterr().err


def test_cli_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO("weights are up on the hub now, q4 runs fine on 24 gb"),
    )
    assert main(["--channel", "reddit-comment", "--stdin"]) == 0


# release kit


def _extract_part3_body(kit_text: str) -> str:
    lines = kit_text.splitlines()
    start = next((i for i, line in enumerate(lines) if "PART 3" in line), 0)
    marker = next(
        (i for i in range(start, len(lines)) if "Post Markdown Body" in lines[i]),
        None,
    )
    if marker is None:
        return ""
    open_idx = next(
        (i for i in range(marker, len(lines)) if lines[i].strip().startswith("```")),
        None,
    )
    if open_idx is None:
        return ""
    close_idx = next(
        (i for i in range(open_idx + 1, len(lines)) if lines[i].strip() == "```"),
        len(lines),
    )
    return "\n".join(lines[open_idx + 1 : close_idx])


def test_release_kit_part3_body_passes_reddit_post() -> None:
    if not RELEASE_KIT.exists():
        return
    body = _extract_part3_body(RELEASE_KIT.read_text(encoding="utf-8"))
    if not body.strip():
        return
    assert lint_draft(body, "reddit-post", allow_hf_first=True) == []


# slack


SLACK_CLEAN_EN = (
    "Morning everyone, the new routing table shipped last night. Latency dropped to"
    " 180 ms and the error rate is flat at 0.2 percent. I will post the dashboard"
    " link in this channel after lunch."
)
SLACK_CLEAN_RU = (
    "Всем привет, вчера выкатили новую таблицу маршрутизации. Задержка упала до"
    " 180 мс, доля ошибок держится на уровне 0.2 процента. Ссылку на дашборд"
    " пришлю в канал после обеда."
)


def test_slack_clean_announcements_pass() -> None:
    assert lint_draft(SLACK_CLEAN_EN, "slack") == []
    assert lint_draft(SLACK_CLEAN_RU, "slack") == []


def test_slack_rejects_llm_brochure_formatting() -> None:
    bad = (
        "### Итоги недели\n\n"
        "- **Скорость:** выросла на 20%\n\n"
        "Запускаем `v2` сегодня — подробности позже 🧵👇"
    )
    violations = lint_draft(bad, "slack")
    assert _has(violations, "markdown heading")
    assert _has(violations, "bold-titled list item")
    assert _has(violations, "inline backtick")
    assert _has(violations, "em-dash")
    assert _has(violations, "llm sign-off or thread emoji")


# neural


CLEAN_COMMENT = "weights are up on the hub now, q4 runs fine on 24 gb"


def test_neural_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lint_mod, "score_neural", lambda _text: {"editlens": 0.20})
    assert lint_draft(CLEAN_COMMENT, "reddit-comment", neural=True) == []

    monkeypatch.setattr(lint_mod, "score_neural", lambda _text: {"editlens": 0.90})
    violations = lint_draft(CLEAN_COMMENT, "reddit-comment", neural=True)
    assert _has(violations, "neural editlens score 0.900 > 0.55")

    monkeypatch.setattr(lint_mod, "score_neural", lambda _text: {"ru_modernbert": 0.80})
    violations = lint_draft(CLEAN_COMMENT, "reddit-comment", neural=True)
    assert _has(violations, "neural ru_modernbert score 0.800 > 0.35")

    monkeypatch.setattr(lint_mod, "score_neural", lambda _text: {"desklib": 0.70})
    violations = lint_draft(CLEAN_COMMENT, "reddit-comment", neural=True)
    assert _has(violations, "neural desklib score 0.700 > 0.50")


def test_cli_neural_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    draft = tmp_path / "draft.txt"
    draft.write_text(CLEAN_COMMENT, encoding="utf-8")
    monkeypatch.setattr(lint_mod, "score_neural", lambda _text: {"editlens": 0.20})
    base = ["--channel", "reddit-comment", "--file", str(draft), "--neural"]
    assert main(base) == 0
    assert "editlens=0.200" in capsys.readouterr().out
    assert main(base + ["--max-editlens", "0.10"]) == 1
    assert capsys.readouterr().err


# stylome


STYLOME_PUBLIC = ("The public benchmark table is live on the hub now. " * 6).strip()


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._payload


def _record_no_network(monkeypatch: pytest.MonkeyPatch, calls: list) -> None:
    def fake(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))
        raise AssertionError("urlopen must not be called")

    monkeypatch.setattr(lint_mod.urllib.request, "urlopen", fake)


def _capture_urlopen(monkeypatch: pytest.MonkeyPatch, payload: bytes, captured: dict) -> None:
    def fake(request: object, timeout: float | None = None) -> _FakeResponse:
        captured["request"] = request
        captured["timeout"] = timeout
        return _FakeResponse(payload)

    monkeypatch.setattr(lint_mod.urllib.request, "urlopen", fake)


def test_stylome_egress_guard_blocks_before_network(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    _record_no_network(monkeypatch, calls)
    monkeypatch.setenv("STYLOME_API_KEY", "test-key")

    slack = lint_draft(STYLOME_PUBLIC, "slack", stylome=True)
    assert _has(slack, "refusing to send internal")

    mvdi = lint_draft(
        "see https://mvdi.app/dashboard for details " * 8, "reddit-comment", stylome=True
    )
    assert _has(mvdi, "refusing to send internal")

    name = lint_draft("the medvidi release is live " * 10, "reddit-comment", stylome=True)
    assert _has(name, "refusing to send internal")
    assert calls == []


def test_stylome_length_window_and_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    _record_no_network(monkeypatch, calls)
    monkeypatch.setenv("STYLOME_API_KEY", "test-key")

    short = lint_draft("public note that is too short", "reddit-comment", stylome=True)
    assert _has(short, "requires 200..10000")
    assert calls == []

    monkeypatch.delenv("STYLOME_API_KEY", raising=False)
    missing = lint_draft(STYLOME_PUBLIC, "reddit-comment", stylome=True)
    assert _has(missing, "STYLOME_API_KEY is not set")
    assert calls == []


def test_stylome_payload_and_human_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}
    _capture_urlopen(monkeypatch, b'{"label": "human_written", "confidence": 0.93}', captured)
    monkeypatch.setenv("STYLOME_API_KEY", "test-key")

    assert lint_draft(STYLOME_PUBLIC, "reddit-comment", stylome=True) == []
    request = captured["request"]
    assert request.full_url == "https://stylome.io/api/v1/score"
    assert captured["timeout"] == 150.0
    assert json.loads(request.data) == {
        "text": STYLOME_PUBLIC,
        "model": "stylome-1.2-large",
        "operating_point": "0.01%",
    }
    assert "Idempotency-Key" not in request.headers
    assert "Idempotency-key" not in request.headers


def test_stylome_ai_edited_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}
    _capture_urlopen(monkeypatch, b'{"label": "ai_edited", "confidence": 0.88}', captured)
    monkeypatch.setenv("STYLOME_API_KEY", "test-key")

    violations = lint_draft(STYLOME_PUBLIC, "reddit-comment", stylome=True)
    assert _has(violations, "stylome verdict ai_edited")
    assert lint_draft(STYLOME_PUBLIC, "reddit-comment", stylome=True, allow_ai_edited=True) == []


def test_reddit_title_rejects_v0314_changelog_laundry_list() -> None:
    title = (
        "Fix Qwen3.6 True/None tool args, dropped mid-turn system prompts, and Gemma-4 "
        "thought-echo loops in local 20 GB .gguf headers in <5 ms in-place "
        "(tenet-lab v0.3.14, zero PyTorch)"
    )
    violations = lint_draft(title, "reddit-title")
    assert _has(violations, "title length")
    assert _has(violations, "title word count")
    assert _has(violations, "changelog version tag")
    assert _has(violations, "multi-item laundry list")


def test_reddit_title_accepts_focused_universal_hook() -> None:
    title = "Inspect and patch broken GGUF chat templates in <5 ms without downloading 20 GB"
    assert lint_draft(title, "reddit-title") == []


def test_repo_card_rejects_appsec_first_and_accepts_gguf_first() -> None:
    historical = (
        "Air-gapped vulnerability patching (tenet audit), ~52% Sparse MoE compaction "
        "(REAP + Forward-KL), zero-torch SFT/DPO dataset linter & CKA-guided "
        "GGUF/MLX/FP8 quantization CLI (pip install tenet-lab)."
    )
    violations = lint_draft(historical, "repo-card")
    assert _has(violations, "AppSec-first")

    focused = (
        "Zero-PyTorch GGUF X-ray & <5 ms header repair (tenet inspect), llama.cpp/Ollama "
        "VRAM planner (tenet fit), ~52% Sparse MoE compaction & CKA-GGUF/MLX/FP8 CLI "
        "(pip install tenet-lab)."
    )
    assert lint_draft(focused, "repo-card") == []


def test_visual_linter_social_card_blocks_sator_ecosystem_matrix(tmp_path: Path) -> None:
    script = (
        REPO_ROOT / ".agents" / "skills" / "engineering-visuals" / "scripts" / "lint_visual_spec.py"
    )
    spec = importlib.util.spec_from_file_location("lint_visual_spec", script)
    assert spec is not None and spec.loader is not None
    visual_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(visual_mod)

    svg = tmp_path / "card.svg"
    svg.write_text(
        '<svg><text font-size="24">WEIGHTS, AGENTS & METAL</text></svg>',
        encoding="utf-8",
    )
    assert visual_mod.lint_path(svg, social_card=True)
    json_card = tmp_path / "card.json"
    json_card.write_text('{"title": "retem-wire"}', encoding="utf-8")
    assert visual_mod.lint_path(json_card, social_card=True)
    clean = tmp_path / "raw-terminal.json"
    clean.write_text('{"title": "raw-terminal"}', encoding="utf-8")
    assert visual_mod.lint_path(clean, social_card=True) == []
