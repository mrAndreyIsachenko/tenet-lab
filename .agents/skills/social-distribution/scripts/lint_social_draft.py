"""Deterministic anti-stylometry linter for social drafts.

Structural linting is 100% Python 3.12 stdlib. Optional neural scoring
(torch / transformers) is lazy-imported inside _load_neural_model, so the
default structural pass has zero ML import overhead.

Channels: reddit-comment, reddit-title, reddit-post, repo-card, x, x-links,
linkedin, hf-post, slack, show-hn.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

VALID_CHANNELS = (
    "reddit-comment",
    "reddit-title",
    "reddit-post",
    "repo-card",
    "x",
    "x-links",
    "linkedin",
    "hf-post",
    "slack",
    "show-hn",
)

CANONICAL_GITHUB_URL = "https://github.com/mrAndreyIsachenko/tenet-lab"
_EXTRACT_URLS_RE = re.compile(r"https?://\S+")
_COMMERCIAL_URL_RE = re.compile(r"(?i)(?:[?&]buy=|#pricing\b|polar\.sh|utm_source=)")
_TENET_CLI_RE = re.compile(
    r"\b(?:pip\s+install\s+(?:-U\s+)?tenet-lab"
    r"|uvx\s+--from\s+tenet-lab"
    r"|tenet\s+(?:build|fit|compact|quant|llama-args|audit|inspect|doctor|lint))\b"
)

_HEADING_RE = re.compile(r"^\s*#{1,6}\s+", re.M)
_FENCE_RE = re.compile(r"```.*?```", re.S)
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$", re.M)
_LINK_BULLET_RE = re.compile(r"^\s*-\s+[^:\n*`]+:\s+https?://\S+\s*$", re.M)
_URL_RE = re.compile(r"https?://")
_HASHTAG_RE = re.compile(r"(?<!\S)#[A-Za-z]\w*")
_MD_LINK_RE = re.compile(r"\[[^\]]+\]\([^)]+\)")
_COLON_TITLE_RE = re.compile(
    r"^\s*(?:[-*\u2022]|\d+[.)])\s*(?:\*\*)?[A-Z][A-Za-z0-9 /()_-]{2,45}(?:\*\*)?:\s+\S",
    re.M,
)
_BOLD_TITLE_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s*\*\*[^*\n]{2,60}\*\*", re.M)
_LLM_TEMPLATE_RE = re.compile(
    r"(?i)\b(?:curious\s+(?:about|if|whether|how)"
    r"|have\s+you\s+(?:tried|tested|considered)"
    r"|happy\s+to\s+share\b.*?\bif\s+useful"
    r"|would\s+love\s+to\s+hear\s+your\s+thoughts)"
)
_LLM_SIGNOFF_RE = re.compile(
    r"(?i)\b(?:happy\s+to\s+share\b.*?\bif\s+useful"
    r"|let\s+me\s+know\s+what\s+you\s+think"
    r"|delve\b)"
)
_SMOOTH_LLM_CONNECTOR_RE = re.compile(
    r"(?i)\b(?:"
    r"though\s+in\s+practice"
    r"|almost\s+as\s+much\s+as"
    r"|changes\s+the\s+feel\s+of"
    r"|at\s+the\s+end\s+of\s+the\s+day"
    r"|it(?:'s|\s+is)\s+worth\s+noting\s+that"
    r"|the\s+real\s+takeaway\s+here"
    r"|in\s+practice\s+what\s+matters"
    r")\b"
)
_INTERNAL_JARGON_RE = re.compile(
    r"(?i)\b(?:tenet\s+v\d|h1[4-9]|h2[0-9]|lancet|strata|gram-schmidt)\b"
)
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_THREAD_EMOJI_RE = re.compile("[\U0001f9f5\U0001f447]")

_STYLOME_URL = "https://stylome.io/api/v1/score"
_INTERNAL_EGRESS_RE = re.compile(r"(?i)\b(?:mvdi\.app|medvidi|\.svc\.cluster\.local)\b")
_NEURAL_CACHE: dict[str, object] = {}


def utf16_units(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def _strip_fences(text: str) -> str:
    return _FENCE_RE.sub("", text)


def _hook_block(text: str) -> str:
    """First paragraph (up to first blank line), capped at the first 2 lines."""
    lines = text.strip().splitlines()
    block: list[str] = []
    for line in lines[:2]:
        if not line.strip():
            break
        block.append(line)
    return "\n".join(block)


def _check_github_first_links(
    text: str,
    *,
    max_urls: int,
    require_cli_when_linked: bool = False,
    allow_hf_first: bool = False,
) -> list[str]:
    """Enforce GitHub-star conversion invariants on launch links."""
    violations: list[str] = []
    urls = [url.rstrip(".,)") for url in _EXTRACT_URLS_RE.findall(text)]

    for url in urls:
        if _COMMERCIAL_URL_RE.search(url):
            violations.append(
                "commercial/tracking url in community launch "
                "(kills GitHub star conversion & triggers spam filters)"
            )

    if urls:
        if len(urls) > max_urls:
            violations.append(
                f"link bloat: {len(urls)} > {max_urls} outbound urls dilutes GitHub star CTR"
            )
        if not allow_hf_first and not urls[0].startswith(CANONICAL_GITHUB_URL):
            violations.append(
                "github repo https://github.com/mrAndreyIsachenko/tenet-lab must be the first url"
            )
        if require_cli_when_linked and not _TENET_CLI_RE.search(text):
            violations.append(
                "missing tenet CLI command (show tenet fit/compact/llama-args/inspect "
                "so readers have a utility reason to star GitHub)"
            )
    return violations


def _lint_reddit_comment(text: str, *, allow_links: bool, allow_long: bool) -> list[str]:
    violations: list[str] = []
    prose = _strip_fences(text)

    if "`" in prose:
        violations.append("inline backtick in prose (wrap nothing in ` inside comments)")
    if "\u2014" in text or re.search(r"(?<!\S)--(?!\S)", text):
        violations.append("em-dash or spaced double-hyphen")
    if _HEADING_RE.search(prose):
        violations.append("markdown heading")
    if _COLON_TITLE_RE.search(prose):
        violations.append("colon-titled list item")
    if _LLM_TEMPLATE_RE.search(text):
        violations.append("llm template phrase (curious if / have you tried / happy to share)")
    if _SMOOTH_LLM_CONNECTOR_RE.search(text):
        violations.append("smooth llm connector phrase (stylome trigger)")
    if not allow_links and _URL_RE.search(text):
        violations.append("outbound url (pass --allow-links to permit)")
    if not allow_long and len(text.split()) > 95:
        violations.append(f"word count {len(text.split())} > 95")
    return violations


def _lint_reddit_title(text: str, *, allow_long: bool = False) -> list[str]:
    violations: list[str] = []
    stripped = text.strip()

    if "\n" in stripped:
        violations.append("multiline reddit title (must be a single line)")
    if not allow_long:
        if len(stripped) > 110:
            violations.append(
                f"title length {len(stripped)} > 110 chars (changelog-wall titles kill feed CTR)"
            )
        if len(stripped.split()) > 16:
            violations.append(
                f"title word count {len(stripped.split())} > 16 (lead with 1 universal hook)"
            )
    if re.search(r"(?i)\bv?\d+\.\d+\.\d+\b", stripped):
        violations.append(
            "changelog version tag in title "
            "(looks like routine point-release noise; lead with user outcome)"
        )
    if stripped.count(",") >= 2 and re.search(r"\band\b", stripped, re.I):
        violations.append(
            "multi-item laundry list in title "
            "(focus on 1 universal pain, move extra fixes to Comment #1)"
        )
    if "`" in stripped:
        violations.append("inline backtick in title")
    if "\u2014" in stripped or re.search(r"(?<!\S)--(?!\S)", stripped):
        violations.append("em-dash or spaced double-hyphen in title")
    if _URL_RE.search(stripped):
        violations.append("outbound url in title")
    if _INTERNAL_JARGON_RE.search(stripped):
        violations.append("internal lab codename in title")
    return violations


def _lint_repo_card(text: str) -> list[str]:
    """Validate GitHub About / og:description for LocalLLaMA & LLM launches."""
    violations: list[str] = []
    stripped = text.strip()

    if "\n" in stripped:
        violations.append("multiline repo description")
    if len(stripped) > 200:
        violations.append(
            f"repo description length {len(stripped)} > 200 chars (truncates in Reddit/X cards)"
        )
    if re.search(
        r"(?i)^\s*(?:air-gapped\s+vulnerability|vulnerability\s+patching|devsecops|sarif\b)",
        stripped,
    ):
        violations.append(
            "AppSec-first repo description kills LocalLLaMA/LLM conversion "
            "(lead with GGUF/MoE/local LLM tooling)"
        )
    if not re.search(
        r"(?i)\b(?:gguf|llama\.cpp|llama-server|ollama|moe|local\s+llm|quantization)\b",
        stripped[:95],
    ):
        violations.append(
            "missing local-LLM keyword (GGUF/llama.cpp/Ollama/MoE) "
            "in first 95 chars of repo description"
        )
    return violations


def _lint_reddit_post(text: str, *, allow_long: bool, allow_hf_first: bool = False) -> list[str]:
    violations: list[str] = []
    without_fences = _strip_fences(text)
    kept_lines: list[str] = []
    for line in without_fences.splitlines():
        if _TABLE_LINE_RE.match(line):
            continue
        if _LINK_BULLET_RE.match(line):
            continue
        kept_lines.append(line)
    prose = "\n".join(kept_lines)

    if _HEADING_RE.search(prose):
        violations.append("markdown heading in prose")
    if _BOLD_TITLE_RE.search(prose):
        violations.append("bold-titled list item in prose")
    if "`" in prose:
        violations.append("inline backtick in prose")
    if "\u2014" in text:
        violations.append("em-dash")
    if _LLM_SIGNOFF_RE.search(text):
        violations.append("llm sign-off (happy to share / let me know / delve)")
    words = len(prose.split())
    if not allow_long and words > 240:
        violations.append(f"prose word count {words} > 240")
    violations.extend(
        _check_github_first_links(
            text,
            max_urls=3,
            require_cli_when_linked=True,
            allow_hf_first=allow_hf_first,
        )
    )
    return violations


def _lint_x(text: str, *, allow_long: bool, is_reply: bool) -> list[str]:
    violations: list[str] = []
    stripped = text.strip()
    units = utf16_units(stripped)

    if is_reply:
        if not (1 <= units <= 280):
            violations.append(f"reply utf16 length {units} outside 1..280")
    elif allow_long:
        if units < 600:
            violations.append(f"post utf16 length {units} < 600")
    elif not (600 <= units <= 1100):
        violations.append(f"post utf16 length {units} outside 600..1100")

    if _URL_RE.search(text):
        violations.append("outbound url (put links in Reply #1)")
    if _HASHTAG_RE.search(text):
        violations.append("hashtag")
    if "*" in text:
        violations.append("asterisk")
    if "`" in text:
        violations.append("backtick")
    if "\u20e3" in text:
        violations.append("keycap emoji")

    if not is_reply:
        hook = _hook_block(stripped)
        if utf16_units(hook) > 160:
            violations.append(f"hook length {utf16_units(hook)} > 160")
        if _INTERNAL_JARGON_RE.search(hook):
            violations.append("internal jargon in hook")
    return violations


def _lint_x_links(text: str, *, allow_hf_first: bool = False) -> list[str]:
    """Lint an X Reply #1 link block (links are allowed here)."""
    violations: list[str] = []
    stripped = text.strip()
    units = utf16_units(stripped)

    if not (1 <= units <= 280):
        violations.append(f"x-links utf16 length {units} outside 1..280")
    if "*" in text:
        violations.append("asterisk")
    if "`" in text:
        violations.append("backtick")
    if _HASHTAG_RE.search(text):
        violations.append("hashtag")

    urls = [url.rstrip(".,)") for url in _EXTRACT_URLS_RE.findall(text)]
    if not urls:
        violations.append("x-links reply must include at least one url")
    violations.extend(
        _check_github_first_links(
            text,
            max_urls=3,
            require_cli_when_linked=False,
            allow_hf_first=allow_hf_first,
        )
    )
    return violations


def _lint_show_hn(
    text: str, *, allow_long: bool = False, allow_hf_first: bool = False
) -> list[str]:
    """Lint a Hacker News Show HN launch."""
    violations: list[str] = []
    lines = text.strip().splitlines()
    first_line = lines[0].strip() if lines else ""
    if not first_line.startswith("Show HN: ") or len(first_line) > 80:
        violations.append("Show HN title must start with 'Show HN: ' and be <= 80 chars")

    prose = _strip_fences(text)
    if _HEADING_RE.search(prose):
        violations.append("markdown heading")
    if "*" in prose:
        violations.append("asterisk")
    if "`" in prose:
        violations.append("inline backtick in prose")
    if "\u2014" in text:
        violations.append("em-dash")
    if _LLM_SIGNOFF_RE.search(text):
        violations.append("llm sign-off (happy to share / let me know / delve)")

    words = len(prose.split())
    if not allow_long and words > 220:
        violations.append(f"prose word count {words} > 220")
    if CANONICAL_GITHUB_URL not in text:
        violations.append(
            "show-hn body must include https://github.com/mrAndreyIsachenko/tenet-lab"
        )

    violations.extend(
        _check_github_first_links(
            text,
            max_urls=2,
            require_cli_when_linked=True,
            allow_hf_first=allow_hf_first,
        )
    )
    return violations


def _lint_linkedin(text: str, *, allow_long: bool) -> list[str]:
    violations: list[str] = []
    body = text.strip()

    if not allow_long and not (900 <= len(body) <= 1600):
        violations.append(f"char count {len(body)} outside 900..1600")

    hook = body.split("\n\n", 1)[0].strip()
    if len(hook) > 180:
        violations.append(f"hook length {len(hook)} > 180")

    if "*" in text:
        violations.append("asterisk")
    if "`" in text:
        violations.append("backtick")
    if _MD_LINK_RE.search(text):
        violations.append("markdown link")
    if _HASHTAG_RE.search(text):
        violations.append("hashtag")
    if _HEADING_RE.search(text):
        violations.append("markdown heading")
    if "\u20e3" in text:
        violations.append("keycap emoji")
    return violations


def _lint_hf_post(text: str) -> list[str]:
    violations: list[str] = []
    body = text.strip()
    units = utf16_units(body)

    if not (1 <= units <= 1400):
        violations.append(f"utf16 length {units} outside 1..1400")
    if "*" in text:
        violations.append("asterisk")
    if _HEADING_RE.search(text):
        violations.append("markdown heading")
    if re.search(r"^\s*\|", text, re.M):
        violations.append("markdown table")
    return violations


def _lint_slack(text: str, *, allow_long: bool) -> list[str]:
    violations: list[str] = []
    without_fences = _strip_fences(text)
    prose = "\n".join(
        line for line in without_fences.splitlines() if not _TABLE_LINE_RE.match(line)
    )

    if _HEADING_RE.search(prose):
        violations.append("markdown heading in prose")
    if _BOLD_TITLE_RE.search(prose):
        violations.append("bold-titled list item in prose")
    if _COLON_TITLE_RE.search(prose):
        violations.append("colon-titled list item")
    if "`" in prose:
        violations.append("inline backtick in prose")
    if "\u2014" in text or re.search(r"(?<!\S)--(?!\S)", text):
        violations.append("em-dash or spaced double-hyphen")
    if _LLM_SIGNOFF_RE.search(text) or _THREAD_EMOJI_RE.search(text):
        violations.append("llm sign-off or thread emoji")
    if not allow_long and len(prose.split()) > 360:
        violations.append(f"prose word count {len(prose.split())} > 360")
    return violations


def _select_device() -> tuple[str, object]:
    import torch

    if torch.backends.mps.is_available():
        return "mps", torch
    if torch.cuda.is_available():
        return "cuda", torch
    return "cpu", torch


def _build_editlens() -> tuple[object, object, str]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    repo = "reneeice/editlens-qwen3-0.6b-repro"
    device, _ = _select_device()
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(repo)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(repo, dtype=dtype).to(device).eval()
    return model, tokenizer, device


def _build_ru_modernbert() -> tuple[object, object, list[dict]]:
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification, PreTrainedTokenizerFast

    repo = "toiletsandpaper/russian-ai-text-detector-modernbert"
    device, _ = _select_device()
    rules_path = Path(hf_hub_download(repo, "inference.json"))
    rules = json.loads(rules_path.read_text(encoding="utf-8"))["normalize"]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(repo, "tokenizer.json"),
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        unk_token="[UNK]",
        mask_token="[MASK]",
    )
    model = AutoModelForSequenceClassification.from_pretrained(repo).to(device).eval()
    return model, tokenizer, rules


def _build_desklib() -> tuple[object, object, str]:
    from torch import nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

    class DesklibAIDetectionModel(PreTrainedModel):
        config_class = AutoConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = AutoModel.from_config(config)
            self.classifier = nn.Linear(config.hidden_size, 1)
            self.post_init()

        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs[0]
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return self.classifier(pooled)

    repo = "desklib/ai-text-detector-v1.01"
    device, _ = _select_device()
    config = AutoConfig.from_pretrained(repo)
    tokenizer = AutoTokenizer.from_pretrained(repo)
    model = DesklibAIDetectionModel.from_pretrained(repo, config=config).to(device).eval()
    return model, tokenizer, device


def _load_neural_model(name: str, builder):
    cached = _NEURAL_CACHE.get(name)
    if cached is None:
        cached = builder()
        _NEURAL_CACHE[name] = cached
    return cached


def score_neural(text: str) -> dict[str, float]:
    """Run local neural AI-text detectors. Heavy: lazy-imports torch/transformers."""
    scores: dict[str, float] = {}
    _, torch = _select_device()

    model, tokenizer, dev = _load_neural_model("editlens", _build_editlens)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits.float()
    probs = torch.softmax(logits, dim=-1)[0]
    n_buckets = probs.shape[-1]
    scores["editlens"] = float(
        (probs * torch.arange(n_buckets, dtype=torch.float32, device=probs.device)).sum().item()
        / (n_buckets - 1)
    )

    if _CYRILLIC_RE.search(text):
        model, tokenizer, rules = _load_neural_model("ru_modernbert", _build_ru_modernbert)
        out = text[:8192]
        for rule in rules:
            out = re.sub(rule["pattern"], rule["replacement"], out, flags=re.MULTILINE)
        out = out.strip()
        inputs = tokenizer(out, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
        scores["ru_modernbert"] = float(torch.softmax(logits.float(), dim=-1)[0][1].item())

    alpha_chars = [ch for ch in text if ch.isalpha()]
    cyr_chars = sum(1 for ch in alpha_chars if _CYRILLIC_RE.search(ch))
    cyr_ratio = cyr_chars / len(alpha_chars) if alpha_chars else 0.0
    if cyr_ratio < 0.25:
        model, tok, dk_dev = _load_neural_model("desklib", _build_desklib)
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=768)
        inputs = {k: v.to(dk_dev) for k, v in inputs.items()}
        with torch.no_grad():
            logit = model(**inputs)
        scores["desklib"] = float(torch.sigmoid(logit).item())
    return scores


def check_neural_thresholds(
    scores: dict[str, float],
    *,
    max_editlens: float = 0.55,
    max_ru_ai: float = 0.35,
    max_en_ai: float = 0.50,
) -> list[str]:
    violations: list[str] = []
    if (v := scores.get("editlens")) is not None and v > max_editlens:
        violations.append(f"neural editlens score {v:.3f} > {max_editlens:.2f}")
    if (v := scores.get("ru_modernbert")) is not None and v > max_ru_ai:
        violations.append(f"neural ru_modernbert score {v:.3f} > {max_ru_ai:.2f}")
    if (v := scores.get("desklib")) is not None and v > max_en_ai:
        violations.append(f"neural desklib score {v:.3f} > {max_en_ai:.2f}")
    return violations


def score_stylome(
    text: str,
    *,
    channel: str,
    api_key: str | None = None,
    operating_point: str = "0.01%",
) -> dict[str, object]:
    """Score text against the external stylome.io oracle (public content only)."""
    if channel == "slack" or _INTERNAL_EGRESS_RE.search(text):
        raise ValueError(
            "refusing to send internal or confidential text to external stylome.io API"
        )
    key = (api_key if api_key is not None else os.environ.get("STYLOME_API_KEY", "")).strip()
    if not key:
        raise ValueError("STYLOME_API_KEY is not set")
    collapsed = re.sub(r"\s+", " ", text).strip()
    if not (200 <= len(collapsed) <= 10000):
        raise ValueError(
            f"stylome-1.2-large requires 200..10000 normalized chars, got {len(collapsed)}"
        )
    if operating_point not in ("0.01%", "0.1%"):
        raise ValueError(f"unknown operating point: {operating_point!r}")
    body = json.dumps(
        {"text": text, "model": "stylome-1.2-large", "operating_point": operating_point}
    ).encode("utf-8")
    request = urllib.request.Request(
        _STYLOME_URL,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=150.0) as response:
        return json.loads(response.read().decode("utf-8"))


def check_stylome_verdict(
    verdict: dict[str, object], *, allow_ai_edited: bool = False
) -> list[str]:
    allowed = {"human_written", "ai_edited"} if allow_ai_edited else {"human_written"}
    label = verdict.get("label")
    if label not in allowed:
        return [f"stylome verdict {label} (confidence={verdict.get('confidence')})"]
    return []


def lint_draft(
    text: str,
    channel: str,
    *,
    allow_links: bool = False,
    allow_long: bool = False,
    is_reply: bool = False,
    neural: bool = False,
    max_editlens: float = 0.55,
    max_ru_ai: float = 0.35,
    max_en_ai: float = 0.50,
    stylome: bool = False,
    stylome_operating_point: str = "0.01%",
    allow_ai_edited: bool = False,
    allow_hf_first: bool = False,
    _scores_out: dict[str, float] | None = None,
) -> list[str]:
    if channel not in VALID_CHANNELS:
        raise ValueError(f"unknown channel: {channel!r}")
    if not text.strip():
        return ["empty draft"]

    if channel == "reddit-comment":
        violations = _lint_reddit_comment(text, allow_links=allow_links, allow_long=allow_long)
    elif channel == "reddit-title":
        violations = _lint_reddit_title(text, allow_long=allow_long)
    elif channel == "reddit-post":
        violations = _lint_reddit_post(text, allow_long=allow_long, allow_hf_first=allow_hf_first)
    elif channel == "repo-card":
        violations = _lint_repo_card(text)
    elif channel == "x":
        violations = _lint_x(text, allow_long=allow_long, is_reply=is_reply)
    elif channel == "x-links":
        violations = _lint_x_links(text, allow_hf_first=allow_hf_first)
    elif channel == "show-hn":
        violations = _lint_show_hn(text, allow_long=allow_long, allow_hf_first=allow_hf_first)
    elif channel == "linkedin":
        violations = _lint_linkedin(text, allow_long=allow_long)
    elif channel == "slack":
        violations = _lint_slack(text, allow_long=allow_long)
    else:
        violations = _lint_hf_post(text)

    if neural:
        scores = score_neural(text)
        if _scores_out is not None:
            _scores_out.update(scores)
        violations.extend(
            check_neural_thresholds(
                scores,
                max_editlens=max_editlens,
                max_ru_ai=max_ru_ai,
                max_en_ai=max_en_ai,
            )
        )
    if stylome:
        try:
            verdict = score_stylome(text, channel=channel, operating_point=stylome_operating_point)
            violations.extend(check_stylome_verdict(verdict, allow_ai_edited=allow_ai_edited))
        except (ValueError, urllib.error.URLError) as exc:
            violations.append(f"stylome error: {exc}")
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lint a social draft for anti-stylometry rules.")
    parser.add_argument("--channel", required=True, choices=VALID_CHANNELS)
    parser.add_argument("--file")
    parser.add_argument("--stdin", action="store_true")
    parser.add_argument("--allow-links", action="store_true")
    parser.add_argument("--long", dest="allow_long", action="store_true")
    parser.add_argument("--reply", action="store_true")
    parser.add_argument("--neural", action="store_true")
    parser.add_argument("--max-editlens", type=float, default=0.55)
    parser.add_argument("--max-ru-ai", type=float, default=0.35)
    parser.add_argument("--max-en-ai", type=float, default=0.50)
    parser.add_argument("--stylome", action="store_true")
    parser.add_argument("--stylome-operating-point", default="0.01%")
    parser.add_argument("--allow-ai-edited", action="store_true")
    parser.add_argument("--allow-hf-first", action="store_true")
    args = parser.parse_args(argv)

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.stdin:
        text = sys.stdin.read()
    else:
        print("error: pass --file or --stdin", file=sys.stderr)
        return 2

    neural_scores: dict[str, float] = {}
    violations = lint_draft(
        text,
        args.channel,
        allow_links=args.allow_links,
        allow_long=args.allow_long,
        is_reply=args.reply,
        neural=args.neural,
        max_editlens=args.max_editlens,
        max_ru_ai=args.max_ru_ai,
        max_en_ai=args.max_en_ai,
        stylome=args.stylome,
        stylome_operating_point=args.stylome_operating_point,
        allow_ai_edited=args.allow_ai_edited,
        allow_hf_first=args.allow_hf_first,
        _scores_out=neural_scores,
    )
    if violations:
        for violation in violations:
            print(violation, file=sys.stderr)
        return 1
    ok_line = f"OK ({args.channel})"
    if args.neural and neural_scores:
        ok_line += " scores " + " ".join(f"{k}={v:.3f}" for k, v in neural_scores.items())
    print(ok_line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
