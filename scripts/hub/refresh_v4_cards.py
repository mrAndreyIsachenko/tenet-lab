#!/usr/bin/env python3
"""Deterministic, grant-safe Hugging Face model card upgrades for Tenet v4 repos."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

GITHUB_URL = "https://github.com/mrAndreyIsachenko/tenet-lab"
PYPI_VERSION = "0.3.14"
GITHUB_STAR_BADGE = (
    "[![GitHub Stars](https://img.shields.io/github/stars/mrAndreyIsachenko/tenet-lab"
    "?style=social&label=Star%20tenet-lab)](https://github.com/mrAndreyIsachenko/tenet-lab)"
)
PRO_PACK_BADGE = (
    "[![AppSec Pro Pack](https://img.shields.io/badge/AppSec_Pro_Pack-%2449_All_4_Models-1a365d.svg)]"
    "(https://tenet-lab.org/?buy=pro_pack&utm_source=hf_card#pricing)"
)
PRO_PACK_BULLET = (
    "- **Optional Stage-2 `AppSec-Pro v4` Pack & Team Air-Gapped CI "
    "([`tenet-lab.org/#pricing`](https://tenet-lab.org/#pricing)):** "
    "Subspace-orthogonal white-box vulnerability patching `.gguf` & PEFT LoRA + "
    "air-gapped `pytest` Docker runner — "
    "[**`AppSec Pro Pack` ($49 one-time, all 4 models)**]"
    "(https://tenet-lab.org/?buy=pro_pack&utm_source=hf_card#pricing) "
    "(`87.5%` `SecGym v0.3` `pass@4`, `83.3%` `vuln_pass@4`, `100.0%` `Paired-SAFE`) and "
    "[**`Team Air-Gapped CI` ($249/mo or $2,400/yr, unlimited devs & repos)**]"
    "(https://tenet-lab.org/?buy=team_ci_monthly&utm_source=hf_card#pricing)."
)
BADGE_LINE = " ".join(
    (
        GITHUB_STAR_BADGE,
        "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
        "(https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/blob/main/"
        "notebooks/tenet_1click_colab_t4.ipynb)",
        "[![PyPI](https://img.shields.io/pypi/v/tenet-lab.svg)]"
        "(https://pypi.org/project/tenet-lab/)",
        "[![v4 Paper DOI](https://img.shields.io/badge/v4_Paper_DOI-10.5281%2Fzenodo.24945467-007ec6.svg)]"
        "(https://doi.org/10.5281/zenodo.24945467)",
        "[![Systems Report DOI](https://img.shields.io/badge/Systems_Report_DOI-10.5281%2Fzenodo.24845085-475569.svg)]"
        "(https://doi.org/10.5281/zenodo.24845085)",
        "[![Website](https://img.shields.io/badge/Website-tenet--lab.org-0F172A.svg)]"
        "(https://tenet-lab.org)",
        "[![HF Collection](https://img.shields.io/badge/HF_Collection-Tenet_v4-FFD21E.svg)]"
        "(https://huggingface.co/collections/tenet-lab/"
        "tenet-v4-compact-moe-edge-cka-gguf-and-air-gapped-appsec-6b19215fdd229aa9a132f55c)",
        PRO_PACK_BADGE,
    )
)
CTA_MARKER = "<!-- tenet-github-cta -->"
EARLY_ACCESS_LINE = (
    "> 🎁 **Early Access ($0, No Card):** "
    "[**Claim $15 Free Foundry GPU Credits & Vote Next 16–24GB MoE**]"
    "(https://tenet-lab.org/?early=foundry_credits_15&utm_source=hf_card#early-access) · "
    "[**Free Sandbox-Verified Repo Security Audit (11 GHSAs)**]"
    "(https://tenet-lab.org/?early=free_repo_audit&utm_source=hf_card#early-access) · "
    "[**B2B Custom MoE Compaction (-50% GPU Cost)**]"
    "(https://tenet-lab.org/?early=custom_moe_b2b&utm_source=hf_card#early-access)"
)
COMPACT_V4_LINE = (
    "> 🗜️ **Need `<10 GiB` Compact / Edge v4 GGUFs (4–16 GB GPU / Mac)?** "
    "[Qwen4-16B-A3B (`10.1 GiB` GPU)](https://huggingface.co/tenet-lab/"
    "Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF) · "
    "[Qwen3.6-16B-A3B (`9.7 GiB`)](https://huggingface.co/tenet-lab/"
    "Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF) · "
    "[Gemma-4-14B-A4B (`9.7 GiB`)](https://huggingface.co/tenet-lab/"
    "Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF) · "
    "[Gemma-4-E4B (`5.0 GiB`, Apache-2.0)](https://huggingface.co/tenet-lab/"
    "Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF) · "
    "[Qwen3.5-4B (`2.6 GiB`)](https://huggingface.co/tenet-lab/"
    "Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF)"
)
CTA_QWEN4 = (
    "> ⚡ **Auto-tune GPU/CPU PLE split & inspect MoE quant health "
    "(`pip install -U tenet-lab`):** run `tenet llama-args` & `tenet inspect` — "
    f"[**⭐ Star `mrAndreyIsachenko/tenet-lab` on GitHub**]({GITHUB_URL}) for "
    "reproducible `REAP` compaction recipes and air-gapped `tenet audit`.\n"
    f"{COMPACT_V4_LINE}\n"
    f"{EARLY_ACCESS_LINE}"
)
CTA_EDGE = (
    "> ⚡ **Size VRAM, inspect MoE quant health, or prune checkpoints locally "
    "(`pip install -U tenet-lab`):** run `tenet fit`, `tenet inspect`, & `tenet compact` — "
    f"[**⭐ Star `mrAndreyIsachenko/tenet-lab` on GitHub**]({GITHUB_URL}) for "
    "reproducible `REAP` recipes and air-gapped `tenet audit`.\n"
    f"{COMPACT_V4_LINE}\n"
    f"{EARLY_ACCESS_LINE}"
)
FOOTER_PREFIX = "- **CLI & Source Repository"
FOOTER_LINE = f"{FOOTER_PREFIX} (`tenet-lab v{PYPI_VERSION}+`):** <{GITHUB_URL}>"
GRANT_SAFE_TAGS = (
    "lmstudio",
    "model-compression",
    "edge-ai",
    "low-overrefusal",
    "false-refusal-calibration",
    "devsecops",
)
COMPACT_TAGS = ("pruned", "moe-pruned", "expert-pruning", "compact-moe")
FORBIDDEN_TAG_SUBSTRINGS = ("abliterated", "abliteration", "uncensored")
V4_REPOS: tuple[str, ...] = (
    "tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF",
)
_FRONTMATTER = re.compile(r"^---\n(.*?)\n---\n?", re.DOTALL)
_CTA_BLOCK = re.compile(rf"^{re.escape(CTA_MARKER)}\n(?:>[^\n]*\n)*\n?", re.MULTILINE)


def _split_card(text: str) -> tuple[str | None, str]:
    match = _FRONTMATTER.match(text)
    if not match:
        return None, text
    return match.group(1), text[match.end() :]


def _upgrade_frontmatter(repo_id: str, raw: str) -> str:
    data: dict[str, Any] = yaml.safe_load(raw) or {}
    tags = [str(tag) for tag in (data.get("tags") or [])]
    tags = [tag for tag in tags if not any(bad in tag.lower() for bad in FORBIDDEN_TAG_SUBSTRINGS)]
    extra = GRANT_SAFE_TAGS + (COMPACT_TAGS if "Compact" in repo_id else ())
    for tag in extra:
        if tag not in tags:
            tags.append(tag)
    data["tags"] = tags
    data["base_model_relation"] = "finetune"
    data["quantized_by"] = "tenet-lab"
    data["library_name"] = "gguf"
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False)


def _h1_index(lines: list[str]) -> int | None:
    return next((i for i, line in enumerate(lines) if line.startswith("# ")), None)


def _insert_badge(body: str) -> str:
    lines = body.split("\n")
    h1 = _h1_index(lines)
    if h1 is None:
        return body
    nxt = h1 + 1
    while nxt < len(lines) and not lines[nxt].strip():
        nxt += 1
    if nxt < len(lines) and ("img.shields.io" in lines[nxt] or "[![Open In Colab]" in lines[nxt]):
        lines[nxt] = BADGE_LINE
        return "\n".join(lines)
    if nxt == h1 + 1:
        lines[h1 + 1 : h1 + 1] = ["", BADGE_LINE, ""]
    else:
        lines[h1 + 1 : h1 + 1] = ["", BADGE_LINE]
    return "\n".join(lines)


def _insert_cta(repo_id: str, body: str) -> str:
    body = _CTA_BLOCK.sub("", body)
    lines = body.split("\n")
    h1 = _h1_index(lines)
    if h1 is None:
        return body
    anchor = next(
        (
            i
            for i in range(h1 + 1, len(lines))
            if lines[i].startswith("## ") or lines[i].strip() == "---"
        ),
        None,
    )
    quote = CTA_QWEN4 if "Qwen4" in repo_id else CTA_EDGE
    block = f"{CTA_MARKER}\n{quote}\n"
    if anchor is None:
        return f"{body.rstrip(chr(10))}\n\n{block}\n"
    before = "\n".join(lines[:anchor]).rstrip("\n")
    after = "\n".join(lines[anchor:])
    return f"{before}\n\n{block}\n{after}"


def _upgrade_versions(body: str) -> str:
    body = body.replace(
        "https://zenodo.org/badge/DOI/10.5281/zenodo.24945467.svg",
        "https://img.shields.io/badge/v4_Paper_DOI-10.5281%2Fzenodo.24945467-007ec6.svg",
    ).replace(
        "https://zenodo.org/badge/DOI/10.5281/zenodo.24845085.svg",
        "https://img.shields.io/badge/Systems_Report_DOI-10.5281%2Fzenodo.24845085-475569.svg",
    )
    body = re.sub(
        r"https://zenodo\.org/badge/DOI/10\.5281/zenodo\.(\d+)\.svg",
        r"https://img.shields.io/badge/DOI-10.5281%2Fzenodo.\1-007ec6.svg",
        body,
    )
    body = re.sub(r"tenet-lab v0\.3\.\d+\+", f"tenet-lab v{PYPI_VERSION}+", body)
    body = body.replace(
        "Coordinated Open-Source Security Disclosures (`7` Official GHSAs):",
        "Coordinated Open-Source Security Disclosures "
        "(`11` Official GHSAs — 1 Critical, 8 High, 2 Medium):",
    ).replace(
        "and `6` privately reported advisories under maintainer triage",
        "and `10` privately reported advisories under 90-day PVR maintainer triage",
    )
    body = re.sub(
        r"\[!\[AppSec Pro Add-On\]\(https://img\.shields\.io/badge/[^)]+\)\]"
        r"\(https://tenet-lab\.org/\?buy=[a-z0-9_]+&utm_source=hf_card#pricing\)",
        PRO_PACK_BADGE,
        body,
    )
    body = re.sub(
        r"^- \*\*Optional Stage-2 `AppSec-Pro v4` SwiGLU/GeGLU Add-Ons[^\n]*$",
        PRO_PACK_BULLET,
        body,
        flags=re.MULTILINE,
    )
    return re.sub(r"tenet-lab>=\d+\.\d+\.\d+", f"tenet-lab>={PYPI_VERSION}", body)


def _ensure_footer(body: str) -> str:
    lines = body.split("\n")
    replaced = False
    out: list[str] = []
    for line in lines:
        if line.startswith(FOOTER_PREFIX):
            if not replaced:
                out.append(FOOTER_LINE)
                replaced = True
        else:
            out.append(line)
    if replaced:
        return f"{chr(10).join(out).rstrip(chr(10))}\n"
    return f"{chr(10).join(out).rstrip(chr(10))}\n{FOOTER_LINE}\n"


def upgrade_v4_model_card(repo_id: str, raw_markdown: str) -> str:
    frontmatter, body = _split_card(raw_markdown)
    body = _ensure_footer(_insert_cta(repo_id, _insert_badge(_upgrade_versions(body))))
    if frontmatter is None:
        return body
    return f"---\n{_upgrade_frontmatter(repo_id, frontmatter)}---\n{body}"


def _load_token(env_file: str | None) -> str:
    if env_file:
        for line in Path(env_file).read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.strip().split("=", 1)
                os.environ.setdefault(key, value.strip("\"'"))
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        raise SystemExit("HF_TOKEN is required (set it or pass --env-file)")
    return token


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upgrade Tenet v4 HF model cards.")
    parser.add_argument("--repo", action="append", dest="repos", default=None)
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=_load_token(args.env_file))
    repos = tuple(args.repos) if args.repos else V4_REPOS
    commit = "docs(card): unify AppSec Pro Pack ($49 all 4 models) & Team CI pricing links"
    for repo_id in repos:
        path = hf_hub_download(repo_id=repo_id, filename="README.md")
        raw = Path(path).read_text(encoding="utf-8")
        upgraded = upgrade_v4_model_card(repo_id, raw)
        if upgraded == raw:
            print(f"  {repo_id}: unchanged")
            continue
        if not args.apply:
            print(f"  {repo_id}: would update ({len(upgraded) - len(raw):+d} chars)")
            continue
        api.upload_file(
            path_or_fileobj=upgraded.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit,
        )
        print(f"  {repo_id}: updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
