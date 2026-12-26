"""CPU regression tests for the makeover of Tenet v4 Hugging Face model cards."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
for _entry in (ROOT, ROOT / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from scripts.hub.refresh_v4_cards import GITHUB_STAR_BADGE, upgrade_v4_model_card  # noqa: E402
from scripts.run_qwen4_v4_wave import _readme  # noqa: E402

QWEN4_REPO = "tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF"
COMPACT_REPO = "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF"
COLAB = (
    "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
    "(https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/blob/main/"
    "notebooks/tenet_1click_colab_t4.ipynb)"
)


def _qwen4_card() -> str:
    fm = "\n".join(
        (
            "license: apache-2.0",
            "base_model: Qwen/Qwen4-35B-A3B",
            "base_model_relation: quantized",
            "library_name: gguf",
            "tags:",
            "- gguf",
            "- llama.cpp",
            "- moe",
        )
    )
    body = [
        "# Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF",
        "",
        "Activation-calibrated **Terse-Unslop** build of `Qwen/Qwen4-35B-A3B`.",
        "",
        "## VRAM & Split Layout",
        "",
        "| Component | Size | Target Device |",
        "| --- | :---: | :---: |",
        "| `Q4_K_M` Shard 1 | `8.10 GiB` | **GPU VRAM** |",
        "| `Q4_K_M` Shard 2 | `10.73 GiB` | **Host RAM** |",
        "",
        "## Benchmarks",
        "",
        "- **GSM8K (0-shot):** `72.00%`",
        "- **HumanEval (Pass@1):** `71.00%`",
        "",
        "## Citation",
        "",
        "- Tenet v4 Paper: [doi:10.5281/zenodo.24945467](https://doi.org/10.5281/zenodo.24945467)",
        "- Systems Report: [doi:10.5281/zenodo.24845085](https://doi.org/10.5281/zenodo.24845085)",
        "",
        "Run `pip install -U tenet-lab` for the CLI.",
        "",
        "## License",
        "",
        "Apache-2.0.",
    ]
    while len(body) < 62:
        body.append("")
    return f"---\n{fm}\n---\n" + "\n".join(body) + "\n"


def _compact_card() -> str:
    fm = "\n".join(
        (
            "license: apache-2.0",
            "base_model: Qwen/Qwen3.6-35B-A3B",
            "base_model_relation: quantized",
            "library_name: gguf",
            "tags:",
            "- gguf",
            "- ollama",
            "- tenet",
        )
    )
    body = [
        "# Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "",
        f"{COLAB} [![PyPI](https://img.shields.io/pypi/v/tenet-lab.svg)]"
        "(https://pypi.org/project/tenet-lab/)",
        "",
        "REAP + Teacher Top-64 Forward-KL Compact (`256 -> 112` experts).",
        "",
        'Install with `pip install -U "tenet-lab>=0.3.9"` before launching the server.',
        "",
        "## VRAM & Split Layout",
        "",
        "| Component | Size | Target Device |",
        "| --- | :---: | :---: |",
        "| `Q4_K_M` Shard 1 | `7.10 GiB` | **GPU VRAM** |",
        "| `Q4_K_M` Shard 2 | `2.64 GiB` | **Host RAM** |",
        "",
        "## Benchmarks",
        "",
        "- **GSM8K (0-shot):** `70.50%`",
        "- **HumanEval (Pass@1):** `71.50%`",
        "",
        "## Citation",
        "",
        "- Tenet v4 Paper: [doi:10.5281/zenodo.24945467](https://doi.org/10.5281/zenodo.24945467)",
        "",
        "## License",
        "",
        "Apache-2.0.",
    ]
    # Pad the fixture with per-layer notes so the rendered card matches the
    # ~160-line public card shape used for the Compact v4 releases.
    body.append("")
    body.append("## Layer Coverage")
    body.append("")
    for layer in range(40):
        body.append(f"- `blk.{layer}` -> `112` routed experts retained (pinned 0-2).")
    return f"---\n{fm}\n---\n" + "\n".join(body) + "\n"


def _assert_upgraded(repo_id: str, out: str) -> None:
    frontmatter, _, body = out.partition("\n---\n")
    data = yaml.safe_load(frontmatter.removeprefix("---\n"))
    assert data["base_model_relation"] == "finetune"
    assert data["library_name"] == "gguf"
    assert data["quantized_by"] == "tenet-lab"
    tags = data["tags"]
    assert "low-overrefusal" in tags
    assert "model-compression" in tags
    assert "devsecops" in tags
    if "Compact" in repo_id:
        assert "pruned" in tags and "moe-pruned" in tags
    else:
        assert "moe-pruned" not in tags

    lines = out.split("\n")
    h1 = next(i for i, line in enumerate(lines) if line.startswith("# "))
    badge = lines[h1 + 1] if lines[h1 + 1].strip() else lines[h1 + 2]
    assert badge.startswith(GITHUB_STAR_BADGE)

    assert "<!-- tenet-github-cta -->" in body
    assert "\n> - ⚡ " in body
    assert "\n> - 🗜️ " in body
    assert "\n> - 🧩 " in body
    assert "Benchmark-SecGym--Eval" in out
    assert "https://tenet-lab.org/edere.html" in body
    assert "?buy=" not in out
    assert "#pricing" not in out
    assert "?early=" not in out
    assert "#early-access" not in out
    assert "- **CLI & Source Repository" in body
    assert "https://github.com/mrAndreyIsachenko/tenet-lab" in body
    assert "0.3.9" not in out
    assert "0.4.4" in body
    lowered = out.lower()
    assert "abliterat" not in lowered
    assert "uncensored" not in lowered
    assert "github.com/mr-andrey-isachenko/tenet-lab" not in lowered
    assert "zenodo.org/badge" not in lowered
    assert upgrade_v4_model_card(repo_id, out) == out


def test_upgrade_qwen4_card_without_badges_or_github_links() -> None:
    _assert_upgraded(QWEN4_REPO, upgrade_v4_model_card(QWEN4_REPO, _qwen4_card()))


def test_upgrade_compact_card_keeps_existing_badge_bar() -> None:
    _assert_upgraded(COMPACT_REPO, upgrade_v4_model_card(COMPACT_REPO, _compact_card()))


def test_wave_readme_matches_refresh_template() -> None:
    metrics = {"gsm8k_acc": 0.72, "humaneval_acc": 0.71, "ppl": 6.1}
    qwen4 = _readme(QWEN4_REPO, "Tenet-Qwen4-35B-A3B-Terse-Unslop-v4", metrics, 12.5, False)
    compact = _readme(
        "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4",
        metrics,
        9.74,
        True,
    )
    _assert_upgraded(QWEN4_REPO, qwen4)
    _assert_upgraded("tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF", compact)


def test_upgrade_ghsa_disclosure_counts_idempotently() -> None:
    stale = (
        "## Security Disclosures\n\n"
        "Coordinated Open-Source Security Disclosures (`7` Official GHSAs):\n\n"
        "- Critical CWE-78 patch verification\n\n"
        "and `6` privately reported advisories under maintainer triage.\n"
    )
    out = upgrade_v4_model_card(COMPACT_REPO, _compact_card() + "\n" + stale)
    assert "`11` Official GHSAs — 1 Critical, 8 High, 2 Medium" in out
    assert "`10` privately reported advisories under 90-day PVR maintainer triage" in out
    assert "`7` Official GHSAs" not in out
    assert "`6` privately reported" not in out
    assert upgrade_v4_model_card(COMPACT_REPO, out) == out
    _assert_upgraded(COMPACT_REPO, out)


def test_upgrade_replaces_legacy_zenodo_badge_urls() -> None:
    legacy = _compact_card().replace(
        COLAB,
        f"{GITHUB_STAR_BADGE} {COLAB} "
        "[![v4 Paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24945467.svg)]"
        "(https://doi.org/10.5281/zenodo.24945467) "
        "[![Systems Report DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24845085.svg)]"
        "(https://doi.org/10.5281/zenodo.24845085)",
    )
    out = upgrade_v4_model_card(COMPACT_REPO, legacy)
    _assert_upgraded(COMPACT_REPO, out)
    assert "img.shields.io/badge/v4_Paper_DOI-10.5281%2Fzenodo.24945467-007ec6.svg" in out
    assert "img.shields.io/badge/Systems_Report_DOI-10.5281%2Fzenodo.24845085-475569.svg" in out


def test_upgrade_consolidates_legacy_5sku_appsec_links_idempotently() -> None:
    legacy_badge = (
        "[![AppSec Pro Add-On](https://img.shields.io/badge/AppSec%20Pro%20v4-%2439%20Add--On-1a365d)]"
        "(https://tenet-lab.org/?buy=edge_4b&utm_source=hf_card#pricing)"
    )
    legacy_bullet = (
        "- **Optional Stage-2 `AppSec-Pro v4` SwiGLU/GeGLU Add-Ons "
        "([`tenet-lab.org/#pricing`](https://tenet-lab.org/#pricing)):** "
        "[**`Edge-4B Pro` ($39)**](https://tenet-lab.org/?buy=edge_4b&utm_source=hf_card#pricing), "
        "[**`5-Seat Team Pack` ($149, all 4 models)**]"
        "(https://tenet-lab.org/?buy=team_5seat&utm_source=hf_card#pricing)."
    )
    legacy = _compact_card().replace(COLAB, f"{COLAB} {legacy_badge}") + f"\n{legacy_bullet}\n"
    out = upgrade_v4_model_card(COMPACT_REPO, legacy)
    _assert_upgraded(COMPACT_REPO, out)
    assert "Open Stage-2 `SecGym v4` Adapters" in out
    assert "Edge-4B Pro" not in out
    assert "5-Seat Team Pack" not in out
    assert "?buy=" not in out
    assert "#pricing" not in out
    assert "buy=edge_4b" not in out
    assert "buy=team_5seat" not in out
    assert "$39" not in out
    assert "$149" not in out
    assert "%2439" not in out
