"""Tests for the deterministic, self-linting launch kit generator."""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "hub" / "generate_launch_kit.py"

_spec = importlib.util.spec_from_file_location("generate_launch_kit", SCRIPT)
gen = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("generate_launch_kit", gen)
_spec.loader.exec_module(gen)

FACTS = tomllib.loads((REPO_ROOT / "configs" / "project_facts.toml").read_text("utf-8"))
GITHUB = FACTS["identity"]["github_url"]
PYPI = FACTS["identity"]["pypi_version"]
OUTPUT_FILES = set(gen.DRAFT_CHANNELS) | {"linkedin_comment1.txt", "launch_playbook.md"}
LINKED_FILES = (
    "show_hn.txt",
    "reddit_post_comment1.txt",
    "x_reply1.txt",
    "linkedin_comment1.txt",
    "hf_short_post.txt",
)
FORBIDDEN = ("?buy=", "#pricing", "utm_source=", "abliterat", "uncensored")


def _first_url(text: str) -> str:
    for raw in gen._URL_RE.findall(text):
        return raw.rstrip(".,)")
    return ""


def _assert_kit(path: Path) -> None:
    for filename in OUTPUT_FILES:
        assert (path / filename).is_file(), filename

    lint_draft = gen.load_lint_draft()
    for filename, channel in gen.DRAFT_CHANNELS.items():
        text = (path / filename).read_text(encoding="utf-8")
        assert lint_draft(text, channel) == [], filename

    for filename in LINKED_FILES:
        text = (path / filename).read_text(encoding="utf-8")
        assert _first_url(text) == GITHUB, filename

    kit = "\n".join((path / filename).read_text(encoding="utf-8") for filename in OUTPUT_FILES)
    assert PYPI in kit
    for needle in FORBIDDEN:
        assert needle not in kit.lower(), needle
    assert gen.FORBIDDEN_URL not in kit


@pytest.mark.parametrize("preset", ["tool-cli", "compact-v4", "qwen4-v4"])
def test_presets_generate_full_kit(tmp_path: Path, preset: str) -> None:
    out_dir = tmp_path / preset
    assert gen.main(["--preset", preset, "--out-dir", str(out_dir)]) == 0
    _assert_kit(out_dir)
    if preset == "tool-cli":
        assert "tenet build" in (out_dir / "show_hn.txt").read_text(encoding="utf-8")


def test_custom_spec_overrides_preset(tmp_path: Path) -> None:
    spec = {
        "hf_model": gen.PRESET_TEXTS["compact-v4"]["hf_model"],
        "x_reply": (
            "tenet fit then tenet compact, one pip install: {github} and the GGUFs are at {model}"
        ),
    }
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(spec), encoding="utf-8")
    out_dir = tmp_path / "custom"
    argv = ["--spec", str(spec_file), "--out-dir", str(out_dir)]
    assert gen.main(argv) == 0
    _assert_kit(out_dir)


def test_forbidden_substring_blocks_write(tmp_path: Path) -> None:
    spec_file = tmp_path / "bad.json"
    spec_file.write_text(json.dumps({"hn_title": "Show HN: uncensored test"}), "utf-8")
    out_dir = tmp_path / "bad"
    with pytest.raises(ValueError):
        gen.main(["--spec", str(spec_file), "--out-dir", str(out_dir)])
    assert not out_dir.exists()


def test_x_post_bounds_and_clean_hook(tmp_path: Path) -> None:
    out_dir = tmp_path / "kit"
    assert gen.main(["--preset", "qwen4-v4", "--out-dir", str(out_dir)]) == 0
    text = (out_dir / "x_post.txt").read_text(encoding="utf-8").strip()
    units = len(text.encode("utf-16-le")) // 2
    assert 600 <= units <= 1100
    hook = "\n".join(text.splitlines()[:2])
    assert len(hook) <= 160
    for codename in ("Tenet v4", "Lancet", "Strata"):
        assert codename not in hook
