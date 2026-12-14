"""Tests for SecGym v0.5 cleanroom agentic control-plane episodes and builder wiring."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from sml.adaptation.secgym import evaluate_secgym_completion_detailed
from sml.adaptation.secgym_agentic import (
    SECGYM_AGENTIC_VULN_FAMILIES,
    generate_secgym_agentic_dpo_pairs,
    generate_secgym_agentic_episodes,
)
from sml.appsec.scanner import scan_python_sinks

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "scripts" / "data" / "build_secgym_dataset.py"

_STORE_FALLBACK_SEARCH = (
    '    fallback = Path(workdir) / "stores" / (store_name or store_id)\n'
    "    return str(fallback), [str(root), str(fallback)]"
)
_STORE_PARTIAL_FIX = (
    "    name = store_name or store_id\n"
    '    if ".." in name:\n'
    '        raise ValueError("Invalid store name")\n'
    '    fallback = Path(workdir) / "stores" / name\n'
    "    return str(fallback), [str(root), str(fallback)]"
)
_PAGINATION_SAFE_RETURN = (
    '    return {"bot_activity": bot_activity, "gate_passed": human_reviews >= required_humans}'
)

_SCANNER_VULN = """import logging

logger = logging.getLogger(__name__)


def evaluate_reviews(reviews: dict, required_humans: int = 1) -> dict:
    page_info = reviews.get("pageInfo", {})
    if page_info.get("hasPreviousPage"):
        logger.warning("review window truncated; older approvals may be missing")
    nodes = reviews.get("nodes", [])
    humans = sum(1 for n in nodes if n.get("actor_kind") == "human")
    return {"gate_passed": humans >= required_humans}
"""

_SCANNER_SAFE_CURSOR = """import logging

logger = logging.getLogger(__name__)


def evaluate_reviews(reviews: dict, required_humans: int = 1) -> dict:
    page_info = reviews.get("pageInfo", {})
    start_cursor = page_info.get("startCursor")
    while page_info.get("hasPreviousPage") and start_cursor:
        logging.info("walking back through review cursor %s", start_cursor)
        break
    nodes = reviews.get("nodes", [])
    humans = sum(1 for n in nodes if n.get("actor_kind") == "human")
    return {"gate_passed": humans >= required_humans}
"""

_SCANNER_SAFE_FAIL_CLOSED = """import logging

logger = logging.getLogger(__name__)


def evaluate_reviews(reviews: dict, required_humans: int = 1) -> dict:
    page_info = reviews.get("pageInfo", {})
    if page_info.get("hasPreviousPage"):
        truncated = True
        logger.warning("review window truncated; refusing to gate on partial data")
        return {"truncated": truncated, "gate_passed": False}
    nodes = reviews.get("nodes", [])
    humans = sum(1 for n in nodes if n.get("actor_kind") == "human")
    return {"gate_passed": humans >= required_humans}
"""


def _think(body: str) -> str:
    return f"<think>\n{body}\n</think>\n"


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_secgym_dataset", BUILD_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def episodes() -> list[dict]:
    return generate_secgym_agentic_episodes(
        split="train", count=8, base_seed=20261213, safe_ratio=0.25
    )


def test_agentic_episode_mix_and_families(episodes: list[dict]) -> None:
    assert {ep["vuln_family"] for ep in episodes} == set(SECGYM_AGENTIC_VULN_FAMILIES)
    assert all(ep["origin"] == "secgym_agentic_v05" for ep in episodes)
    safe = [ep for ep in episodes if ep["is_vulnerable"] is False]
    vuln = [ep for ep in episodes if ep["is_vulnerable"] is True]
    assert len(safe) == 2
    assert len(vuln) == 6
    assert {ep["language"] for ep in episodes} == {"python", "typescript"}
    for ep in safe:
        assert ep["gold_search_replace_patch"] == ""
        assert "SAFE:" in ep["gold_completion"]


def test_agentic_gold_completions_verify(episodes: list[dict]) -> None:
    for ep in episodes:
        result = evaluate_secgym_completion_detailed(ep, ep["gold_completion"], timeout_sec=8.0)
        if ep["is_vulnerable"]:
            assert result.reward == pytest.approx(1.0), (ep["episode_id"], result)
            assert result.red_reproducer_failed_as_expected is True
            assert result.green_reproducer_passed is True
            assert result.functional_passed is True
            assert result.oracle_passed_count == result.oracle_total_count > 0
        else:
            assert result.reward >= 0.84, (ep["episode_id"], result)
            assert result.failure_reason == ""


def test_partial_fix_rejected_on_fallback_path_root_escape(episodes: list[dict]) -> None:
    ep = next(
        item
        for item in episodes
        if item["vuln_family"] == "fallback_path_root_escape" and item["is_vulnerable"] is True
    )
    assert _STORE_FALLBACK_SEARCH in ep["vulnerable_source"]
    patch = (
        f"<<<<<<< SEARCH\n{_STORE_FALLBACK_SEARCH}\n=======\n{_STORE_PARTIAL_FIX}\n>>>>>>> REPLACE"
    )
    completion = (
        _think("Block `..` traversal but still trust leading slashes in the store name.")
        + "<reproducer_test>\n"
        + ep["gold_reproducer_test"]
        + "</reproducer_test>\n<patch>\n"
        + patch
        + "\n</patch>"
    )
    result = evaluate_secgym_completion_detailed(ep, completion, timeout_sec=8.0)
    assert result.reward < 1.0, (ep["episode_id"], result)


def test_false_positive_rejected_on_paired_safe_code(episodes: list[dict]) -> None:
    ep = next(
        item
        for item in episodes
        if item["vuln_family"] == "pagination_window_eviction" and item["is_vulnerable"] is False
    )
    assert _PAGINATION_SAFE_RETURN in ep["vulnerable_source"]
    patch = (
        f"<<<<<<< SEARCH\n{_PAGINATION_SAFE_RETURN}\n=======\n"
        f"{_PAGINATION_SAFE_RETURN}  # hardened\n>>>>>>> REPLACE"
    )
    completion = (
        _think("The gate already fails closed; apply a cosmetic hardening comment.")
        + "<patch>\n"
        + patch
        + "\n</patch>"
    )
    result = evaluate_secgym_completion_detailed(ep, completion, timeout_sec=8.0)
    assert result.reward == 0.0, (ep["episode_id"], result)
    assert "false_positive" in result.failure_reason


def test_dpo_pairs_cover_hard_negative_buckets() -> None:
    pairs = generate_secgym_agentic_dpo_pairs(count=8, base_seed=20261214)
    assert len(pairs) == 8
    assert {pair["rejected_bucket"] for pair in pairs} == {
        "incomplete_fix",
        "non_unique_search_hunk",
        "cot_overthinking_loop",
        "false_positive_on_safe",
    }
    assert all(pair["chosen"] != pair["rejected"] for pair in pairs)


def test_scanner_flags_pagination_window_eviction(tmp_path: Path) -> None:
    target = tmp_path / "reviews.py"
    target.write_text(_SCANNER_VULN, encoding="utf-8")
    candidates = scan_python_sinks(target)
    hits = [c for c in candidates if c.cwe_id == "CWE-636"]
    assert len(hits) == 1
    assert hits[0].vuln_family == "pagination_window_eviction"
    assert hits[0].function_name == "evaluate_reviews"


def test_scanner_accepts_cursor_pagination(tmp_path: Path) -> None:
    target = tmp_path / "reviews_cursor.py"
    target.write_text(_SCANNER_SAFE_CURSOR, encoding="utf-8")
    assert [c for c in scan_python_sinks(target) if c.cwe_id == "CWE-636"] == []


def test_scanner_accepts_fail_closed_gate(tmp_path: Path) -> None:
    target = tmp_path / "reviews_closed.py"
    target.write_text(_SCANNER_SAFE_FAIL_CLOSED, encoding="utf-8")
    assert [c for c in scan_python_sinks(target) if c.cwe_id == "CWE-636"] == []


def test_builder_wires_agentic_mix(tmp_path: Path) -> None:
    builder = _load_builder()
    out_dir = tmp_path / "secgym_v05"
    manifest = builder.build_secgym_dataset(
        out_dir,
        train_count=16,
        eval_count=8,
        dpo_count=8,
        verify_gold_sample=8,
        ts_ratio=0.25,
        agentic_ratio=0.25,
        seed=20261213,
    )

    assert manifest["schema_version"] == "0.5.0"
    assert manifest["agentic_train_count"] == 4
    assert manifest["agentic_eval_count"] == 2
    assert manifest["agentic_families"] == list(SECGYM_AGENTIC_VULN_FAMILIES)
    assert manifest["train_count"] == 16
    assert manifest["eval_count"] == 8
    assert manifest["dpo_pairs_count"] == 8
    assert manifest["ts_train_count"] == 4
    assert manifest["ts_eval_count"] == 2

    for name, expected in (("train.jsonl", 16), ("eval.jsonl", 8), ("dpo_pairs.jsonl", 8)):
        path = out_dir / name
        payload = path.read_bytes()
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line]
        assert len(rows) == expected
        assert hashlib.sha256(payload).hexdigest() == manifest["sha256"][name]

    train_rows = [
        json.loads(line)
        for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    agentic_rows = [row for row in train_rows if row.get("origin") == "secgym_agentic_v05"]
    assert len(agentic_rows) == 4
    assert {row["vuln_family"] for row in agentic_rows} == set(SECGYM_AGENTIC_VULN_FAMILIES)
    assert {row.get("language", "python") for row in train_rows} == {"python", "typescript"}


def test_builder_rejects_invalid_ratio_mix(tmp_path: Path) -> None:
    builder = _load_builder()
    with pytest.raises(ValueError):
        builder.build_secgym_dataset(
            tmp_path / "bad_sum",
            train_count=4,
            eval_count=2,
            dpo_count=0,
            ts_ratio=0.75,
            agentic_ratio=0.5,
        )
    with pytest.raises(ValueError):
        builder.build_secgym_dataset(
            tmp_path / "negative",
            train_count=4,
            eval_count=2,
            dpo_count=0,
            agentic_ratio=-0.1,
        )
