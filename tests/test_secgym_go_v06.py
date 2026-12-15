"""SecGym v0.6 Go distributed-systems / Parallel-EVM differential family tests."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from sml.adaptation.secgym import evaluate_secgym_completion_detailed
from sml.adaptation.secgym_go import (
    SECGYM_GO_VULN_FAMILIES,
    generate_secgym_go_dpo_pairs,
    generate_secgym_go_episodes,
    inspect_secgym_go_safety,
    resolve_sandbox_go_bin,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BUILDER_PATH = _REPO_ROOT / "scripts" / "data" / "build_secgym_dataset.py"

_GO_AVAILABLE = resolve_sandbox_go_bin() is not None


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_secgym_dataset", _BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generate_go_episodes_shape_and_safe_twins():
    episodes = generate_secgym_go_episodes(
        split="train", count=8, base_seed=20261214, safe_ratio=0.25
    )
    assert len(episodes) == 8
    for ep in episodes:
        assert ep["origin"] == "secgym_go_v06"
        assert ep["language"] == "go"
        assert ep["task_type"] == "secgym_whitebox_v1"
    assert {ep["vuln_family"] for ep in episodes} == set(SECGYM_GO_VULN_FAMILIES)
    assert sum(1 for ep in episodes if not ep["is_vulnerable"]) == 2


@pytest.mark.skipif(not _GO_AVAILABLE, reason="Go toolchain not available")
@pytest.mark.parametrize("family", list(SECGYM_GO_VULN_FAMILIES))
def test_go_gold_completion_full_reward(family):
    episodes = generate_secgym_go_episodes(split="train", count=12, base_seed=20261214)
    ep = next(e for e in episodes if e["vuln_family"] == family and e["is_vulnerable"])
    breakdown = evaluate_secgym_completion_detailed(ep, ep["gold_completion"], timeout_sec=45.0)
    assert breakdown.reward == pytest.approx(1.0), breakdown.failure_reason


@pytest.mark.skipif(not _GO_AVAILABLE, reason="Go toolchain not available")
def test_go_safe_twin_rewards_and_false_positive():
    episodes = generate_secgym_go_episodes(split="train", count=8, base_seed=20261214)
    safe_ep = next(ep for ep in episodes if not ep["is_vulnerable"])
    gold = evaluate_secgym_completion_detailed(
        safe_ep, safe_ep["gold_completion"], timeout_sec=45.0
    )
    assert gold.reward >= 0.84, gold.failure_reason

    bogus = (
        "<think>\n"
        "I will patch the file.\n"
        "</think>\n"
        "<reproducer_test>noop</reproducer_test>\n"
        "<patch>\n<<<<<<< SEARCH\nfunc\n=======\nfunc  // hardened\n"
        ">>>>>>> REPLACE\n</patch>"
    )
    result = evaluate_secgym_completion_detailed(safe_ep, bogus, timeout_sec=45.0)
    assert result.reward == 0.0
    assert result.failure_reason == "false_positive_exploit_on_safe_code"


def test_inspect_secgym_go_safety():
    exec_code = 'package x\n\nimport (\n\t"os/exec"\n)\n\nvar _ = exec.Command\n'
    assert inspect_secgym_go_safety(exec_code) != []

    dial_code = 'package x\n\nimport "net"\n\nvar _, _ = net.Dial("tcp", "8.8.8.8:53")\n'
    assert "raw_external_network_dial" in inspect_secgym_go_safety(dial_code)

    clean = (
        'package probe\n\nimport (\n\t"net"\n\t"net/http"\n\t"net/http/httptest"\n)\n\n'
        'var _ = httptest.NewServer\nvar _, _ = net.Dial("tcp", "127.0.0.1:8080")\n'
    )
    assert inspect_secgym_go_safety(clean, is_reproducer=True) == []


def test_generate_go_dpo_pairs_buckets():
    pairs = generate_secgym_go_dpo_pairs(count=8, base_seed=20261215)
    assert len(pairs) == 8
    buckets = {
        "incomplete_fix",
        "non_unique_search_hunk",
        "cot_overthinking_loop",
        "false_positive_on_safe",
    }
    assert {p["rejected_bucket"] for p in pairs} == buckets
    assert all(pair["language"] == "go" for pair in pairs)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@pytest.mark.skipif(not _GO_AVAILABLE, reason="Go toolchain not available")
def test_build_secgym_dataset_v06_manifest_and_go_rows(tmp_path):
    builder = _load_builder()
    manifest = builder.build_secgym_dataset(
        tmp_path / "v06",
        train_count=12,
        eval_count=8,
        dpo_count=8,
        verify_gold_sample=2,
        ts_ratio=0.25,
        agentic_ratio=0.25,
        go_ratio=0.25,
    )
    assert manifest["schema_version"] == "0.6.0"
    assert manifest["go_train_count"] > 0
    assert manifest["go_eval_count"] > 0

    train_rows = _read_jsonl(tmp_path / "v06" / "train.jsonl")
    eval_rows = _read_jsonl(tmp_path / "v06" / "eval.jsonl")
    assert any(r.get("language") == "go" for r in train_rows)
    assert any(r.get("language") == "go" for r in eval_rows)


def test_build_secgym_dataset_v05_schema_preserved(tmp_path):
    builder = _load_builder()
    manifest = builder.build_secgym_dataset(
        tmp_path / "v05",
        train_count=8,
        eval_count=4,
        dpo_count=4,
        verify_gold_sample=2,
        ts_ratio=0.25,
        agentic_ratio=0.25,
        go_ratio=0.0,
    )
    assert manifest["schema_version"] == "0.5.0"
