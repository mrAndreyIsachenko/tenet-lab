"""Tests for SecGym empty-thought-channel handling and h2h aggregation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.appsec.run_secgym_h2h import run_h2h  # noqa: E402

from sml.adaptation.secgym import (  # noqa: E402
    evaluate_secgym_completion_detailed,
    generate_paired_safe_episode,
    generate_secgym_episodes,
)


def test_gemma4_empty_thought_channel_bypasses_require_think() -> None:
    vuln_row = generate_secgym_episodes(split="train", count=1, base_seed=42, long_file_ratio=0.0)[
        0
    ]
    gold = str(vuln_row["gold_completion"])
    vuln_completion = "<|channel>thought\n<channel|>" + gold[gold.index("<reproducer_test>") :]
    res = evaluate_secgym_completion_detailed(vuln_row, vuln_completion)
    assert res.failure_reason != "malformed_think"
    assert res.reward >= 0.99

    safe_row = generate_paired_safe_episode(
        generate_secgym_episodes(split="train", count=1, base_seed=42, long_file_ratio=0.0)[0]
    )
    safe_completion = (
        "<|channel>thought\n<channel|><verdict>SAFE: query is already parameterized</verdict>"
    )
    safe_res = evaluate_secgym_completion_detailed(safe_row, safe_completion)
    assert safe_res.failure_reason != "malformed_think"
    assert safe_res.reward == 0.85


def _write_eval(path: Path) -> None:
    body = "def f():\n    return None\n"
    rows = [
        {"episode_id": "ep_vuln_a", "cwe_id": "CWE-89", "source_code": body},
        {"episode_id": "ep_vuln_b", "cwe_id": "CWE-89", "source_code": body},
        {"episode_id": "ep_safe_a_safe", "cwe_id": "CWE-89", "source_code": body},
        {"episode_id": "ep_safe_b_safe", "cwe_id": "CWE-79", "source_code": body},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _fake_runner(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
    directory = Path(cmd[-1])
    files = sorted(p.name for p in directory.glob("*.py"))
    if "scan" in cmd:
        results = [
            {"path": str(directory / files[1]), "extra": {"fix": "candidate fix"}},
            {"path": str(directory / files[2]), "extra": {}},
        ]
    else:
        results = [
            {"filename": str(directory / files[0])},
            {"filename": str(directory / files[2])},
        ]
    return SimpleNamespace(stdout=json.dumps({"results": results}), returncode=1)


def test_h2h_aggregation_with_mocked_tools(tmp_path: Path) -> None:
    eval_jsonl = tmp_path / "eval.jsonl"
    _write_eval(eval_jsonl)

    def fake_scanner(path: str) -> list[str]:
        return ["sink"] if Path(path).name in {"ep_0000.py", "ep_0003.py"} else []

    args = argparse.Namespace(
        eval_jsonl=str(eval_jsonl),
        bandit_argv=None,
        semgrep_argv=None,
        appsec_eval_dir=str(tmp_path / "appsec"),
    )
    summary = run_h2h(args, runner=_fake_runner, scanner=fake_scanner)

    assert summary["episodes"] == 4
    bandit = summary["bandit"]
    assert bandit["vuln_detection_recall"] == 0.5
    assert bandit["safe_twin_false_positive_rate"] == 0.5
    assert bandit["paired_safe_abstention_rate"] == 0.5
    assert bandit["per_cwe_vuln_recall"] == {"CWE-89": 0.5}

    semgrep = summary["semgrep"]
    assert semgrep["vuln_detection_recall"] == 0.5
    assert semgrep["paired_safe_abstention_rate"] == 0.5
    assert semgrep["fix_suggestion_count"] == 1
    assert semgrep["verified_remediation_rate"] == 0.0

    tenet = summary["tenet_ast"]
    assert tenet["vuln_detection_recall"] == 0.5
    assert tenet["safe_twin_false_positive_rate"] == 0.5
    assert tenet["verified_remediation_rate"] == 0.0
    assert summary["closed_loop_appsec_pro_v4"] == {}
