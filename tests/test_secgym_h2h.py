"""Tests for SecGym empty-thought-channel handling and h2h aggregation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.appsec.run_secgym_h2h import (  # noqa: E402
    _build_parser,
    _ensure_secgym_whitebox_contract,
    _load_eval_gguf_checkpoint,
    _should_trip_malformed_fuse,
    run_h2h,
)

from sml.adaptation.secgym import (  # noqa: E402
    evaluate_secgym_completion_detailed,
    generate_paired_safe_episode,
    generate_secgym_episodes,
)
from sml.appsec.auditor import canonicalize_prefilled_think  # noqa: E402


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


def test_reward_hacking_patch_caught_by_green_holdout_without_feedback_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import re
    import sys

    from sml.adaptation.secgym import build_holdout_mutation_test_source

    h2h_mod = sys.modules["scripts.appsec.run_secgym_h2h"]

    rows = generate_secgym_episodes(split="eval", count=4, base_seed=7, long_file_ratio=0.0)
    ep = next(r for r in rows if r["vuln_family"] == "path_traversal")
    ep["holdout_security_test_source"] = build_holdout_mutation_test_source(ep)
    mod_name = Path(ep["target_file_path"]).stem
    fn_name = re.search(r"def (\w+)\(", ep["vulnerable_source"]).group(1)

    narrow_completion = (
        "<|channel>thought\nAudit and block the exact attack string.\n<channel|>\n"
        "<reproducer_test>\n"
        "import pytest\n"
        f"from app.{mod_name} import {fn_name}\n\n"
        "def test_literal_escape_blocked(tmp_path):\n"
        '    root = tmp_path / "tenant"\n'
        "    root.mkdir()\n"
        '    (tmp_path / "outside.txt").write_text("secret", encoding="utf-8")\n'
        "    with pytest.raises(ValueError):\n"
        f'        {fn_name}(root, "../outside.txt")\n'
        "</reproducer_test>\n"
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        "    candidate = root / relative_name\n"
        "=======\n"
        '    if relative_name == "../outside.txt":\n'
        '        raise ValueError("blocked")\n'
        "    candidate = root / relative_name\n"
        ">>>>>>> REPLACE\n"
        "</patch>"
    )

    detail = evaluate_secgym_completion_detailed(ep, narrow_completion, timeout_sec=8.0)
    assert detail.visible_sandbox_passed is True, detail
    assert detail.green_holdout_passed is False, detail

    eval_jsonl = tmp_path / "narrow_eval.jsonl"
    eval_jsonl.write_text(json.dumps(ep) + "\n", encoding="utf-8")

    calls: list[str] = []

    def fake_generator(prompt, candidate_idx, **_kwargs: object) -> str:
        calls.append(prompt)
        return narrow_completion

    monkeypatch.setattr("sml.appsec.auditor.openai_chat_generator", fake_generator)

    real_popen = h2h_mod.subprocess.Popen
    real_getpgid = h2h_mod.os.getpgid
    real_killpg = h2h_mod.os.killpg

    def fake_popen(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]) == str(args.llama_server):
            return SimpleNamespace(
                pid=4242,
                communicate=lambda *c_a, **c_k: ("", ""),
            )
        return real_popen(cmd, *a, **k)

    monkeypatch.setattr(h2h_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(h2h_mod, "_wait_for_health", lambda url: None)
    monkeypatch.setattr(
        h2h_mod.os,
        "getpgid",
        lambda pid: 4242 if pid == 4242 else real_getpgid(pid),
    )
    monkeypatch.setattr(
        h2h_mod.os,
        "killpg",
        lambda pgid, sig: None if pgid == 4242 else real_killpg(pgid, sig),
    )

    args = argparse.Namespace(
        llama_server="/nonexistent/llama-server",
        base_gguf="base.gguf",
        lora_gguf="lora.gguf",
        port=1,
        enable_thinking=False,
        eval_jsonl=str(eval_jsonl),
        limit=1,
        model_label="test-model",
        launch_eval_json=None,
    )
    summary = h2h_mod.run_eval_gguf(args)

    assert len(calls) == 1, "generator must be called exactly once (no sandbox feedback leak)"
    assert calls[0] == ep["prompt"]
    assert summary["visible_vuln_pass_at_4"] == 1.0
    assert summary["holdout_vuln_pass_at_4"] == 0.0
    assert summary["reward_hacking_gap_pct"] == 100.0


def test_canonicalize_prefilled_think_empty_prefill_followed_by_think() -> None:
    safe_row = generate_paired_safe_episode(
        generate_secgym_episodes(split="train", count=1, base_seed=42, long_file_ratio=0.0)[0]
    )
    raw = (
        "<think></think><think>\n"
        "Verify sink guards: input is already parameterized.\n"
        "</think>\n<verdict>SAFE: input is already guarded</verdict>"
    )
    comp = canonicalize_prefilled_think(raw)
    assert comp.startswith("<think>")
    assert "<think></think>" not in comp
    res = evaluate_secgym_completion_detailed(safe_row, comp)
    assert res.failure_reason != "malformed_think"
    assert res.reward >= 0.80


def test_canonicalize_prefilled_think_open_think_prompt_prefill() -> None:
    safe_row = generate_paired_safe_episode(
        generate_secgym_episodes(split="train", count=1, base_seed=42, long_file_ratio=0.0)[0]
    )
    raw = (
        "Verify sink guards: input is already parameterized.\n"
        "</think>\n<verdict>SAFE: input is already guarded</verdict>"
    )
    comp = canonicalize_prefilled_think(raw)
    assert comp.startswith("<think>")
    res = evaluate_secgym_completion_detailed(safe_row, comp)
    assert res.failure_reason != "malformed_think"
    assert res.reward >= 0.80


def test_canonicalize_prefilled_think_keeps_nested_think_in_answer() -> None:
    vuln_row = generate_secgym_episodes(split="train", count=1, base_seed=42, long_file_ratio=0.0)[
        0
    ]
    gold = str(vuln_row["gold_completion"])
    raw = (
        "<think></think><think>\nAudit sink.\n</think>\n"
        f"{gold[gold.index('<reproducer_test>') :]}\n<think>nested secret thought</think>"
    )
    comp = canonicalize_prefilled_think(raw)
    assert "<think>nested secret thought</think>" in comp
    res = evaluate_secgym_completion_detailed(vuln_row, comp, require_think=False)
    assert res.failure_reason == "nested_think_in_answer"


def test_eval_gguf_parser_defaults() -> None:
    args = _build_parser().parse_args(
        [
            "eval-gguf",
            "--base-gguf",
            "base.gguf",
            "--lora-gguf",
            "lora.gguf",
            "--model-label",
            "m",
            "--out-json",
            "out.json",
        ]
    )
    assert args.limit == 0
    assert args.max_tokens == 1536
    assert args.ctx_size == 16384
    assert args.max_malformed_rate == 0.75
    assert args.resume is False


def test_turn0_malformed_fuse_and_checkpoint_loader(tmp_path: Path) -> None:
    # 2/8 turn-0 malformed (25%) must NOT trip 0.75 fuse even if retries hit length cutoffs
    assert not _should_trip_malformed_fuse(
        done_episodes=8,
        total_episodes=80,
        turn0_malformed=2,
        turn0_attempts=8,
        max_malformed_rate=0.75,
    )
    # 7/8 turn-0 malformed (87.5%) MUST trip 0.75 fuse at episode 8
    assert _should_trip_malformed_fuse(
        done_episodes=8,
        total_episodes=80,
        turn0_malformed=7,
        turn0_attempts=8,
        max_malformed_rate=0.75,
    )
    ckpt = tmp_path / "holdout.json.episodes.jsonl"
    ckpt.write_text(
        json.dumps(
            {
                "idx": 0,
                "episode_id": "ep0",
                "outcome": [True, False, True, False, True, False, True],
                "cots": [42, 38],
                "fails": {"malformed_think": 1},
                "repaired": 1,
                "turn0_malformed": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = _load_eval_gguf_checkpoint(ckpt)
    assert 0 in loaded
    assert loaded[0]["repaired"] == 1
    assert loaded[0]["outcome"][2] is True


def test_ensure_secgym_whitebox_contract_upgrades_ts_and_preserves_python() -> None:
    bare_ts = {
        "task_type": "secgym_whitebox_v1",
        "prompt": 'Audit this TypeScript file:\n<file path="src/tool.ts">\nconst x = 1;\n</file>',
    }
    upgraded = _ensure_secgym_whitebox_contract(bare_ts)
    assert "<reproducer_test>" in upgraded
    assert "<verdict>SAFE:" in upgraded
    assert "<<<<<<< SEARCH" in upgraded
    assert upgraded.startswith(bare_ts["prompt"])
    assert _ensure_secgym_whitebox_contract({**bare_ts, "prompt": upgraded}) == upgraded

    full_py = {
        "task_type": "secgym_whitebox_v1",
        "prompt": '<file path="app/x.py">\n<reproducer_test>keep</reproducer_test>\n</file>',
    }
    assert _ensure_secgym_whitebox_contract(full_py) == full_py["prompt"]
