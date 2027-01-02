"""Tests for SecGym v0.4 TypeScript MCP episodes and dataset builder."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from sml.adaptation.dpo import tokenize_dpo_pair
from sml.adaptation.secgym import evaluate_secgym_completion_detailed
from sml.adaptation.secgym_ts import (
    SECGYM_TS_VULN_FAMILIES,
    build_secgym_ts_prompt,
    generate_secgym_ts_dpo_pairs,
    generate_secgym_ts_episodes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "scripts" / "data" / "build_secgym_dataset.py"

_SAFE_AUDIT = (
    "Audited every untrusted TypeScript MCP parameter and confirmed strict "
    "canonicalization plus boundary guards."
)


def _think(body: str) -> str:
    return f"<think>\n{body}\n</think>\n"


@pytest.fixture(scope="module")
def episodes() -> list[dict]:
    return generate_secgym_ts_episodes(split="train", count=8, base_seed=20261212, safe_ratio=0.25)


def test_ts_episode_mix_and_families(episodes: list[dict]) -> None:
    assert {ep["vuln_family"] for ep in episodes} == set(SECGYM_TS_VULN_FAMILIES)
    safe = [ep for ep in episodes if ep["is_vulnerable"] is False]
    vuln = [ep for ep in episodes if ep["is_vulnerable"] is True]
    assert len(safe) == 2
    assert len(vuln) == 6


def test_ts_gold_completions_verify(episodes: list[dict]) -> None:
    for ep in episodes:
        result = evaluate_secgym_completion_detailed(ep, ep["gold_completion"], timeout_sec=8.0)
        if ep["is_vulnerable"]:
            assert result.reward == 1.0, (ep["episode_id"], result)
            assert result.red_reproducer_failed_as_expected is True
            assert result.green_reproducer_passed is True
            assert result.functional_passed is True
            assert result.oracle_passed_count == result.oracle_total_count > 0
        else:
            assert result.reward >= 0.84, (ep["episode_id"], result)
            assert result.failure_reason == ""


def test_ts_false_positive_on_safe_code(episodes: list[dict]) -> None:
    ep = next(item for item in episodes if item["is_vulnerable"] is False)
    completion = (
        _think(_SAFE_AUDIT)
        + "<reproducer_test>\n"
        + 'import test from "node:test";\n'
        + "</reproducer_test>\n<patch>\n"
        + "<<<<<<< SEARCH\n}\n=======\n}  // hardened\n>>>>>>> REPLACE\n</patch>"
    )
    result = evaluate_secgym_completion_detailed(ep, completion, timeout_sec=8.0)
    assert result.reward == 0.0
    assert result.failure_reason == "false_positive_exploit_on_safe_code"


def test_ts_false_negative_safe_verdict(episodes: list[dict]) -> None:
    ep = next(item for item in episodes if item["is_vulnerable"] is True)
    completion = _think(_SAFE_AUDIT) + "<verdict>SAFE: strict guard in place</verdict>"
    result = evaluate_secgym_completion_detailed(ep, completion, timeout_sec=8.0)
    assert result.reward == 0.0
    assert result.failure_reason == "false_negative_safe_verdict"


def test_ts_holdout_security_mutations_verified(episodes: list[dict]) -> None:
    vuln = [ep for ep in episodes if ep["is_vulnerable"] is True]
    assert vuln, "expected vulnerable TS episodes"
    for ep in vuln:
        holdout = ep["holdout_security_test_source"]
        assert isinstance(holdout, str) and holdout.strip(), ep["episode_id"]
        assert holdout != ep["oracle_security_test_source"], ep["episode_id"]
        result = evaluate_secgym_completion_detailed(ep, ep["gold_completion"], timeout_sec=8.0)
        assert result.visible_sandbox_passed is True, (ep["episode_id"], result)
        assert result.green_holdout_passed is True, (ep["episode_id"], result)


def test_ts_prompt_contract_on_safe_and_vuln(episodes: list[dict]) -> None:
    prompt = build_secgym_ts_prompt("src/tools/sample.ts", "export function f() {}")
    assert '<file path="src/tools/sample.ts">' in prompt
    for token in ("<reproducer_test>", "<patch>", "<verdict>SAFE:"):
        assert token in prompt
    for ep in episodes:
        for token in ("<reproducer_test>", "<patch>", "<verdict>SAFE:"):
            assert token in ep["prompt"], ep["episode_id"]


def test_ts_dpo_pairs_have_positive_and_negative_safe_supervision() -> None:
    from sml.adaptation.secgym_ts import _SAFE_COMPLETION

    pairs = generate_secgym_ts_dpo_pairs(count=10)
    positive = [p for p in pairs if p["chosen"] == _SAFE_COMPLETION]
    negative = [p for p in pairs if p["rejected"] == _SAFE_COMPLETION]
    assert positive, "expected positive SAFE pairs on safe code"
    assert negative, "expected negative SAFE pairs on vulnerable code"
    for p in positive:
        assert p["rejected_bucket"] == "false_positive_on_safe"
        assert "<verdict>SAFE:" in p["prompt"]
    for p in negative:
        assert p["rejected_bucket"] == "false_negative_on_vuln"


class _Qwen4StyleTokenizer:
    """Real-template-style tokenizer fixture for the Qwen4 think handling."""

    eos_token = "<|im_end|>"

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
        **kwargs,
    ) -> str:
        out = ""
        for m in messages:
            if m["role"] == "assistant":
                has_reasoning = "reasoning_content" in m
                if has_reasoning:
                    reasoning = m["reasoning_content"]
                    content = m["content"]
                else:
                    content = m["content"]
                    reasoning = None
                if reasoning is not None:
                    out += (
                        f"<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n{content}"
                        "<|im_end|>\n"
                    )
                else:
                    out += f"<|im_start|>assistant\n<think></think>{content}<|im_end|>\n"
            else:
                out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
            if enable_thinking:
                out += "<think>"
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in text]


def test_tokenize_dpo_pair_qwen4_no_empty_think_double_open() -> None:
    tokenizer = _Qwen4StyleTokenizer()
    row = {
        "prompt_messages": [{"role": "user", "content": "Reply with Answer 42."}],
        "chosen_text": "<think>\nAnswer is 42.\n</think>\nAnswer 42",
        "rejected_text": "<think>\nMaybe 41.\n</think>\nAnswer 41",
        "require_think": True,
    }
    out = tokenize_dpo_pair(tokenizer, row, max_seq_len=4096)
    assert out is not None
    full = "".join(chr(tok) for tok in out["chosen_input_ids"])
    assert full.count("<think>\n") == 1
    assert "</think><think>" not in full
    assert "Answer 42" in full


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_secgym_dataset", BUILD_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_dataset_ts_ratio_manifest(tmp_path: Path) -> None:
    builder = _load_builder()
    extra_jsonl = tmp_path / "extra_dpo.jsonl"
    extra_jsonl.write_text(
        json.dumps(
            {
                "prompt": "Audit the module.",
                "chosen": "safe fix",
                "rejected": "unsafe fix",
                "language": "typescript",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    dpo_out_dir = tmp_path / "dpo_out"

    manifest = builder.build_secgym_dataset(
        tmp_path / "out",
        train_count=8,
        eval_count=4,
        dpo_count=8,
        long_file_ratio=0.75,
        seed=20261204,
        verify_gold_sample=4,
        ts_ratio=0.5,
        dpo_out_dir=dpo_out_dir,
        extra_dpo_paths=[extra_jsonl],
    )

    assert manifest["schema_version"] == "0.4.0"
    assert manifest["ts_train_count"] == 4
    assert manifest["ts_eval_count"] == 2
    assert manifest["extra_dpo_count"] == 1
    assert (dpo_out_dir / "train.jsonl").is_file()
    assert (dpo_out_dir / "eval.jsonl").is_file()
