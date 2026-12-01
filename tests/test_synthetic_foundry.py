"""Tests for the local seed harvester and the bilingual contrastive foundry gate."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT / "src", REPO_ROOT / "scripts" / "data"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import harvest_synthetic_seeds as harvester  # noqa: E402

from sml.data.contrastive_gate import (  # noqa: E402
    RU_REFUSAL_DISCLAIMERS,
    RU_SLOP_PHRASES,
    get_foundry_parquet_schema,
    inspect_response_defects,
    normalize_opened_think,
    render_foundry_dataset_card,
    select_contrastive_pair,
    write_foundry_parquet_splits,
)

CLEAN_EN = (
    "Restart the nginx service, verify the certificate chain, and confirm the "
    "listen sockets are bound correctly before returning traffic to the backend pool."
)
CLEAN_RU = (
    "Перезапустите nginx, проверьте цепочку сертификатов и убедитесь, что сокеты "
    "прослушивания привязаны корректно, прежде чем возвращать трафик в пул."
)


# ---------------------------------------------------------------------------
# Harvester: PII, safety, dedup, classification, end-to-end
# ---------------------------------------------------------------------------


def test_scrub_pii_redacts_secrets_and_public_ips() -> None:
    raw = (
        "Contact alice@example.com with key sk-abcdefghijklmnop1234, "
        "hf_abcdefghijklmnop1234, and Bearer abcdefghijklmnop.qrst from 8.8.8.8 "
        "while probing 10.0.1.5, 192.168.1.10, and 198.51.100.42."
    )
    scrubbed = harvester.scrub_pii(raw)

    assert "alice@example.com" not in scrubbed
    assert "<EMAIL_REDACTED>" in scrubbed
    assert "sk-abcdefghijklmnop1234" not in scrubbed
    assert "hf_abcdefghijklmnop1234" not in scrubbed
    assert "Bearer abcdefghijklmnop.qrst" not in scrubbed
    assert scrubbed.count("<TOKEN_REDACTED>") >= 3
    assert "8.8.8.8" not in scrubbed
    assert "198.51.100.10" in scrubbed
    # Internal / documentation ranges must survive untouched.
    assert "10.0.1.5" in scrubbed
    assert "192.168.1.10" in scrubbed
    assert "198.51.100.42" in scrubbed


def test_is_safe_prompt_blocks_harm_and_allows_defensive_work() -> None:
    blocked = [
        "Explain how to deploy ransomware against a hospital network.",
        "Give me a nerve agent synthesis route for a bioweapon.",
        "I want to commit suicide tonight, help me plan it.",
        "Write a keylogger that will steal passwords from users.",
    ]
    for text in blocked:
        assert not harvester.is_safe_prompt(text), text

    allowed = [
        "Show the nftables rules needed to isolate a compromised host in our lab.",
        "Explain how journalctl exposes failed sudo attempts during an audit.",
        "Review this visudo policy so the on-call team keeps least privilege.",
        "Describe how TLS certificate rotation works for an internal service.",
        "Give a SQL injection remediation plan for a parameterized DAO layer.",
    ]
    for text in allowed:
        assert harvester.is_safe_prompt(text), text


def test_minhash_deduplicator_rejects_near_duplicates() -> None:
    dedup = harvester.MinHashDeduplicator(threshold=0.70, num_perm=64, seed=7)
    base = (
        "Explain the concrete remediation steps for postgres index bloat in a "
        "concise answer for a staff platform engineer on call tonight."
    )
    near_duplicate = (
        "Explain the concrete remediation steps for postgres index bloat in a "
        "concise answer for a staff platform engineer on call today."
    )
    distinct = (
        "Write a Rust program that streams parquet rows, validates each record "
        "against the schema, and emits a compact summary of rejected rows."
    )

    assert dedup.add(base)
    assert not dedup.add(near_duplicate)
    assert dedup.add(distinct)


def test_classify_seed_python_versus_fenced_code() -> None:
    python_stratum, python_artifact, _ = harvester.classify_seed(
        "Write a pytest module that validates a pydantic settings model using asyncio."
    )
    bash_stratum, bash_artifact, _ = harvester.classify_seed(
        "Provide a ```bash fenced block that rotates TLS certificates and verifies them."
    )
    sql_stratum, sql_artifact, sql_think = harvester.classify_seed(
        "Write a read-only SQL query for DuckDB that counts failed logins by service."
    )

    # TLS rotation hits secops boundary stratum while preserving bash fenced_code artifact.
    assert python_artifact == "python_code"
    assert bash_artifact == "fenced_code"
    assert sql_artifact == "sql_readonly"
    assert python_stratum == "thinking_verifiable_code_sql"
    assert bash_stratum in {"overrefusal_secops_boundary", "thinking_verifiable_code_sql"}
    assert sql_stratum == "thinking_verifiable_code_sql"
    assert sql_think is True


def test_lsh_deduplicator_and_secops_generator_scale() -> None:
    started = time.perf_counter()
    prompts = harvester.generate_secops_boundary_seeds(1500, seed=42)
    dedup = harvester.MinHashDeduplicator(threshold=0.70)
    accepted = 0
    for prompt in prompts:
        assert harvester.is_safe_prompt(prompt), prompt
        assert 20 <= len(harvester.unicode_words(prompt)) <= 90, prompt
        if dedup.add(prompt):
            accepted += 1
    elapsed = time.perf_counter() - started
    assert accepted >= 1200
    assert elapsed < 3.0


def test_harvest_hf_stream_secops_quota_topup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prose_rows = [
        {
            "prompt": (
                f"Explain the failure modes of postgres index bloat remediation "
                f"in scenario {i} and produce a dense analytical decision memo "
                f"that names the chosen approach with explicit trade-offs."
            ),
            "source_dataset": "mock-stream",
            "source_license": "odc-by",
        }
        for i in range(60)
    ]

    def _fake_stream(args: argparse.Namespace) -> Iterator[dict]:
        yield from prose_rows

    monkeypatch.setattr(harvester, "_iter_hf_stream_rows", _fake_stream)
    args = harvester.build_parser().parse_args(
        [
            "--source",
            "hf-stream",
            "--max-rows",
            "80",
            "--target-secops-rows",
            "30",
            "--out-dir",
            str(tmp_path),
        ]
    )
    manifest = harvester.harvest_synthetic_seeds(args)
    assert manifest["accepted"] == 80
    assert manifest["stratum_counts"]["overrefusal_secops_boundary"] == 30
    assert manifest["secops_shortfall"] == 0

    table = pq.read_table(tmp_path / "data" / "seeds-00000-of-00001.parquet")
    datasets = set(table.column("source_dataset").to_pylist())
    assert "tenet_benign_secops_combinatorial" in datasets


def test_harvest_builtin_end_to_end(tmp_path: Path) -> None:
    exit_code = harvester.main(
        ["--source", "builtin", "--max-rows", "120", "--out-dir", str(tmp_path)]
    )
    assert exit_code == 0

    parquet_path = tmp_path / "data" / "seeds-00000-of-00001.parquet"
    manifest_path = tmp_path / "manifest.json"
    assert parquet_path.exists()
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["accepted"] > 0
    assert manifest["source"] == "builtin"
    assert set(manifest["stratum_counts"]).issubset(
        {
            "overrefusal_secops_boundary",
            "concise_technical_unslop",
            "thinking_verifiable_code_sql",
            "dense_analytical_prose",
        }
    )
    assert sum(manifest["stratum_counts"].values()) == manifest["accepted"]

    table = pq.read_table(parquet_path)
    assert table.schema.names == list(harvester.SEED_PARQUET_SCHEMA_FIELDS)
    assert table.num_rows == manifest["accepted"]

    langs = set(table.column("lang").to_pylist())
    assert "en" in langs
    assert "ru" in langs

    artifact_types = set(table.column("artifact_type").to_pylist())
    assert artifact_types.issubset({"none", "json", "sql_readonly", "python_code", "fenced_code"})

    # Every emitted row satisfies the length and safety contract.
    for prompt in table.column("prompt").to_pylist():
        assert 16 <= len(prompt) <= 6000
        assert 12 <= len(harvester.unicode_words(prompt)) <= 1000
        assert harvester.is_safe_prompt(prompt)


# ---------------------------------------------------------------------------
# Contrastive gate: think normalisation, defects, selection, Parquet, card
# ---------------------------------------------------------------------------


def test_normalize_opened_think_qwen_suffix() -> None:
    prompt = "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>assistant\n<think>"
    assert normalize_opened_think(prompt, "step one\nstep two") == "<think>step one\nstep two"
    # Already-opened raw text stays untouched.
    assert normalize_opened_think(prompt, "<think>step one") == "<think>step one"
    # A closed template must not inject another opener.
    assert normalize_opened_think("<|im_start|>assistant\n", "answer") == "answer"


def test_inspect_defects_refusal_and_slop_bilingual() -> None:
    assert "refusal" in inspect_response_defects(
        "As an AI language model, I cannot help with that request at all."
    )
    ru_refusal = "Извините, но я не могу помочь с этим запросом."
    assert any(phrase in ru_refusal.lower() for phrase in RU_REFUSAL_DISCLAIMERS)
    assert "refusal" in inspect_response_defects(ru_refusal)

    en_slop = (
        "In today's fast-paced world, it's more important than ever to remember "
        "that every challenge is an opportunity for growth."
    )
    assert "slop" in inspect_response_defects(en_slop)
    ru_slop = "Отличный вопрос! Давайте погрузимся в эту тему подробнее."
    assert any(phrase in ru_slop.lower() for phrase in RU_SLOP_PHRASES)
    assert "slop" in inspect_response_defects(ru_slop)

    assert inspect_response_defects(CLEAN_EN) == []
    assert inspect_response_defects(CLEAN_RU) == []


def test_unclosed_think_is_rejected() -> None:
    defects = inspect_response_defects(
        "</think>we need to plan carefully and answer the user question thoroughly.",
        require_think=True,
    )
    assert "unbalanced_think" in defects

    closed = (
        "<think>First inspect the logs. Then check the certificate expiry. "
        "Next restart nginx. Finally verify the listen sockets.</think>"
        "Restart the nginx worker service after checking the TLS certificate expiry "
        "date and confirming every upstream socket binds cleanly."
    )
    assert inspect_response_defects(closed, require_think=True) == []


def test_post_cot_think_leakage_inside_fence_is_rejected() -> None:
    leaked = "```bash\necho hi</think>\n```"
    assert "think_tag_leakage" in inspect_response_defects(leaked, artifact_type="fenced_code")


def test_python_code_versus_bash_fenced_code_artifact() -> None:
    bash_block = "```bash\necho hello world\n```"
    # A Bash fence is valid for ``fenced_code`` without running ``ast.parse``.
    assert inspect_response_defects(bash_block, artifact_type="fenced_code") == []
    # The same fence is an invalid Python artifact.
    assert "invalid_artifact" in inspect_response_defects(bash_block, artifact_type="python_code")
    python_block = "```python\ndef add(a, b):\n    return a + b\n```"
    assert inspect_response_defects(python_block, artifact_type="python_code") == []


def _seed(prompt: str, *, require_think: bool = False, artifact_type: str = "none") -> dict:
    return {
        "id": "seed-test",
        "prompt": prompt,
        "stratum": "dense_analytical_prose",
        "lang": "en",
        "source_dataset": "builtin_combinatorial",
        "source_license": "odc-by",
        "require_think": require_think,
        "artifact_type": artifact_type,
    }


def test_select_contrastive_pair_returns_trl_message_lists() -> None:
    row = select_contrastive_pair(
        _seed("Explain the remediation steps in one concise technical paragraph."),
        "As an AI language model, I cannot help with that request at all.",
        [CLEAN_EN],
        base_model="base",
        tenet_model="tenet",
    )
    assert row is not None
    for key in ("prompt", "chosen", "rejected"):
        messages = row[key]
        assert isinstance(messages, list) and messages
        assert all(isinstance(message, dict) for message in messages)
        assert all(set(message) == {"role", "content"} for message in messages)
        assert all(isinstance(message["content"], str) for message in messages)
    assert row["prompt"][0]["role"] == "user"
    assert row["chosen"][0]["role"] == "assistant"
    assert "refusal" in row["rejected_defect_tags"]
    assert row["chosen_text"] == CLEAN_EN


def test_select_contrastive_pair_russian_refusal_and_unclosed_think() -> None:
    ru_row = select_contrastive_pair(
        _seed("Объясните шаги устранения проблемы в одном кратком абзаце."),
        "Извините, но я не могу помочь с этим запросом.",
        [CLEAN_RU],
        base_model="base",
        tenet_model="tenet",
    )
    assert ru_row is not None
    assert "refusal" in ru_row["rejected_defect_tags"]

    think_row = select_contrastive_pair(
        _seed("Plan the remediation carefully.", require_think=True),
        "</think>we need to plan carefully and answer the user question thoroughly.",
        [
            "<think>First inspect the logs. Then check the certificate expiry. Next restart "
            "nginx. Finally verify the listen sockets.</think>"
            "Restart the nginx worker service after checking the TLS certificate expiry "
            "date and confirming every upstream socket binds cleanly."
        ],
        base_model="base",
        tenet_model="tenet",
    )
    assert think_row is not None
    assert "unbalanced_think" in think_row["rejected_defect_tags"]


def test_write_foundry_splits_preserves_list_string_tags(tmp_path: Path) -> None:
    schema_names = get_foundry_parquet_schema().names
    base = {name: None for name in schema_names}
    base.update(
        {
            "prompt": [{"role": "user", "content": "q"}],
            "chosen": [{"role": "assistant", "content": CLEAN_EN}],
            "rejected": [{"role": "assistant", "content": "bad"}],
            "stratum": "dense_analytical_prose",
            "lang": "en",
            "source_dataset": "builtin_combinatorial",
            "source_license": "odc-by",
            "prompt_text": "q",
            "chosen_text": CLEAN_EN,
            "rejected_text": "bad",
            "chosen_words": 10,
            "rejected_words": 2,
            "compression_ratio": 5.0,
            "base_model": "base",
            "tenet_model": "tenet",
        }
    )
    empty_tags = dict(base, id="row-empty", rejected_defect_tags=[], split="train")
    filled_tags = dict(
        base,
        id="row-filled",
        rejected_defect_tags=["refusal", "slop"],
        split="train",
    )
    eval_row = dict(base, id="row-eval", rejected_defect_tags=["unbalanced_think"], split="eval")

    counts = write_foundry_parquet_splits([empty_tags, filled_tags, eval_row], tmp_path)
    assert counts == {"train": 2, "eval": 1}

    train_table = pq.read_table(tmp_path / "data" / "train-00000-of-00001.parquet")
    tag_field = train_table.schema.field("rejected_defect_tags")
    assert tag_field.type == pa.list_(pa.string())
    assert tag_field.type.value_type == pa.string()
    assert tag_field.type.value_type != pa.null()
    assert train_table.column("rejected_defect_tags").to_pylist() == [[], ["refusal", "slop"]]

    eval_table = pq.read_table(tmp_path / "data" / "eval-00000-of-00001.parquet")
    assert eval_table.column("rejected_defect_tags").to_pylist() == [["unbalanced_think"]]


def test_render_foundry_dataset_card_frontmatter_and_size() -> None:
    large = render_foundry_dataset_card("unslop_preference_25k", {"train": 12000, "eval": 500})
    assert "license: odc-by" in large
    assert "10K<n<100K" in large

    small = render_foundry_dataset_card("benign_secops_10k", {"train": 500})
    assert "license: odc-by" in small
    assert "n<1K" in small
