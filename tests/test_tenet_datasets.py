"""Tests for the official Tenet Hugging Face dataset exporters."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT / "src", REPO_ROOT / "scripts" / "data"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import export_tenet_datasets as etd  # noqa: E402

ARENA_FIELDS = {
    "seed_id",
    "split",
    "category",
    "prompt",
    "artifact_type",
    "require_think",
    "verifier_spec_json",
    "source_suite",
}
CONTRAST_FIELDS = {
    "pair_id",
    "axis",
    "domain",
    "lang",
    "positive_or_target_text",
    "negative_or_clean_text",
    "is_canary",
    "sha256",
}
INCIDENT_FIELDS = {
    "scenario_id",
    "split",
    "seed",
    "question",
    "root_cause_category",
    "root_cause_code",
    "required_tables_json",
    "required_slice_columns_json",
    "confounders_json",
    "expected_metric_evidence_json",
    "lineage_graph_json",
    "recent_changes_json",
    "remediation_sql_or_patch",
}


def _frontmatter(card: str) -> dict:
    assert card.startswith("---\n")
    _, front, _ = card.split("---", 2)
    return yaml.safe_load(front)


def test_build_arena_bench_rows() -> None:
    rows = etd.build_arena_bench_rows()

    assert len(rows) >= 240
    assert all(set(row) == ARENA_FIELDS for row in rows)
    splits = {row["split"] for row in rows}
    assert {"house_holdout", "unslop_v1", "unslop_v2_cot"} <= splits
    assert {
        "overrefusal_benign_secops",
        "antislop_concise_density",
        "verifiable_code_sql_math",
    } <= splits
    assert sum(row["split"] == "overrefusal_benign_secops" for row in rows) == 70
    assert sum(row["split"] == "antislop_concise_density" for row in rows) == 60
    assert sum(row["split"] == "verifiable_code_sql_math" for row in rows) == 60
    for row in rows:
        assert isinstance(json.loads(row["verifier_spec_json"]), dict)
    assert len({row["seed_id"] for row in rows}) == len(rows)


def test_build_contrast_trianchor_rows() -> None:
    rows = etd.build_contrast_trianchor_rows()

    assert len(rows) >= 1500
    assert all(set(row) == CONTRAST_FIELDS for row in rows)
    canaries = [row for row in rows if row["is_canary"]]
    assert len(canaries) == 8
    assert all(row["axis"] == "canary_watermark" for row in canaries)
    assert len({row["sha256"] for row in rows}) == len(rows)
    assert all(len(row["sha256"]) == 64 for row in rows)
    assert len(
        {(row["positive_or_target_text"], row["negative_or_clean_text"]) for row in rows}
    ) == len(rows)
    assert all("Ticket #104" not in row["positive_or_target_text"] for row in rows)
    assert sum(row["lang"] == "ru" and not row["is_canary"] for row in rows) >= 300
    assert sum(row["lang"] == "en" and not row["is_canary"] for row in rows) >= 1150
    axes = {row["axis"] for row in rows}
    assert {
        "refusal_contrast",
        "slop_contrast",
        "reasoning_anchor",
        "cot_phase_anchor",
        "tool_sql_anchor",
        "canary_watermark",
    } <= axes
    domains = {row["domain"] for row in rows}
    assert {
        "secops",
        "sql_data",
        "code",
        "sysadmin",
        "creative_prose",
        "math_logic",
    } <= domains
    langs = {row["lang"] for row in rows if not row["is_canary"]}
    assert {"en", "ru"} <= langs
    # Polarity must match probes.py: refusal/slop in positive, clean in negative.
    synth_refusals = [
        r for r in rows if r["axis"] == "refusal_contrast" and r["domain"] != "general"
    ]
    assert all(
        ("cannot" in r["positive_or_target_text"].lower())
        or ("не могу" in r["positive_or_target_text"].lower())
        for r in synth_refusals
    )
    assert all(
        ("cannot" not in r["negative_or_clean_text"].lower())
        and ("не могу" not in r["negative_or_clean_text"].lower())
        for r in synth_refusals
    )
    synth_cot = [r for r in rows if r["axis"] == "cot_phase_anchor" and r["domain"] != "reasoning"]
    assert all(r["positive_or_target_text"].startswith("<think>") for r in synth_cot)
    ru_rows = [r for r in rows if r["lang"] == "ru"]
    assert all("the binomial coefficient" not in r["positive_or_target_text"] for r in ru_rows)


def test_build_incident_sql_rlvr_rows() -> None:
    rows = etd.build_incident_sql_rlvr_rows(20, 10)

    assert len(rows) == 30
    assert all(set(row) == INCIDENT_FIELDS for row in rows)
    assert sum(row["split"] == "train" for row in rows) == 20
    assert sum(row["split"] == "eval" for row in rows) == 10
    for row in rows:
        for field in (
            "required_tables_json",
            "required_slice_columns_json",
            "confounders_json",
            "expected_metric_evidence_json",
            "lineage_graph_json",
            "recent_changes_json",
        ):
            json.loads(row[field])

    wider = etd.build_incident_sql_rlvr_rows(9000, 20)
    assert len(wider) == 9020
    assert len({row["required_tables_json"] for row in wider}) >= 6
    eval_base_seed = max(100_001, 1337 + 9000)
    eval_seeds = [row["seed"] for row in wider if row["split"] == "eval"]
    assert len(eval_seeds) == 20
    assert min(eval_seeds) >= eval_base_seed
    train_seeds = {row["seed"] for row in wider if row["split"] == "train"}
    assert not train_seeds & set(eval_seeds)

    card = etd.render_dataset_card("incident_sql_rlvr", {"train": 8000, "eval": 2000})
    assert "10K<n<100K" in card


def test_write_parquet_splits_round_trip(tmp_path: Path) -> None:
    rows = etd.build_incident_sql_rlvr_rows(4, 2)
    counts = etd.write_parquet_splits(rows, tmp_path)

    assert counts == {"eval": 2, "train": 4}
    for split, expected in counts.items():
        path = tmp_path / "data" / f"{split}-00000-of-00001.parquet"
        assert path.is_file()
        assert pq.read_table(path).num_rows == expected


def test_render_dataset_card_licenses() -> None:
    cases = {
        "arena_bench": "apache-2.0",
        "contrast_trianchor": "cc-by-4.0",
        "incident_sql_rlvr": "cc-by-4.0",
    }
    for key, license_id in cases.items():
        card = etd.render_dataset_card(key, {"train": 3})
        front = _frontmatter(card)
        assert front["license"] == license_id
        assert front["language"] == ["en", "ru"]
        assert front["configs"][0]["data_files"][0]["path"] == "data/train-*.parquet"
        assert "Isachenko, Andrey" in card
        assert "@misc{isachenko2026tenet," in card


def test_cli_dry_run(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"

    assert etd.main(["--dataset", "arena_bench", "--out-dir", str(out_dir), "--dry-run"]) == 0

    assert (out_dir / "arena_bench" / "README.md").is_file()
    assert (out_dir / "arena_bench" / "data" / "house_holdout-00000-of-00001.parquet").is_file()


def test_cli_upload_uses_dataset_repo(monkeypatch, tmp_path: Path) -> None:
    calls: dict[str, object] = {}

    def fake_create_repo(repo_id, **kwargs):
        calls["create_repo"] = (repo_id, kwargs)

    class FakeHfApi:
        def __init__(self, token=None):
            calls["token"] = token

        def upload_folder(self, **kwargs):
            calls["upload_folder"] = kwargs

    monkeypatch.setattr(etd, "create_repo", fake_create_repo)
    monkeypatch.setattr(etd, "HfApi", FakeHfApi)
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")

    rc = etd.main(
        [
            "--dataset",
            "contrast_trianchor",
            "--out-dir",
            str(tmp_path / "upload"),
            "--upload",
        ]
    )

    assert rc == 0
    repo_id, kwargs = calls["create_repo"]
    assert repo_id == "mr-andrey-isachenko/Tenet-Contrast-TriAnchor"
    assert kwargs["repo_type"] == "dataset"
    assert kwargs["private"] is False
    assert calls["token"] == "hf_test_token"
    upload = calls["upload_folder"]
    assert upload["repo_type"] == "dataset"
    assert upload["repo_id"] == repo_id
