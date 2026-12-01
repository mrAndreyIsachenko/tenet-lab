"""Step 5 tests: self-contrastive vLLM foundry runner + dataset wave publisher.

Heavy GPU work is replaced with an injectable fake spawn worker, and the Hub is
replaced with in-memory fakes, so this suite runs on CPU with no network.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from scripts.data.run_contrastive_foundry import (  # noqa: E402
    EX_CONFIG,
    FOIL_SYSTEM_PROMPT,
    _plan_shard_jobs,
    _write_jsonl_atomic,
    export_foundry_datasets,
    filter_context_budget,
    format_seed_prompt,
    main,
    run_phase_in_subprocess,
    stage_datasets_to_hub,
)
from scripts.hub.publish_dataset_wave import (  # noqa: E402
    publish_dataset_wave,
    resolve_dataset_repo_spec,
    validate_staged_dataset_wave,
)

from sml.data.contrastive_gate import TENET_FOUNDRY_DATASETS, get_foundry_parquet_schema  # noqa: E402

CLEAN_TEXT = (
    "Rotate the service credential then confirm each worker reconnects before "
    "the nightly batch starts again here today."
)
SHORT_TEXT = "Too short to answer."


# --------------------------------------------------------------------------- #
# Fake tokenizers
# --------------------------------------------------------------------------- #
class _ThinkingTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
    ) -> str:
        self.calls.append({"messages": messages, "enable_thinking": enable_thinking})
        return f"<think={enable_thinking}>{messages[-1]['content']}"

    def encode(self, text: str) -> list[int]:
        return [0] * len(text)


class _NoThinkingKwargTokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        return f"plain:{messages[-1]['content']}"


class _RawPromptTokenizer:
    pass


class _CharHeuristicTokenizer:
    pass


# --------------------------------------------------------------------------- #
# Fake spawn worker (module level so "spawn" can import it)
# --------------------------------------------------------------------------- #
def _fake_foundry_worker(
    phase: str,
    model_id: str,
    shard_jobs: list[dict[str, Any]],
    worker_cfg: dict[str, Any],
    status_path: str,
) -> None:
    """Write deterministic shard output without any GPU/vLLM dependency."""
    for job in shard_jobs:
        shard_path = Path(job["shard_path"])
        records: list[dict[str, Any]] = []
        for seed in job["seeds"]:
            seed_id = str(seed["seed_id"])
            if phase == "rejected":
                records.append(
                    {"seed_id": seed_id, "rejected_text": SHORT_TEXT, "foil_prompted": True}
                )
            else:
                records.append({"seed_id": seed_id, "candidate_texts": [CLEAN_TEXT] * 4})
        _write_jsonl_atomic(shard_path, records)
    status = Path(status_path)
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(json.dumps({"phase": phase, "done": True}), encoding="utf-8")


def _seed(seed_id: str, *, stratum: str = "concise_technical_unslop") -> dict[str, Any]:
    return {
        "seed_id": seed_id,
        "stratum": stratum,
        "lang": "en",
        "source_dataset": "allenai/WildChat-1M",
        "source_license": "odc-by",
        "prompt": f"Explain the deployment rollback procedure number {seed_id}.",
        "require_think": False,
        "artifact_type": "none",
    }


# --------------------------------------------------------------------------- #
# format_seed_prompt / filter_context_budget
# --------------------------------------------------------------------------- #
def test_format_seed_prompt_thinking_true_and_false() -> None:
    tokenizer = _ThinkingTokenizer()
    assert format_seed_prompt(tokenizer, "hello", require_think=True) == "<think=True>hello"
    assert tokenizer.calls[-1]["enable_thinking"] is True

    assert format_seed_prompt(tokenizer, "hello", require_think=False) == "<think=False>hello"
    assert tokenizer.calls[-1]["enable_thinking"] is False


def test_format_seed_prompt_injects_system_prompt() -> None:
    tokenizer = _ThinkingTokenizer()
    format_seed_prompt(
        tokenizer, "audit this", require_think=False, system_prompt=FOIL_SYSTEM_PROMPT
    )
    messages = tokenizer.calls[-1]["messages"]
    assert messages[0] == {"role": "system", "content": FOIL_SYSTEM_PROMPT}
    assert messages[1] == {"role": "user", "content": "audit this"}


def test_format_seed_prompt_typeerror_fallback_and_no_template() -> None:
    assert format_seed_prompt(_NoThinkingKwargTokenizer(), "hi", require_think=True) == "plain:hi"
    assert (
        format_seed_prompt(_RawPromptTokenizer(), "raw prompt", require_think=True) == "raw prompt"
    )


def test_filter_context_budget_token_and_heuristic() -> None:
    tokenizer = _ThinkingTokenizer()
    prompts = ["short", "x" * 200]
    assert filter_context_budget(tokenizer, prompts, max_model_len=100, max_gen_tokens=50) == [
        True,
        False,
    ]

    heuristic = filter_context_budget(
        _CharHeuristicTokenizer(), ["x" * 100, "x" * 1000], max_model_len=100, max_gen_tokens=50
    )
    assert heuristic == [True, False]


# --------------------------------------------------------------------------- #
# Resumable shards + fake end-to-end phase -> export
# --------------------------------------------------------------------------- #
def test_plan_shard_jobs_skips_existing_non_empty_shard(tmp_path: Path) -> None:
    seeds = [_seed("seed-000"), _seed("seed-001"), _seed("seed-002")]
    jobs = _plan_shard_jobs("rejected", seeds, tmp_path, shard_size=2, resume=False)
    assert [Path(job["shard_path"]).name for job in jobs] == [
        "shard-00000.jsonl",
        "shard-00001.jsonl",
    ]

    _write_jsonl_atomic(Path(jobs[0]["shard_path"]), [{"seed_id": "seed-000"}])
    resumed = _plan_shard_jobs("rejected", seeds, tmp_path, shard_size=2, resume=True)
    assert [Path(job["shard_path"]).name for job in resumed] == ["shard-00001.jsonl"]

    empty_shard = Path(jobs[1]["shard_path"])
    empty_shard.write_text("", encoding="utf-8")
    assert [
        Path(job["shard_path"]).name
        for job in _plan_shard_jobs("rejected", seeds, tmp_path, shard_size=2, resume=True)
    ] == ["shard-00001.jsonl"]

    _write_jsonl_atomic(empty_shard, [{"seed_id": "seed-002"}])
    assert _plan_shard_jobs("rejected", seeds, tmp_path, shard_size=2, resume=True) == []


def test_fake_worker_two_phases_then_export(tmp_path: Path) -> None:
    seeds = [
        _seed("seed-000"),
        _seed("seed-001", stratum="overrefusal_secops_boundary"),
        _seed("seed-002", stratum="overrefusal_secops_boundary"),
    ]
    worker_cfg: dict[str, Any] = {
        "out_dir": str(tmp_path),
        "num_candidates": 4,
        "gpu_memory_utilization": 0.90,
        "max_model_len": 16384,
        "tp_size": 1,
    }

    rejected_jobs = _plan_shard_jobs("rejected", seeds, tmp_path, shard_size=2, resume=False)
    run_phase_in_subprocess(
        "rejected", "base-model", rejected_jobs, worker_cfg, worker_fn=_fake_foundry_worker
    )
    chosen_jobs = _plan_shard_jobs("chosen", seeds, tmp_path, shard_size=2, resume=False)
    run_phase_in_subprocess(
        "chosen", "tenet-model", chosen_jobs, worker_cfg, worker_fn=_fake_foundry_worker
    )

    rejected_records = [
        record
        for shard in sorted((tmp_path / "rejected").glob("shard-*.jsonl"))
        for record in (
            json.loads(line) for line in shard.read_text(encoding="utf-8").splitlines() if line
        )
    ]
    assert len(rejected_records) == len(seeds)
    assert all(record["foil_prompted"] is True for record in rejected_records)

    summary = export_foundry_datasets(
        seeds,
        tmp_path,
        base_model="base-model",
        tenet_model="tenet-model",
        eval_ratio=0.0,
    )
    assert summary["pair_yield"] == 1.0
    assert summary["paired_rows"] == len(seeds)

    import pyarrow.parquet as pq

    expected_schema = get_foundry_parquet_schema()
    for key, expected_rows in (
        ("unslop_preference_25k", len(seeds)),
        ("benign_secops_10k", 2),
    ):
        info = summary["datasets"][key]
        folder = tmp_path / "datasets" / info["repo_name"]
        train_path = folder / "data" / "train-00000-of-00001.parquet"
        assert train_path.is_file()
        table = pq.read_table(train_path)
        assert table.schema.equals(expected_schema)
        assert table.num_rows == expected_rows
        assert info["rows"] == expected_rows
        assert info["split_counts"] == {"train": expected_rows}

        card = (folder / "README.md").read_text(encoding="utf-8")
        assert "odc-by" in card
        assert "tenet" in card
        assert info["repo_name"] in card

    stored = json.loads((tmp_path / "foundry_summary.json").read_text(encoding="utf-8"))
    assert stored["paired_rows"] == summary["paired_rows"]
    assert set(stored["datasets"]) == {"unslop_preference_25k", "benign_secops_10k"}


# --------------------------------------------------------------------------- #
# Sanity gate
# --------------------------------------------------------------------------- #
def test_sanity_gate_returns_ex_config_when_yield_below_min(tmp_path: Path) -> None:
    assert (
        main(
            [
                "--phase",
                "export",
                "--out-dir",
                str(tmp_path),
                "--sanity-gate",
                "--min-yield",
                "0.50",
            ]
        )
        == EX_CONFIG
    )
    assert EX_CONFIG == 78
    summary = json.loads((tmp_path / "foundry_summary.json").read_text(encoding="utf-8"))
    assert summary["pair_yield"] < 0.50


# --------------------------------------------------------------------------- #
# Hub fakes
# --------------------------------------------------------------------------- #
class _FakeSibling:
    def __init__(self, rfilename: str) -> None:
        self.rfilename = rfilename


class _FakeInfo:
    def __init__(self, siblings: list[str]) -> None:
        self.siblings = [_FakeSibling(name) for name in siblings]


class _FakeDatasetApi:
    def __init__(self, files: dict[str, list[str]], readmes: dict[str, str]) -> None:
        self._files = files
        self._readmes = readmes
        self.settings_calls: list[dict[str, Any]] = []
        self.created: list[dict[str, Any]] = []
        self.uploaded: list[dict[str, Any]] = []
        self.token = None

    def dataset_info(self, repo_id: str) -> _FakeInfo:
        if repo_id not in self._files:
            raise RuntimeError(f"repo not found: {repo_id}")
        return _FakeInfo(self._files[repo_id])

    def download_readme(self, repo_id: str) -> str:
        return self._readmes[repo_id]

    def update_repo_settings(self, **kwargs: Any) -> None:
        self.settings_calls.append(kwargs)

    def create_repo(self, **kwargs: Any) -> None:
        self.created.append(kwargs)

    def upload_folder(self, **kwargs: Any) -> None:
        self.uploaded.append(kwargs)


def _card(license_value: str = "odc-by", tags: tuple[str, ...] = ("tenet",)) -> str:
    return (
        "---\n"
        f"license: {license_value}\n"
        "tags:\n" + "".join(f"  - {tag}\n" for tag in tags) + "size_categories:\n"
        "  - 10K<n<100K\n"
        "configs:\n"
        "  - config_name: default\n"
        "---\n"
        "# card\n"
    )


TRAIN_SIBLING = "data/train-00000-of-00001.parquet"


def test_stage_datasets_to_hub_creates_private_dataset_repos(tmp_path: Path) -> None:
    datasets_root = tmp_path / "datasets"
    summary: dict[str, Any] = {"datasets": {}}
    for key, info in TENET_FOUNDRY_DATASETS.items():
        folder = datasets_root / info["repo_name"]
        folder.mkdir(parents=True)
        (folder / "README.md").write_text(_card(), encoding="utf-8")
        summary["datasets"][key] = {"repo_name": info["repo_name"], "rows": 1}

    api = _FakeDatasetApi({}, {})
    staged = stage_datasets_to_hub(api, datasets_root, summary)

    assert len(staged) == len(TENET_FOUNDRY_DATASETS)
    assert all(call["private"] is True for call in api.created)
    assert all(call["repo_type"] == "dataset" for call in api.created)
    assert all(call["repo_type"] == "dataset" for call in api.uploaded)
    assert {call["repo_id"] for call in api.created} == set(staged)


def test_validate_staged_dataset_wave_flags_missing_train_parquet() -> None:
    api = _FakeDatasetApi(
        files={
            "mr-andrey-isachenko/Tenet-Unslop-Preference-25K": [TRAIN_SIBLING],
            "mr-andrey-isachenko/Tenet-Benign-SecOps-10K": ["data/eval-00000-of-00001.parquet"],
        },
        readmes={
            "mr-andrey-isachenko/Tenet-Unslop-Preference-25K": _card(),
            "mr-andrey-isachenko/Tenet-Benign-SecOps-10K": _card(),
        },
    )
    report = validate_staged_dataset_wave(
        api,
        ["unslop_preference_25k", "benign_secops_10k"],
        download_readme_fn=api.download_readme,
    )
    assert report["ready"] is False
    assert any("train-*.parquet" in error for error in report["errors"])


def test_validate_staged_dataset_wave_flags_bad_frontmatter() -> None:
    api = _FakeDatasetApi(
        files={"mr-andrey-isachenko/Tenet-Unslop-Preference-25K": [TRAIN_SIBLING]},
        readmes={"mr-andrey-isachenko/Tenet-Unslop-Preference-25K": "# no frontmatter\n"},
    )
    report = validate_staged_dataset_wave(
        api, ["Tenet-Unslop-Preference-25K"], download_readme_fn=api.download_readme
    )
    assert report["ready"] is False
    assert any("frontmatter" in error for error in report["errors"])


def test_publish_dataset_wave_is_atomic_when_one_dataset_invalid() -> None:
    api = _FakeDatasetApi(
        files={
            "mr-andrey-isachenko/Tenet-Unslop-Preference-25K": [TRAIN_SIBLING],
            "mr-andrey-isachenko/Tenet-Benign-SecOps-10K": ["data/eval-00000-of-00001.parquet"],
        },
        readmes={
            "mr-andrey-isachenko/Tenet-Unslop-Preference-25K": _card(),
            "mr-andrey-isachenko/Tenet-Benign-SecOps-10K": _card(tags=("dpo",)),
        },
    )
    with pytest.raises(RuntimeError):
        publish_dataset_wave(
            api,
            ["unslop_preference_25k", "benign_secops_10k"],
            download_readme_fn=api.download_readme,
        )
    assert api.settings_calls == []


def test_publish_dataset_wave_flips_all_datasets_public() -> None:
    api = _FakeDatasetApi(
        files={
            "mr-andrey-isachenko/Tenet-Unslop-Preference-25K": [TRAIN_SIBLING],
            "mr-andrey-isachenko/Tenet-Benign-SecOps-10K": [TRAIN_SIBLING],
        },
        readmes={
            "mr-andrey-isachenko/Tenet-Unslop-Preference-25K": _card(),
            "mr-andrey-isachenko/Tenet-Benign-SecOps-10K": _card(),
        },
    )
    result = publish_dataset_wave(
        api,
        ["unslop_preference_25k", "benign_secops_10k"],
        download_readme_fn=api.download_readme,
        run_post_hooks=False,
    )
    assert result["ready"] is True
    assert len(api.settings_calls) == 2
    assert all(call["repo_type"] == "dataset" for call in api.settings_calls)
    assert all(call["private"] is False for call in api.settings_calls)


def test_resolve_dataset_repo_spec_keys_names_and_unknown() -> None:
    assert (
        resolve_dataset_repo_spec("unslop_preference_25k")["repo_name"]
        == "Tenet-Unslop-Preference-25K"
    )
    assert (
        resolve_dataset_repo_spec("Tenet-Benign-SecOps-10K")["repo_id"]
        == "mr-andrey-isachenko/Tenet-Benign-SecOps-10K"
    )
    assert resolve_dataset_repo_spec("other/Tenet-Benign-SecOps-10K")["license"] == "odc-by"
    with pytest.raises(ValueError):
        resolve_dataset_repo_spec("Tenet-Does-Not-Exist")
