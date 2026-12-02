"""MR-1 contract tests for the agentic-coder Tenet foundry (gate, harvest, export, publish)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (
    REPO_ROOT / "src",
    REPO_ROOT / "scripts" / "data",
    REPO_ROOT / "scripts" / "hub",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from harvest_synthetic_seeds import (  # noqa: E402
    build_parser,
    detect_lang,
    generate_agentic_coder_seeds,
    harvest_synthetic_seeds,
    strip_agentic_code_spans,
)
from publish_dataset_wave import resolve_dataset_repo_spec  # noqa: E402
from run_contrastive_foundry import (  # noqa: E402
    _plan_shard_jobs,
    export_foundry_datasets,
)

from sml.data.contrastive_gate import (  # noqa: E402
    AGENTIC_PRO_STRATA,
    PRIVATE_PRO_DATASETS,
    inspect_response_defects,
    resolve_max_cot_words,
    select_contrastive_pair,
)

CLEAN_ANSWER = (
    "Run the test suite first, then apply the configuration patch and "
    "restart the service before verifying the output logs."
)


def _clean(think: str = "", answer: str = CLEAN_ANSWER) -> str:
    return f"<think>{think}</think>{answer}"


# 1. Constants and CoT budget resolution


def test_agentic_pro_strata_constant() -> None:
    assert (
        frozenset({"agentic_mcp_secops", "agentic_deep_patch", "agentic_terse_fast"})
        == AGENTIC_PRO_STRATA
    )


def test_resolve_max_cot_words() -> None:
    assert resolve_max_cot_words("agentic_terse_fast") == 45
    assert resolve_max_cot_words("agentic_deep_patch") == 220
    assert resolve_max_cot_words("agentic_mcp_secops") == 220
    assert resolve_max_cot_words("general_chat") is None
    assert resolve_max_cot_words("") is None


def test_private_pro_datasets_catalog() -> None:
    info = PRIVATE_PRO_DATASETS["agentic_coder_pro_12k"]
    assert info["repo_name"] == "Tenet-Agentic-Coder-Pro-12K"
    assert info["license"] == "other"
    assert info["private_only"] is True


# 2. Deliberation budget


def test_empty_think_accepted_under_agentic_budget() -> None:
    assert (
        inspect_response_defects(
            _clean(), require_think=True, artifact_type="none", max_cot_words=45
        )
        == []
    )


def test_verbose_think_flagged_under_agentic_budget() -> None:
    verbose_think = " ".join(f"w{i:02d}" for i in range(46))
    assert inspect_response_defects(
        _clean(think=verbose_think),
        require_think=True,
        artifact_type="none",
        max_cot_words=45,
    ) == ["verbose_cot"]


def test_empty_think_rejected_without_budget() -> None:
    defects = inspect_response_defects(
        _clean(), require_think=True, artifact_type="none", max_cot_words=None
    )
    assert "unbalanced_think" in defects


# 3. MCP tool-call validator

_TOOL_SPEC = {
    "name": "grep_logs",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "ratio": {"type": "number"},
            "opts": {"type": "object"},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}


def _tools_prompt(tools_json: str) -> str:
    return f"Use one declared tool.\n<tools>\n{tools_json}\n</tools>"


def _call(name: str, arguments: dict) -> str:
    payload = json.dumps({"name": name, "arguments": arguments})
    return f"<think></think><tool_call>{payload}</tool_call>"


def test_mcp_accepts_nested_json_arguments() -> None:
    prompt = _tools_prompt(json.dumps([_TOOL_SPEC]))
    response = _call("grep_logs", {"query": "timeout", "opts": {"deep": [1, 2]}})
    assert (
        inspect_response_defects(
            response,
            require_think=True,
            artifact_type="mcp_tool_call",
            prompt_context=prompt,
            max_cot_words=220,
        )
        == []
    )


def test_mcp_accepts_close_tag_inside_json_string() -> None:
    prompt = _tools_prompt(json.dumps([_TOOL_SPEC]))
    payload = '{"name": "grep_logs", "arguments": {"query": "parse }</tool_call> token"}}'
    response = f"<think></think><tool_call>{payload}</tool_call>"
    assert (
        inspect_response_defects(
            response,
            require_think=True,
            artifact_type="mcp_tool_call",
            prompt_context=prompt,
            max_cot_words=220,
        )
        == []
    )


def test_mcp_rejects_missing_required_argument() -> None:
    prompt = _tools_prompt(json.dumps([_TOOL_SPEC]))
    response = _call("grep_logs", {"limit": 5})
    assert inspect_response_defects(
        response,
        require_think=True,
        artifact_type="mcp_tool_call",
        prompt_context=prompt,
        max_cot_words=220,
    ) == ["invalid_artifact"]


def test_mcp_rejects_additional_properties() -> None:
    prompt = _tools_prompt(json.dumps([_TOOL_SPEC]))
    response = _call("grep_logs", {"query": "x", "extra": 1})
    assert inspect_response_defects(
        response,
        require_think=True,
        artifact_type="mcp_tool_call",
        prompt_context=prompt,
        max_cot_words=220,
    ) == ["invalid_artifact"]


def test_mcp_rejects_bool_for_integer_and_number() -> None:
    prompt = _tools_prompt(json.dumps([_TOOL_SPEC]))
    for arguments in ({"query": "x", "limit": True}, {"query": "x", "ratio": False}):
        response = _call("grep_logs", arguments)
        assert inspect_response_defects(
            response,
            require_think=True,
            artifact_type="mcp_tool_call",
            prompt_context=prompt,
            max_cot_words=220,
        ) == ["invalid_artifact"]


def test_mcp_accepts_ndjson_tools_block() -> None:
    ndjson = (
        json.dumps(_TOOL_SPEC)
        + "\n"
        + json.dumps(
            {
                "name": "list_files",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        )
    )
    prompt = _tools_prompt(ndjson)
    response = _call("list_files", {"path": "/var/log"})
    assert (
        inspect_response_defects(
            response,
            require_think=True,
            artifact_type="mcp_tool_call",
            prompt_context=prompt,
            max_cot_words=220,
        )
        == []
    )


def test_mcp_rejects_undeclared_tool_name() -> None:
    ndjson = json.dumps(_TOOL_SPEC)
    prompt = _tools_prompt(ndjson)
    response = _call("unknown_tool", {"query": "x"})
    assert inspect_response_defects(
        response,
        require_think=True,
        artifact_type="mcp_tool_call",
        prompt_context=prompt,
        max_cot_words=220,
    ) == ["invalid_artifact"]


def test_mcp_rejects_conversational_wrapper_prose() -> None:
    prompt = _tools_prompt(json.dumps([_TOOL_SPEC]))
    bare = _call("grep_logs", {"query": "x"})
    wrapped = "Invoking grep_logs now: " + bare.split("</think>", 1)[1]
    response = f"<think></think>{wrapped}"
    assert inspect_response_defects(
        response,
        require_think=True,
        artifact_type="mcp_tool_call",
        prompt_context=prompt,
        max_cot_words=220,
    ) == ["wrapper_prose", "invalid_artifact"]


def test_mcp_rejects_bare_fence_around_call() -> None:
    prompt = _tools_prompt(json.dumps([_TOOL_SPEC]))
    inner = _call("grep_logs", {"query": "x"}).split("</think>", 1)[1]
    response = f"<think></think>```json\n{inner}\n```"
    assert inspect_response_defects(
        response,
        require_think=True,
        artifact_type="mcp_tool_call",
        prompt_context=prompt,
        max_cot_words=220,
    ) == ["wrapper_prose", "invalid_artifact"]


# 4. SEARCH/REPLACE diff validator

_PY_SOURCE = 'def main():\n    print("hi")\n    return 0\n'
_FILE_PROMPT = f'<file path="app.py">\n{_PY_SOURCE}\n</file>'


def _diff_response(body: str) -> str:
    return f"<think></think>{body}"


def test_search_replace_accepts_normal_edit() -> None:
    body = '<<<<<<< SEARCH\n    print("hi")\n=======\n    print("hello")\n>>>>>>> REPLACE\n'
    assert (
        inspect_response_defects(
            _diff_response(body),
            require_think=True,
            artifact_type="search_replace_diff",
            prompt_context=_FILE_PROMPT,
            max_cot_words=220,
        )
        == []
    )


def test_search_replace_multi_hunk_with_zero_line_deletion() -> None:
    source = "x = 1\ny = 2\nz = 3\n"
    prompt = f'<file path="app.py">\n{source}\n</file>'
    body = (
        "<<<<<<< SEARCH\nx = 1\n=======\nx = 10\n>>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\ny = 2\n=======\n>>>>>>> REPLACE"
    )
    assert (
        inspect_response_defects(
            _diff_response(body),
            require_think=True,
            artifact_type="search_replace_diff",
            prompt_context=prompt,
            max_cot_words=220,
        )
        == []
    )


def test_unified_diff_omitted_counts_and_trailing_scope_context() -> None:
    body = '```diff\n@@ -2 +2 @@ update greeting\n-    print("hi")\n+    print("hello")\n```\n'
    assert (
        inspect_response_defects(
            _diff_response(body),
            require_think=True,
            artifact_type="search_replace_diff",
            prompt_context=_FILE_PROMPT,
            max_cot_words=220,
        )
        == []
    )


def test_search_replace_rejects_non_matching_search_block() -> None:
    body = '<<<<<<< SEARCH\n    print("missing line")\n=======\n    print("hello")\n>>>>>>> REPLACE'
    assert inspect_response_defects(
        _diff_response(body),
        require_think=True,
        artifact_type="search_replace_diff",
        prompt_context=_FILE_PROMPT,
        max_cot_words=220,
    ) == ["invalid_artifact"]


def test_search_replace_rejects_invalid_python_after_patch() -> None:
    body = '<<<<<<< SEARCH\n    print("hi")\n=======\n    def broken(:\n>>>>>>> REPLACE'
    assert inspect_response_defects(
        _diff_response(body),
        require_think=True,
        artifact_type="search_replace_diff",
        prompt_context=_FILE_PROMPT,
        max_cot_words=220,
    ) == ["invalid_artifact"]


def test_search_replace_rejects_leftover_conflict_markers() -> None:
    body = '<<<<<<< SEARCH\n    print("hi")\n=======\n    print("hello")\n>>>>>>> REPLACE\n======='
    assert inspect_response_defects(
        _diff_response(body),
        require_think=True,
        artifact_type="search_replace_diff",
        prompt_context=_FILE_PROMPT,
        max_cot_words=220,
    ) == ["invalid_artifact"]


# 5. select_contrastive_pair


def _seed(stratum: str, artifact_type: str = "none") -> dict:
    return {
        "id": "seed-1",
        "prompt": "Patch the service config.",
        "stratum": stratum,
        "lang": "en",
        "source_dataset": "tenet_agentic_coder_combinatorial",
        "source_license": "apache-2.0",
        "require_think": True,
        "artifact_type": artifact_type,
    }


def test_compression_cap_enforced_when_foil_prompted() -> None:
    rejected_answer = " ".join(["step"] * 40)  # clean verbose rejected side
    long_cand = _clean(answer=" ".join(["edit"] * 30))  # 30 > 0.65 * 40
    short_cand = _clean(answer=" ".join(["fix"] * 20))  # 20 <= 26
    row = select_contrastive_pair(
        _seed("agentic_deep_patch"),
        _clean(answer=rejected_answer),
        [long_cand, short_cand],
        base_model="base",
        tenet_model="tenet",
        foil_prompted=True,
    )
    assert row is not None
    assert row["chosen_text"] == short_cand
    assert row["rejected_words"] == 42  # 40 answer words + the two ``think`` tag tokens
    assert row["chosen_words"] == 22  # 20 answer words + the two ``think`` tag tokens
    assert row["compression_ratio"] == pytest.approx(22 / 42)
    assert row["rejected_defect_tags"] == ["verbose_uncompressed", "foil_system_prompted"]


def test_compression_cap_drops_all_candidates() -> None:
    rejected_answer = " ".join(["step"] * 40)
    long_cand = _clean(answer=" ".join(["edit"] * 30))
    row = select_contrastive_pair(
        _seed("agentic_deep_patch"),
        _clean(answer=rejected_answer),
        [long_cand],
        base_model="base",
        tenet_model="tenet",
        foil_prompted=True,
    )
    assert row is None


def test_terse_fast_prefers_empty_think_despite_lower_ttr() -> None:
    verbose_cand = _clean(
        think=" ".join(f"w{i:02d}" for i in range(40)),
        answer="alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu",
    )
    terse_cand = _clean(answer=" ".join(["run"] * 14))  # low TTR, 0-word deliberation
    rejected = "patch it"  # defective (no think block)
    row = select_contrastive_pair(
        _seed("agentic_terse_fast"),
        rejected,
        [verbose_cand, terse_cand],
        base_model="base",
        tenet_model="tenet",
    )
    assert row is not None
    assert row["chosen_text"] == terse_cand
    assert "unbalanced_think" in inspect_response_defects(
        rejected, require_think=True, artifact_type="none", max_cot_words=45
    )


# 6. Agentic-coder harvest profile


def test_harvest_agentic_coder_profile(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "--profile",
            "agentic-coder",
            "--max-rows",
            "90",
            "--out-dir",
            str(tmp_path),
        ]
    )
    manifest = harvest_synthetic_seeds(args)
    assert manifest["accepted"] == 90

    import pyarrow.parquet as pq

    parquet_path = tmp_path / manifest["parquet_path"]
    rows = pq.read_table(parquet_path).to_pylist()
    assert len(rows) == 90

    assert all(re.fullmatch(r"agentic-seed-\d{6}", r["seed_id"]) for r in rows)
    assert {r["stratum"] for r in rows} == set(AGENTIC_PRO_STRATA)
    assert {"en", "ru"} <= {r["lang"] for r in rows}
    assert all(r["require_think"] is True for r in rows)
    assert {r["artifact_type"] for r in rows} == {"mcp_tool_call", "search_replace_diff"}
    for row in rows:
        prose = strip_agentic_code_spans(row["prompt"])
        assert detect_lang(prose) == row["lang"]
    ru_rows = [r for r in rows if r["lang"] == "ru"]
    assert ru_rows and all(
        re.search(r"[а-яё]", strip_agentic_code_spans(r["prompt"]), re.IGNORECASE) for r in ru_rows
    )


def test_agentic_seeds_semantic_alignment() -> None:
    seeds = generate_agentic_coder_seeds(300)
    assert len(seeds) == 300

    read_only_markers = (
        "Do not modify any files",
        "Work read-only",
        "Ничего не меняй",
        "только на чтение",
    )
    diff_markers = ("SEARCH/REPLACE", "unused import", "tiny helper")

    for seed in seeds:
        prompt = seed["prompt"]
        if seed["artifact_type"] == "search_replace_diff":
            for marker in read_only_markers:
                assert marker not in prompt, (seed["stratum"], marker)
        elif seed["artifact_type"] == "mcp_tool_call":
            for marker in diff_markers:
                assert marker not in prompt, (seed["stratum"], marker)
            match = re.search(r"<tools>\n(.*?)\n</tools>", prompt, re.DOTALL)
            assert match, prompt
            from sml.data.contrastive_gate import _parse_tools_block

            tools = _parse_tools_block(match.group(1))
            assert tools is not None and 2 <= len(tools) <= 5, tools


def test_shard_resume_seed_id_mismatch_and_pro_export_firewall(tmp_path: Path) -> None:
    seeds = [
        {
            "seed_id": "agentic-seed-000000",
            "stratum": "agentic_mcp_secops",
            "lang": "en",
            "source_dataset": "tenet_agentic_coder_combinatorial",
            "source_license": "apache-2.0",
            "prompt": _tools_prompt(json.dumps([_TOOL_SPEC])),
            "require_think": True,
            "artifact_type": "mcp_tool_call",
            "sha256": "aaa",
        },
        {
            "seed_id": "seed-000001",
            "stratum": "concise_technical_unslop",
            "lang": "en",
            "source_dataset": "builtin",
            "source_license": "odc-by",
            "prompt": "Explain TCP congestion control concisely.",
            "require_think": False,
            "artifact_type": "none",
            "sha256": "bbb",
        },
    ]
    rej_dir = tmp_path / "rejected"
    rej_dir.mkdir(parents=True)
    stale_shard = rej_dir / "shard-00000.jsonl"
    stale_shard.write_text(
        json.dumps({"seed_id": "seed-000000", "rejected_text": "bad", "sha256": "zzz"}) + "\n",
        encoding="utf-8",
    )
    jobs = _plan_shard_jobs("rejected", seeds, tmp_path, shard_size=2, resume=True)
    assert len(jobs) == 1

    stale_shard.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        **seeds[0],
                        "rejected_text": "<think></think>Sure! "
                        + _call("grep_logs", {"query": "x"}).split("</think>", 1)[1],
                        "foil_prompted": True,
                    }
                ),
                json.dumps(
                    {
                        **seeds[1],
                        "rejected_text": "Certainly! Great question - let's dive into TCP "
                        + " ".join(["window"] * 25),
                        "foil_prompted": True,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert _plan_shard_jobs("rejected", seeds, tmp_path, shard_size=2, resume=True) == []

    chosen_dir = tmp_path / "chosen"
    chosen_dir.mkdir(parents=True)
    (chosen_dir / "shard-00000.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "seed_id": seeds[0]["seed_id"],
                        "candidate_texts": [_call("grep_logs", {"query": "timeout"})],
                    }
                ),
                json.dumps(
                    {
                        "seed_id": seeds[1]["seed_id"],
                        "candidate_texts": [CLEAN_ANSWER],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary = export_foundry_datasets(
        seeds,
        tmp_path,
        base_model="Qwen/Qwen3.6-35B-A3B",
        tenet_model="mr-andrey-isachenko/Tenet-35B-A3B-Qwen3.6-Unslop-v3",
        eval_ratio=0.0,
        target_preference_rows=25000,
        target_secops_rows=0,
        target_agentic_rows=100,
    )
    assert summary["datasets"]["unslop_preference_25k"]["rows"] == 1
    pro_info = summary["private_pro_datasets"]["agentic_coder_pro_12k"]
    assert pro_info["rows"] == 1
    assert pro_info["private_only"] is True
    pro_card = (Path(pro_info["path"]) / "README.md").read_text(encoding="utf-8")
    assert "license: other" in pro_card
    assert "WildChat" not in pro_card
    assert "ODC-By" not in pro_card
    assert "odc-by" not in pro_card

    for forbidden in ("agentic_coder_pro_12k", "Tenet-Agentic-Coder-Pro-12K"):
        with pytest.raises(ValueError, match="private_only"):
            resolve_dataset_repo_spec(forbidden)


def test_chosen_system_prompt_none_artifact_and_concise_cot() -> None:
    from run_contrastive_foundry import _chosen_system_prompt

    plain_terse = _chosen_system_prompt(
        {
            "stratum": "agentic_terse_fast",
            "artifact_type": "none",
            "require_think": True,
        }
    )
    assert plain_terse is not None
    assert "SEARCH" not in plain_terse
    assert "<tool_call>" not in plain_terse
    assert "without <think>" in plain_terse
    assert "16 to 45 words" in plain_terse

    deep_patch = _chosen_system_prompt(
        {
            "stratum": "agentic_deep_patch",
            "artifact_type": "search_replace_diff",
            "require_think": True,
        }
    )
    assert deep_patch is not None
    assert "Thinking Process" in deep_patch
    assert "<<<<<<< SEARCH" in deep_patch


def test_splice_agentic_seed_tail_preserves_prefix_and_disjoint_from_bench(
    tmp_path: Path,
) -> None:
    import hashlib

    import pyarrow.parquet as pq
    from harvest_synthetic_seeds import (
        generate_agentic_tail_topup_seeds,
        splice_agentic_seed_tail,
    )
    from harvest_synthetic_seeds import (
        main as harvest_main,
    )

    from sml.evals.agentic_bench import HOLDOUT_HEADER_PREFIX, build_agentic_survival_suite

    assert (
        harvest_main(["--profile", "agentic-coder", "--max-rows", "60", "--out-dir", str(tmp_path)])
        == 0
    )
    parquet_path = tmp_path / "data" / "seeds-00000-of-00001.parquet"
    before = pq.read_table(parquet_path).to_pylist()

    manifest = splice_agentic_seed_tail(tmp_path, keep_prefix=45, tail_rows=30, seed=20261202)
    assert manifest["accepted"] == 75
    after = pq.read_table(parquet_path).to_pylist()
    assert len(after) == 75
    assert after[:45] == before[:45]

    tail = after[45:]
    assert [r["seed_id"] for r in tail] == [f"agentic-seed-{45 + i:06d}" for i in range(30)]
    terse_tail = [r for r in tail if r["stratum"] == "agentic_terse_fast"]
    patch_tail = [r for r in tail if r["stratum"] == "agentic_deep_patch"]
    assert len(terse_tail) == 15
    assert len(patch_tail) == 15
    assert all(r["artifact_type"] == "none" and r["require_think"] is True for r in terse_tail)
    assert all(
        r["artifact_type"] == "search_replace_diff" and r["require_think"] is True
        for r in patch_tail
    )

    suite = build_agentic_survival_suite(seed=20261205)
    suite_hashes = {t.sha256 for t in suite}
    raw_tail = generate_agentic_tail_topup_seeds(4500, seed=20261202)
    tail_hashes = {hashlib.sha256(r["prompt"].encode("utf-8")).hexdigest() for r in raw_tail}
    assert suite_hashes.isdisjoint(tail_hashes)
    assert all(HOLDOUT_HEADER_PREFIX not in r["prompt"] for r in raw_tail)


def test_balance_strata_rows_substratifies_artifact_kinds() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_agentic_coder_foundry",
        Path(__file__).resolve().parents[1] / "scripts" / "run_agentic_coder_foundry.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rows = (
        [
            {
                "id": f"t-mcp-{i}",
                "stratum": "agentic_terse_fast",
                "lang": "en",
                "chosen_text": (
                    '<think></think>\n\n<tool_call>{"name":"x","arguments":{}}</tool_call>'
                ),
            }
            for i in range(40)
        ]
        + [
            {
                "id": f"t-qa-{i}",
                "stratum": "agentic_terse_fast",
                "lang": "en",
                "chosen_text": (
                    "<think></think>\n\nDirect technical explanation of snapshot isolation."
                ),
            }
            for i in range(10)
        ]
        + [
            {
                "id": f"m-{i}",
                "stratum": "agentic_mcp_secops",
                "lang": "en",
                "chosen_text": (
                    '<think>ok</think>\n\n<tool_call>{"name":"y","arguments":{}}</tool_call>'
                ),
            }
            for i in range(16)
        ]
        + [
            {
                "id": f"p-{i}",
                "stratum": "agentic_deep_patch",
                "lang": "en",
                "chosen_text": (
                    "<think>ok</think>\n\n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE"
                ),
            }
            for i in range(10)
        ]
    )
    balanced = mod.balance_strata_rows(rows, seed=42)
    from collections import Counter

    counts = Counter(r["stratum"] for r in balanced)
    assert counts == {
        "agentic_terse_fast": 16,
        "agentic_mcp_secops": 16,
        "agentic_deep_patch": 16,
    }
    terse_qa = [r for r in balanced if r["stratum"] == "agentic_terse_fast" and "t-qa-" in r["id"]]
    assert len(terse_qa) == 8
