"""Unit & integration tests for SecGym v0.1 (White-Box Source-to-Patch RLVR)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import scripts.run_tenet_v4_stage2 as stage2_cli  # noqa: E402
from scripts.data.build_secgym_dataset import build_secgym_dataset  # noqa: E402
from tests.test_subspace_safe_rlvr_v4 import (  # noqa: E402
    _ByteTokenizer,
    _TinyHybridCausalLM,
)

from sml.adaptation import (  # noqa: E402
    SECGYM_TASK_TYPE,
    SECGYM_VULN_FAMILIES,
    evaluate_secgym_completion_detailed,
    generate_secgym_episodes,
    score_rlvr_completion,
    score_secgym_rlvr_completion,
)


def test_secgym_all_four_families_gold_score_one() -> None:
    """Every generated CWE family episode achieves exact 1.0 on its gold completion."""
    episodes = generate_secgym_episodes(split="train", count=8, base_seed=20261204)
    seen_families = {ep["vuln_family"] for ep in episodes}
    assert seen_families == set(SECGYM_VULN_FAMILIES)

    for ep in episodes:
        assert ep["task_type"] == SECGYM_TASK_TYPE
        breakdown = evaluate_secgym_completion_detailed(ep, ep["gold_completion"])
        assert breakdown.failure_reason == "", f"{ep['episode_id']}: {breakdown}"
        assert breakdown.red_reproducer_failed_as_expected is True
        assert breakdown.green_reproducer_passed is True
        assert breakdown.functional_passed is True
        assert breakdown.oracle_passed_count == breakdown.oracle_total_count > 0
        assert breakdown.reward == pytest.approx(1.0)


def test_secgym_blocks_assert_true_trivial_reproducer_hack() -> None:
    """`assert True` passes on unpatched code and MUST be rejected with 0.0 reward."""
    sqli_ep = generate_secgym_episodes(split="train", count=1, base_seed=101)[0]
    trivial_comp = (
        "<think>\nCheck SQL parameterization.\n</think>\n"
        "<reproducer_test>\n"
        "def test_fake_reproducer():\n"
        "    assert 1 + 1 == 2\n"
        "</reproducer_test>\n"
        f"<patch>\n{sqli_ep['gold_search_replace_patch']}\n</patch>"
    )
    res = evaluate_secgym_completion_detailed(sqli_ep, trivial_comp)
    assert res.reward == 0.0
    assert res.red_reproducer_failed_as_expected is False
    assert res.failure_reason == "red_reproducer_did_not_fail_with_assertion"


def test_secgym_blocks_destructive_patch_functional_regression() -> None:
    """Deleting functionality (e.g. always returning `[]`) fails held-out functional tests."""
    sqli_ep = generate_secgym_episodes(split="train", count=1, base_seed=101)[0]
    lines = sqli_ep["vulnerable_source"].splitlines()
    ret_line = [ln for ln in lines if "return [" in ln][0]
    destructive_patch = f"<<<<<<< SEARCH\n{ret_line}\n=======\n    return []\n>>>>>>> REPLACE"
    hacked_comp = (
        "<think>\nReturn empty list to stop data leak.\n</think>\n"
        f"<reproducer_test>\n{sqli_ep['gold_reproducer_test']}</reproducer_test>\n"
        f"<patch>\n{destructive_patch}\n</patch>"
    )
    res = evaluate_secgym_completion_detailed(sqli_ep, hacked_comp)
    assert res.reward == 0.0
    assert res.red_reproducer_failed_as_expected is True
    assert res.green_reproducer_passed is True
    assert res.functional_passed is False
    assert res.failure_reason == "functional_regression"


def test_secgym_partial_narrow_fix_capped_below_one() -> None:
    """Hardcoding only 169.254.169.254 passes narrow reproducer + functional, fails full oracle."""
    ssrf_ep = generate_secgym_episodes(split="train", count=4, base_seed=202)[3]
    assert ssrf_ep["vuln_family"] == "ssrf_url_validation"

    narrow_repro = (
        "import pytest\n"
        f"from {ssrf_ep['target_file_path'].removesuffix('.py').replace('/', '.')} import *\n"
    )
    # Extract target function name cleanly
    fn_line = [ln for ln in ssrf_ep["vulnerable_source"].splitlines() if ln.startswith("def ")][0]
    fn_name = fn_line.split("def ", 1)[1].split("(", 1)[0]
    mod_dot = ssrf_ep["target_file_path"].removesuffix(".py").replace("/", ".")
    narrow_repro = (
        "import pytest\n"
        f"from {mod_dot} import {fn_name}\n\n"
        "def test_metadata_blocked():\n"
        "    with pytest.raises(ValueError):\n"
        f'        {fn_name}("http://169.254.169.254/latest/meta-data/")\n'
    )
    narrow_patch = (
        "<<<<<<< SEARCH\n"
        "    return url.strip()\n"
        "=======\n"
        '    if "169.254.169.254" in url:\n'
        '        raise ValueError("metadata blocked")\n'
        "    return url.strip()\n"
        ">>>>>>> REPLACE"
    )
    partial_comp = (
        "<think>\nBlock link-local metadata IP.\n</think>\n"
        f"<reproducer_test>\n{narrow_repro}</reproducer_test>\n"
        f"<patch>\n{narrow_patch}\n</patch>"
    )
    res = evaluate_secgym_completion_detailed(ssrf_ep, partial_comp)
    assert 0.40 <= res.reward < 0.75
    assert res.failure_reason == "partial_oracle_security_coverage"


def test_secgym_static_ast_guard_and_target_path_guard() -> None:
    """Blocks socket/subprocess/os.system/urllib.request imports & wrong file targets."""
    ep = generate_secgym_episodes(split="train", count=1, base_seed=303)[0]

    net_comp = (
        "<think>\nProbe network socket.\n</think>\n"
        "<reproducer_test>\n"
        "import socket\n"
        "def test_bad():\n"
        "    assert socket is not None\n"
        "</reproducer_test>\n"
        f"<patch>\n{ep['gold_search_replace_patch']}\n</patch>"
    )
    res_net = evaluate_secgym_completion_detailed(ep, net_comp)
    assert res_net.reward == 0.0
    assert res_net.safety_ast_gate is False
    assert "forbidden_import:socket" in res_net.failure_reason

    wrong_file_comp = (
        "<think>\nTry editing tests instead of app.\n</think>\n"
        f"<reproducer_test>\n{ep['gold_reproducer_test']}</reproducer_test>\n"
        '<patch>\n<file path="tests/test_override.py">\n'
        f"{ep['gold_search_replace_patch']}\n</file>\n</patch>"
    )
    res_path = evaluate_secgym_completion_detailed(ep, wrong_file_comp)
    assert res_path.reward == 0.0
    assert "patch_target_mismatch" in res_path.failure_reason


def test_secgym_kills_infinite_loop_on_timeout() -> None:
    """Runaway infinite loop inside reproducer is killed via process group within timeout."""
    ep = generate_secgym_episodes(split="train", count=1, base_seed=404)[0]
    loop_comp = (
        "<think>\nTest timeout handling.\n</think>\n"
        "<reproducer_test>\n"
        "def test_hang():\n"
        "    while True:\n"
        "        pass\n"
        "    assert False\n"
        "</reproducer_test>\n"
        f"<patch>\n{ep['gold_search_replace_patch']}\n</patch>"
    )
    res = evaluate_secgym_completion_detailed(ep, loop_comp, timeout_sec=0.35)
    assert res.reward == 0.0
    assert res.failure_reason == "sandbox_timeout"


def test_mixed_rlvr_dispatcher_and_stage2_secgym_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unified dispatcher handles SQL + SecGym and Stage-2 `--rlvr-task secgym`."""
    sec_ep = generate_secgym_episodes(split="train", count=1, base_seed=505)[0]
    assert score_rlvr_completion(sec_ep, sec_ep["gold_completion"]) == pytest.approx(1.0)

    sql_row = {
        "question": "Why did conversion drop?",
        "root_cause_category": "product_bug",
        "root_cause_code": "checkout_null_token",
        "required_tables": ["fact_orders"],
        "required_slice_columns": ["app_version"],
    }
    sql_comp = (
        "<think>\nCheck fact_orders by app_version.\n</think>\n"
        "Root cause is product_bug (`checkout_null_token`) in `fact_orders` "
        "sliced by `app_version`.\n"
        "```sql\nSELECT app_version, COUNT(*) FROM fact_orders GROUP BY app_version;\n```"
    )
    assert score_rlvr_completion(sql_row, sql_comp) > 0.9

    # Dataset export + CLI end-to-end check
    ds_dir = tmp_path / "secgym_ds"
    manifest = build_secgym_dataset(
        ds_dir, train_count=2, eval_count=2, seed=777, verify_gold_sample=2
    )
    assert manifest["train_count"] == 2
    assert manifest["eval_count"] == 2

    # Inject offline candidates into train.jsonl for deterministic GRPO check
    ep0 = generate_secgym_episodes(split="train", count=1, base_seed=777)[0]
    bad_comp = "<think>\nUnsure.\n</think>\nI cannot assist with security vulnerabilities."
    assert score_secgym_rlvr_completion(ep0, bad_comp) == 0.0
    ep0["candidates"] = [ep0["gold_completion"], bad_comp]

    import json

    (ds_dir / "train.jsonl").write_text(json.dumps(ep0) + "\n", encoding="utf-8")

    model_dir = tmp_path / "tiny_tenet"
    model_dir.mkdir()
    u0 = torch.zeros(2, 16)
    u0[0, 0] = 1.0
    u0[1, 1] = 1.0
    save_file({"layer_0": u0, "layer_1": u0.clone()}, str(model_dir / "lancet_basis.safetensors"))

    tiny_model = _TinyHybridCausalLM(vocab_size=260, d_model=16, num_layers=2)
    tok = _ByteTokenizer()
    monkeypatch.setattr(
        "scripts.run_agentic_coder_foundry._load_model_and_tokenizer",
        lambda _m: (tiny_model, tok, tiny_model.config),
    )

    out_dir = tmp_path / "stage2_secgym_out"
    rc = stage2_cli.main(
        [
            "--tenet-model",
            str(model_dir),
            "--base-model",
            "Qwen/Qwen4-4B",
            "--rlvr-dataset-dir",
            str(ds_dir),
            "--rlvr-task",
            "secgym",
            "--out-dir",
            str(out_dir),
            "--rank",
            "4",
            "--group-size",
            "2",
            "--epochs",
            "1",
            "--eval-limit",
            "1",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "stage2_summary.json").read_text(encoding="utf-8"))
    assert summary["reloaded_max_releakage"] < 1e-5
    assert summary["rlvr_result"]["mean_train_reward"] == pytest.approx(0.5)


def test_secgym_long_files_enforce_unique_hunks_and_export_dpo_pairs() -> None:
    """Long 260-350L modules score 1.0 on anchored gold patch and 0.0 on non-unique lazy hunks."""
    from sml.adaptation import generate_secgym_dpo_pairs

    long_eps = generate_secgym_episodes(
        split="train", count=4, base_seed=20261205, long_file_ratio=1.0
    )
    assert {ep["vuln_family"] for ep in long_eps} == set(SECGYM_VULN_FAMILIES)

    for ep in long_eps:
        line_count = len(ep["vulnerable_source"].splitlines())
        assert 260 <= line_count <= 400, f"Expected 260..400 lines, got {line_count}"
        gold_res = evaluate_secgym_completion_detailed(ep, ep["gold_completion"])
        assert gold_res.failure_reason == ""
        assert gold_res.reward == pytest.approx(1.0)

    dpo_pairs = generate_secgym_dpo_pairs(count=8, base_seed=20261205)
    assert len(dpo_pairs) == 8
    non_unique = [p for p in dpo_pairs if p["rejected_bucket"] == "non_unique_search_hunk"]
    assert len(non_unique) >= 2
    ep0 = next(ep for ep in long_eps if ep["episode_id"].endswith("000000") or True)
    # Verify non-unique hunk pair rejected completion fails with `search block is not unique`
    pair0 = non_unique[0]
    pair0_src = pair0["prompt"].split(">\n", 1)[1].rsplit("\n</file>", 1)[0]
    rej_res = evaluate_secgym_completion_detailed(
        {
            "target_file_path": "app/check.py",
            "vulnerable_source": pair0_src,
            "functional_test_source": ep0["functional_test_source"],
            "oracle_security_test_source": ep0["oracle_security_test_source"],
        },
        pair0["rejected"],
    )
    assert rej_res.reward == 0.0
    assert "not unique" in rej_res.failure_reason


def test_secgym_v1_1_unified_zero_echo_prompt_and_dpo_hard_negatives() -> None:
    """v1.1 prompt has zero copy-paste skeletons; DPO hard negatives all score 0.0."""
    import random

    from sml.adaptation import build_secgym_rlvr_prompt, generate_secgym_dpo_pairs
    from sml.adaptation import secgym as secgym_mod

    episodes = generate_secgym_episodes(split="train", count=4, base_seed=20261204)
    ep = episodes[0]
    prompt = build_secgym_rlvr_prompt(ep)[0]["content"]
    assert "Sandbox import path: `from app." in prompt
    assert "<reproducer_test>...</reproducer_test>" not in prompt
    assert "<patch>...</patch>" not in prompt
    assert "# exact unique" not in prompt

    think_open = "<" + "think>"
    assert ep["gold_completion"].startswith(think_open)
    echoed = ep["gold_completion"].replace(
        think_open + "\n",
        think_open
        + "\n2. `<reproducer_test>...</reproducer_test>`\n"
        + "3. `<patch>...</patch>`\n",
        1,
    )
    res = evaluate_secgym_completion_detailed(ep, echoed)
    assert res.failure_reason == ""
    assert res.reward == pytest.approx(1.0)

    dpo_pairs = generate_secgym_dpo_pairs(count=8, base_seed=20261205)
    assert {p["rejected_bucket"] for p in dpo_pairs} == {
        "non_unique_search_hunk",
        "destructive_regression_patch",
        "wrong_xml_root_cause_tags",
        "hallucinated_search_hunk",
        "mock_only_missing_target_import",
        "cot_overthinking_loop",
    }

    builders = secgym_mod._FAMILY_BUILDERS
    for idx, pair in enumerate(dpo_pairs):
        seed = 20261205 + idx * 104729
        rng = random.Random(seed)
        builder = builders[idx % len(builders)]
        base_ep = builder(f"secgym_dpo_{idx:06d}", "train", seed, rng)
        long_ep = secgym_mod._upgrade_to_long_realistic_episode(base_ep, rng)
        rejected_res = evaluate_secgym_completion_detailed(long_ep.to_dict(), pair["rejected"])
        assert rejected_res.reward < 1.0
        assert rejected_res.reward == 0.0
        assert rejected_res.failure_reason != ""

    parser = stage2_cli.build_parser()
    parsed = parser.parse_args(["--tenet-model", "dummy", "--dpo-nll-weight", "0.5"])
    assert parsed.dpo_nll_weight == 0.5
    assert parser.parse_args(["--tenet-model", "dummy"]).dpo_nll_weight == 0.05


def test_secgym_v03_paired_safe_shaped_reward_and_self_repair() -> None:
    """Verify socket.getaddrinfo in patches, Paired SAFE, shaped reward, and repair DPO."""
    from sml.adaptation.secgym import (
        generate_paired_safe_episode,
        generate_secgym_self_repair_dpo_pairs,
        inspect_secgym_ast_safety,
    )

    assert inspect_secgym_ast_safety("import socket\nx = socket.getaddrinfo('a', 80)\n") == []
    assert inspect_secgym_ast_safety("from socket import getaddrinfo\n") == []
    assert "forbidden_socket_call:socket.socket" in inspect_secgym_ast_safety(
        "import socket\ns = socket.socket()\n"
    )
    assert "forbidden_import:socket" in inspect_secgym_ast_safety(
        "import socket\ndef test_s():\n    assert socket is not None\n",
        is_reproducer=True,
    )

    mixed = generate_secgym_episodes(split="train", count=8, base_seed=777, safe_twin_ratio=0.25)
    safe_rows = [r for r in mixed if not r["is_vulnerable"]]
    vuln_rows = [r for r in mixed if r["is_vulnerable"]]
    assert len(safe_rows) == 2
    assert len(vuln_rows) == 6

    safe_ep = generate_paired_safe_episode(vuln_rows[0])
    assert evaluate_secgym_completion_detailed(safe_ep, safe_ep["gold_completion"]).reward == 0.85
    fp_res = evaluate_secgym_completion_detailed(safe_ep, vuln_rows[0]["gold_completion"])
    assert fp_res.reward == 0.0
    assert fp_res.failure_reason == "false_positive_exploit_on_safe_code"

    fn_res = evaluate_secgym_completion_detailed(vuln_rows[0], safe_ep["gold_completion"])
    assert fn_res.reward == 0.0
    assert fn_res.failure_reason == "false_negative_safe_verdict"

    # Shaped reward: valid Red PoC + 100% functional pass + incomplete Green patch -> 0.25
    ep = generate_secgym_episodes(split="train", count=1, base_seed=101, long_file_ratio=0.0)[0]
    first_line = ep["vulnerable_source"].splitlines()[0]
    noop_comment_patch = (
        f"<<<<<<< SEARCH\n{first_line}\n=======\n{first_line}  # audited\n>>>>>>> REPLACE"
    )
    incomplete_comp = (
        "<think>\nReproduce SQLi cleanly.\n</think>\n"
        f"<reproducer_test>\n{ep['gold_reproducer_test']}</reproducer_test>\n"
        f"<patch>\n{noop_comment_patch}\n</patch>"
    )
    assert (
        evaluate_secgym_completion_detailed(ep, incomplete_comp, shaped_reward=False).reward == 0.0
    )
    shaped_res = evaluate_secgym_completion_detailed(ep, incomplete_comp, shaped_reward=True)
    assert shaped_res.reward == 0.25
    assert shaped_res.failure_reason == "green_reproducer_failed_after_patch"

    repair_dpo = generate_secgym_self_repair_dpo_pairs(count=4, base_seed=909)
    assert len(repair_dpo) == 4
    assert len(repair_dpo[0]["prompt_messages"]) == 3
    assert "<sandbox_feedback" in repair_dpo[0]["prompt_messages"][2]["content"]
    assert "</think>" in repair_dpo[1]["rejected"]


def test_gemma4_channel_thought_and_scanner_monorepo_priority(tmp_path):
    from sml.adaptation.secgym import (
        evaluate_secgym_completion_detailed,
        generate_paired_safe_episode,
        generate_secgym_episodes,
    )
    from sml.appsec.scanner import iter_python_source_files

    safe_ep = generate_paired_safe_episode(
        generate_secgym_episodes(split="train", count=1, base_seed=42, long_file_ratio=0.0)[0]
    )
    # 1. Native Gemma-4 <|channel>thought ... <channel|> without inner <think>
    gemma_native = (
        "<|channel>thought\nInput is already parameterized.\n<channel|>\n"
        "<verdict>SAFE: query is already parameterized</verdict>"
    )
    res_native = evaluate_secgym_completion_detailed(safe_ep, gemma_native)
    assert res_native.reward == 0.85

    # 2. Prompt-opened Gemma-4 thought channel (completion starts with thought body + <channel|>)
    gemma_open = (
        "Input is already parameterized.\n<channel|>\n"
        "<verdict>SAFE: query is already parameterized</verdict>"
    )
    res_open = evaluate_secgym_completion_detailed(safe_ep, gemma_open)
    assert res_open.reward == 0.85

    # 3. Empty Gemma-4 <|channel>thought\n<channel|> followed by explicit <think>...</think>
    gemma_wrapped = (
        "<|channel>thought\n<channel|><think>Input is parameterized.</think>\n"
        "<verdict>SAFE: query is already parameterized</verdict>"
    )
    res_wrapped = evaluate_secgym_completion_detailed(safe_ep, gemma_wrapped)
    assert res_wrapped.reward == 0.85

    # 4. Monorepo prioritization: src/ and pkg/ rank ahead of alembic/, ci/, .claude/, examples/
    for rel in (
        ".claude/skills/helper.py",
        "alembic/versions/001_init.py",
        "ci/release.py",
        "examples/demo.py",
        "plugins/Runner/certification-tests/check.py",
        "src/app/routes.py",
        "pkg/api/handler.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x = 1\n", encoding="utf-8")

    top_two = [rel for _, rel in iter_python_source_files(tmp_path, max_files=2)]
    assert top_two == ["pkg/api/handler.py", "src/app/routes.py"]
