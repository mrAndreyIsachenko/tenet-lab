"""Offline tests for the edere-eval harvest -> DPO ingestion bridge."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "data" / "ingest_edere_harvest.py"
_SPEC = importlib.util.spec_from_file_location("ingest_edere_harvest", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
mod = importlib.util.module_from_spec(_SPEC)
sys.modules["ingest_edere_harvest"] = mod
_SPEC.loader.exec_module(mod)

DIFF_CHOSEN = (
    "--- a/src/app.py\n"
    "+++ b/src/app.py\n"
    "@@ -1,3 +1,3 @@\n"
    " def main():\n"
    "-    return 1\n"
    "+    return 2\n"
)
DIFF_REJECTED = (
    "--- a/src/app.py\n"
    "+++ b/src/app.py\n"
    "@@ -1,3 +1,3 @@\n"
    " def main():\n"
    "-    return 1\n"
    "+    return 0\n"
)


def _record(**overrides):
    base = {
        "task_id": "task-42",
        "directory": "/Users/" + "alice/Developer/personal/repo",
        "prompt": "Fix the return value in src/app.py",
        "chosen": DIFF_CHOSEN,
        "rejected": DIFF_REJECTED,
        "rejected_reason": "wrong return code",
        "chosen_model": "stoic-32b",
        "rejected_model": "flash-8b",
    }
    base.update(overrides)
    return base


def test_scrub_machine_paths_relative_and_secrets():
    fake_key = "sk-demo-" + "1234567890abcdef"
    user_path = "/Users/" + "alice/Developer/personal/repo/src/mod.py"
    text = f"see {user_path} with {fake_key} and hf_" + "abcdef0123456789"

    cleaned = mod.scrub_machine_paths(text, repo_dir="/Users/" + "alice/Developer/personal/repo")

    assert "alice" not in cleaned
    assert fake_key not in cleaned
    assert "hf_abcdef0123456789" not in cleaned
    assert "<REDACTED>" in cleaned
    assert "src/mod.py" in cleaned
    assert "personal/repo" not in cleaned


def test_scrub_without_repo_dir_uses_workspace_marker():
    user_path = "/Users/" + "alice/Developer/personal/repo/src/mod.py"
    cleaned = mod.scrub_machine_paths(f"open {user_path} now")
    assert "alice" not in cleaned
    assert "<WORKSPACE>/Developer/personal/repo/src/mod.py" in cleaned

    linux_path = "/home/" + "bob/work/repo/main.py"
    cleaned_linux = mod.scrub_machine_paths(f"open {linux_path} now")
    assert "bob" not in cleaned_linux
    assert "<WORKSPACE>/work/repo/main.py" in cleaned_linux


def test_is_valid_unified_diff_rejects_missing_headers_and_conflicts():
    assert mod.is_valid_unified_diff(DIFF_CHOSEN) is True
    assert mod.is_valid_unified_diff("") is False
    assert mod.is_valid_unified_diff("just text") is False
    assert mod.is_valid_unified_diff("--- a\n+++ b\nno hunks\n") is False
    conflicted = DIFF_CHOSEN + "<<<<<<< HEAD\n" + "=======\n" + ">>>>>>> other\n"
    assert mod.is_valid_unified_diff(conflicted) is False


def test_convert_harvest_record_formats_think_block_and_diff_fence():
    row = mod.convert_harvest_record(_record())

    assert row is not None
    assert row["seed_id"].startswith("edere-")
    assert len(row["seed_id"]) == len("edere-") + 12
    assert row["source"] == "edere_harvest"
    assert row["stratum"] == "agentic_deep_patch"
    assert row["artifact_type"] == "unified_diff"
    assert row["require_think"] is True
    assert row["task_id"] == "task-42"
    assert row["prompt"] == "Fix the return value in src/app.py"
    assert row["prompt_messages"] == [
        {"role": "user", "content": "Fix the return value in src/app.py"}
    ]
    empty_think = "<" + "think></" + "think>"
    assert row["chosen_text"].startswith(f"{empty_think}\n```diff\n")
    assert row["chosen_text"].endswith("\n```")
    assert row["rejected_text"].startswith(f"{empty_think}\n```diff\n")
    assert row["chosen"] == row["chosen_text"]
    assert row["rejected"] == row["rejected_text"]
    assert row["rejected_reason"] == "wrong return code"
    assert row["chosen_model"] == "stoic-32b"
    assert row["rejected_model"] == "flash-8b"


def test_convert_harvest_record_without_think_prefix():
    row = mod.convert_harvest_record(_record(), wrap_empty_think=False)

    assert row is not None
    assert row["require_think"] is False
    assert row["chosen_text"] == f"```diff\n{DIFF_CHOSEN.strip()}\n```"
    assert row["rejected_text"] == f"```diff\n{DIFF_REJECTED.strip()}\n```"
    assert "<!--" not in row["chosen_text"]


def test_convert_harvest_record_seed_is_deterministic_and_path_scrubbed():
    first = mod.convert_harvest_record(_record())
    second = mod.convert_harvest_record(_record())
    assert first is not None and second is not None
    assert first["seed_id"] == second["seed_id"]

    leaked = mod.convert_harvest_record(
        _record(prompt="Look at /Users/" + "alice/Developer/personal/repo/src/app.py")
    )
    assert leaked is not None
    assert "alice" not in leaked["prompt"]
    assert leaked["prompt_messages"][0]["content"] == leaked["prompt"]


def test_convert_harvest_record_rejects_invalid_inputs():
    assert mod.convert_harvest_record(_record(prompt="")) is None
    assert mod.convert_harvest_record(_record(prompt="   ")) is None
    assert mod.convert_harvest_record(_record(chosen="not a diff")) is None
    assert mod.convert_harvest_record(_record(rejected="   ")) is None
    assert mod.convert_harvest_record(_record(rejected=DIFF_CHOSEN)) is None
    assert mod.convert_harvest_record(_record(rejected=DIFF_CHOSEN + " \n")) is None

    conflicted = DIFF_CHOSEN + "<<<<<<< HEAD\n" + "=======\n" + ">>>>>>> other\n"
    assert mod.convert_harvest_record(_record(chosen=conflicted)) is None


DIFF_ALT = "--- a/src/lib.py\n+++ b/src/lib.py\n@@ -0,0 +1,1 @@\n+print('ok')\n"


def _write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_ingest_from_input_jsonl_dedupes_and_honors_existing(tmp_path):
    inp = tmp_path / "pairs.jsonl"
    _write_jsonl(
        inp,
        [
            _record(),
            _record(),
            _record(task_id="t-2", chosen=DIFF_ALT),
            _record(prompt=""),
            _record(chosen="bad"),
        ],
    )

    existing = tmp_path / "existing.jsonl"
    existing_row = mod.convert_harvest_record(_record())
    assert existing_row is not None
    _write_jsonl(existing, [{"seed_id": existing_row["seed_id"]}])

    out = tmp_path / "out" / "dpo.jsonl"
    summary = mod.ingest_from_source(input_jsonl=inp, output_jsonl=out, existing_jsonl=existing)

    assert summary["raw_pairs"] == 5
    assert summary["accepted"] == 1
    assert summary["skipped_invalid"] == 2
    assert summary["skipped_duplicate"] == 2
    assert summary["output"] == str(out)

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 1
    assert rows[0]["task_id"] == "t-2"
    assert rows[0]["require_think"] is True


def test_cli_main_writes_jsonl_and_prints_summary(tmp_path, capsys):
    inp = tmp_path / "pairs.jsonl"
    _write_jsonl(inp, [_record()])
    out = tmp_path / "cli.jsonl"

    code = mod.main(["--input-jsonl", str(inp), "-o", str(out), "--json", "--no-think"])

    assert code == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["accepted"] == 1
    row = json.loads(out.read_text(encoding="utf-8").strip())
    assert row["require_think"] is False
    assert "--- a/src/app.py" in row["chosen_text"]


def _install_fake_edere(monkeypatch, records):
    package = types.ModuleType("edere_eval")
    cli_module = types.ModuleType("edere_eval.cli")
    calls = {}

    def harvest_dpo_pairs(state_dir, project_filter=None):
        calls["state_dir"] = Path(state_dir)
        calls["project_filter"] = project_filter
        return records

    cli_module.harvest_dpo_pairs = harvest_dpo_pairs
    package.cli = cli_module
    monkeypatch.setitem(sys.modules, "edere_eval", package)
    monkeypatch.setitem(sys.modules, "edere_eval.cli", cli_module)
    return calls


def test_ingest_from_state_dir_uses_harvest_api(monkeypatch, tmp_path):
    state_dir = tmp_path / "state"
    runs = state_dir / "runs"
    runs.mkdir(parents=True)
    (runs / "run.jsonl").write_text(json.dumps(_record()) + "\n", encoding="utf-8")
    calls = _install_fake_edere(monkeypatch, [_record()])

    out = tmp_path / "state_out.jsonl"
    summary = mod.ingest_from_source(state_dir=state_dir, output_jsonl=out)

    assert summary["accepted"] == 1
    assert calls["state_dir"] == state_dir
    assert calls["project_filter"] == "/personal/"
