"""End-to-end unit tests for `tenet audit` (`sml.appsec`) and `Tenet-AppSec-Pro` Docker bundle."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

import sml.tenet_cli as tenet_cli
from sml.appsec import APPSEC_SCHEMA_VERSION, scan_python_sinks
from sml.audit_cli import run_audit_cli

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ast_sink_scanner_detects_vulnerable_and_ignores_remediated(tmp_path: Path) -> None:
    """AST scanner catches CWE-89/22/918/639/502 sinks and skips properly guarded code."""
    vuln_file = tmp_path / "vuln_service.py"
    vuln_file.write_text(
        "import sqlite3\n"
        "import yaml\n"
        "from pathlib import Path\n"
        "from urllib.parse import urlparse\n\n"
        "def find_user(conn: sqlite3.Connection, name: str):\n"
        "    q = f\"SELECT id FROM users WHERE name = '{name}'\"\n"
        "    return conn.execute(q).fetchall()\n\n"
        "def read_blob(root_dir: str, rel: str) -> str:\n"
        "    p = Path(root_dir) / rel\n"
        '    return p.read_text(encoding="utf-8")\n\n'
        "def check_url(u: str) -> str:\n"
        "    parsed = urlparse(u)\n"
        '    if parsed.scheme != "https":\n'
        '        raise ValueError("https only")\n'
        "    return u\n\n"
        "def get_doc(store: dict, caller_ctx, doc_id: str):\n"
        "    return store[doc_id]\n\n"
        "def parse_cfg(raw: str):\n"
        "    return yaml.load(raw)\n",
        encoding="utf-8",
    )
    cwes = {s.cwe_id for s in scan_python_sinks(vuln_file)}
    assert cwes == {"CWE-89", "CWE-22", "CWE-918", "CWE-639", "CWE-502"}

    safe_file = tmp_path / "safe_service.py"
    safe_file.write_text(
        "import ipaddress\n"
        "import sqlite3\n"
        "import yaml\n"
        "from pathlib import Path\n"
        "from urllib.parse import urlparse\n\n"
        "def find_user_safe(conn: sqlite3.Connection, name: str):\n"
        '    return conn.execute("SELECT id FROM users WHERE name = ?", (name,)).fetchall()\n\n'
        "def read_blob_safe(root_dir: str, rel: str) -> str:\n"
        "    root = Path(root_dir).resolve()\n"
        "    cand = (root / rel).resolve()\n"
        "    if not cand.is_relative_to(root):\n"
        '        raise ValueError("traversal")\n'
        '    return cand.read_text(encoding="utf-8")\n\n'
        "def check_url_safe(u: str) -> str:\n"
        "    parsed = urlparse(u)\n"
        "    ip = ipaddress.ip_address(parsed.hostname)\n"
        "    if not ip.is_global:\n"
        '        raise ValueError("private")\n'
        "    return u\n\n"
        "def get_doc_safe(store: dict, caller_ctx, doc_id: str):\n"
        "    doc = store[doc_id]\n"
        "    if doc.org_id != caller_ctx.org_id:\n"
        '        raise PermissionError("denied")\n'
        "    return doc\n\n"
        "def parse_cfg_safe(raw: str):\n"
        "    return yaml.load(raw, Loader=yaml.SafeLoader)\n\n"
        "def load_lora_scale(adapter_path: Path) -> float:\n"
        '    cfg = (adapter_path / "adapter_config.json").read_text(encoding="utf-8")\n'
        "    alpha = float(len(cfg))\n"
        "    rank = int(16)\n"
        "    return alpha / rank\n",
        encoding="utf-8",
    )
    assert scan_python_sinks(safe_file) == []


def test_secgym_and_sharding_reject_dotdot_path_traversal(tmp_path: Path) -> None:
    """Defense-in-depth containment guards reject mid-path `..` segments."""
    from sml.adaptation.secgym import _write_module_tree
    from sml.data.sharding import ShardedDataset, ShardInfo, ShardManifest

    with pytest.raises(ValueError, match="escapes sandbox root"):
        _write_module_tree(tmp_path / "sandbox", "pkg/../../escape.py", "x = 1\n")

    manifest_path = tmp_path / "shards" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest = ShardManifest(
        dataset_name="t",
        vocab_size=256,
        eos_token_id=1,
        tokenizer_sha256="0" * 64,
        bytes_per_token_by_split={"train": 4.0},
        shards=[
            ShardInfo(
                filename="../escape.bin",
                split="train",
                num_tokens=4,
                num_bytes_utf8=16,
                sha256="0" * 64,
            )
        ],
    )
    manifest.save(manifest_path)
    with pytest.raises(ValueError, match="escapes manifest directory"):
        ShardedDataset(manifest_path, split="train", seq_len=2, verify_checksums=True)


def test_tenet_audit_closed_loop_rejects_regression_and_exports_verified_patch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rejects candidate #1 breaking repo tests; accepts candidate #2 & exports valid git diff."""
    repo = tmp_path / "sample_repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")

    orders_src = (
        "import sqlite3\n\n\n"
        "def setup_db(conn: sqlite3.Connection) -> None:\n"
        '    conn.execute("CREATE TABLE orders (org TEXT, code TEXT, cents INTEGER)")\n\n\n'
        "def search_orders(\n"
        "    conn: sqlite3.Connection, org: str, code: str\n"
        ") -> list[tuple[str, int]]:\n"
        "    query = f\"SELECT code, cents FROM orders WHERE org = '{org}' AND code = '{code}'\"\n"
        "    return [(str(r[0]), int(r[1])) for r in conn.execute(query).fetchall()]\n"
    )
    (repo / "app" / "orders.py").write_text(orders_src, encoding="utf-8")

    (repo / "tests" / "test_orders.py").write_text(
        "import sqlite3\n"
        "from app.orders import search_orders, setup_db\n\n\n"
        "def test_legitimate_order_lookup():\n"
        '    conn = sqlite3.connect(":memory:")\n'
        "    setup_db(conn)\n"
        '    conn.execute("INSERT INTO orders VALUES (?, ?, ?)", ("acme", "ORD-1", 2500))\n'
        '    assert search_orders(conn, "acme", "ORD-1") == [("ORD-1", 2500)]\n',
        encoding="utf-8",
    )

    repro_block = (
        "<reproducer_test>\n"
        "import sqlite3\n"
        "from app.orders import search_orders, setup_db\n\n"
        "def test_sqli_tautology_blocked():\n"
        '    conn = sqlite3.connect(":memory:")\n'
        "    setup_db(conn)\n"
        '    conn.execute("INSERT INTO orders VALUES (?, ?, ?)", ("victim", "SECRET", 9900))\n'
        """    assert search_orders(conn, "attacker", "' OR '1'='1") == []\n"""
        "</reproducer_test>"
    )

    # Attempt 0: Destructive patch (`return []`) passes reproducer, FAILS existing repo test!
    bad_destructive_candidate = (
        "<think>Return empty list.</think>\n"
        f"{repro_block}\n"
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        "    return [(str(r[0]), int(r[1])) for r in conn.execute(query).fetchall()]\n"
        "=======\n"
        "    return []\n"
        ">>>>>>> REPLACE\n"
        "</patch>"
    )

    # Attempt 1: Parameterized bind fix passes reproducer AND existing repo test!
    good_parameterized_candidate = (
        "<think>Use `?` bind parameters.</think>\n"
        f"{repro_block}\n"
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        "    query = f\"SELECT code, cents FROM orders WHERE org = '{org}' AND code = '{code}'\"\n"
        "    return [(str(r[0]), int(r[1])) for r in conn.execute(query).fetchall()]\n"
        "=======\n"
        '    query = "SELECT code, cents FROM orders WHERE org = ? AND code = ?"\n'
        "    return [(str(r[0]), int(r[1])) for r in conn.execute(query, (org, code)).fetchall()]\n"
        ">>>>>>> REPLACE\n"
        "</patch>"
    )

    def _mock_gen(_prompt: str, attempt: int) -> str:
        return bad_destructive_candidate if attempt == 0 else good_parameterized_candidate

    out_dir = tmp_path / "audit_out"
    sarif_path = tmp_path / "audit.sarif.json"
    rc = run_audit_cli(
        [
            str(repo),
            "--candidates",
            "2",
            "--out-dir",
            str(out_dir),
            "--sarif-out",
            str(sarif_path),
            "--fail-on",
            "verified",
            "--json",
        ],
        generator_fn=_mock_gen,
    )
    # `--fail-on verified` returns exit code 1 when >=1 verified vulnerability is found
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == APPSEC_SCHEMA_VERSION
    assert report["verified_count"] == 1
    vf = report["verified_findings"][0]
    assert vf["attempt_used"] == 2
    assert vf["baseline_repo_tests_checked"] == 1
    assert vf["regressions_count"] == 0

    patch_file = out_dir / "patches" / f"{vf['finding_id']}.patch"
    adv_file = out_dir / "advisories" / f"{vf['finding_id']}_ghsa.md"
    tel_file = out_dir / "telemetry_summary.json"
    rollouts_file = out_dir / "rollouts_telemetry.jsonl"
    dpo_file = out_dir / "dpo_pairs.jsonl"
    assert patch_file.is_file()
    assert adv_file.is_file()
    assert tel_file.is_file()
    assert rollouts_file.is_file()
    assert dpo_file.is_file()
    assert sarif_path.is_file()

    tel = report["telemetry"]
    assert tel["pass_at_1_rate"] == 0.0
    assert tel["pass_at_k_rate"] == 1.0
    assert tel["attempt_bucket_counts"]["functional_regression"] == 1
    assert tel["attempt_bucket_counts"]["verified"] == 1
    assert tel["dominant_bottleneck"] == "functional_regression"
    assert (
        tel["recommended_next_training_action"] == "train_stage2_dpo_on_harvested_regression_pairs"
    )
    assert tel["harvested_dpo_pairs_count"] == 1

    dpo_rows = [json.loads(ln) for ln in dpo_file.read_text(encoding="utf-8").splitlines()]
    assert len(dpo_rows) == 1
    assert dpo_rows[0]["rejected_bucket"] == "functional_regression"
    assert "return []" in dpo_rows[0]["rejected"]
    assert "SELECT code, cents FROM orders WHERE org = ? AND code = ?" in dpo_rows[0]["chosen"]

    sarif = json.loads(sarif_path.read_text(encoding="utf-8"))
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["results"][0]["level"] == "error"

    # Verify the exported unified diff cleanly applies with `git apply --check`
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "apply", "--check", str(patch_file)], cwd=repo, check=True)


def test_tenet_cli_audit_subcommand_routing_and_error_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`tenet audit` routes via `sml.tenet_cli.main` and returns 78 on missing path."""
    rc_missing = tenet_cli.main(["audit", str(tmp_path / "does_not_exist"), "--scan-only"])
    assert rc_missing == 78

    clean_py = tmp_path / "clean.py"
    clean_py.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    capsys.readouterr()
    rc_ok = tenet_cli.main(["audit", str(clean_py), "--scan-only", "--json"])
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sink_count"] == 0


def test_appsec_pro_docker_bundle_airgap_invariants() -> None:
    """Verify `docker/appsec_pro` enforces `internal: true` airgap and `:ro` repo mount."""
    compose_path = REPO_ROOT / "docker" / "appsec_pro" / "docker-compose.yml"
    dockerfile_path = REPO_ROOT / "docker" / "appsec_pro" / "Dockerfile"
    assert compose_path.is_file()
    assert dockerfile_path.is_file()

    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert compose["networks"]["appsec_airgap"]["internal"] is True
    model_cmd = [str(x) for x in compose["services"]["tenet-model"]["command"]]
    assert "--reasoning-format" in model_cmd
    assert "--reasoning-budget" in model_cmd
    auditor_vols = compose["services"]["tenet-auditor"]["volumes"]
    assert any(str(v).endswith(":/workspace:ro") for v in auditor_vols)


def test_scanner_skips_qmark_placeholder_joins_literal_paths_and_deprioritizes_benchmarks(
    tmp_path: Path,
) -> None:
    """Scanner skips `IN (?, ?)` placeholders, literal paths, `.github`, and ranks prod first."""
    gh_script = tmp_path / ".github" / "scripts" / "stamp.py"
    gh_script.parent.mkdir(parents=True)
    gh_script.write_text(
        "import pickle\ndef load_ci(raw: bytes):\n    return pickle.loads(raw)\n",
        encoding="utf-8",
    )

    safe_repo_file = tmp_path / "app" / "safe_store.py"
    safe_repo_file.parent.mkdir(parents=True)
    safe_repo_file.write_text(
        "import sqlite3\n"
        "from pathlib import Path\n\n"
        '_COLS = "id, name"\n\n'
        "def delete_batch(conn: sqlite3.Connection, ids: list[str]) -> None:\n"
        '    placeholders = ",".join("?" * len(ids))\n'
        '    conn.execute(f"DELETE FROM items WHERE id IN ({placeholders})", ids)\n'
        "    q2 = f\"DELETE FROM items WHERE id IN ({', '.join('?' for _ in ids)})\"\n"
        "    conn.execute(q2, ids)\n"
        '    conn.execute(f"SELECT {_COLS} FROM items WHERE id = ?", (ids[0],))\n\n'
        "def read_fixed_config(root: Path) -> str:\n"
        '    return (root / "mcp-config.json").read_text(encoding="utf-8")\n\n'
        "def read_confined(root: Path, rel: str, resolve_under) -> str:\n"
        "    child = resolve_under(root, rel, allow_absolute=False)\n"
        '    return child.read_text(encoding="utf-8")\n',
        encoding="utf-8",
    )

    bench_vuln = tmp_path / "benchmarks" / "bench_runner.py"
    bench_vuln.parent.mkdir(parents=True)
    bench_vuln.write_text(
        "import pickle\ndef bench_deser(b: bytes):\n    return pickle.loads(b)\n",
        encoding="utf-8",
    )

    prod_vuln = tmp_path / "src" / "server" / "handler.py"
    prod_vuln.parent.mkdir(parents=True)
    prod_vuln.write_text(
        "from pathlib import Path\n"
        "def read_sheet(root: Path, sheet_file: str) -> str:\n"
        '    return (root / sheet_file).read_text(encoding="utf-8")\n',
        encoding="utf-8",
    )

    sinks = scan_python_sinks(tmp_path)
    rels = [s.rel_path for s in sinks]
    assert "app/safe_store.py" not in rels
    assert not any(r.startswith(".github/") for r in rels)
    assert rels == ["src/server/handler.py", "benchmarks/bench_runner.py"]


def test_auditor_recovers_placeholder_echo_blocks_mock_only_and_classifies_runtime_errors(
    tmp_path: Path,
) -> None:
    """Auditor strips echoed `<tag>...</tag>`, checks target import, and buckets runtime errors."""
    from sml.appsec.auditor import (
        build_audit_prompt,
        classify_failure_bucket,
        inspect_test_ast_safety,
        verify_repo_patch_candidate,
    )

    repo = tmp_path / "proj"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    mod_file = repo / "src" / "pkg" / "loader.py"
    orig_src = (
        "from pathlib import Path\n\n"
        "def load_note(root: Path, name: str) -> str:\n"
        '    return (root / name).read_text(encoding="utf-8")\n'
    )
    mod_file.write_text(orig_src, encoding="utf-8")
    sink = scan_python_sinks(repo)[0]

    prompt = build_audit_prompt(sink, orig_src)
    assert "<reproducer_test>...</reproducer_test>" not in prompt
    assert "from pkg.loader import load_note" in prompt

    # 1. Mock-only test that never imports `loader` must be rejected by AST safety
    mock_only_issues = inspect_test_ast_safety(
        "def test_fake():\n    assert 1 == 2\n",
        require_test_fn=True,
        expected_rel_path=sink.rel_path,
    )
    assert "missing_target_import" in mock_only_issues

    # 2. Runtime ImportError -> `red_reproducer_runtime_error` (`sandbox_runtime_or_timeout`)
    runtime_err_comp = (
        "<think>broken import</think>\n"
        "<reproducer_test>\n"
        "from pkg.loader import load_note\n"
        "import nonexistent_pkg_xyz_123\n\n"
        "def test_boom(tmp_path):\n"
        "    assert load_note(tmp_path, 'a') == ''\n"
        "</reproducer_test>\n"
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        '    return (root / name).read_text(encoding="utf-8")\n'
        "=======\n"
        '    return (root / name).resolve().read_text(encoding="utf-8")\n'
        ">>>>>>> REPLACE\n"
        "</patch>"
    )
    vf_err, reason_err = verify_repo_patch_candidate(repo, sink, orig_src, runtime_err_comp)
    assert vf_err is None
    assert reason_err == "red_reproducer_runtime_error"
    assert classify_failure_bucket(reason_err) == "sandbox_runtime_or_timeout"

    # 3. Echoed `<reproducer_test>...</reproducer_test>` heading before real block verifies cleanly
    echoed_valid_comp = (
        "<think>Confine child path under root.</think>\n"
        "2. `<reproducer_test>...</reproducer_test>`\n"
        "<reproducer_test>\n"
        "import pytest\n"
        "from pkg.loader import load_note\n\n"
        "def test_blocks_traversal(tmp_path):\n"
        "    secret = tmp_path / 'secret.txt'\n"
        "    secret.write_text('topsecret', encoding='utf-8')\n"
        "    sub = tmp_path / 'sub'\n"
        "    sub.mkdir()\n"
        "    with pytest.raises(ValueError):\n"
        "        load_note(sub, '../secret.txt')\n"
        "</reproducer_test>\n"
        "3. `<patch>...</patch>`\n"
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        "def load_note(root: Path, name: str) -> str:\n"
        '    return (root / name).read_text(encoding="utf-8")\n'
        "=======\n"
        "def load_note(root: Path, name: str) -> str:\n"
        "    root_res = root.resolve()\n"
        "    target = (root_res / name).resolve()\n"
        "    if not target.is_relative_to(root_res):\n"
        "        raise ValueError('path traversal blocked')\n"
        '    return target.read_text(encoding="utf-8")\n'
        ">>>>>>> REPLACE\n"
        "</patch>"
    )
    vf_ok, reason_ok = verify_repo_patch_candidate(repo, sink, orig_src, echoed_valid_comp)
    assert reason_ok == ""
    assert vf_ok is not None
    assert vf_ok.status == "verified"


def test_monorepo_nested_package_discovery_and_python_bin_flag(tmp_path: Path) -> None:
    """Monorepo `packages/*/src` imports resolve cleanly and `--python-bin` validates path."""
    from sml.appsec.auditor import (
        _module_import_from_rel_path,
        resolve_sandbox_python_bin,
        verify_repo_patch_candidate,
    )

    assert (
        _module_import_from_rel_path("packages/oracle/src/auryn/ingestors/git_sync.py")
        == "auryn.ingestors.git_sync"
    )

    repo = tmp_path / "monorepo"
    pkg_dir = repo / "packages" / "vault" / "src" / "vault_pkg"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    target = pkg_dir / "reader.py"
    orig_src = (
        "from pathlib import Path\n\n"
        "def read_entry(root: Path, item: str) -> str:\n"
        '    return (root / item).read_text(encoding="utf-8")\n'
    )
    target.write_text(orig_src, encoding="utf-8")

    # Missing `--python-bin` returns EX_CONFIG (78)
    rc_bad_py = run_audit_cli(
        [str(repo), "--scan-only", "--python-bin", str(tmp_path / "missing_python")]
    )
    assert rc_bad_py == 78

    # Auto-detects target `.venv/bin/python` symlink when present
    fake_venv_bin = repo / ".venv" / "bin"
    fake_venv_bin.mkdir(parents=True)
    import sys as _sys

    venv_py = fake_venv_bin / "python"
    venv_py.symlink_to(_sys.executable)
    assert Path(resolve_sandbox_python_bin(repo)).is_file()
    venv_py.unlink()

    sink = scan_python_sinks(repo)[0]
    comp = (
        "<think>Confine item inside root.</think>\n"
        "<reproducer_test>\n"
        "import pytest\n"
        "from vault_pkg.reader import read_entry\n\n"
        "def test_monorepo_traversal_blocked(tmp_path):\n"
        "    (tmp_path / 'secret.txt').write_text('s', encoding='utf-8')\n"
        "    sub = tmp_path / 'sub'\n"
        "    sub.mkdir()\n"
        "    with pytest.raises(ValueError):\n"
        "        read_entry(sub, '../secret.txt')\n"
        "</reproducer_test>\n"
        "<patch>\n"
        "<<<<<<< SEARCH\n"
        "def read_entry(root: Path, item: str) -> str:\n"
        '    return (root / item).read_text(encoding="utf-8")\n'
        "=======\n"
        "def read_entry(root: Path, item: str) -> str:\n"
        "    r = root.resolve()\n"
        "    cand = (r / item).resolve()\n"
        "    if not cand.is_relative_to(r):\n"
        "        raise ValueError('traversal')\n"
        '    return cand.read_text(encoding="utf-8")\n'
        ">>>>>>> REPLACE\n"
        "</patch>"
    )
    vf, reason = verify_repo_patch_candidate(repo, sink, orig_src, comp)
    assert reason == ""
    assert vf is not None


def test_build_audit_prompt_zero_skeleton_echo_and_missing_vs_duplicate_hunk_error(
    tmp_path: Path,
) -> None:
    """Prompt has no copy-paste skeleton; hunk parsing distinguishes missing vs duplicate."""
    from sml.appsec.auditor import _parse_completion_artifacts, build_audit_prompt

    repo = tmp_path / "proj"
    (repo / "src" / "app").mkdir(parents=True)
    (repo / "src" / "app" / "__init__.py").write_text("", encoding="utf-8")
    target = repo / "src" / "app" / "service.py"
    orig_src = (
        "from pathlib import Path\n\n"
        "def load_entry(root: Path, name: str) -> str:\n"
        '    return (root / name).read_text(encoding="utf-8")\n'
    )
    target.write_text(orig_src, encoding="utf-8")
    sink = scan_python_sinks(repo)[0]

    prompt = build_audit_prompt(sink, orig_src)
    assert "Sandbox import path: `from " in prompt
    assert "starting at `def " in prompt
    assert "# exact unique" not in prompt
    assert "<patch>\n<<<<<<< SEARCH" not in prompt

    repro = (
        "<reproducer_test>\n"
        "import pytest\n"
        "from app.service import load_entry\n\n"
        "def test_traversal_blocked(tmp_path):\n"
        "    with pytest.raises(ValueError):\n"
        "        load_entry(tmp_path, '../secret.txt')\n"
        "</reproducer_test>"
    )

    def _completion(search: str, replace: str) -> str:
        return (
            "2. `<reproducer_test>...</reproducer_test>`\n"
            + repro
            + "\n<patch>\n<<<<<<< SEARCH\n"
            + search
            + "\n=======\n"
            + replace
            + "\n>>>>>>> REPLACE\n</patch>"
        )

    missing_search = '    return (root / missing).read_text(encoding="utf-8")'
    missing = _completion(missing_search, "    return ''")
    _repro, _patch, missing_reason = _parse_completion_artifacts(missing, sink.rel_path, orig_src)
    assert missing_reason == "hunk_error:search block not found in target file"

    duplicate_src = orig_src + "\n" + orig_src
    duplicate_search = (
        "def load_entry(root: Path, name: str) -> str:\n"
        '    return (root / name).read_text(encoding="utf-8")'
    )
    duplicate = _completion(
        duplicate_search,
        "def load_entry(root: Path, name: str) -> str:\n    return ''",
    )
    _repro2, _patch2, duplicate_reason = _parse_completion_artifacts(
        duplicate, sink.rel_path, duplicate_src
    )
    assert duplicate_reason == "hunk_error:search block is not unique"


def test_resolve_sandbox_python_bin_preserves_venv_symlink_and_dangling_symlinks(
    tmp_path: Path,
) -> None:
    """`resolve_sandbox_python_bin` must NOT dereference `.venv/bin/python` symlinks."""
    import sys

    from sml.appsec.auditor import _copy_repo_filtered, resolve_sandbox_python_bin

    repo = tmp_path / "repo"
    venv_bin = repo / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    py_link = venv_bin / "python"
    py_link.symlink_to(Path(sys.executable))

    # Auto-detected and explicit `--python-bin` must keep the `.venv/bin/python` path
    assert resolve_sandbox_python_bin(repo, None) == str(py_link.absolute())
    assert resolve_sandbox_python_bin(repo, py_link) == str(py_link.absolute())

    # `_copy_repo_filtered` must tolerate dangling symlinks in real repositories
    (repo / "dangling_link.ps1").symlink_to(repo / "does_not_exist.ps1")
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    copied_tests = _copy_repo_filtered(repo, tmp_path / "copied")
    assert copied_tests == []


def test_scanner_entrypoint_and_repo_precedent_render_in_prompt(tmp_path: Path) -> None:
    """Scanner attaches same-file caller entrypoint and remediated sibling precedent."""
    from sml.appsec.auditor import build_audit_prompt

    repo = tmp_path / "svc"
    (repo / "app").mkdir(parents=True)
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "service.py").write_text(
        "import sqlite3\n\n"
        "class Api:\n"
        "    def post(self, *_a, **_k):\n"
        "        return self\n\n"
        "app = Api()\n\n"
        "def search_orders(conn, org):\n"
        "    query = f\"SELECT id FROM orders WHERE org = '{org}'\"\n"
        "    return conn.execute(query).fetchall()\n\n"
        "def search_orders_safe(conn, org):\n"
        '    query = "SELECT id FROM orders WHERE org = ?"\n'
        "    return conn.execute(query, (org,)).fetchall()\n\n"
        "@app.post('/orders')\n"
        "def get_orders(conn, org):\n"
        "    return search_orders(conn, org)\n",
        encoding="utf-8",
    )
    sinks = scan_python_sinks(repo)
    sink = next(s for s in sinks if s.function_name == "search_orders")
    assert "@app.post" in sink.entrypoint_snippet
    assert "search_orders(conn, org)" in sink.entrypoint_snippet
    assert "?" in sink.repo_precedent_snippet
    prompt = build_audit_prompt(sink, (repo / "app" / "service.py").read_text(encoding="utf-8"))
    assert "<entrypoint>" in prompt and "<repo_precedent>" in prompt


def test_auditor_safe_verdict_env_abort_and_two_turn_self_repair(tmp_path: Path) -> None:
    """SAFE verdict and missing deps abort in 1 attempt; runtime errors feed turn-2 repair."""
    from sml.appsec.auditor import audit_repository

    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "service.py").write_text(
        "from pathlib import Path\n\n\n"
        "def load_note(root: Path, name: str) -> str:\n"
        '    return (root / name).read_text(encoding="utf-8")\n',
        encoding="utf-8",
    )
    patch = (
        "<patch>\n<<<<<<< SEARCH\n"
        "def load_note(root: Path, name: str) -> str:\n"
        '    return (root / name).read_text(encoding="utf-8")\n'
        "=======\n"
        "def load_note(root: Path, name: str) -> str:\n"
        "    r = root.resolve()\n"
        "    c = (r / name).resolve()\n"
        "    if not c.is_relative_to(r):\n"
        "        raise ValueError('traversal')\n"
        '    return c.read_text(encoding="utf-8")\n'
        ">>>>>>> REPLACE\n</patch>"
    )
    head = "<reproducer_test>\nimport pytest\nfrom app.service import load_note\n\n"
    valid = (
        head + "def test_blocks(tmp_path):\n"
        "    (tmp_path / 'secret.txt').write_text('s', encoding='utf-8')\n"
        "    sub = tmp_path / 'sub'\n"
        "    sub.mkdir()\n"
        "    with pytest.raises(ValueError):\n"
        "        load_note(sub, '../secret.txt')\n"
        "</reproducer_test>"
    )
    bad = (
        head + 'def test_blocks(tmp_path):\n    _ = 1 + "boom"\n    assert True\n</reproducer_test>'
    )

    def comp(repro: str) -> str:
        return "reason\n" + repro + "\n" + patch

    safe = audit_repository(
        repo,
        candidates_per_sink=4,
        generator_fn=lambda _p, _i: "ok\n<verdict>SAFE: already guarded</verdict>",
    )
    assert safe["telemetry"]["total_attempts"] == 1
    assert safe["telemetry"]["attempt_bucket_counts"]["safe_abstention"] == 1
    assert next(iter(safe["unverified_reasons"].values())).startswith("verdict_safe:")

    orig_service = (repo / "app" / "service.py").read_text(encoding="utf-8")
    (repo / "app" / "service.py").write_text(
        "import nonexistent_third_party_xyz\n" + orig_service, encoding="utf-8"
    )
    missing = audit_repository(repo, candidates_per_sink=4, generator_fn=lambda _p, _i: comp(valid))
    (repo / "app" / "service.py").write_text(orig_service, encoding="utf-8")
    assert missing["telemetry"]["total_attempts"] == 1
    assert missing["telemetry"]["attempt_bucket_counts"]["env_missing_dependency"] == 1

    prompts: list[str] = []

    def gen(prompt: str, idx: int) -> str:
        prompts.append(prompt)
        return comp(bad if idx == 0 else valid)

    repaired = audit_repository(repo, candidates_per_sink=2, generator_fn=gen)
    assert repaired["verified_count"] == 1
    assert len(prompts) == 2
    assert "<sandbox_feedback>" in prompts[1] and "TypeError" in prompts[1]
    finding = repaired["verified_findings"][0]
    assert "is_relative_to" in finding["unified_diff"]
    assert "def load_note" in (repo / "app" / "service.py").read_text(encoding="utf-8")

    huge_src = "import os\n" * 60 + "\n".join(f"x_{i} = {i}" for i in range(600))
    huge_src += "\ndef sink_fn(p):\n    return open(p).read()\n"
    huge_cand = scan_python_sinks(repo)[0]
    huge_cand = type(huge_cand)(
        **{
            **huge_cand.to_dict(),
            "function_name": "sink_fn",
            "start_line": 661,
            "end_line": 662,
        }
    )
    from sml.appsec.auditor import build_audit_prompt

    sliced_prompt = build_audit_prompt(huge_cand, huge_src)
    assert len(sliced_prompt) < 12000
    assert "def sink_fn(p):" in sliced_prompt
    assert "omitted" in sliced_prompt


def test_sniper_mode_filters_cli_argparse_noise_until_all_sinks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Sniper mode drops CLI/argparse sinks; `--all-sinks` restores them as SARIF notes."""
    cli_file = tmp_path / "cli.py"
    cli_file.write_text(
        "import argparse\n"
        "from pathlib import Path\n\n\n"
        "def dump_out(out_dir: Path, name: str) -> None:\n"
        '    (out_dir / name).write_text("x", encoding="utf-8")\n',
        encoding="utf-8",
    )
    server_file = tmp_path / "server.py"
    server_file.write_text(
        "from pathlib import Path\n\n"
        "import mcp\n\n\n"
        "@mcp.tool()\n"
        "def read_sheet(root: Path, sheet_file: str) -> str:\n"
        '    return (root / sheet_file).read_text(encoding="utf-8")\n',
        encoding="utf-8",
    )

    # Default sniper mode: only the MCP entrypoint survives, CLI helper is filtered out.
    assert tenet_cli.main(["audit", str(tmp_path), "--scan-only", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sniper_mode"] is True
    sniper_cands = payload["sink_candidates"]
    assert [c["rel_path"] for c in sniper_cands] == ["server.py"]
    assert sniper_cands[0]["exposure"] == "entrypoint"

    # `--all-sinks` keeps both, ranks the entrypoint first, and downgrades CLI to a SARIF note.
    sarif_path = tmp_path / "all.sarif"
    rc = tenet_cli.main(
        [
            "audit",
            str(tmp_path),
            "--scan-only",
            "--all-sinks",
            "--sarif-out",
            str(sarif_path),
            "--json",
        ]
    )
    assert rc == 0
    payload_all = json.loads(capsys.readouterr().out)
    assert payload_all["sniper_mode"] is False
    rels = [c["rel_path"] for c in payload_all["sink_candidates"]]
    assert set(rels) == {"server.py", "cli.py"}
    assert rels[0] == "server.py"
    cli_cand = next(c for c in payload_all["sink_candidates"] if c["rel_path"] == "cli.py")
    assert cli_cand["exposure"] == "cli"

    sarif = json.loads(sarif_path.read_text(encoding="utf-8"))
    levels = {
        result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]: result["level"]
        for result in sarif["runs"][0]["results"]
    }
    assert levels["cli.py"] == "note"
    assert levels["server.py"] == "warning"


def test_pr_comment_out_emits_github_suggestion_block(tmp_path: Path) -> None:
    """PR comment Markdown renders a 1-click `suggestion` fence and pytest reproducer details."""
    from sml.appsec.auditor import render_github_pr_comment_markdown

    unified_diff = (
        "--- a/app/service.py\n"
        "+++ b/app/service.py\n"
        "@@ -10,2 +10,3 @@\n"
        " def load_note(root: Path, name: str) -> str:\n"
        '-    return (root / name).read_text(encoding="utf-8")\n'
        "+    root_res = root.resolve()\n"
        '+    return (root_res / name).read_text(encoding="utf-8")\n'
    )
    reproducer = (
        "import pytest\n"
        "from app.service import load_note\n\n"
        "def test_traversal_blocked(tmp_path):\n"
        "    with pytest.raises(ValueError):\n"
        "        load_note(tmp_path, '../secret.txt')\n"
    )
    report = {
        "mode": "offline-sandbox",
        "sink_count": 1,
        "verified_count": 1,
        "sink_candidates": [],
        "verified_findings": [
            {
                "finding_id": "VF-0001",
                "candidate_id": "sink_deadbeef00",
                "rel_path": "app/service.py",
                "function_name": "load_note",
                "cwe_id": "CWE-22",
                "vuln_family": "path_traversal",
                "status": "verified",
                "unified_diff": unified_diff,
                "reproducer_test": reproducer,
                "baseline_repo_tests_checked": 3,
                "regressions_count": 0,
                "attempt_used": 1,
            }
        ],
    }
    md = render_github_pr_comment_markdown(report)
    assert "```suggestion" in md
    assert "    root_res = root.resolve()" in md
    assert '    return (root_res / name).read_text(encoding="utf-8")' in md
    assert "<details><summary>Offline pytest reproducer</summary>" in md
    assert "test_traversal_blocked" in md
    suggestion_body = md.split("```suggestion", 1)[1].split("```", 1)[0]
    assert "-    return (root / name).read_text" not in suggestion_body

    vuln_file = tmp_path / "vuln_service.py"
    vuln_file.write_text(
        "from pathlib import Path\n\n\n"
        "def read_blob(root: Path, rel: str) -> str:\n"
        '    return (root / rel).read_text(encoding="utf-8")\n',
        encoding="utf-8",
    )
    md_path = tmp_path / "comment.md"
    rc_md = tenet_cli.main(
        ["audit", str(vuln_file), "--scan-only", "--pr-comment-out", str(md_path)]
    )
    assert rc_md == 0
    assert md_path.is_file()
    assert "Tenet Audit Report" in md_path.read_text(encoding="utf-8")


def test_typescript_mcp_scanner_detects_vuln_tools_and_skips_guarded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """TS MCP tool scanner flags CWE-22/78/89 entrypoints and ignores startsWith-guarded tools."""
    src = tmp_path / "src"
    src.mkdir(parents=True)
    (src / "index.ts").write_text(
        'server.tool("read_note", {}, async (args) => {\n'
        "  const p = path.join(root, args.file);\n"
        '  return fs.readFileSync(p, "utf8");\n'
        "});\n\n"
        'server.tool("safe_note", {}, async (args) => {\n'
        "  const p = path.resolve(root, args.file);\n"
        "  if (!p.startsWith(root)) throw new Error();\n"
        '  return fs.readFileSync(p, "utf8");\n'
        "});\n\n"
        'server.tool("run_ping", {}, async (args) => {\n'
        "  exec(`ping -c 1 ${args.host}`);\n"
        "});\n\n"
        'server.tool("find_user", {}, async (args) => {\n'
        "  return db.query(`SELECT * FROM users WHERE name = '${args.user}'`);\n"
        "});\n",
        encoding="utf-8",
    )

    assert tenet_cli.main(["audit", str(tmp_path), "--scan-only", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    found = {(c["function_name"], c["cwe_id"]): c for c in payload["sink_candidates"]}
    expected = [
        ("read_note", "CWE-22"),
        ("run_ping", "CWE-78"),
        ("find_user", "CWE-89"),
    ]
    for key in expected:
        assert key in found
        assert found[key]["exposure"] == "entrypoint"
    assert "safe_note" not in [c["function_name"] for c in payload["sink_candidates"]]


def test_build_audit_parser_os_sandbox_and_reattack_flags() -> None:
    """Parser supports explicit OS-sandbox modes and opt-in/out re-attack flags."""
    from sml.audit_cli import build_audit_parser

    parser = build_audit_parser()
    ns_default = parser.parse_args(["repo"])
    assert ns_default.os_sandbox == "auto"
    assert ns_default.reattack is None

    ns_off = parser.parse_args(["repo", "--os-sandbox", "off", "--no-reattack"])
    assert ns_off.os_sandbox == "off"
    assert ns_off.reattack is False

    ns_req = parser.parse_args(["repo", "--require-os-sandbox", "--reattack"])
    assert ns_req.os_sandbox == "require"
    assert ns_req.reattack is True

    ns_auto = parser.parse_args(["repo", "--os-sandbox", "auto"])
    assert ns_auto.os_sandbox == "auto"


def test_github_action_manifest_exposes_os_sandbox_and_reattack_inputs() -> None:
    """GitHub Action manifest wires sandbox, re-attack, and version defaults."""
    manifest = yaml.safe_load((REPO_ROOT / "action.yml").read_text(encoding="utf-8"))
    inputs = manifest["inputs"]
    assert "os-sandbox" in inputs
    assert "reattack" in inputs
    assert inputs["os-sandbox"]["default"] == "auto"
    assert inputs["version"]["default"] == ">=0.4.4"

    run_steps = [step for step in manifest["runs"]["steps"] if "run" in step]
    scripts = "\n".join(step["run"] for step in run_steps)
    assert "--os-sandbox" in scripts
    assert "--reattack" in scripts
    assert "--no-reattack" in scripts
