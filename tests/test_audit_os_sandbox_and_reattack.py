"""Unit and integration tests for OS-level sandboxing and blind re-attack verification."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sml.appsec import os_sandbox
from sml.appsec.auditor import build_reattack_prompt
from sml.appsec.scanner import scan_python_sinks
from sml.audit_cli import run_audit_cli


def test_seatbelt_profile_enforces_write_network_and_secret_denials(tmp_path: Path) -> None:
    profile = os_sandbox.build_seatbelt_profile([tmp_path])
    for token in ("(deny file-write*)", "(deny network-outbound)", "(deny network-inbound)"):
        assert token in profile
    assert "(allow file-write* (subpath" in profile
    for secret in (".ssh", ".aws", ".npmrc"):
        assert secret in profile
        assert "(deny file-read*" in profile
    assert "localhost:*" not in profile
    assert "(deny default)" not in profile


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt only")
def test_darwin_live_seatbelt_blocks_outside_writes_and_tcp(tmp_path: Path) -> None:
    if os_sandbox.probe_os_sandbox_backend() != "seatbelt":
        pytest.skip("Seatbelt backend not available")
    script = (
        "import json, os, socket\n"
        "r = {}\n"
        "for k, fn in [('inside', lambda: open(os.environ['IN'], 'w').write('ok')),"
        " ('outside', lambda: open(os.environ['OUT'], 'w').write('ok')),"
        " ('net', lambda: socket.create_connection(('127.0.0.1', 80), timeout=1))]:\n"
        "    try:\n        fn(); r[k] = 'ok'\n"
        "    except OSError as e:\n        r[k] = f'{type(e).__name__}:{e.errno}'\n"
        "print(json.dumps(r))\n"
    )
    wrapped = os_sandbox.wrap_os_sandbox(
        [sys.executable, "-c", script], tmp_dir=tmp_path, allow_write_dirs=[tmp_path]
    )
    env = {
        **os.environ,
        "IN": str(tmp_path / "in.txt"),
        "OUT": str(tmp_path.parent / "outside_tenet_probe.txt"),
    }
    proc = subprocess.run(wrapped, capture_output=True, text=True, timeout=15, env=env)
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["inside"] == "ok"
    assert res["outside"].startswith("PermissionError:") and res["outside"].endswith(":1")
    assert res["net"].startswith("PermissionError:") and res["net"].endswith(":1")


def test_linux_bwrap_probe_auto_fallback_and_require_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vuln_file = tmp_path / "vuln.py"
    vuln_file.write_text(
        "import os\n\ndef read_doc(root_dir: str, rel_path: str) -> str:\n"
        "    return open(os.path.join(root_dir, rel_path), encoding='utf-8').read()\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(os_sandbox.sys, "platform", "linux")
    monkeypatch.setattr(
        os_sandbox.shutil, "which", lambda n: "/usr/bin/bwrap" if n == "bwrap" else None
    )

    def _probe(rc: int) -> None:
        monkeypatch.setattr(
            os_sandbox.subprocess, "run", lambda *a, **k: type("P", (), {"returncode": rc})()
        )
        os_sandbox.reset_os_sandbox_probe_cache()

    try:
        _probe(0)
        assert os_sandbox.probe_os_sandbox_backend() == "bwrap"
        wrapped = os_sandbox.wrap_os_sandbox(
            ["python", "-c", "pass"], tmp_dir=tmp_path, allow_write_dirs=[tmp_path]
        )
        joined = " ".join(wrapped)
        assert wrapped[0] == "/usr/bin/bwrap"
        assert "--ro-bind / / --dev /dev --proc /proc" in joined
        assert "--tmpfs /tmp --unshare-net --die-with-parent" in joined
        resolved = tmp_path.resolve()
        assert f"--bind {resolved} {resolved}" in joined
        assert "--" in wrapped

        _probe(1)
        assert os_sandbox.probe_os_sandbox_backend() == "in_process_only"
        called = {"gen": False}

        def _gen(_p: str, _i: int) -> str:
            called["gen"] = True
            return ""

        assert run_audit_cli([str(vuln_file), "--require-os-sandbox"], generator_fn=_gen) == 78
        assert called["gen"] is False
        rc_scan = run_audit_cli(
            [str(vuln_file), "--scan-only", "--require-os-sandbox", "--json"], generator_fn=_gen
        )
        assert rc_scan == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["telemetry"]["isolation_backend"] == "none"
    finally:
        os_sandbox.reset_os_sandbox_probe_cache()


def test_reattack_prompt_is_blind_to_original_and_stage1_artifacts(tmp_path: Path) -> None:
    src = tmp_path / "svc.py"
    src.write_text(
        "import os\n\ndef read_doc(root_dir: str, rel_path: str) -> str:\n"
        "    ORIGINAL_ONLY_MARKER = 1\n"
        "    return open(os.path.join(root_dir, rel_path), encoding='utf-8').read()\n",
        encoding="utf-8",
    )
    sink = scan_python_sinks(src)[0]
    patched_1 = (
        "import os\n\ndef read_doc(root_dir: str, rel_path: str) -> str:\n"
        "    base = os.path.abspath(root_dir)\n"
        "    full = os.path.abspath(os.path.join(base, rel_path))\n"
        "    if not full.startswith(base):\n        raise ValueError('blocked')\n"
        "    return open(full, encoding='utf-8').read()\n"
    )
    prompt = build_reattack_prompt(sink, patched_1)
    assert "full.startswith(base)" in prompt
    assert sink.function_name in prompt
    for forbidden in (
        "ORIGINAL_ONLY_MARKER",
        "<<<<<<< SEARCH",
        ">>>>>>> REPLACE",
        "--- a/",
        "naive prefix check",
        "test_traversal_blocked",
    ):
        assert forbidden not in prompt


_DOC_ORIG = (
    "import os\n\ndef read_doc(root_dir: str, rel_path: str) -> str:\n"
    "    full = os.path.join(root_dir, rel_path)\n"
    "    return open(full, encoding='utf-8').read()\n"
)
_DOC_PATCHED = (
    "import os\n\ndef read_doc(root_dir: str, rel_path: str) -> str:\n"
    "    base = os.path.abspath(root_dir)\n"
    "    full = os.path.abspath(os.path.join(base, rel_path))\n"
    "    if full != base and not full.startswith(base + os.sep):\n"
    '        raise ValueError("blocked")\n'
    "    return open(full, encoding='utf-8').read()\n"
)
_STAGE1 = (
    "<think>naive prefix check</think>\n<reproducer_test>\n"
    "import pytest\nfrom app.docs import read_doc\n\n"
    "def test_traversal_blocked(tmp_path):\n"
    '    (tmp_path / "secret.txt").write_text("s", encoding="utf-8")\n'
    '    root = tmp_path / "public"\n    root.mkdir()\n'
    "    with pytest.raises(ValueError):\n"
    '        read_doc(str(root), "../secret.txt")\n'
    "</reproducer_test>\n<patch>\n<<<<<<< SEARCH\n"
    "    full = os.path.join(root_dir, rel_path)\n"
    "    return open(full, encoding='utf-8').read()\n"
    "=======\n    base = os.path.abspath(root_dir)\n"
    "    full = os.path.abspath(os.path.join(base, rel_path))\n"
    "    if not full.startswith(base):\n"
    '        raise ValueError("blocked")\n'
    "    return open(full, encoding='utf-8').read()\n"
    ">>>>>>> REPLACE\n</patch>"
)
_STAGE2 = (
    "<reproducer_test>\nimport pytest\nfrom app.docs import read_doc\n\n"
    "def test_sibling_prefix_blocked(tmp_path):\n"
    '    (tmp_path / "docs_secret").mkdir()\n'
    '    (tmp_path / "docs_secret" / "flag.txt").write_text("flag", encoding="utf-8")\n'
    '    root = tmp_path / "docs"\n    root.mkdir()\n'
    "    with pytest.raises(ValueError):\n"
    '        read_doc(str(root), "../docs_secret/flag.txt")\n'
    "</reproducer_test>"
)
_REPAIR_SEARCH = (
    "    if not full.startswith(base):\n"
    '        raise ValueError("blocked")\n'
    "=======\n"
    "    if full != base and not full.startswith(base + os.sep):\n"
    '        raise ValueError("blocked")\n'
)
_REPAIR = (
    "<think>guard with os.sep</think>\n"
    f"<patch>\n<<<<<<< SEARCH\n{_REPAIR_SEARCH}>>>>>>> REPLACE\n</patch>"
)


def _build_docs_repo(base: Path) -> Path:
    repo = base / "docs_repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "docs.py").write_text(_DOC_ORIG, encoding="utf-8")
    (repo / "tests" / "test_docs.py").write_text(
        "from app.docs import read_doc\n\n\n"
        "def test_legitimate_read(tmp_path):\n"
        '    (tmp_path / "hello.txt").write_text("hello", encoding="utf-8")\n'
        '    assert read_doc(str(tmp_path), "hello.txt") == "hello"\n',
        encoding="utf-8",
    )
    return repo


def _run_reattack(
    base: Path, capsys: pytest.CaptureFixture[str], stage2: str, repair: str
) -> tuple[int, dict, Path, list[int]]:
    repo = _build_docs_repo(base)
    out_dir = base / "out"
    calls: list[int] = []

    def _gen(prompt: str, idx: int) -> str:
        if idx == 100:
            assert "naive prefix check" not in prompt
            assert "test_traversal_blocked" not in prompt
            assert "<<<<<<< SEARCH" not in prompt
        calls.append(idx)
        return {0: _STAGE1, 100: stage2, 101: repair}[idx]

    args = [str(repo), "--reattack", "--out-dir", str(out_dir), "--json"]
    rc = run_audit_cli(args, generator_fn=_gen)
    return rc, json.loads(capsys.readouterr().out), out_dir, calls


def test_reattack_repairs_sibling_prefix_bypass_and_exports_repros(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, report, out_dir, calls = _run_reattack(tmp_path, capsys, _STAGE2, _REPAIR)
    assert rc == 0, report
    assert 100 in calls and 101 in calls
    assert report["verified_count"] == 1
    vf = report["verified_findings"][0]
    assert vf["reattack_status"] == "repaired"
    assert vf["reattack_survived"] is True
    assert "+ os.sep" in vf["unified_diff"]
    tel = report["telemetry"]
    assert tel["reattack_bypasses_caught"] == 1
    assert tel["reattack_repaired_count"] == 1
    assert tel["reattack_survived_count"] == 0

    repro_files = list((out_dir / "reproducers").glob("test_repro_*.py"))
    assert len(repro_files) == 1
    repro_text = repro_files[0].read_text(encoding="utf-8")
    assert "def test_traversal_blocked" in repro_text
    assert "sibling_prefix_blocked" in repro_text

    patched_repo = tmp_path / "patched_repo"
    shutil.copytree(tmp_path / "docs_repo", patched_repo)
    (patched_repo / "app" / "docs.py").write_text(_DOC_PATCHED, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(repro_files[0])],
        cwd=patched_repo,
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "PYTHONPATH": str(patched_repo)},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_reattack_unfixed_bypass_is_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    weak = (
        "<think>not enough</think>\n<patch>\n<<<<<<< SEARCH\n"
        "    if not full.startswith(base):\n"
        '        raise ValueError("blocked")\n'
        "=======\n    if not full.startswith(base):\n"
        '        raise ValueError("still blocked")\n'
        ">>>>>>> REPLACE\n</patch>"
    )
    rc, report, _out, calls = _run_reattack(tmp_path, capsys, _STAGE2, weak)
    assert rc == 0
    assert report["verified_count"] == 0
    cid = report["sink_candidates"][0]["candidate_id"]
    assert report["unverified_reasons"][cid] == "reattack_bypass_unfixed"
    assert report["telemetry"]["attempt_bucket_counts"]["green_patch_incomplete"] == 1
    assert 101 in calls
    assert report["telemetry"]["reattack_repaired_count"] == 0


def test_reattack_runtime_error_and_no_bypass_verdict_stay_survived(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime_error_repro = (
        "<reproducer_test>\nfrom app.docs import read_doc\n\n"
        "def test_runtime_error_probe(tmp_path):\n"
        '    root = tmp_path / "docs"\n    root.mkdir()\n'
        '    read_doc(str(root), "../missing.txt")\n'
        "    _ = 1 / 0\n    assert True\n</reproducer_test>"
    )
    rc1, rep1, _o1, calls1 = _run_reattack(tmp_path / "err", capsys, runtime_error_repro, _REPAIR)
    assert rc1 == 0
    assert rep1["verified_count"] == 1
    assert 101 not in calls1
    assert rep1["verified_findings"][0]["reattack_status"] == "survived"
    assert rep1["verified_findings"][0]["reattack_survived"] is True

    no_bypass = "<think>tight</think><verdict>NO_BYPASS: guarded with os.sep</verdict>"
    rc2, rep2, _o2, calls2 = _run_reattack(tmp_path / "ok", capsys, no_bypass, _REPAIR)
    assert rc2 == 0
    assert rep2["verified_count"] == 1
    assert 101 not in calls2
    assert rep2["verified_findings"][0]["reattack_status"] == "survived"
    assert rep2["verified_findings"][0]["reattack_survived"] is True
    assert rep2["telemetry"]["reattack_bypasses_caught"] == 0
