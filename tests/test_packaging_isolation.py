"""Packaging isolation tests: core package must import without duckdb/sqlglot."""

import os
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_SUBPROCESS_CODE = """
import sys

sys.modules['duckdb'] = None
sys.modules['sqlglot'] = None
sys.modules['peft'] = None

import importlib

mods = [
    'sml.cli',
    'sml.tenet_cli',
    'sml.quant_cli',
    'sml.audit_cli',
    'sml.appsec',
    'sml.appsec.scanner',
    'sml.appsec.auditor',
    'sml.tui',
    'sml.data',
    'sml.data.contrastive_gate',
    'sml.surgery',
    'sml.surgery.hardware',
    'sml.surgery.llama_args',
    'sml.surgery.quant_cli',
    'sml.surgery.live_hooks',
    'sml.surgery.lora_export',
    'sml.surgery.subspace',
    'sml.surgery.compact',
    'sml.surgery.pareto',
    'sml.surgery.gguf_lora',
    'sml.adaptation',
    'sml.adaptation.lora',
    'sml.adaptation.dpo',
    'sml.adaptation.rlvr',
    'sml.adaptation.secgym',
    'sml.hub.model_card',
    'sml.evals',
    'sml.evals.agentic_bench',
    'sml.evals.artifact_verifier',
    'sml.envs.unslop_rubric',
]
for name in mods:
    importlib.import_module(name)

import sml.cli

sml.cli.build_parser().format_help()

import sml.envs

try:
    sml.envs.load_environment
except ImportError as exc:
    assert 'Install tenet-lab[envs]' in str(exc), str(exc)
else:
    raise AssertionError('expected ImportError for sml.envs.load_environment')

print('OK')
"""


def test_core_imports_without_duckdb_or_sqlglot() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS_CODE],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_pyproject_dependency_groups() -> None:
    with (REPO_ROOT / "pyproject.toml").open("rb") as fh:
        data = tomllib.load(fh)

    project = data["project"]
    deps = project["dependencies"]
    opt = project["optional-dependencies"]

    for pkg in ("duckdb", "sqlglot"):
        assert not any(d.startswith(pkg) for d in deps)
        assert any(d.startswith(pkg) for d in opt["envs"])

    for pkg in ("rich", "pyyaml", "huggingface-hub", "gguf", "numpy"):
        assert any(d.startswith(pkg) for d in deps)

    for pkg in ("torch", "safetensors", "transformers", "accelerate", "tokenizers"):
        assert not any(d.startswith(pkg) for d in deps)
        assert any(d.startswith(pkg) for d in opt["gpu"])
        assert any(d.startswith(pkg) for d in opt["surgery"])

    only_include = data["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"]
    assert "results" not in only_include
    assert "site" not in only_include

    assert project["requires-python"] == ">=3.11,<3.15"
    assert {"devsecops", "appsec", "moe", "gguf", "lora", "unslop"}.issubset(
        set(project["keywords"])
    )
    assert "abliteration" not in project["keywords"]
    assert "uncensored-llm" not in project["keywords"]
    assert len(project["classifiers"]) >= 12
    assert project["urls"]["Homepage"] == "https://tenet-lab.org"
    assert {"Documentation", "Issues", "Changelog", "Foundry"}.issubset(project["urls"].keys())


def test_zero_torch_and_numpy_isolation_for_data_gate_and_tenet_lint(tmp_path: Path) -> None:
    """Ensure sml.data.phase_segmenter, contrastive_gate, and tenet lint run with torch=None."""
    sample = tmp_path / "sample.jsonl"
    sample.write_text(
        '{"prompt":"Tune TCP keepalive.","chosen":"<think>Check sysctl.</think>\\n'
        "Configure net.ipv4.tcp_keepalive_time = 60 in Linux sysctl files so idle NAT "
        'sessions probe peers predictably."}\n',
        encoding="utf-8",
    )
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        '{"model_type":"qwen4_moe","num_hidden_layers":8,"num_experts":16,'
        '"layer_types":["linear_attention","indexed_attention","linear_attention",'
        '"indexed_attention","linear_attention","indexed_attention","linear_attention",'
        '"indexed_attention"],"ple_layer_ids":[1,3]}',
        encoding="utf-8",
    )
    vuln_py = tmp_path / "vuln_mod.py"
    vuln_py.write_text(
        "def run_q(conn, uid):\n"
        "    return conn.execute(f\"SELECT * FROM u WHERE id = '{uid}'\").fetchall()\n",
        encoding="utf-8",
    )
    code = f"""
import json, sys
sys.modules['torch'] = None
sys.modules['numpy'] = None
sys.modules['duckdb'] = None
sys.modules['sqlglot'] = None

import sml.appsec
import sml.audit_cli
import sml.data
import sml.data.phase_segmenter as ps
import sml.data.contrastive_gate as cg
import sml.quant_cli as qcli
import sml.tenet_cli as cli

span = ps.PhaseSegmenter.for_format("think").segment_text("<think>a b</think>answer")
assert span.is_balanced and span.deliberation_text == "a b"
rc = cli.main(["lint", {str(sample)!r}, "--json", "--fail-below", "0.95"])
assert rc == 0, rc
rc_q = cli.main(["quant", {str(ckpt)!r}, "--backend", "gguf", "--json"])
assert rc_q == 0, rc_q
rc_a = cli.main(["audit", {str(vuln_py)!r}, "--scan-only", "--json", "--fail-on", "candidate"])
assert rc_a == 1, rc_a
print("ZERO_TORCH_LINT_OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert result.returncode == 0, result.stderr
    assert "ZERO_TORCH_LINT_OK" in result.stdout


def test_zero_torch_cli_startup_for_v039_commands(tmp_path: Path) -> None:
    """v0.3.9 CLI help/fit/doctor/completions must start with torch=None."""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        '{"model_type":"qwen4_moe","num_hidden_layers":8,"num_experts":16,'
        '"layer_types":["linear_attention","indexed_attention","linear_attention",'
        '"indexed_attention","linear_attention","indexed_attention","linear_attention",'
        '"indexed_attention"],"ple_layer_ids":[1,3]}',
        encoding="utf-8",
    )
    code = f"""
import sys

sys.modules['torch'] = None
sys.modules['safetensors'] = None
sys.modules['transformers'] = None
sys.modules['accelerate'] = None

import sml.tenet_cli as cli
import sml.tui  # noqa: F401
import sml.update_check as uc

uc.maybe_notify_pypi_update = lambda *a, **k: None
uc.fetch_pypi_latest_version = lambda *a, **k: None

rc_fit = cli.main(["fit", {str(ckpt)!r}, "--vram", "12", "--json"])
assert rc_fit == 0, rc_fit
rc_llama = cli.main(["llama-args", {str(ckpt)!r}, "--vram", "12", "--json"])
assert rc_llama == 0, rc_llama
rc_doctor = cli.main(["doctor", "--json"])
assert rc_doctor == 0, rc_doctor
rc_completions = cli.main(["completions", "zsh"])
assert rc_completions == 0, rc_completions
rc_config = cli.main([{str(ckpt)!r}, "--dry-run"])
assert rc_config == 78, rc_config
print("ZERO_TORCH_CLI_OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert result.returncode == 0, result.stderr
    assert "ZERO_TORCH_CLI_OK" in result.stdout
