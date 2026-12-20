"""Hermetic Wave-4 (tenet-lab v0.4.0 Umbrella) contract tests."""

from __future__ import annotations

import json
import struct
import subprocess
import tomllib
from pathlib import Path

from sml.appsec.context_graph import (
    DEFAULT_STAGE_A_XFAMILY_MODELS,
    DEFAULT_STAGE_B_BUDGET_MODEL,
    DEFAULT_STAGE_B_ESCALATION_MODEL,
    STRATIFIED72_ZENODO_DOI,
    build_audit_context_graph,
    recommend_stage_ab_cascade,
)
from sml.sator_square import probe_sator_companions
from sml.tenet_cli import _dispatch_main

REPO_ROOT = Path(__file__).resolve().parent.parent


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _init_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "baseline")


def test_umbrella_extras_and_companion_probe() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]

    def _reqs(name: str) -> list[str]:
        return [str(r).replace(" ", "") for r in extras[name]]

    audit = _reqs("audit")
    assert any(r.startswith("ereme-box>=0.3.0") for r in audit)
    assert any(r.startswith("edere-eval>=0.3.0") for r in audit)

    sator = _reqs("sator")
    for req in (
        "retem-wire>=0.4.0",
        "edere-eval>=0.3.0",
        "ereme-box>=0.3.0",
        "meter-scan>=0.3.0",
    ):
        assert any(r.startswith(req) for r in sator), f"missing {req} in sator extra"

    companions = probe_sator_companions()
    assert len(companions) == 5
    assert [c["word"] for c in companions] == ["RETEM", "EDERE", "TENET", "EREME", "METER"]
    for entry in companions:
        assert set(entry) >= {"word", "package", "binary", "installed", "version"}


def test_audit_context_graph_six_languages_and_playbook(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_files = {
        "app.py": (
            "from fastapi import FastAPI\n"
            "from pydantic import BaseModel\n"
            "app = FastAPI()\n"
            "class CmdRequest(BaseModel):\n"
            "    cmd: str\n"
            "@app.post('/run')\n"
            "def run_cmd(req: CmdRequest) -> dict:\n"
            "    return {'cmd': req.cmd}\n"
        ),
        "handler.ts": (
            "import { run_cmd } from './app';\n"
            "export function handle(): void {\n"
            "  run_cmd({ cmd: 'ls' });\n"
            "}\n"
        ),
        "server.go": (
            "package main\n"
            'import "net/http"\n'
            "type User struct {\n"
            '    ID int `json:"id"`\n'
            "}\n"
            "func main() {\n"
            '    http.HandleFunc("/u", func(w http.ResponseWriter, r *http.Request) {})\n'
            "}\n"
        ),
        "Api.cs": (
            "using Microsoft.AspNetCore.Mvc;\n"
            "public record UserRequest(string Name);\n"
            "public class Api {\n"
            '    [HttpPost("/users")]\n'
            "    public IActionResult Create(UserRequest req) => Ok();\n"
            "}\n"
        ),
        "lib.rs": (
            "#[derive(Deserialize)]\n"
            "pub struct UserInput {\n"
            "    pub id: u64,\n"
            "}\n"
            "pub fn process(id: u64) -> u64 { id }\n"
        ),
        "Vault.sol": (
            "contract Vault {\n"
            "    mapping(address => uint256) balances;\n"
            "    function withdraw(uint256 amount) external {\n"
            "        balances[msg.sender] -= amount;\n"
            "    }\n"
            "}\n"
        ),
        "test_app.py": ("def test_run_cmd():\n    assert True\n"),
        "pyproject.toml": '[project]\nname = "demo"\nversion = "0.1.0"\n',
    }
    _init_repo(repo, base_files)
    (repo / "app.py").write_text(
        base_files["app.py"].replace("return {'cmd': req.cmd}", "return {'cmd': req.cmd.strip()}"),
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "modify run_cmd")

    playbook = tmp_path / "playbook.toml"
    playbook.write_text(
        'name = "wave4"\n'
        'invariants = ["no shell injection"]\n'
        'rules = ["validate inputs"]\n'
        'out_of_scope = ["test_"]\n',
        encoding="utf-8",
    )

    full_graph = build_audit_context_graph(repo)
    assert full_graph["schema"] == "tenet.audit_graph.v2"
    assert set(full_graph["languages"]) >= {
        "csharp",
        "go",
        "python",
        "rust",
        "solidity",
        "typescript",
    }

    graph = build_audit_context_graph(repo, diff_base="HEAD~1", playbook_path=playbook)
    assert graph["schema"] == "tenet.audit_graph.v2"
    assert "python" in graph["languages"]
    assert "app.py" in graph["touched_files"]
    assert any(c["symbol"] == "run_cmd" and c["file"] == "handler.ts" for c in graph["callers"])
    assert "test_app.py" in graph["sibling_tests"]
    assert graph["wire_entrypoints"]
    assert any(d["name"] == "CmdRequest" for d in graph["wire_dtos"])
    assert graph["playbook"]["name"] == "wave4"

    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = _dispatch_main(
            [
                "audit",
                str(repo),
                "--scan-only",
                "--playbook",
                str(playbook),
                "--emit-graph",
                "--json",
            ]
        )
    assert rc == 0
    report = json.loads(buf.getvalue())
    assert report["context_graph"]["schema"] == "tenet.audit_graph.v2"
    assert report["context_graph"]["playbook"]["name"] == "wave4"
    assert all("test_" not in str(c.get("rel_path", "")) for c in report.get("sink_candidates", []))


def _write_gguf(
    path: Path,
    *,
    ple_type: int,
    backbone_experts: int = 8,
    mtp_experts: int = 8,
) -> None:
    tensors = [
        ("blk.0.ffn_gate_exps.weight", (4, 4, backbone_experts), 8),
        ("mtp.0.ffn_gate_exps.weight", (4, 4, mtp_experts), 8),
        ("per_layer_token_embd.weight", (256,), ple_type),
    ]
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<I", 3)
    header += struct.pack("<Q", len(tensors))
    header += struct.pack("<Q", 0)  # n_kv
    offset = 0
    payloads: list[bytes] = []
    block_info = {
        8: (32, 34),  # Q8_0
        12: (256, 144),  # Q4_K
        30: (1, 2),  # BF16
    }
    for name, dims, qtype in tensors:
        name_bytes = name.encode("utf-8")
        header += struct.pack("<Q", len(name_bytes)) + name_bytes
        header += struct.pack("<I", len(dims))
        header += struct.pack(f"<{len(dims)}Q", *dims)
        header += struct.pack("<I", qtype)
        header += struct.pack("<Q", offset)
        n_elems = 1
        for d in dims:
            n_elems *= d
        bs, ts = block_info[qtype]
        nbytes = (n_elems * ts) // bs
        payloads.append(b"\x00" * nbytes)
        offset += nbytes
    data_offset = ((len(header) + 31) // 32) * 32
    data = bytearray(b"\x00" * data_offset)
    data[: len(header)] = header
    for payload in payloads:
        data += payload
    path.write_bytes(bytes(data))


def test_compact_verify_ple_gguf_and_safetensors(tmp_path: Path) -> None:
    import io
    from contextlib import redirect_stdout

    def _run(args: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = _dispatch_main(args)
        return rc, json.loads(buf.getvalue())

    gguf_ok = tmp_path / "ok.gguf"
    _write_gguf(gguf_ok, ple_type=8)
    rc, payload = _run(["compact", str(gguf_ok), "--verify-ple", "--json"])
    assert rc == 0
    assert payload["passed"] is True
    assert payload["ple_precision_ok"] is True
    assert payload["mtp_head_present"] is True
    assert payload["mtp_expert_parity_ok"] is True
    assert payload["mmap_alignment_ok"] is True

    gguf_bad = tmp_path / "bad.gguf"
    _write_gguf(gguf_bad, ple_type=12, backbone_experts=8, mtp_experts=16)
    rc, payload = _run(["compact", str(gguf_bad), "--verify-ple", "--json"])
    assert rc == 1
    assert payload["passed"] is False
    assert payload["ple_precision_ok"] is False
    assert payload["mtp_expert_parity_ok"] is False

    st_dir = tmp_path / "safetensors_model"
    st_dir.mkdir()
    header_obj = {
        "model.layers.0.self_attn.ple.weight": {
            "dtype": "BF16",
            "shape": [8, 8],
            "data_offsets": [0, 128],
        }
    }
    header_bytes = json.dumps(header_obj).encode("utf-8")
    (st_dir / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header_bytes)) + header_bytes + b"\x00" * 128
    )
    rc, payload = _run(["compact", str(st_dir), "--verify-ple", "--json"])
    assert rc == 0
    assert payload["passed"] is True
    assert payload["ple_precision_ok"] is True


def test_advisory_sync_90d_pvr_redaction(tmp_path: Path) -> None:
    import io
    from contextlib import redirect_stdout

    facts_in = (
        "[advisories_summary]\n"
        "total_count = 2\n"
        "published_count = 1\n"
        "triage_count = 1\n"
        "critical_count = 0\n"
        "high_count = 1\n"
        "medium_count = 1\n"
        "\n"
        "[[advisories]]\n"
        'ghsa_id = "GHSA-AAAA-2222-3333"\n'
        'state = "published"\n'
        'severity = "high"\n'
        'cwe_ids = ["CWE-78"]\n'
        'public_target = "acme/widget"\n'
        "\n"
        "[[advisories]]\n"
        'ghsa_id = "GHSA-BBBB-2222-3333"\n'
        'state = "triage"\n'
        'severity = "medium"\n'
        'cwe_ids = ["CWE-20"]\n'
        'public_target = "Upstream OSS target (withheld under 90d PVR)"\n'
    )
    configs = tmp_path / "configs"
    configs.mkdir(parents=True)
    facts_path = configs / "project_facts.toml"
    facts_path.write_text(facts_in, encoding="utf-8")

    receipts = tmp_path / "receipts"

    def _receipt(name: str, payload: dict) -> None:
        d = receipts / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "submitted_ghsa_receipt.json").write_text(json.dumps(payload), encoding="utf-8")

    _receipt(
        "new_triage",
        {
            "ghsa_id": "GHSA-1111-2222-3333",
            "state": "triage",
            "severity": "high",
            "cwe_ids": ["CWE-78"],
            "html_url": (
                "https://github.com/secret-org/embargo-zero-day/"
                "security/advisories/GHSA-1111-2222-3333"
            ),
        },
    )
    _receipt(
        "promote",
        {
            "ghsa_id": "GHSA-BBBB-2222-3333",
            "state": "published",
            "severity": "medium",
            "cwe_ids": ["CWE-20"],
            "html_url": ("https://github.com/acme/widget/security/advisories/GHSA-BBBB-2222-3333"),
        },
    )
    _receipt(
        "closed",
        {
            "ghsa_id": "GHSA-AAAA-2222-3333",
            "state": "closed",
            "severity": "high",
            "cwe_ids": ["CWE-78"],
            "html_url": ("https://github.com/acme/widget/security/advisories/GHSA-AAAA-2222-3333"),
        },
    )

    base_argv = [
        "advisory",
        "sync",
        "--repo-root",
        str(tmp_path),
        "--receipts-dir",
        str(receipts),
        "--json",
    ]
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert _dispatch_main(base_argv + ["--check"]) == 1

    buf = io.StringIO()
    with redirect_stdout(buf):
        assert _dispatch_main(base_argv) == 0

    facts_text = facts_path.read_text(encoding="utf-8")
    assert "secret-org" not in facts_text
    assert "embargo-zero-day" not in facts_text
    data = tomllib.loads(facts_text)
    summary = data["advisories_summary"]
    assert summary["total_count"] == 2
    assert summary["published_count"] == 1
    assert summary["triage_count"] == 1
    assert summary["high_count"] == 1
    assert summary["medium_count"] == 1
    ids = {a["ghsa_id"] for a in data["advisories"]}
    assert ids == {"GHSA-1111-2222-3333", "GHSA-BBBB-2222-3333"}
    new_adv = next(a for a in data["advisories"] if a["ghsa_id"] == "GHSA-1111-2222-3333")
    assert new_adv["state"] == "triage"
    assert "withheld under 90d PVR" in new_adv["public_target"]

    buf = io.StringIO()
    with redirect_stdout(buf):
        assert _dispatch_main(base_argv + ["--check"]) == 0


def test_recommend_stage_ab_cascade_stratified72() -> None:
    for att, fk in ((1, ""), (2, ""), (1, "compile_error"), (2, "compile_error")):
        rec = recommend_stage_ab_cascade(att, failure_kind=fk)
        assert rec["stage_b_attempt"] == att
        assert rec["stage_b_model"] == DEFAULT_STAGE_B_BUDGET_MODEL
        assert rec["escalated"] is False
        assert rec["failure_kind"] == fk
        assert rec["stage_a_models"] == list(DEFAULT_STAGE_A_XFAMILY_MODELS)
        assert len(rec["stage_a_models"]) == 3
        assert any("glm-5.3" in m for m in rec["stage_a_models"])
        assert rec["benchmark_doi"] == "10.5281/zenodo.25465508"
        assert rec["benchmark_doi"] == STRATIFIED72_ZENODO_DOI

    for att in (3, 4):
        rec = recommend_stage_ab_cascade(att, failure_kind="compile_error")
        assert rec["stage_b_attempt"] == att
        assert rec["stage_b_model"] == DEFAULT_STAGE_B_ESCALATION_MODEL
        assert rec["escalated"] is True
        assert rec["stage_a_models"] == list(DEFAULT_STAGE_A_XFAMILY_MODELS)

    rec = recommend_stage_ab_cascade(2, failure_kind="semantic_assertion_mismatch")
    assert rec["stage_b_attempt"] == 2
    assert rec["stage_b_model"] == DEFAULT_STAGE_B_ESCALATION_MODEL
    assert rec["escalated"] is True
    assert rec["failure_kind"] == "semantic_assertion_mismatch"
    assert rec["stage_a_models"] == list(DEFAULT_STAGE_A_XFAMILY_MODELS)
    assert rec["benchmark_doi"] == "10.5281/zenodo.25465508"
    assert len(rec["stage_a_models"]) == 3
    assert any("glm-5.3" in m for m in rec["stage_a_models"])
