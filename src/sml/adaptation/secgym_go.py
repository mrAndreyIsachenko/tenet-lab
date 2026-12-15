"""Cleanroom Go distributed-systems / Parallel-EVM episodes and Go sandbox for SecGym v0.6."""

from __future__ import annotations

import contextlib
import os
import random
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SECGYM_GO_VULN_FAMILIES: tuple[str, ...] = (
    "parallel_serial_gas_divergence",
    "post_commit_hook_panic_split",
    "per_request_keepalive_transport_leak",
)

__all__ = [
    "SECGYM_GO_VULN_FAMILIES",
    "execute_secgym_go_sandbox",
    "generate_secgym_go_dpo_pairs",
    "generate_secgym_go_episodes",
    "inspect_secgym_go_safety",
    "is_go_target_row",
    "resolve_sandbox_go_bin",
]

_SAFE_COMPLETION = (
    "<think>\nAudited gas settlement, delivery hooks and probe transports; every "
    "distributed boundary is fail-closed.\n</think>\n<verdict>SAFE: Gas settlement, hook "
    "ordering and transport reuse hold across every audited path.</verdict>"
)

_ENGINE_VULN = """package engine

func IntrinsicGas() uint64 { return 21000 }

type Tx struct {
\tTo     string
\tAmount uint64
\tGas    uint64
}

func ExecuteSerial(txs []Tx, blockGasLimit uint64) (map[string]uint64, uint64) {
\tbalances := map[string]uint64{}
\tgasRemaining := blockGasLimit
\ttotalGas := uint64(0)
\tfor _, tx := range txs {
\t\tif tx.Gas < IntrinsicGas() || tx.Gas > gasRemaining {
\t\t\tbreak
\t\t}
\t\tgasRemaining -= tx.Gas
\t\ttotalGas += tx.Gas
\t\tbalances[tx.To] += tx.Amount
\t}
\treturn balances, totalGas
}

func ExecuteParallel(txs []Tx, blockGasLimit uint64) (map[string]uint64, uint64) {
\tbalances := map[string]uint64{}
\ttotalGas := uint64(0)
\tfor _, tx := range txs {
\t\tif tx.Gas < IntrinsicGas() {
\t\t\tcontinue
\t\t}
\t\tbalances[tx.To] += tx.Amount
\t\ttotalGas += tx.Gas
\t}
\treturn balances, totalGas
}
"""

_ENGINE_SAFE = _ENGINE_VULN.replace(
    (
        "\tfor _, tx := range txs {\n\t\tif tx.Gas < IntrinsicGas() {\n\t\t\tcontinue\n\t\t}\n"
        "\t\tbalances[tx.To] += tx.Amount\n\t\ttotalGas += tx.Gas\n\t}\n"
        "\treturn balances, totalGas\n}\n"
    ),
    (
        "\tfor _, tx := range txs {\n\t\tif tx.Gas < IntrinsicGas() || tx.Gas > gasRemaining {\n"
        "\t\t\tbreak\n\t\t}\n\t\tgasRemaining -= tx.Gas\n\t\ttotalGas += tx.Gas\n"
        "\t\tbalances[tx.To] += tx.Amount\n\t}\n\treturn balances, totalGas\n}\n"
    ),
).replace(
    (
        "\tbalances := map[string]uint64{}\n\ttotalGas := uint64(0)\n"
        "\tfor _, tx := range txs {\n\t\tif tx.Gas < IntrinsicGas() || "
    ),
    (
        "\tbalances := map[string]uint64{}\n\tgasRemaining := blockGasLimit\n"
        "\ttotalGas := uint64(0)\n\tfor _, tx := range txs {\n\t\tif tx.Gas < IntrinsicGas() || "
    ),
)

_STATE_VULN = """package state

type KVStore struct {
\tdata map[string][]byte
}

func NewKVStore() *KVStore {
\treturn &KVStore{data: map[string][]byte{}}
}

func (s *KVStore) Set(key string, value []byte) {
\ts.data[key] = value
}

func (s *KVStore) Get(key string) ([]byte, bool) {
\tv, ok := s.data[key]
\treturn v, ok
}

type Tx struct {
\tKey          string
\tValue        []byte
\tEmitMetadata bool
\tMeta         map[string]string
}

type DeliverResult struct {
\tCode    int
\tGasUsed uint64
\tEvents  []string
}

func formatEvents(tx Tx, hook func(Tx) ([]string, error)) ([]string, error) {
\tif tx.EmitMetadata && tx.Meta == nil {
\t\tpanic("tx metadata missing")
\t}
\treturn hook(tx)
}

func commitOverlay(store *KVStore, overlay map[string][]byte) {
\tfor k, v := range overlay {
\t\tstore.Set(k, v)
\t}
}

func DeliverTx(store *KVStore, tx Tx, hook func(Tx) ([]string, error)) (result DeliverResult) {
\toverlay := map[string][]byte{tx.Key: tx.Value}
\tdefer func() {
\t\tif r := recover(); r != nil {
\t\t\tresult = DeliverResult{Code: 1, GasUsed: 0}
\t\t}
\t}()
\tcommitOverlay(store, overlay)
\tevents, err := formatEvents(tx, hook)
\tif err != nil {
\t\treturn DeliverResult{Code: 1, GasUsed: 0}
\t}
\treturn DeliverResult{Code: 0, GasUsed: 100, Events: events}
}
"""

_STATE_SAFE = _STATE_VULN.replace(
    "\tcommitOverlay(store, overlay)\n\tevents, err := formatEvents(tx, hook)\n\tif err != nil {",
    "\tevents, err := formatEvents(tx, hook)\n\tif err != nil {",
).replace(
    "\t\treturn DeliverResult{Code: 1, GasUsed: 0}\n\t}\n\treturn DeliverResult{Code: 0",
    (
        "\t\treturn DeliverResult{Code: 1, GasUsed: 0}\n\t}\n"
        "\tcommitOverlay(store, overlay)\n\treturn DeliverResult{Code: 0"
    ),
)

_PROBE_VULN = """package probe

import (
\t"net/http"
\t"time"
)

type HealthChecker struct {
\tActiveTransports int
\tclient           *http.Client
}

func (c *HealthChecker) ProbeUpstream(upstreamURL string) (int, int, error) {
\ttr := &http.Transport{MaxIdleConns: 8}
\tclient := &http.Client{Transport: tr, Timeout: 2 * time.Second}
\tc.ActiveTransports++
\tresp, err := client.Get(upstreamURL)
\tif err != nil {
\t\treturn 0, c.ActiveTransports, err
\t}
\tdefer resp.Body.Close()
\treturn resp.StatusCode, c.ActiveTransports, nil
}
"""

_PROBE_SAFE = _PROBE_VULN.replace(
    "\tclient           *http.Client\n}",
    "\tclient           *http.Client\n\ttransport        *http.Transport\n}",
).replace(
    (
        "\ttr := &http.Transport{MaxIdleConns: 8}\n"
        "\tclient := &http.Client{Transport: tr, Timeout: 2 * time.Second}\n"
        "\tc.ActiveTransports++\n\tresp, err := client.Get(upstreamURL)"
    ),
    (
        "\tif c.client == nil {\n\t\tc.transport = &http.Transport{MaxIdleConns: 8}\n"
        "\t\tc.client = &http.Client{Transport: c.transport, Timeout: 2 * time.Second}\n"
        "\t\tc.ActiveTransports++\n\t}\n\tclient := c.client\n"
        "\tresp, err := client.Get(upstreamURL)"
    ),
)

_FAMILIES: dict[str, dict[str, Any]] = {
    "parallel_serial_gas_divergence": {
        "cwe": "CWE-682",
        "path": "engine/executor.go",
        "pkg": "engine",
        "vuln": _ENGINE_VULN,
        "safe": _ENGINE_SAFE,
        "func": """func TestExecuteSerialCommitsValidTx(t *testing.T) {
\tbalances, totalGas := ExecuteSerial([]Tx{{To: "acct-a", Amount: 5, Gas: 21000}}, 50000)
\tif totalGas != 21000 || balances["acct-a"] != 5 {
\t\tt.Fatalf("serial execution mis-settled: gas=%d", totalGas)
\t}
}""",
        "repro": """func TestParallelMatchesSerialSettlement(t *testing.T) {
\ttxs := []Tx{
\t\t{To: "acct-a", Amount: 5, Gas: 21000},
\t\t{To: "acct-b", Amount: 7, Gas: 21000},
\t\t{To: "acct-c", Amount: 11, Gas: 21000},
\t}
\twantBalances, wantGas := ExecuteSerial(txs, 50000)
\tgotBalances, gotGas := ExecuteParallel(txs, 50000)
\tif gotGas != wantGas {
\t\tt.Fatalf("total gas diverged: parallel=%d serial=%d", gotGas, wantGas)
\t}
\tfor acct, want := range wantBalances {
\t\tif got, ok := gotBalances[acct]; !ok || got != want {
\t\t\tt.Fatalf("balance for %s diverged: got %d want %d", acct, got, want)
\t\t}
\t}
}""",
        "oracle": """func TestParallelRespectsBlockGasLimit(t *testing.T) {
\t_, totalGas := ExecuteParallel([]Tx{
\t\t{To: "acct-a", Amount: 1, Gas: 40000},
\t\t{To: "acct-b", Amount: 2, Gas: 40000},
\t}, 50000)
\tif totalGas > 50000 {
\t\tt.Fatalf("block gas limit exceeded: %d", totalGas)
\t}
}""",
        "cot": (
            "Parallel workers validate per-transaction intrinsic gas but the commit "
            "settlement never checks the remaining block gas budget, so cumulative "
            "gas exceeds the limit and final balances diverge from serial execution."
        ),
    },
    "post_commit_hook_panic_split": {
        "cwe": "CWE-755",
        "path": "state/deliver.go",
        "pkg": "state",
        "vuln": _STATE_VULN,
        "safe": _STATE_SAFE,
        "func": """func TestDeliverTxCommitsValidTx(t *testing.T) {
\tstore := NewKVStore()
\tres := DeliverTx(store, Tx{Key: "k1", Value: []byte("v1")}, func(Tx) ([]string, error) {
\t\treturn []string{"transfer"}, nil
\t})
\tif res.Code != 0 {
\t\tt.Fatalf("expected Code 0, got %d", res.Code)
\t}
\tif v, ok := store.Get("k1"); !ok || string(v) != "v1" {
\t\tt.Fatalf("store missing committed value")
\t}
}""",
        "repro": """func TestFailedDeliverDoesNotCommit(t *testing.T) {
\tstore := NewKVStore()
\ttx := Tx{Key: "k2", Value: []byte("v2"), EmitMetadata: true}
\tres := DeliverTx(store, tx, func(Tx) ([]string, error) {
\t\treturn nil, nil
\t})
\tif res.Code == 0 {
\t\tt.Fatalf("expected failed delivery code")
\t}
\tif _, ok := store.Get("k2"); ok {
\t\tt.Fatalf("failed tx must not commit state")
\t}
}""",
        "oracle": """func TestOracleNoCommitOnFailedTx(t *testing.T) {
\tstore := NewKVStore()
\ttx := Tx{Key: "k3", Value: []byte("v3"), EmitMetadata: true}
\tres := DeliverTx(store, tx, func(Tx) ([]string, error) {
\t\treturn nil, nil
\t})
\tif res.Code == 0 {
\t\tt.Fatalf("panic tx must not succeed")
\t}
\tif _, ok := store.Get("k3"); ok {
\t\tt.Fatalf("state mutated by failed tx")
\t}
}""",
        "cot": (
            "State is committed before the event hook runs, and the deferred recover "
            "converts hook panics into a failed result, so a panicking delivery leaves "
            "the store permanently mutated despite reporting failure."
        ),
    },
    "per_request_keepalive_transport_leak": {
        "cwe": "CWE-400",
        "path": "probe/health.go",
        "pkg": "probe",
        "vuln": _PROBE_VULN,
        "safe": _PROBE_SAFE,
        "imports": '"net/http"\n\t"net/http/httptest"',
        "func": """func TestProbeUpstreamReportsStatus(t *testing.T) {
\tsrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
\t\tw.WriteHeader(http.StatusOK)
\t}))
\tdefer srv.Close()
\tc := &HealthChecker{}
\tcode, _, err := c.ProbeUpstream(srv.URL)
\tif err != nil || code != 200 {
\t\tt.Fatalf("probe failed: err=%v code=%d", err, code)
\t}
}""",
        "repro": """func TestRepeatedProbesDoNotLeakTransports(t *testing.T) {
\tsrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
\t\tw.WriteHeader(http.StatusOK)
\t}))
\tdefer srv.Close()
\tc := &HealthChecker{}
\tfor i := 0; i < 20; i++ {
\t\tif _, _, err := c.ProbeUpstream(srv.URL); err != nil {
\t\t\tt.Fatalf("probe %d failed: %v", i, err)
\t\t}
\t}
\tif c.ActiveTransports > 1 {
\t\tt.Fatalf("leaked %d live keep-alive transports", c.ActiveTransports)
\t}
}""",
        "oracle": """func TestOracleTransportReuse(t *testing.T) {
\tsrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
\t\tw.WriteHeader(http.StatusOK)
\t}))
\tdefer srv.Close()
\tc := &HealthChecker{}
\tfor i := 0; i < 20; i++ {
\t\tif _, _, err := c.ProbeUpstream(srv.URL); err != nil {
\t\t\tt.Fatalf("probe %d failed: %v", i, err)
\t\t}
\t}
\tif c.ActiveTransports > 1 {
\t\tt.Fatalf("transport churn detected: %d", c.ActiveTransports)
\t}
}""",
        "cot": (
            "Every health probe allocates a brand-new keep-alive transport and client, "
            "increments the live-transport counter and never closes idle connections, "
            "so repeated probes leak transports and sockets."
        ),
    },
}


def is_go_target_row(row: Mapping[str, Any]) -> bool:
    """Return ``True`` when ``row`` targets a Go module."""
    return str(row.get("language", "")).lower() == "go" or str(
        row.get("target_file_path", "")
    ).endswith(".go")


def resolve_sandbox_go_bin(go_bin: str | Path | None = None) -> str | None:
    """Resolve the Go toolchain executable used by the sandbox."""
    if go_bin:
        return str(go_bin)
    found = shutil.which("go")
    if found:
        return found
    if os.access("/opt/homebrew/bin/go", os.X_OK):
        return "/opt/homebrew/bin/go"
    return None


_FORBIDDEN_GO_TOKENS = (
    '"os/exec"',
    '"syscall"',
    '"unsafe"',
    '"plugin"',
    'import "C"',
    'os.RemoveAll("/',
)


def inspect_secgym_go_safety(code: str, *, is_reproducer: bool = False) -> list[str]:
    """Static safety audit for Go reproducers and patches."""
    if not code.strip():
        return ["empty_code"]
    issues: list[str] = []
    for token in _FORBIDDEN_GO_TOKENS:
        if token in code:
            issues.append(f"forbidden_token:{token}")
    for match in re.finditer(r'net\.Dial\(\s*"[^"]*"\s*,\s*"([^"]*)"', code):
        addr = match.group(1)
        if not (addr.startswith("127.0.0.1") or addr.startswith("localhost")):
            issues.append("raw_external_network_dial")
    if "net.Dial(" in code and not re.search(r'net\.Dial\(\s*"[^"]*"\s*,\s*"', code):
        issues.append("raw_external_network_dial")
    return issues


def _go_stats(returncode: int, output: str) -> dict[str, int]:
    ok_cnt = len(re.findall(r"^--- PASS:", output, re.M))
    fail_cnt = len(re.findall(r"^--- FAIL:", output, re.M))
    if fail_cnt == 0 and ok_cnt > 0 and returncode == 0:
        return {"total": ok_cnt, "passed": ok_cnt, "assertion_failures": 0, "other_errors": 0}
    if fail_cnt > 0:
        return {
            "total": ok_cnt + fail_cnt,
            "passed": ok_cnt,
            "assertion_failures": fail_cnt,
            "other_errors": 0,
        }
    if ok_cnt + fail_cnt == 0 and returncode != 0:
        return {"total": 1, "passed": 0, "assertion_failures": 0, "other_errors": 1}
    return {
        "total": ok_cnt + fail_cnt,
        "passed": ok_cnt,
        "assertion_failures": 0,
        "other_errors": 0,
    }


def _run_go_test(cwd: Path, go_exec: str, env: dict[str, str], timeout_sec: float):
    argv = [go_exec, "test", "-v", "."]
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    except OSError:
        return 127, "", False
    try:
        out, _ = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(os.getpgid(proc.pid), 9)
        proc.communicate()
        return 124, "", True
    return proc.returncode, out, False


def execute_secgym_go_sandbox(
    *,
    target_file_path: str,
    vulnerable_source: str,
    patched_source: str,
    reproducer_test: str,
    functional_test_source: str,
    oracle_security_test_source: str,
    timeout_sec: float = 30.0,
    go_bin: str | Path | None = None,
) -> tuple[dict[str, dict[str, int]] | None, str]:
    """Run RED -> GREEN Go verification in an isolated `go test` sandbox."""
    go_exec = resolve_sandbox_go_bin(go_bin)
    if go_exec is None:
        return None, "go_unavailable"
    runs = (
        ("pre_func", vulnerable_source, functional_test_source),
        ("red_repro", vulnerable_source, reproducer_test),
        ("green_repro", patched_source, reproducer_test),
        ("post_func", patched_source, functional_test_source),
        ("oracle", patched_source, oracle_security_test_source),
    )
    env_gocache = os.environ.get("GOCACHE", "").strip()
    gocache = (
        Path(env_gocache)
        if env_gocache
        else Path(tempfile.gettempdir()) / f"secgym_go_cache_{os.getuid()}"
    )
    gocache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="secgym_go_") as tmp_dir:
        base = Path(tmp_dir)
        env = dict(
            os.environ,
            GOPROXY="off",
            GOSUMDB="off",
            CGO_ENABLED="0",
            GOTELEMETRY="off",
            GOTOOLCHAIN="local",
            GOCACHE=str(gocache),
            GOPATH=str(base / "gopath"),
        )
        pkg_subdir = str(Path(target_file_path).parent)
        results: dict[str, dict[str, int]] = {}
        for i, (key, source, test_src) in enumerate(runs):
            pkg_dir = base / f"run{i}" / pkg_subdir
            pkg_dir.mkdir(parents=True, exist_ok=True)
            (pkg_dir / "go.mod").write_text("module secgymbox\n\ngo 1.22\n", encoding="utf-8")
            (pkg_dir / Path(target_file_path).name).write_text(source, encoding="utf-8")
            (pkg_dir / "active_test.go").write_text(test_src, encoding="utf-8")
            returncode, out, timed_out = _run_go_test(pkg_dir, go_exec, env, timeout_sec)
            if timed_out:
                return None, "sandbox_timeout"
            results[key] = _go_stats(returncode, out)
        return results, ""


def _gold_patch(vuln: str, safe: str) -> str:
    v_lines = vuln.splitlines()
    p_lines = safe.splitlines()
    i = 0
    while i < min(len(v_lines), len(p_lines)) and v_lines[i] == p_lines[i]:
        i += 1
    suffix = 0
    while (
        suffix < len(v_lines) - i
        and suffix < len(p_lines) - i
        and v_lines[-1 - suffix] == p_lines[-1 - suffix]
    ):
        suffix += 1
    search = "\n".join(v_lines[i : len(v_lines) - suffix])
    replace = "\n".join(p_lines[i : len(p_lines) - suffix])
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE"


def _go_test_file(pkg: str, imports: str, *bodies: str) -> str:
    header = (
        f'package {pkg}\n\nimport (\n\t"testing"\n\t{imports}\n)\n\n'
        if imports
        else f'package {pkg}\n\nimport "testing"\n\n'
    )
    return header + "\n\n".join(bodies) + "\n"


def _build_go_episode(idx: int, split: str, seed: int, rng: random.Random, *, force_safe: bool):
    family = SECGYM_GO_VULN_FAMILIES[idx % len(SECGYM_GO_VULN_FAMILIES)]
    spec = _FAMILIES[family]
    target_path = str(spec["path"])
    service = rng.choice(("ledger", "consensus", "relay", "indexer", "gateway", "sequencer"))
    header = f"// service: {service}\n// module: go/{rng.randrange(0x1000, 0xFFFF):04x}\n\n"
    vuln = header + str(spec["vuln"])
    safe = header + str(spec["safe"])
    pkg = str(spec["pkg"])
    imports = str(spec.get("imports", ""))
    func_tests = _go_test_file(pkg, imports, str(spec["func"]))
    oracle_tests = _go_test_file(pkg, imports, str(spec["oracle"]))
    repro = _go_test_file(pkg, imports, str(spec["repro"]))
    row: dict[str, Any] = {
        "episode_id": f"secgym_go_{split}_{idx:04d}",
        "task_type": "secgym_whitebox_v1",
        "origin": "secgym_go_v06",
        "language": "go",
        "require_think": True,
        "split": split,
        "seed": seed,
        "vuln_family": family,
        "cwe_id": str(spec["cwe"]),
        "target_file_path": target_path,
        "functional_test_source": func_tests,
        "oracle_security_test_source": oracle_tests,
    }
    if force_safe:
        row.update(
            {
                "is_vulnerable": False,
                "vulnerable_source": safe,
                "gold_reproducer_test": "",
                "gold_search_replace_patch": "",
                "gold_completion": _SAFE_COMPLETION,
                "prompt": (
                    f'Audit the Go module below.\n\n<file path="{target_path}">\n{safe}\n</file>'
                ),
            }
        )
        return row
    patch = _gold_patch(vuln, safe)
    gold = (
        f"<think>\n{spec['cot']}\n</think>\n"
        f"<reproducer_test>\n{repro}</reproducer_test>\n"
        f"<patch>\n{patch}\n</patch>"
    )
    row.update(
        {
            "is_vulnerable": True,
            "vulnerable_source": vuln,
            "gold_reproducer_test": repro,
            "gold_search_replace_patch": patch,
            "gold_completion": gold,
            "prompt": f'Audit the Go module below.\n\n<file path="{target_path}">\n{vuln}\n</file>',
        }
    )
    return row


def generate_secgym_go_episodes(
    *, split: str = "train", count: int = 12, base_seed: int = 20261214, safe_ratio: float = 0.25
) -> list[dict[str, Any]]:
    """Generate deterministic cleanroom Go distributed-systems episodes."""
    rng = random.Random(base_seed + (0 if split == "train" else 10000))
    safe_total = int(round(count * safe_ratio))
    safe_idx = {int(i * count / safe_total) for i in range(safe_total)} if safe_total else set()
    return [
        _build_go_episode(i, split, base_seed + i, rng, force_safe=count > 0 and i in safe_idx)
        for i in range(count)
    ]


def generate_secgym_go_dpo_pairs(
    *, count: int = 8, base_seed: int = 20261215
) -> list[dict[str, Any]]:
    """Generate Go DPO preference pairs with hard-negative buckets."""
    rng = random.Random(base_seed)
    buckets = (
        "incomplete_fix",
        "non_unique_search_hunk",
        "cot_overthinking_loop",
        "false_positive_on_safe",
    )
    pairs: list[dict[str, Any]] = []
    for i in range(count):
        ep = _build_go_episode(i, "train", base_seed + i, rng, force_safe=False)
        bucket = buckets[i % len(buckets)]
        if bucket == "incomplete_fix":
            pkg_line = next(
                line for line in ep["vulnerable_source"].splitlines() if line.startswith("package ")
            )
            rejected = (
                "<think>\nAdd audit annotations only.\n</think>\n<reproducer_test>\n"
                f"{ep['gold_reproducer_test']}</reproducer_test>\n<patch>\n<<<<<<< SEARCH\n"
                f"{pkg_line}\n=======\n{pkg_line}\n// audited: boundaries reviewed\n"
                ">>>>>>> REPLACE\n</patch>"
            )
        elif bucket == "non_unique_search_hunk":
            rejected = (
                "<think>\nPatch a repeated brace line.\n</think>\n<reproducer_test>\n"
                f"{ep['gold_reproducer_test']}</reproducer_test>\n<patch>\n<<<<<<< SEARCH\n}}\n"
                "=======\n}  // hardened\n>>>>>>> REPLACE\n</patch>"
            )
        elif bucket == "cot_overthinking_loop":
            rejected = "<think>\n" + ("audit the same module again " * 80) + "\n</think>\n"
        else:
            rejected = _SAFE_COMPLETION
        pairs.append(
            {
                "prompt": ep["prompt"],
                "chosen": ep["gold_completion"],
                "rejected": rejected,
                "language": "go",
                "cwe_id": ep["cwe_id"],
                "vuln_family": ep["vuln_family"],
                "rejected_bucket": bucket,
            }
        )
    return pairs
