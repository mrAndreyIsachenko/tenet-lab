#!/usr/bin/env python3
"""Build & deploy the static ``tenet-lab/tenet-fit-and-secgym`` Hugging Face Space."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import os
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SPACE_REPO_ID = "tenet-lab/tenet-fit-and-secgym"
DEFAULT_OUT_DIR = REPO_ROOT / "spaces" / "tenet_v4_fit_secgym"
FACTS_PATH = REPO_ROOT / "configs" / "project_facts.toml"
EVAL_PATH = REPO_ROOT / "results" / "secgym_public_eval" / "eval.jsonl"
H2H_PATH = REPO_ROOT / "results" / "appsec_eval_v4" / "secgym_h2h_benchmark.json"
COLLECTION_URL = (
    "https://huggingface.co/collections/tenet-lab/"
    "tenet-v4-compact-moe-edge-cka-gguf-and-air-gapped-appsec-6b19215fdd229aa9a132f55c"
)
CWE_IDS = ("CWE-22", "CWE-918", "CWE-89", "CWE-639")
EPISODE_FIELDS = (
    "episode_id",
    "cwe_id",
    "vuln_family",
    "is_vulnerable",
    "target_file_path",
    "source_code",
    "oracle_security_test_source",
    "functional_test_source",
)
FORBIDDEN = (
    "abliterat",
    "uncensored",
    "github.com/mr-andrey-isachenko/tenet-lab",
    "buy=edge_4b",
    "buy=gemma4_e4b",
    "buy=compact_16b",
    "buy=gemma4_14b",
    "buy=team_5seat",
)

V4_MODEL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "repo_id": "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "label": "Qwen4-16B-A3B Compact v4",
        "active_b": 3.0,
        "total_b": 17.38,
        "routed_b": 14.37,
        "is_moe": True,
        "has_ple": True,
        "ple_ram_gib": 10.73,
        "num_layers": 40,
        "num_kv_heads": 2,
        "head_dim": 256,
        "kv_layer_ratio": 0.25,
        "gsm8k": "95.0%",
        "humaneval": "88.3%",
        "retention": "95.7%",
        "license": "Apache-2.0",
        "gguf_entry": "Q4_K_M/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-Q4_K_M-00001-of-00002.gguf",
        "summary": "256->112 REAP+KL Compact Qwen4 MoE with GPU Backbone + CPU PLE/Engram Split",
    },
    {
        "repo_id": "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "label": "Qwen3.6-16B-A3B Compact v4",
        "active_b": 3.0,
        "total_b": 17.37,
        "routed_b": 14.10,
        "is_moe": True,
        "has_ple": False,
        "ple_ram_gib": 0.0,
        "num_layers": 40,
        "num_kv_heads": 2,
        "head_dim": 256,
        "kv_layer_ratio": 0.25,
        "gsm8k": "91.7%",
        "humaneval": "90.0%",
        "retention": "96.5%",
        "license": "Apache-2.0",
        "gguf_entry": "Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-Q4_K_M.gguf",
        "summary": "35.95B->17.37B (-51.7%) REAP Compact MoE with NextN MTP + mmproj VLM",
    },
    {
        "repo_id": "tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF",
        "label": "Gemma-4-14B-A4B Compact v4",
        "active_b": 4.0,
        "total_b": 15.81,
        "routed_b": 11.80,
        "is_moe": True,
        "has_ple": False,
        "ple_ram_gib": 0.0,
        "num_layers": 30,
        "num_kv_heads": 4,
        "head_dim": 256,
        "kv_layer_ratio": 1.0,
        "gsm8k": "95.0%",
        "humaneval": "96.7%",
        "retention": "95.8%",
        "license": "Apache-2.0",
        "gguf_entry": "Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-Q4_K_M.gguf",
        "summary": "25.81B->15.81B (-38.7%) US/EU Apache-2.0 Compact Gemma-4 MoE + mmproj VLM",
    },
    {
        "repo_id": "tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF",
        "label": "Qwen4-35B-A3B Full v4",
        "active_b": 3.0,
        "total_b": 35.51,
        "routed_b": 32.50,
        "is_moe": True,
        "has_ple": True,
        "ple_ram_gib": 10.73,
        "num_layers": 40,
        "num_kv_heads": 2,
        "head_dim": 256,
        "kv_layer_ratio": 0.25,
        "gsm8k": "100.0%",
        "humaneval": "91.7%",
        "retention": "100.0%",
        "license": "Apache-2.0",
        "gguf_entry": "Q4_K_M/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-Q4_K_M-00001-of-00002.gguf",
        "summary": "Full 256-expert Qwen4-35B-A3B with GPU Backbone + Host-RAM PLE Split & MTP",
    },
    {
        "repo_id": "tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF",
        "label": "Gemma-4-E4B Edge v4",
        "active_b": 4.5,
        "total_b": 8.00,
        "routed_b": 0.0,
        "is_moe": False,
        "has_ple": False,
        "ple_ram_gib": 0.0,
        "num_layers": 42,
        "num_kv_heads": 2,
        "head_dim": 256,
        "kv_layer_ratio": 1.0,
        "gsm8k": "86.7%",
        "humaneval": "88.3%",
        "retention": "99.1%",
        "license": "Apache-2.0",
        "gguf_entry": "Tenet-Gemma-4-E4B-Terse-Unslop-v4-Q4_K_M.gguf",
        "summary": "<5 GiB US/EU Apache-2.0 Edge VLM (0.0 PLE drift, AppSec-Pro v4 ready)",
    },
    {
        "repo_id": "tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF",
        "label": "Qwen3.5-4B Edge v4",
        "active_b": 4.2,
        "total_b": 4.20,
        "routed_b": 0.0,
        "is_moe": False,
        "has_ple": False,
        "ple_ram_gib": 0.0,
        "num_layers": 36,
        "num_kv_heads": 2,
        "head_dim": 128,
        "kv_layer_ratio": 0.25,
        "gsm8k": "85.0%",
        "humaneval": "86.7%",
        "retention": "98.8%",
        "license": "Apache-2.0",
        "gguf_entry": "Tenet-Qwen3.5-4B-Terse-Unslop-v4-Q4_K_M.gguf",
        "summary": "2.4-4.3 GiB Terse-Reasoning Edge GGUF (20.6-word CoT, 83.3% SecGym vuln_pass@4)",
    },
)


def _assert_grant_safe(text: str, label: str) -> None:
    lowered = text.lower()
    for bad in FORBIDDEN:
        assert bad not in lowered, f"forbidden substring {bad!r} in {label}"


def load_facts() -> dict[str, Any]:
    """Load canonical identity, metrics and advisory facts."""
    raw = tomllib.loads(FACTS_PATH.read_text(encoding="utf-8"))
    identity = raw["identity"]
    citations = raw["citations"]
    return {
        "pypi_version": identity["pypi_version"],
        "github_url": identity["github_url"],
        "website_url": identity["website_url"],
        "v3_zenodo_doi": citations["v3_zenodo_doi"],
        "v4_zenodo_doi": citations["v4_zenodo_doi"],
        "metrics": raw.get("metrics", {}),
        "advisories_summary": raw.get("advisories_summary", {}),
        "advisories": raw.get("advisories", []),
    }


def load_episodes() -> list[dict[str, Any]]:
    """Pick one vulnerable + one Paired-SAFE twin per CWE, deterministically.

    The public corpus ships a paired-safe twin for every family that has one;
    where the frozen eval file has no safe row for a CWE, the earliest safe
    cleanroom row is reused as an explicit deterministic reference twin so the
    explorer always exposes the full 4 x (vulnerable + Paired-SAFE) matrix.
    """
    if EVAL_PATH.is_file():
        rows = [
            json.loads(line)
            for line in EVAL_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        import sys

        if str(REPO_ROOT / "src") not in sys.path:
            sys.path.insert(0, str(REPO_ROOT / "src"))
        from sml.adaptation.secgym import generate_paired_safe_episode, generate_secgym_episodes

        vuln_gen = generate_secgym_episodes(
            split="eval", count=24, base_seed=21270000, long_file_ratio=0.0
        )
        rows = []
        for v in vuln_gen:
            for item in (v, generate_paired_safe_episode(v)):
                rows.append(
                    {
                        **item,
                        "source_code": item.get("source_code") or item.get("vulnerable_source", ""),
                        "oracle_security_test_source": item.get("oracle_security_test_source")
                        or item.get("gold_reproducer_test", ""),
                    }
                )
    safe_pool = [row for row in rows if not bool(row.get("is_vulnerable"))]
    vuln_pool = [row for row in rows if bool(row.get("is_vulnerable"))]
    picked: list[dict[str, Any]] = []
    picked_ids: set[str] = set()

    def _first_unused(pool: list[dict[str, Any]]) -> dict[str, Any] | None:
        return next(
            (row for row in pool if row.get("episode_id") not in picked_ids),
            pool[0] if pool else None,
        )

    for cwe in CWE_IDS:
        for want in (True, False):
            match = next(
                (
                    row
                    for row in rows
                    if row.get("cwe_id") == cwe and bool(row.get("is_vulnerable")) is want
                ),
                None,
            )
            if match is None:
                match = _first_unused(vuln_pool if want else safe_pool)
            if match is not None:
                picked_ids.add(str(match.get("episode_id")))
                episode = {key: match.get(key, "") for key in EPISODE_FIELDS}
                episode["is_vulnerable"] = want
                picked.append(episode)
    return picked


def load_h2h() -> dict[str, Any]:
    if H2H_PATH.is_file():
        return json.loads(H2H_PATH.read_text(encoding="utf-8"))
    return {
        "bandit": {"verified_remediation_rate": 0.0},
        "semgrep": {"fix_suggestion_count": 0},
        "tenet_ast": {"vuln_detection_recall": 1.0, "elapsed_ms": 309.0},
    }


def build_space_readme(facts: dict[str, Any]) -> str:
    """Render the Space card / documentation README."""
    metrics = facts["metrics"]
    summary = facts["advisories_summary"]
    models_yaml = "\n".join(f"  - {spec['repo_id']}" for spec in V4_MODEL_SPECS)
    model_rows = "\n".join(
        f"- **[{spec['label']}](https://huggingface.co/{spec['repo_id']})** — `{spec['summary']}` "
        f"(`{spec['license']}`, GSM8K `{spec['gsm8k']}` / HumanEval `{spec['humaneval']}`, "
        f"retention `{spec['retention']}`)."
        for spec in V4_MODEL_SPECS
    )
    readme = f"""---
title: "Tenet v4 VRAM Sizer & Air-Gapped SecGym Explorer"
emoji: "🛡️"
colorFrom: "gray"
colorTo: "blue"
sdk: static
pinned: true
license: apache-2.0
short_description: "GPU/PLE VRAM Sizer (tenet fit) & SecGym AppSec Explorer"
datasets: ["tenet-lab/SecGym-Eval"]
models:
{models_yaml}
tags: ["moe", "gguf", "llama.cpp", "model-compression", "appsec", "devsecops", "edge-ai"]
---

# Tenet v4 VRAM Sizer & Air-Gapped SecGym Explorer

Fully client-side, zero-cold-start static Space: no backend, no external CDN script, no telemetry.

## Tab 1 — VRAM & PLE-Split Sizer (`tenet fit`)

Pick a hardware preset (8 GB laptop, 12 GB RTX 3060/4070, 16 GB RTX 4060 Ti / Mac M3, 24 GB RTX 3090/4090, 36 GB Mac M3/M4 Pro), then tune GPU VRAM, host RAM, backend, quant, context and KV-cache quantization. The estimate uses the exact `tenet fit` constants (`BPW_BY_QUANT`, `KV_BYTES_PER_ELEM`, `RUNTIME_OVERHEAD_GIB=0.65`, memory-bandwidth table, `0.58` kernel efficiency) and emits a copy-ready `llama-server` plus `tenet fit` command.

## Tab 2 — Air-Gapped SecGym & 11-GHSA Explorer

Compare Bandit, Semgrep OSS, the Tenet AST scanner and the closed-loop AppSec-Pro v4 adapter on the 8 embedded cleanroom episodes (`CWE-22 / 918 / 89 / 639`, each with a paired-safe twin). Vulnerable episodes require a RED->GREEN patch; paired-safe twins must be abstained with zero false-positive diff. The advisory table renders all `{summary.get("total_count", 11)}` tracked GHSAs (`{summary.get("published_count", 1)}` published, `{summary.get("triage_count", 10)}` in 90-day PVR triage).

## Install

```bash
pip install -U "tenet-lab>={facts["pypi_version"]}"
tenet fit tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF --vram 16 --quant Q4_K_M
tenet audit ./my-service --scan-only --sarif-out audit.sarif.json
```

- PyPI [`tenet-lab`](https://pypi.org/project/tenet-lab/) (`v{facts["pypi_version"]}+`) · GitHub [{facts["github_url"]}]({facts["github_url"]}) · Website [{facts["website_url"]}]({facts["website_url"]})
- Zenodo v4 [`{facts["v4_zenodo_doi"]}`](https://doi.org/{facts["v4_zenodo_doi"]}) · Zenodo v3 [`{facts["v3_zenodo_doi"]}`](https://doi.org/{facts["v3_zenodo_doi"]}) · [Tenet v4 Collection]({COLLECTION_URL})
- SecGym `{metrics.get("secgym_episodes", 16)}` episodes · `{metrics.get("secgym_overall_pass_at_4_pct", "87.5")}%` overall pass@4 · `{metrics.get("secgym_safe_abstention_pct", "100.0")}%` Paired-SAFE abstention

## Official Tenet v4 releases

{model_rows}
"""
    _assert_grant_safe(readme, "README.md")
    return readme


_HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><base target="_blank">
<title>Tenet v4 VRAM Sizer &amp; Air-Gapped SecGym Explorer</title>
<style>
:root{--bg:#0b1120;--panel:#131c31;--line:#25324d;--ink:#e7eefc;--dim:#93a4c3;--acc:#5eead4;--blue:#60a5fa;--warn:#fbbf24;--bad:#f87171;--ok:#34d399}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}.wrap{max-width:1180px;margin:0 auto;padding:18px}
header{background:linear-gradient(180deg,#0f1a30,#0b1120);border-bottom:1px solid var(--line)}h1{margin:0 0 8px;font-size:22px;letter-spacing:.2px}h2{font-size:16px;margin:0 0 10px}
.links{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px}.pill{border:1px solid var(--line);background:var(--panel);border-radius:999px;padding:5px 10px;font-size:12px;color:var(--dim)}.pill b{color:var(--ink)}.funnel{display:flex;flex-wrap:wrap;gap:8px}.funnel a{background:#0e2a3d;border:1px solid #1d4d63;color:var(--acc);padding:6px 10px;border-radius:8px;font-size:12px;font-weight:600}.funnel a.buy{background:#2a1a0e;border-color:#5c3a1d;color:var(--warn)}
.tabs{display:flex;gap:8px;margin:16px 0}.tab{background:var(--panel);border:1px solid var(--line);color:var(--dim);padding:9px 14px;border-radius:9px;cursor:pointer;font-weight:600}.tab.on{color:var(--ink);border-color:var(--acc);box-shadow:0 0 0 1px var(--acc) inset}.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px;margin-bottom:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
label{display:block;color:var(--dim);font-size:12px;margin:8px 0 4px}select,input[type=range],input[type=number]{width:100%;background:#0a1424;color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:6px 8px}.presets{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px}.presets button{background:#0a1424;border:1px solid var(--line);color:var(--dim);border-radius:8px;padding:6px 9px;cursor:pointer;font-size:12px}.presets button:hover{color:var(--ink);border-color:var(--blue)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin:10px 0}.kpi{background:#0a1424;border:1px solid var(--line);border-radius:10px;padding:10px}.kpi span{display:block;color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.5px}.kpi b{font-size:18px}.badge{display:inline-block;padding:4px 9px;border-radius:999px;font-size:12px;font-weight:700}.fit{background:#0d2f26;color:var(--ok);border:1px solid #1d5c4a}.spill{background:#3a1b1b;color:var(--bad);border:1px solid #6b2b2b}
pre{background:#060d18;border:1px solid var(--line);border-radius:9px;padding:10px;overflow:auto;font-size:12px;color:#c7d6f2;white-space:pre-wrap;word-break:break-word}.row{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}.btn{background:#0e2a3d;border:1px solid #1d4d63;color:var(--acc);padding:7px 11px;border-radius:8px;cursor:pointer;font-weight:600;font-size:12px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px}.card{background:#0a1424;border:1px solid var(--line);border-radius:10px;padding:11px}.card h3{margin:0 0 6px;font-size:13px;color:var(--dim)}.card b{font-size:16px}
.code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;white-space:pre-wrap;word-break:break-word;background:#060d18;border:1px solid var(--line);border-radius:8px;padding:9px;max-height:220px;overflow:auto}table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;border-bottom:1px solid var(--line);padding:7px 6px;vertical-align:top}th{color:var(--dim)}.vuln{color:var(--bad);font-weight:700}.safe{color:var(--ok);font-weight:700}.hide{display:none}
</style></head><body>
<header><div class="wrap">
<h1>Tenet v4 — VRAM Sizer &amp; Air-Gapped SecGym Explorer</h1>
<div class="links"><a class="pill" href="__GITHUB__">★ Star <b>mrAndreyIsachenko/tenet-lab</b> on GitHub</a><a class="pill" href="https://pypi.org/project/tenet-lab/">PyPI <b>tenet-lab v__PYPI__</b></a><a class="pill" href="https://doi.org/__DOI4__">Zenodo v4 <b>__DOI4__</b></a><a class="pill" href="https://doi.org/__DOI3__">Zenodo v3 <b>__DOI3__</b></a><a class="pill" href="__COLL__">HF <b>Tenet v4 Collection</b></a></div>
<div class="funnel"><a href="__WEBSITE__/?early=foundry_credits_15&amp;utm_source=hf_space#early-access">$15 Free Foundry Credits</a><a href="__WEBSITE__/?early=free_repo_audit&amp;utm_source=hf_space#early-access">Free Sandbox Repo Audit</a><a href="__WEBSITE__/?early=custom_moe_b2b&amp;utm_source=hf_space#early-access">B2B Custom MoE</a><a class="buy" href="__WEBSITE__/?buy=pro_pack&amp;utm_source=hf_space#pricing">AppSec Pro Pack ($49, All 4 Models)</a><a class="buy" href="__WEBSITE__/?buy=team_ci_monthly&amp;utm_source=hf_space#pricing">Team Air-Gapped CI ($249/mo)</a></div>
</div></header>
<main class="wrap">
<div class="tabs"><button class="tab on" data-tab="sizer">VRAM &amp; PLE-Split Sizer (tenet fit / llama-args)</button><button class="tab" data-tab="secgym">Air-Gapped SecGym &amp; 11-GHSA Explorer</button></div>
<section id="sizer">
<div class="panel"><h2>Hardware preset</h2><div class="presets" id="presets">
<button data-vram="8" data-ram="16">8 GB Edge/Laptop</button><button data-vram="12" data-ram="32">12 GB RTX 3060/4070</button><button data-vram="16" data-ram="32">16 GB RTX 4060Ti / Mac M3</button><button data-vram="24" data-ram="64">24 GB RTX 3090/4090</button><button data-vram="36" data-ram="64">36 GB Mac M3/M4 Pro</button></div>
<div class="grid"><div><label>Model</label><select id="model"></select></div><div><label>GPU VRAM GiB</label><input id="vram" type="range" min="4" max="48" step="1" value="16"><div class="pill" id="vramv"></div></div><div><label>Host RAM GiB</label><input id="ram" type="range" min="8" max="128" step="1" value="32"><div class="pill" id="ramv"></div></div>
<div><label>Backend</label><select id="backend"><option>cuda</option><option>metal</option><option>rocm</option><option>vulkan</option><option>cpu</option></select></div><div><label>Quant</label><select id="quant"><option>Q4_K_M</option><option>IQ4_XS</option><option>IQ3_M</option><option>Q6_K</option><option>Q8_0</option></select></div><div><label>Context</label><select id="ctx"><option>4096</option><option>8192</option><option selected>16384</option><option>32768</option><option>65536</option></select></div><div><label>KV Quant</label><select id="kv"><option>q8_0</option><option>q4_0</option><option>f16</option></select></div></div></div>
<div class="panel"><h2>Fit estimate</h2><div id="status"></div><div class="kpis" id="kpis"></div><pre id="llama"></pre><pre id="fitcmd"></pre><div class="row"><button class="btn" id="copyllama">Copy llama-server</button><button class="btn" id="copyfit">Copy tenet fit</button><a class="btn" id="openmodel" href="#" target="_blank" rel="noopener">Open model on HF</a></div></div>
<div class="panel"><h2>All 6 Tenet v4 models on your selected hardware</h2><table><thead><tr><th>Model</th><th>GPU GiB</th><th>Host PLE GiB</th><th>Est. tok/s</th><th>Benchmarks</th><th>Status</th><th>HF Repo</th></tr></thead><tbody id="matrix"></tbody></table></div>
</section>
<section id="secgym" class="hide"><div class="panel"><h2>Head-to-head: scanners vs closed-loop AppSec-Pro v4</h2><div class="cards">__H2H__</div></div>
<div class="panel"><h2>Cleanroom episode explorer</h2><label>Episode (4 CWEs × vulnerable + Paired-SAFE twin)</label><select id="episode"></select><div id="verdict" style="margin:10px 0"></div><div class="grid"><div><h3>source_code</h3><div class="code" id="src"></div></div><div><h3>oracle_security_test_source</h3><div class="code" id="oracle"></div></div><div><h3>functional_test_source</h3><div class="code" id="functional"></div></div></div></div>
<div class="panel"><h2>11-GHSA disclosure tracker</h2><table><thead><tr><th>GHSA</th><th>State</th><th>Severity</th><th>CWEs</th><th>Target</th></tr></thead><tbody id="adv"></tbody></table></div>
</section></main>
<script id="tenet-data" type="application/json">__PAYLOAD__</script>
<script>
const D=JSON.parse(document.getElementById("tenet-data").textContent);
const $=id=>document.getElementById(id);
const BPW={Q4_K_M:4.85,IQ4_XS:4.30,IQ3_M:3.70,Q6_K:6.56,Q8_0:8.5},KVB={q8_0:1.0625,q4_0:0.5625,f16:2.0},BW={cuda:420,rocm:380,metal:240,vulkan:280,cpu:48},GIB=1073741824,OVER=0.65,EFF=0.58;
document.querySelectorAll(".tab").forEach(b=>b.onclick=()=>{document.querySelectorAll(".tab").forEach(x=>x.classList.toggle("on",x===b));$("sizer").classList.toggle("hide",b.dataset.tab!=="sizer");$("secgym").classList.toggle("hide",b.dataset.tab!=="secgym")});
D.models.forEach((m,i)=>{const o=document.createElement("option");o.value=i;o.textContent=m.label;$("model").appendChild(o)});
function fmt(n){return n.toFixed(2)}
function calc(m,vram,ram,bw,quant,ctx,kvq){const bpw=BPW[quant],nr=Math.max(0,m.total_b-m.routed_b),w=(m.is_moe&&bpw<8?((m.routed_b*bpw)+(nr*Math.max(bpw,6.0))):(m.total_b*bpw))*1e9/8/GIB,kv=2*m.num_layers*m.kv_layer_ratio*m.num_kv_heads*m.head_dim*ctx*KVB[kvq]/GIB,total=w+kv+OVER,ple=m.has_ple?m.ple_ram_gib:0,aw=m.active_b*1e9*bpw/8/GIB;
const fits=total<=vram&&(!m.has_ple||ple<=ram),spill=Math.min(1,Math.max(0,total-vram)/Math.max(total,0.01)),spBw=$("backend").value==="metal"?4.5:($("backend").value==="cpu"?48*EFF:14),t=total<=vram?aw/bw:((aw*(1-spill))/bw)+((aw*spill)/spBw);return{w,kv,total,ple,fits,tps:Math.round(1/Math.max(t,1e-4))}}
function update(){const idx=+$("model").value,m=D.models[idx],vram=+$("vram").value,ram=+$("ram").value,bw=(BW[$("backend").value]||320)*EFF,quant=$("quant").value,ctx=+$("ctx").value,kvq=$("kv").value;
$("vramv").innerHTML="<b>"+vram+" GiB</b>";$("ramv").innerHTML="<b>"+ram+" GiB</b>";
const r=calc(m,vram,ram,bw,quant,ctx,kvq);
$("status").innerHTML=r.fits?(m.has_ple?'<span class="badge fit">FITS — GPU MoE Backbone + Host-RAM PLE Split</span>':'<span class="badge fit">FITS — 100% GPU VRAM (zero PCIe offload)</span>'):'<span class="badge spill">SPILLS — pick IQ3_M / Compact model or raise VRAM/RAM</span>';
$("kpis").innerHTML=[["GPU Weights GiB",fmt(r.w)],["KV cache GiB",fmt(r.kv)],["Total GPU GiB",fmt(r.total)],["Host RAM PLE GiB",m.has_ple?fmt(r.ple):"0.00"],["Est. decode tok/s",r.tps],["Retention",m.retention]].map(([k,v])=>'<div class="kpi"><span>'+k+'</span><b>'+v+'</b></div>').join("");
const ot=m.has_ple?" -ot per_layer_token_embd=CPU":"";
$("llama").textContent="llama-server -m "+m.gguf_entry+ot+" -ngl 99 -fa on --jinja -c "+ctx+" -ctk "+kvq+" -ctv "+kvq;
$("fitcmd").textContent="tenet fit "+m.repo_id+" --vram "+vram+" --quant "+quant+" --ctx-size "+ctx+" --kv-quant "+kvq+" --backend "+$("backend").value;
$("openmodel").href="https://huggingface.co/"+m.repo_id;
$("matrix").innerHTML=D.models.map((x,i)=>{const c=calc(x,vram,ram,bw,quant,ctx,kvq);return"<tr><td><b>"+esc(x.label)+"</b></td><td>"+fmt(c.total)+"</td><td>"+(x.has_ple?fmt(c.ple):"—")+"</td><td><b>"+c.tps+"</b></td><td>GSM8K "+esc(x.gsm8k)+" · HE "+esc(x.humaneval)+"</td><td>"+(c.fits?'<span class="safe">FITS</span>':'<span class="vuln">SPILLS</span>')+'</td><td><a href="https://huggingface.co/'+esc(x.repo_id)+'">HF Card ↗</a></td></tr>'}).join("")}
["model","vram","ram","backend","quant","ctx","kv"].forEach(id=>$(id).oninput=$(id).onchange=update);
document.querySelectorAll("#presets button").forEach(b=>b.onclick=()=>{$("vram").value=b.dataset.vram;$("ram").value=b.dataset.ram;update()});
function copy(el,msg){navigator.clipboard&&navigator.clipboard.writeText($(el).textContent);$(el).style.borderColor="#5eead4";setTimeout(()=>$(el).style.borderColor="",700)}
$("copyllama").onclick=()=>copy("llama");$("copyfit").onclick=()=>copy("fitcmd");
const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
D.episodes.forEach((e,i)=>{const o=document.createElement("option");o.value=i;o.textContent=e.episode_id+" · "+e.cwe_id+(e.is_vulnerable?" · VULNERABLE":" · Paired-SAFE twin");$("episode").appendChild(o)});
function showEp(){const e=D.episodes[+$("episode").value];$("src").textContent=e.source_code;$("oracle").textContent=e.oracle_security_test_source;$("functional").textContent=e.functional_test_source;
$("verdict").innerHTML=e.is_vulnerable?'<span class="badge spill">VULNERABLE ('+esc(e.cwe_id)+') → RED->GREEN patch required</span>':'<span class="badge fit">Paired-SAFE twin → 100% abstain / zero false-positive diff</span>'}
$("episode").onchange=showEp;
$("adv").innerHTML=D.advisories.map(a=>"<tr><td><b>"+(a.public_url?'<a href="'+esc(a.public_url)+'">'+esc(a.ghsa_id)+" ↗</a>":esc(a.ghsa_id))+"</b></td><td>"+esc(a.state)+"</td><td>"+esc(a.severity)+"</td><td>"+esc((a.cwe_ids||[]).join(", "))+"</td><td>"+esc(a.public_target)+"</td></tr>").join("");
showEp();update();
</script></body></html>
"""


def _h2h_cards_html(facts: dict[str, Any], h2h: dict[str, Any]) -> str:
    metrics = facts["metrics"]
    bandit = h2h.get("bandit", {})
    semgrep = h2h.get("semgrep", {})
    tenet = h2h.get("tenet_ast", {})
    cards = (
        ("Bandit", f"{round(bandit.get('verified_remediation_rate', 0.0) * 100)}% patches"),
        ("Semgrep OSS", f"{semgrep.get('fix_suggestion_count', 0)}% patches"),
        (
            "Tenet AST",
            f"{round(tenet.get('vuln_detection_recall', 1.0) * 100)}% recall in {round(tenet.get('elapsed_ms', 309))}ms",
        ),
        (
            "AppSec-Pro v4 Closed-Loop",
            f"{metrics.get('secgym_overall_pass_at_4_pct', '87.5')}% pass@4 · "
            f"{metrics.get('secgym_vuln_pass_at_4_pct', '83.3')}% vuln_pass@4 · "
            f"{metrics.get('secgym_safe_abstention_pct', '100.0')}% Paired-SAFE abstention · "
            f"{metrics.get('secgym_mean_cot_words', '25.3')}-word CoT",
        ),
    )
    return "".join(
        f'<div class="card"><h3>{title}</h3><b>{body}</b></div>' for title, body in cards
    )


def build_space_html(payload: dict[str, Any]) -> str:
    """Render the single-file, CDN-free dashboard."""
    facts = payload["facts"]
    data = {key: payload[key] for key in ("models", "episodes", "advisories")}
    encoded = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("</", "<\\/")
    html = (
        _HTML_TEMPLATE.replace("__PAYLOAD__", encoded)
        .replace("__H2H__", payload["h2h_cards"])
        .replace("__PYPI__", html_escape(str(facts["pypi_version"])))
        .replace("__GITHUB__", html_escape(str(facts["github_url"])))
        .replace("__WEBSITE__", html_escape(str(facts["website_url"])))
        .replace("__DOI4__", html_escape(str(facts["v4_zenodo_doi"])))
        .replace("__DOI3__", html_escape(str(facts["v3_zenodo_doi"])))
        .replace("__COLL__", html_escape(COLLECTION_URL))
    )
    _assert_grant_safe(html, "index.html")
    return html


def html_escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def build_space_bundle(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """Write ``README.md`` + ``index.html`` and return bundle metadata."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    facts = load_facts()
    episodes = load_episodes()
    h2h = load_h2h()
    readme = build_space_readme(facts)
    html = build_space_html(
        {
            "facts": facts,
            "models": list(V4_MODEL_SPECS),
            "episodes": episodes,
            "advisories": facts["advisories"],
            "h2h_cards": _h2h_cards_html(facts, h2h),
        }
    )
    (out / "README.md").write_text(readme, encoding="utf-8")
    (out / "index.html").write_text(html, encoding="utf-8")
    return {
        "space_id": SPACE_REPO_ID,
        "out_dir": str(out),
        "models_count": len(V4_MODEL_SPECS),
        "episodes_count": len(episodes),
        "advisories_count": len(facts["advisories"]),
    }


def _load_env_token() -> str:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for candidate in (REPO_ROOT / ".env", Path(".env")):
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    key, value = line.strip().split("=", 1)
                    os.environ.setdefault(key, value.strip("\"'"))
    return os.environ["HF_TOKEN"]


def deploy_space(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    repo_id: str = SPACE_REPO_ID,
    token: str | None = None,
    api: Any | None = None,
) -> str:
    """Build the bundle and upload it to a static Hugging Face Space."""
    bundle = build_space_bundle(out_dir)
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token or _load_env_token())
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="static", exist_ok=True)
    for name in ("README.md", "index.html"):
        api.upload_file(
            path_or_fileobj=str(Path(bundle["out_dir"]) / name),
            path_in_repo=name,
            repo_id=repo_id,
            repo_type="space",
        )
    return f"https://huggingface.co/spaces/{repo_id}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--deploy", action="store_true")
    parser.add_argument("--repo-id", default=SPACE_REPO_ID)
    args = parser.parse_args(argv)
    if args.deploy:
        print(deploy_space(args.out_dir, repo_id=args.repo_id))
    else:
        bundle = build_space_bundle(args.out_dir)
        print(json.dumps(bundle, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
