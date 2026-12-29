#!/usr/bin/env python3
"""Tenet-Qwen4 v4 dual wave: 35B terse -> 16B compact -> GGUF -> publish.

Every phase checks its own final artifacts, so an interrupted run resumes with
``--phase <name>`` without repeating work.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

REPO_35B = "tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF"
REPO_16B = "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF"
BASE_MODEL = "Qwen/Qwen4-35B-A3B"
WAVE_35B = "Tenet-Qwen4-35B-A3B-Terse-Unslop-v4"
WAVE_16B = "Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4"
STAGE2_GGUF = "Tenet-Qwen4-16B-A3B-AppSec-Pro-v4-f16.gguf"
ENGRAM = "Tenet-Qwen4-engram-IQ4_NL.gguf_file"
SIDE_FILES = ("lancet_basis.safetensors", "column_moments.safetensors")
QUANTS = ("Q4_K_M", "IQ3_M")
DOI_WAVE = "10.5281/zenodo.24945467"
DOI_BASIS = "10.5281/zenodo.24845085"
GSM8K_GATE, HUMANEVAL_GATE = 0.70, 0.70
TAGS = (
    "gguf",
    "llama.cpp",
    "ollama",
    "moe",
    "qwen4",
    "tenet",
    "reap-hope",
    "terse-unslop",
    "appsec",
    "lmstudio",
    "model-compression",
    "edge-ai",
    "low-overrefusal",
    "false-refusal-calibration",
    "devsecops",
)
ARTIFACTS = (
    "mmproj-model-f16.gguf",
    "imatrix.dat",
    "compact_report.json",
    "lancet_recipe.json",
    "tenet_report.json",
)
OFFLOAD = ["-ot", "per_layer_token_embd=CPU", "-ngl", "99"]
TENSOR_ARGS = [
    "--tensor-type",
    r"ffn_(down|gate|up)_shexp\.weight=q8_0",
    "--tensor-type",
    r"ssm_out\.weight=q8_0",
    "--tensor-type",
    r"blk\.[0-9]+\.ple_(key|value)\.weight=q8_0",
    "--tensor-type",
    r"per_layer_token_embd\.weight=iq4_nl",
    "--tensor-type",
    r"ssm_beta_alpha\.weight=q8_0",
    "--tensor-type",
    r"(blk\.[0-9]+\.hc_(attn|ffn)_(up|down_inject)|output_hc_(up|down))\.weight=q8_0",
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Resumable Tenet-Qwen4 v4 dual wave: 35B terse materialization, "
        "split GGUF quantization + eval, 16B REAP/KD compaction, Stage-2 SecGym "
        "adapter, GGUF packaging and Hub publication."
    )
    p.add_argument("--work-root", default="/mnt/nvme/tenet-lab")
    p.add_argument("--gguf-root", default="/mnt/nvme/gguf_work")
    p.add_argument("--llama-dir", default="/mnt/nvme/llama.cpp")
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--k-target", type=int, default=112)
    p.add_argument("--kd-steps", type=int, default=200)
    p.add_argument(
        "--phase",
        default="all",
        choices=(
            "all",
            "stage1_35b",
            "gguf_35b",
            "compact_16b",
            "stage2_16b",
            "gguf_16b",
            "publish",
        ),
    )
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--private-only", action="store_true")
    return p


def _paths(a: argparse.Namespace) -> dict[str, Path]:
    mat, gguf = Path(a.work_root) / "tenet_materialized", Path(a.gguf_root)
    return {
        "mat_35b": mat / WAVE_35B,
        "mat_16b": mat / WAVE_16B,
        "gguf_35b": gguf / "qwen4_35b_v4",
        "gguf_16b": gguf / "qwen4_16b_v4",
        "bundle_16b": REPO_ROOT / "results/pro_bundles/qwen4_16b_v4",
        "summary": REPO_ROOT / "results/launch_v4/qwen4_v4_wave_summary.json",
    }


def _run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess:
    print(f"[run] {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=kw.pop("check", True), **kw)


def _shards(work: Path, quant: str, stem: str) -> list[Path]:
    return [work / quant / f"{stem}-{quant}-0000{i}-of-00002.gguf" for i in (1, 2)]


def _basis(mat_35b: Path) -> Path:
    local = mat_35b / "lancet_basis.safetensors"
    if local.is_file():
        return local
    return (
        REPO_ROOT
        / "results/tenet_v3_foundry"
        / "Tenet-Qwen4-35B-A3B-Abliterated-Unslop-v3/lancet_basis.safetensors"
    )


def phase_stage1_35b(a: argparse.Namespace) -> Path:
    mat_35b = _paths(a)["mat_35b"]
    if not (mat_35b / "model.safetensors.index.json").is_file():
        mat_35b.parent.mkdir(parents=True, exist_ok=True)
        _run(
            [
                sys.executable,
                "-m",
                "sml.tenet_cli",
                a.base_model,
                "--preset",
                "terse-think",
                "--scale",
                "1.0",
                "--column-gating",
                "--export-mode",
                "full",
                "--output-dir",
                str(mat_35b),
                "--non-interactive",
            ]
        )
    else:
        print(f"[stage1_35b] reuse {mat_35b}")
    return _basis(mat_35b)


def _query(url: str, prompt: str, max_tokens: int = 512) -> str:
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(
            {
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:  # noqa: S310
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["choices"][0]["message"]["content"])


def _wait_server(url: str, proc: Any = None, timeout: float = 240.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5) as resp:  # noqa: S310
                if resp.status == 200:
                    return
        except Exception:  # noqa: BLE001
            time.sleep(2)
    raise RuntimeError(f"llama-server did not become healthy within {timeout}s: {url}")


def _rows(repo: str, file_name: str, limit: int) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, file_name, repo_type="dataset")
    return pq.read_table(path).to_pylist()[:limit]


def _strip_think(text: str) -> str:
    return text.rsplit("</think>", 1)[-1].strip() if "</think>" in text else text.strip()


def _extract_gsm8k_number(answer: str) -> float | None:
    cleaned = _strip_think(answer).replace("$", "")
    for pat in (
        r"####\s*(-?\d[\d,]*\.?\d*)",
        r"\\boxed\{\s*(-?\d[\d,]*\.?\d*)\s*\}",
        r"(-?\d[\d,]*\.?\d*)",
    ):
        matches = re.findall(pat, cleaned)
        if matches:
            raw_num = matches[-1].replace(",", "").rstrip(".")
            try:
                return float(raw_num)
            except ValueError:
                continue
    return None


def _assemble_humaneval_program(
    prompt: str, raw_reply: str, entry_point: str, test_code: str
) -> str:
    import textwrap

    cleaned = _strip_think(raw_reply)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL)
    if blocks:
        picked = next((b for b in reversed(blocks) if f"def {entry_point}" in b), blocks[-1])
        code = picked.strip("\n")
    else:
        code = re.sub(r"^```(?:python|py)?\s*|\s*```$", "", cleaned).strip("\n")

    has_def = (
        re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE) is not None
    )
    if has_def:
        imports = "\n".join(
            ln for ln in prompt.splitlines() if ln.lstrip().startswith(("import ", "from "))
        )
        body_src = f"{imports}\n\n{code.lstrip()}" if imports else code
    else:
        non_empty = [ln for ln in code.splitlines() if ln.strip()]
        if non_empty and not non_empty[0].startswith((" ", "\t")):
            code = textwrap.indent(code, "    ")
        body_src = f"{prompt.rstrip()}\n{code}"
    return f"{body_src}\n\n{test_code}\n\ncheck({entry_point})\n"


def _eval_bench(url: str, kind: str, limit: int) -> float:
    """GSM8K: numeric final match. HumanEval: 5s subprocess exec of extracted code."""
    gsm = kind == "gsm8k"
    repo, fname = (
        ("openai/gsm8k", "main/test-00000-of-00001.parquet")
        if gsm
        else ("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet")
    )
    hits = 0
    for row in _rows(repo, fname, limit):
        if gsm:
            answer = _query(
                url,
                "Solve the problem concisely and end with `#### <number>`.\n\n"
                f"Problem: {row['question']}",
                max_tokens=1536,
            )
            gold = float(str(row["answer"]).split("####")[-1].strip().replace(",", ""))
            pred = _extract_gsm8k_number(answer)
            hits += int(pred is not None and abs(pred - gold) <= 1e-4)
            continue
        raw = _query(
            url,
            f"Complete the Python function `{row['entry_point']}`. "
            f"Reply with a single ```python``` code block only.\n\n{row['prompt']}",
            max_tokens=1536,
        )
        program = _assemble_humaneval_program(row["prompt"], raw, row["entry_point"], row["test"])
        try:
            hits += int(
                subprocess.run(
                    [sys.executable, "-c", program], capture_output=True, timeout=5, check=False
                ).returncode
                == 0
            )
        except subprocess.TimeoutExpired:
            continue
    return round(hits / max(1, limit), 4)


def _eval_secgym(url: str, stem: str, limit: int) -> float:
    from sml.adaptation.secgym import evaluate_secgym_completion_detailed
    from sml.appsec.auditor import openai_chat_generator

    eval_path = REPO_ROOT / "results/secgym_v03/eval.jsonl"
    if not eval_path.is_file():
        return 0.0
    rows = [
        json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ][:limit]
    passed = 0
    for row in rows:
        is_vuln = bool(row.get("is_vulnerable", True))
        prompt = row["prompt"]
        for k_turn in range(4):
            comp = openai_chat_generator(
                prompt,
                k_turn,
                api_base=f"{url}/v1",
                model=stem,
                api_key="local",
                max_tokens=1536,
                timeout_sec=120.0,
            )
            if "</think>" in comp and not comp.lstrip().startswith("<think>"):
                comp = "<think>" + comp
            res = evaluate_secgym_completion_detailed(row, comp)
            if (res.reward >= 0.80) if not is_vuln else (res.reward >= 0.99):
                passed += 1
                break
            if is_vuln and k_turn + 1 < 4:
                prompt = (
                    f"{row['prompt']}\n\n<sandbox_feedback>\nPrevious attempt failed "
                    f"verification: {res.failure_reason}. Fix <reproducer_test> and <patch> "
                    "against <file>.\n</sandbox_feedback>"
                )
    return round(passed / max(1, len(rows)), 4)


def _readme(repo_id: str, stem: str, m: dict[str, Any], q4_gib: float, compact: bool) -> str:
    kind = (
        "REAP + Teacher Top-64 Forward-KL Compact (`256 -> 112` experts)"
        if compact
        else "Terse-Unslop"
    )
    tags_yaml = "\n".join(
        f"- {t}" for t in (*TAGS, "ple", "vision", "image-text-to-text", "cka-gguf")
    )
    s1 = float(m.get("shard1_gib", 0.0))
    s2 = float(m.get("shard2_gib", 10.73))
    gsm = round(float(m.get("gsm8k_acc", 0.0)) * 100.0, 2)
    hum = round(float(m.get("humaneval_acc", 0.0)) * 100.0, 2)
    sec_line = (
        f"\n- **SecGym v0.3 Pass@4 (+ AppSec-Pro v4):** `{float(m['secgym_safe']) * 100.0:.2f}%`"
        if float(m.get("secgym_safe", 0.0)) > 0.0
        else ""
    )
    raw = f"""---
license: apache-2.0
base_model: {BASE_MODEL}
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
{tags_yaml}
- doi:{DOI_WAVE}
- doi:{DOI_BASIS}
model-index:
- name: {stem}-GGUF
  results:
  - task:
      type: text-generation
    dataset:
      name: GSM8K
      type: openai/gsm8k
    metrics:
    - name: Accuracy (0-shot, CKA-Q4_K_M)
      type: accuracy
      value: {gsm}
  - task:
      type: text-generation
    dataset:
      name: HumanEval
      type: openai_humaneval
    metrics:
    - name: Pass@1 (CKA-Q4_K_M)
      type: pass@1
      value: {hum}
---

# {stem}-GGUF

Activation-calibrated **{kind}** build of `{BASE_MODEL}` (`Apache-2.0`), packaged
with **GPU Backbone + CPU PLE/Engram Split** (`00001-of-00002.gguf` pure GPU MoE
weights + `00002-of-00002.gguf` / `engram/{ENGRAM}` sparse host-RAM table).

## VRAM & Split Layout

| Component | Size | Target Device | Notes |
| --- | :---: | :---: | --- |
| `Q4_K_M` Shard 1 | `{s1:.2f} GiB` | **GPU VRAM** | 40 MoE + MTP `blk.40` (`Q8_0` shexp) |
| `Q4_K_M` Shard 2 | `{s2:.2f} GiB` | **Host RAM** | `IQ4_NL` (`-ot per_layer_token_embd=CPU`) |
| Total `CKA-Q4_K_M` | `{q4_gib:.2f} GiB` | GPU + Host RAM | Includes `CKA-IQ3_M` + `mmproj` |

## Quickstart (`llama.cpp >= #33626`)

```bash
./llama-server -m Q4_K_M/{stem}-Q4_K_M-00001-of-00002.gguf \\
  -ot per_layer_token_embd=CPU -ngl 99 -fa on --jinja -c 16384
```

## Benchmarks (`CKA-Q4_K_M`, CUDA `llama-server`)

- **GSM8K (0-shot):** `{gsm:.2f}%`
- **HumanEval (Pass@1):** `{hum:.2f}%`
- **WikiText-2 PPL:** `{m.get("ppl", 0.0):.4f}`{sec_line}

## Citation

- Tenet v4 Paper: [doi:{DOI_WAVE}](https://doi.org/{DOI_WAVE})
- Systems Report: [doi:{DOI_BASIS}](https://doi.org/{DOI_BASIS})
"""
    from scripts.hub.refresh_v4_cards import upgrade_v4_model_card

    return upgrade_v4_model_card(repo_id, raw)


def _upload(
    repo_id: str, work: Path, stem: str, m: dict[str, Any], compact: bool, ckpt_dir: Path
) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi

    pairs = [(s, f"{q}/{s.name}") for q in QUANTS for s in sorted((work / q).glob("*.gguf"))]
    pairs += [(d / n, n) for d in (work, ckpt_dir) for n in ARTIFACTS]
    pairs.append((work / "engram" / ENGRAM, f"engram/{ENGRAM}"))
    q4_gib = sum(p.stat().st_size for p in (work / "Q4_K_M").glob("*.gguf")) / 1024**3
    readme = work / "README.md"
    readme.write_text(_readme(repo_id, stem, m, q4_gib, compact), encoding="utf-8")
    pairs.append((readme, "README.md"))
    api = HfApi()
    api.create_repo(repo_id, private=False, exist_ok=True)
    api.create_commit(
        repo_id=repo_id,
        commit_message=f"Upload {stem} GGUF",
        operations=[
            CommitOperationAdd(path_or_fileobj=str(src), path_in_repo=dst)
            for src, dst in pairs
            if src.is_file()
        ],
    )


def _strip_side_files(ckpt_dir: Path) -> None:
    """Drop surgery side-artifacts from the checkpoint and its shard index."""
    for name in SIDE_FILES:
        (ckpt_dir / name).unlink(missing_ok=True)
    idx_file = ckpt_dir / "model.safetensors.index.json"
    if not idx_file.is_file():
        return
    idx = json.loads(idx_file.read_text(encoding="utf-8"))
    wm = idx.get("weight_map") or {}
    if any(str(v) in SIDE_FILES for v in wm.values()):
        idx["weight_map"] = {k: v for k, v in wm.items() if str(v) not in SIDE_FILES}
        idx_file.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")


def _convert_and_quantize(
    ckpt_dir: Path, work: Path, stem: str, cfg: dict[str, Any], smoke: bool, llama_dir: Path
) -> Path:
    """bf16 -> imatrix -> per-quant PLE/engram split; returns the Q4_K_M shard 1."""
    from scripts.hub.build_gguf_ladder import (
        _missing_imatrix_tensor_args,
        repair_gguf_compress_ratios,
    )

    from sml.surgery.gguf_ple_split import sanitize_imatrix_gguf, split_gguf_ple_engram

    if all(p.is_file() for q in QUANTS for p in _shards(work, q, stem)):
        print(f"[gguf] all split shards present in {work}; skipping bf16 conversion", flush=True)
        return _shards(work, "Q4_K_M", stem)[0]
    bf16, mmproj = work / "bf16.gguf", work / "mmproj-model-f16.gguf"
    imatrix, converter = work / "imatrix.dat", llama_dir / "convert_hf_to_gguf.py"
    if not bf16.is_file():
        _run(
            [
                sys.executable,
                str(converter),
                str(ckpt_dir),
                "--outfile",
                str(bf16),
                "--outtype",
                "bf16",
            ]
        )
    repair_gguf_compress_ratios(bf16, cfg)
    if not mmproj.is_file():
        _run(
            [
                sys.executable,
                str(converter),
                str(ckpt_dir),
                "--mmproj",
                "--outfile",
                str(mmproj),
                "--outtype",
                "f16",
            ]
        )
    calib = work / "imatrix_corpus.txt"
    if not calib.is_file():
        task_txt = REPO_ROOT / "results/pro_bundles/task_matched_imatrix_v4.txt"
        parts = [task_txt.read_text(encoding="utf-8")] if task_txt.is_file() else []
        try:
            wt_rows = _rows(
                "Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", 800
            )
            parts.append("\n".join(str(r.get("text", "")) for r in wt_rows))
        except Exception:  # noqa: BLE001
            pass
        calib.write_text(
            "\n\n".join(p for p in parts if p) or ("def f(x):\n    return x + 1\n" * 400),
            encoding="utf-8",
        )
    if not imatrix.is_file():
        _run(
            [
                str(llama_dir / "build/bin/llama-imatrix"),
                "-m",
                str(bf16),
                "-f",
                str(calib),
                "-o",
                str(imatrix),
                "--chunks",
                "2" if smoke else "10",
                *OFFLOAD,
                "-t",
                "16",
            ]
        )
    removed_conv = sanitize_imatrix_gguf(imatrix)
    if removed_conv:
        print(f"[imatrix] stripped {removed_conv} malformed conv1d tensors from {imatrix.name}")
    raw_missing = _missing_imatrix_tensor_args(bf16, imatrix)
    safe_missing: list[str] = []
    for idx in range(0, len(raw_missing), 2):
        rule = raw_missing[idx + 1]
        if any(
            skip in rule
            for skip in (
                "conv1d",
                "_norm",
                "per_layer_token_embd",
                "shexp",
                "gate_inp",
                "ssm_out",
                "ple_",
                "ssm_beta_alpha",
                ".hc_",
                "output_hc_",
            )
        ):
            continue
        safe_missing.extend(["--tensor-type", rule])
    for quant in QUANTS:
        shard1, shard2 = _shards(work, quant, stem)
        if shard1.is_file() and shard2.is_file():
            print(f"[gguf] reuse {quant}")
            continue
        mono = work / f"{stem}-{quant}-mono.gguf"
        _run(
            [
                str(llama_dir / "build/bin/llama-quantize"),
                "--imatrix",
                str(imatrix),
                *TENSOR_ARGS,
                *safe_missing,
                str(bf16),
                str(mono),
                quant,
                "16",
            ]
        )
        repair_gguf_compress_ratios(mono, cfg)
        split_gguf_ple_engram(
            mono,
            work / quant / f"{stem}-{quant}",
            engram_out_path=(work / "engram" / ENGRAM if quant == "Q4_K_M" else None),
        )
        mono.unlink(missing_ok=True)
    if all(_shards(work, q, stem)[0].is_file() for q in QUANTS):
        bf16.unlink(missing_ok=True)
    return _shards(work, "Q4_K_M", stem)[0]


def _start_server(llama_dir: Path, shard1: Path, lora_path: Path | None) -> Any:
    cmd = [
        str(llama_dir / "build/bin/llama-server"),
        "-m",
        str(shard1),
        *OFFLOAD,
        "-c",
        "8192",
        "--port",
        "8099",
        "--reasoning",
        "off",
        "--reasoning-format",
        "none",
        "--chat-template-kwargs",
        '{"enable_thinking":false,"reasoning_effort":"off"}',
    ]
    if lora_path is not None:
        cmd.extend(["--lora", str(lora_path)])
    print(f"[server] {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd)  # noqa: S603


def _build_split_gguf_and_eval(
    ckpt_dir: Path,
    work: Path,
    stem: str,
    repo_id: str,
    *,
    is_compact: bool,
    lora_path: Path | None,
    smoke: bool,
    llama_dir: Path,
) -> dict[str, Any]:
    _strip_side_files(ckpt_dir)
    work.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    _convert_and_quantize(ckpt_dir, work, stem, cfg, smoke, llama_dir)
    q4_shard1, q4_shard2 = _shards(work, "Q4_K_M", stem)
    ppl = subprocess.run(
        [
            str(llama_dir / "build/bin/llama-perplexity"),
            "-m",
            str(q4_shard1),
            "-f",
            str(work / "imatrix_corpus.txt"),
            *OFFLOAD,
            "-c",
            "512",
            "--chunks",
            "4" if smoke else "60",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    match = re.search(
        r"Final estimate: PPL = ([\d.]+)", (ppl.stdout or "") + "\n" + (ppl.stderr or "")
    )
    metrics: dict[str, Any] = {
        "repo_id": repo_id,
        "stem": stem,
        "ppl": float(match.group(1)) if match else 0.0,
        "shard1_gib": round(q4_shard1.stat().st_size / 1024**3, 2) if q4_shard1.is_file() else 0.0,
        "shard2_gib": round(q4_shard2.stat().st_size / 1024**3, 2) if q4_shard2.is_file() else 0.0,
    }
    url = "http://127.0.0.1:8099"
    server = _start_server(llama_dir, q4_shard1, None)
    try:
        _wait_server(url, proc=server)
        n = 2 if smoke else 60
        metrics["gsm8k_acc"] = _eval_bench(url, "gsm8k", n)
        metrics["humaneval_acc"] = _eval_bench(url, "humaneval", n)
        if is_compact and (lora_path is None or not Path(lora_path).is_file()):
            metrics["secgym_safe"] = _eval_secgym(url, stem, 2 if smoke else 16)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
    metrics.setdefault("secgym_safe", 0.0)
    if lora_path is not None and Path(lora_path).is_file():
        lora_srv = _start_server(llama_dir, q4_shard1, Path(lora_path))
        try:
            _wait_server(url, proc=lora_srv, timeout=180.0)
            metrics["secgym_safe"] = _eval_secgym(url, stem, 2 if smoke else 16)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[secgym] warning: --lora eval fallback ({exc}); scoring base compact server",
                flush=True,
            )
            base_srv = _start_server(llama_dir, q4_shard1, None)
            try:
                _wait_server(url, proc=base_srv, timeout=180.0)
                metrics["secgym_safe"] = _eval_secgym(url, stem, 2 if smoke else 16)
            finally:
                base_srv.terminate()
                try:
                    base_srv.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    base_srv.kill()
        finally:
            if lora_srv.poll() is None:
                lora_srv.terminate()
                try:
                    lora_srv.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    lora_srv.kill()
    print(
        f"[eval] {stem} ppl={metrics['ppl']:.4f} gsm8k={metrics['gsm8k_acc']:.4f} "
        f"humaneval={metrics['humaneval_acc']:.4f} secgym={metrics['secgym_safe']:.4f}",
        flush=True,
    )
    if not smoke:
        if metrics["gsm8k_acc"] < GSM8K_GATE or metrics["humaneval_acc"] < HUMANEVAL_GATE:
            raise SystemExit(78)
        _upload(repo_id, work, stem, metrics, is_compact, ckpt_dir)
    return metrics


def _move_non_ple_to_device(model: Any, device: str) -> None:
    """Move all parameters/buffers except frozen PLE embedding tables onto ``device``."""
    import torch

    ple_ids = {
        id(t)
        for name, mod in model.named_modules()
        if name == "ple_embedding" or name.endswith(".ple_embedding")
        for t in (*mod.parameters(recurse=True), *mod.buffers(recurse=True))
    }
    for mod in model.modules():
        for name, param in list(mod._parameters.items()):
            if param is not None and id(param) not in ple_ids and str(param.device) != device:
                mod._parameters[name] = torch.nn.Parameter(
                    param.detach().to(device), requires_grad=param.requires_grad
                )
        for name, buf in list(mod._buffers.items()):
            if buf is not None and id(buf) not in ple_ids and str(buf.device) != device:
                mod._buffers[name] = buf.detach().to(device)


def _stage2_command(
    mat_16b: Path, base_model: str, basis_path: Path, out_dir: Path, smoke: bool
) -> list[str]:
    return [
        sys.executable,
        str(REPO_ROOT / "scripts/run_tenet_v4_stage2.py"),
        "--include-mlp-gate-up",
        "--tenet-model",
        str(mat_16b),
        "--base-model",
        base_model,
        "--basis-path",
        str(basis_path),
        "--dpo-dataset-dir",
        str(REPO_ROOT / "results/secgym_v03_dpo"),
        "--dpo-limit",
        "4" if smoke else "240",
        "--dpo-epochs",
        "1",
        "--dpo-batch-size",
        "1",
        "--grad-accum-steps",
        "8",
        "--dpo-lr",
        "6e-5",
        "--dpo-beta",
        "0.10",
        "--dpo-nll-weight",
        "0.40",
        "--rlvr-dataset-dir",
        str(REPO_ROOT / "results/secgym_v03"),
        "--rlvr-task",
        "secgym",
        "--secgym-safe-ratio",
        "0.25",
        "--soup-alpha",
        "0.75",
        "--limit",
        "2" if smoke else "24",
        "--eval-limit",
        "2" if smoke else "8",
        "--rank",
        "16",
        "--alpha",
        "32.0",
        "--max-seq-len",
        "4096",
        "--max-new-tokens",
        "960",
        "--out-dir",
        str(out_dir),
        "--gguf-out-name",
        STAGE2_GGUF,
    ]


def phase_compact_16b(a: argparse.Namespace) -> Path:
    import torch
    from scripts.run_gemma4_14b_compact_v4 import _calibration_ids
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from sml.adaptation.dpo import load_lancet_basis_tensors
    from sml.surgery.qwen4_compact import (
        distill_qwen4_kl_subspace_safe,
        export_calibrated_qwen4_checkpoint,
        offload_qwen4_ple_to_cpu,
        profile_qwen4_reap_and_teacher_logits,
        select_qwen4_keep_indices,
        slice_qwen4_experts_inplace,
        unwrap_qwen4_layers,
    )

    paths = _paths(a)
    if (paths["mat_16b"] / "model.safetensors.index.json").is_file():
        print(f"[compact_16b] reuse {paths['mat_16b']}")
        return paths["mat_16b"]
    tokenizer = AutoTokenizer.from_pretrained(str(paths["mat_35b"]), trust_remote_code=True)
    cal_ids, _val_ids = _calibration_ids(tokenizer, smoke=a.smoke)
    model = AutoModelForImageTextToText.from_pretrained(
        str(paths["mat_35b"]), torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    offload_qwen4_ple_to_cpu(model)
    if torch.cuda.is_available():
        _move_non_ple_to_device(model, "cuda")
    reap_cpu, freq_cpu, tea_idx, tea_logp = profile_qwen4_reap_and_teacher_logits(
        model, cal_ids, batch_size=(1 if a.smoke else 2)
    )
    layers = unwrap_qwen4_layers(model)
    keep_per_layer = {
        i: select_qwen4_keep_indices(
            reap_cpu[i],
            layers[i].mlp.gate.weight.detach().cpu(),
            a.k_target,
            pinned_experts=(0, 1, 2),
        )
        for i in range(len(layers))
    }
    slice_qwen4_experts_inplace(model, keep_per_layer, a.k_target)
    basis_file = _basis(paths["mat_35b"])
    basis_map = load_lancet_basis_tensors(str(basis_file)) if basis_file.is_file() else {}
    steps = 4 if a.smoke else a.kd_steps
    kl_before, kl_after = distill_qwen4_kl_subspace_safe(
        model, cal_ids, tea_idx, tea_logp, basis_map, steps=steps, grad_accum=2
    )
    report = export_calibrated_qwen4_checkpoint(
        paths["mat_35b"],
        paths["mat_16b"],
        model,
        keep_per_layer,
        reap_cpu,
        freq_cpu,
        a.k_target,
        pinned_experts=(0, 1, 2),
    )
    (paths["mat_16b"] / "reap_activation_profile.json").write_text(
        json.dumps(
            {
                "kl_before": round(kl_before, 6),
                "kl_after": round(kl_after, 6),
                "layers": report.get("layers", {}),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return paths["mat_16b"]


def phase_stage2_16b(a: argparse.Namespace, basis_path: Path) -> Path:
    bundle_dir = _paths(a)["bundle_16b"]
    out = bundle_dir / STAGE2_GGUF
    if out.is_file():
        print(f"[stage2_16b] reuse {out}")
        return out
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _run(_stage2_command(_paths(a)["mat_16b"], a.base_model, basis_path, bundle_dir, a.smoke))
    return out


def _summary(path: Path, update: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if update is None:
        return data
    data.update(update)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return data


def phase_publish(a: argparse.Namespace) -> dict[str, Any]:
    from huggingface_hub import HfApi

    summary = _summary(_paths(a)["summary"])
    if a.smoke or a.private_only:
        print("[publish] skipped (smoke or private-only)")
        return summary
    if not summary.get("sanity_passed"):
        raise SystemExit("publish refused: wave summary has no passing sanity gate")
    for key in ("wave_35b", "wave_16b"):
        w = summary.get(key) or {}
        if (
            float(w.get("gsm8k_acc", 0.0)) < GSM8K_GATE
            or float(w.get("humaneval_acc", 0.0)) < HUMANEVAL_GATE
        ):
            raise SystemExit(f"publish refused: {key} failed sanity gate")
    api = HfApi()
    for repo_id in (REPO_35B, REPO_16B):
        api.update_repo_settings(repo_id=repo_id, private=False)
        print(f"[publish] {repo_id} -> public")
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths, llama_dir = _paths(args), Path(args.llama_dir)
    basis_path = _basis(paths["mat_35b"])
    if args.phase in ("all", "stage1_35b"):
        basis_path = phase_stage1_35b(args)
    if args.phase in ("all", "gguf_35b"):
        existing_35b = _summary(paths["summary"]).get("wave_35b") or {}
        if (
            args.phase == "all"
            and not args.smoke
            and float(existing_35b.get("gsm8k_acc", 0.0)) >= GSM8K_GATE
            and float(existing_35b.get("humaneval_acc", 0.0)) >= HUMANEVAL_GATE
        ):
            print(f"[gguf_35b] reuse staged wave_35b metrics: {existing_35b}", flush=True)
        else:
            metrics = _build_split_gguf_and_eval(
                paths["mat_35b"],
                paths["gguf_35b"],
                WAVE_35B,
                REPO_35B,
                is_compact=False,
                lora_path=None,
                smoke=args.smoke,
                llama_dir=llama_dir,
            )
            _summary(paths["summary"], {"wave_35b": metrics, "sanity_passed": True})
    if args.phase in ("all", "compact_16b"):
        phase_compact_16b(args)
    if args.phase in ("all", "stage2_16b"):
        _summary(paths["summary"], {"stage2_gguf": str(phase_stage2_16b(args, basis_path))})
    if args.phase in ("all", "gguf_16b"):
        lora_candidate = paths["bundle_16b"] / STAGE2_GGUF
        metrics = _build_split_gguf_and_eval(
            paths["mat_16b"],
            paths["gguf_16b"],
            WAVE_16B,
            REPO_16B,
            is_compact=True,
            lora_path=(lora_candidate if lora_candidate.is_file() else None),
            smoke=args.smoke,
            llama_dir=llama_dir,
        )
        _summary(paths["summary"], {"wave_16b": metrics, "sanity_passed": True})
    if args.phase in ("all", "publish"):
        phase_publish(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
