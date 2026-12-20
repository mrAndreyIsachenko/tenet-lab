# Tenet Lab (`tenet-lab`) — Zero-PyTorch GGUF X-Ray, Local LLM Weight Surgery & Sparse MoE Compaction CLI

**Zero-download GGUF header & `chat_template` X-ray with `<5 ms` in-place repair (`tenet inspect`), `llama.cpp` / `Ollama` VRAM & multi-slot flag planning (`tenet fit`, `tenet llama-args`), reproducible local weight surgery and `~4–35 MB` native `.gguf` LoRA export (`tenet_report.json`, `tenet.inspector.v1`), `~52%` Sparse MoE compaction plus `CKA-GGUF` / `MLX` / `FP8` export, and zero-torch dataset/code linting (`tenet lint`, `tenet audit`, `Apache-2.0`). Trim verbose `<think>` loops and sycophantic filler on Dense, Sparse MoE, and Looped MoE models (`3B`–`125B`) or export a `~4–35 MB` native `llama.cpp` `.gguf` LoRA in `~60s` while preserving task accuracy and safety boundaries.**

[![PyPI](https://img.shields.io/pypi/v/tenet-lab.svg)](https://pypi.org/project/tenet-lab/)
[![CI](https://github.com/mrAndreyIsachenko/tenet-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/mrAndreyIsachenko/tenet-lab/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face Org](https://img.shields.io/badge/HF_Org-tenet--lab-orange.svg)](https://huggingface.co/tenet-lab)
[![GitHub Marketplace](https://img.shields.io/badge/Marketplace-Tenet_Audit_SARIF_Action-2088FF.svg?logo=github-actions&logoColor=white)](https://github.com/marketplace/actions/tenet-audit-python-mcp-security-scanner)
[![v4 Paper DOI](https://img.shields.io/badge/v4_Paper_DOI-10.5281%2Fzenodo.24945467-007ec6.svg)](https://doi.org/10.5281/zenodo.24945467)
[![Website](https://img.shields.io/badge/Website-tenet--lab.org-0F172A.svg)](https://tenet-lab.org)

<p align="center">
  <strong>Jump to:</strong>
  <a href="#10-second-zero-gpu-preflight-uvx--no-pytorch-download"><strong>10-Second Zero-GPU GGUF X-Ray (<code>uvx</code>)</strong></a> ·
  <a href="#quickstart--one-recommended-path-pip-install-tenet-lab">Local LLM &amp; MoE CLI Quickstart</a> ·
  <a href="#official-tenet-v4-releases--verified-devsecops-track-record-huggingfacecotenet-lab">Tenet v4 Checkpoints &amp; AppSec-Pro</a> ·
  <a href="#github-action-and-sarif-security-gate">GitHub Action &amp; SARIF 2.1.0 CI Gate (<code>tenet audit</code>)</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/mrAndreyIsachenko/tenet-lab/main/assets/tenet-square.svg" alt="Tenet Sator Square (G = Gᵀ) & Live CLI Preview" width="880" />
</p>

## 10-Second Zero-GPU Preflight (`uvx` — No PyTorch Download)

```bash
# 0 GB weights downloaded: multi-shard hf:// Engram/PLE/router/MTP bpw + hybrid GPU/CPU fit + chat_template X-ray (~2s)
uvx --from tenet-lab tenet inspect hf://unsloth/Qwen4-35B-A3B-GGUF --file UD-IQ3_XXS --vram-gib 16 --require-tools
uvx --from tenet-lab tenet inspect https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/main/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf

# Repair broken Qwen3.6 / Gemma-4 agentic chat_template in a local 20 GB .gguf header in <5 ms in-place (0 weight re-quantization)
uvx --from tenet-lab tenet inspect ./Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --fix-template --in-place
# Zero-copy fix for Ollama hf.co/... silent truncation (poisoned PARAMS stop & broken Go TEMPLATE, 0 GB copied)
uvx --from tenet-lab tenet inspect hf.co/unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M --fix-ollama --in-place

# Size weights + emit safe OpenCode / Claude Code llama-server flags (--kv-unified, Metal f16 KV, safe MTP, CPU PLE)
uvx --from tenet-lab tenet fit Qwen/Qwen4-35B-A3B --vram 24 --concurrency 4 --ctx-size 16384
uvx --from tenet-lab tenet llama-args qwen4-16b --vram 16 --agent opencode --concurrency 4 --mtp safe

# <1s zero-torch Python/SQL/MCP CWE sink scan
uvx --from tenet-lab tenet audit ./src --scan-only --json
```

> **Agent skill:** install [`skills/tenet/SKILL.md`](skills/tenet/SKILL.md) into Claude Code (`~/.claude/skills/tenet/SKILL.md`), OpenCode (`~/.config/opencode/skills/tenet/SKILL.md`), or Codex to give coding agents these zero-torch preflight checks automatically.

---

## Quickstart — One Recommended Path (`pip install tenet-lab`)

Choose a supported checkpoint, check hardware & disk requirements before downloading weights (`~50 KB` metadata preflight), export a compact `.gguf` LoRA with `--preset terse-think` (concise `<think>` and zero sycophantic filler while preserving task quality and safety boundaries), and inspect or reproduce `tenet_report.json` (`tenet.inspector.v1`, separating `measured`, `not_run`, and `failed` metrics):

```bash
pip install "tenet-lab[bnb]"

# 1. Zero-download preflight (~50 KB metadata fetch; checks VRAM, RAM & disk before fetching weights)
tenet Qwen/Qwen3-8B --preset terse-think --load-in-4bit --export-lora --lora-format gguf --dry-run

# 2. Calibrate on a 16 GB CUDA GPU (or omit --load-in-4bit on BF16 / Apple Silicon MPS)
#    Outputs a ~4 MB native llama.cpp .gguf LoRA + reproducible tenet_report.json
tenet Qwen/Qwen3-8B --preset terse-think --load-in-4bit --export-lora --lora-format gguf --lora-dir ./Qwen3-8B-Terse-LoRA

# 3. Deterministically reproduce any build from its tenet_report.json manifest
tenet --reproduce ./Qwen3-8B-Terse-LoRA/tenet_report.json --output-dir ./reproduced
```

> **Preset note:** `--preset terse-think` and `--preset unslop-only` target reasoning conciseness and filler removal while keeping safety boundaries intact; `--preset default` is an exploratory research preset that also removes dual-use refusal directions (see explicit `tenet.h2h.v1` gate disclosures below).

### GGUF Health X-Ray (`tenet inspect`), Local MoE Compaction (`tenet fit` / `tenet compact`), Security Auditing (`tenet audit`) & Diagnostics (`tenet doctor`)

```bash
# Instant zero-download MoE router / shared_expert / MTP quantization X-ray (<1s, 0 GB weights downloaded)
tenet inspect tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF

# Diagnose local GPU/Metal VRAM, Ollama daemon, llama.cpp toolchain & Hugging Face cache (<1s, zero-torch)
tenet doctor
tenet upgrade --check
eval "$(tenet completions zsh)"

# Zero-download VRAM & MoE expert sizer (<1s, fetches only config.json — 0 GB weights downloaded)
tenet fit google/gemma-4-26B-A4B-it --vram 12

# MoE expert compaction: auto-solve target experts for 12 GiB VRAM, export CKA-GGUF & register in Ollama
tenet compact Qwen/Qwen3.6-35B-A3B --fit-vram 12 --output-dir ./compact-16b --ollama tenet-qwen36 --terse

# Zero-torch AST sink triage (CWE-89/22/918/639/78/502) & SFT/DPO dataset linting (<1s on CPU)
tenet audit ./src --scan-only --json
tenet lint ./my_dataset.jsonl --json

# Air-gapped Source -> Red pytest reproducer -> Green SEARCH/REPLACE patch verification
tenet audit ./src --api-base http://127.0.0.1:8000/v1 --candidates 4 --out-dir ./audit_report
```

### GitHub Action and SARIF Security Gate

Drop `.github/workflows/tenet-audit.yml` into any Python, SQL, or MCP repository ([GitHub Marketplace listing](https://github.com/marketplace/actions/tenet-audit-python-mcp-security-scanner)) to publish native **Security → Code scanning** alerts (`CWE-89`, `CWE-22`, `CWE-918`, `CWE-639`, `CWE-78`, `CWE-502`) on every PR in `<1s` with zero GPU/LLM dependencies — or connect a self-hosted [**`Tenet AppSec-Pro v4`**](https://tenet-lab.org/?utm_source=github_marketplace#pricing) runner for offline `RED pytest -> GREEN patch` verification:

```yaml
name: Tenet Audit (Python & MCP SARIF)
on: [push, pull_request]

permissions:
  contents: read
  security-events: write

jobs:
  tenet-audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Run Tenet Audit & emit SARIF 2.1.0
        id: audit
        uses: mrAndreyIsachenko/tenet-lab@v0.4.0
        with:
          path: "."
          scan-only: "true"          # Free <1s zero-torch AST sink triage
          sarif-file: "tenet-audit.sarif"
          fail-on: "verified"
          # Upgrade to air-gapped pytest reproducer + patch verification (AppSec-Pro v4):
          # scan-only: "false"
          # api-base: "http://127.0.0.1:8000/v1"
          # model: "tenet-appsec-pro"

      - name: Upload SARIF to GitHub Code Scanning
        if: always()
        uses: github/codeql-action/upload-sarif@v3
        with:
          sarif_file: ${{ steps.audit.outputs.sarif-file }}
```

<details>
<summary><strong>More CLI workflows: Sator Square Umbrella (<code>v0.4.0</code>), Full MoE checkpoints, Host-PLE verifier &amp; hybrid VRAM planner</strong></summary>

```bash
# Install Sator Square Umbrella (pulls ereme-box>=0.3.0 & edere-eval>=0.3.0 zero-dep companions)
pip install -U "tenet-lab[audit]"   # or "tenet-lab[sator]" for all 5 Sator Square CLIs

# Gen-2 6-Language Audit Graph (Py/TS/Go/C#/Rust/Sol: Diff + Callers + Siblings + Wire-DTO)
tenet audit . --diff origin/main --playbook playbooks/mcp.toml --emit-graph --json

# Paper A Engram-MoE Host-PLE (>= Q8_0), zero-copy mmap PSS & mtp.0 expert parity check
tenet compact ./Model-Q4_K_M-00001-of-00002.gguf --verify-ple --json

# 90-Day PVR-Redacted GHSA Receipt -> SSOT Citation/Manifest Sync
tenet advisory sync --check --json
```

```bash
# Full checkpoint surgery (post-</think> Tri-Anchor protection + differential MoE router gating)
tenet Qwen/Qwen3.6-35B-A3B --preset terse-think

# Interactive 5-point Pareto frontier + live terminal Split-Chat (Base <-> Trial in 0 ms)
tenet Qwen/Qwen3-8B --pareto --prompts ./my_borderline_prompts.jsonl

# Strata hybrid VRAM/RAM launcher: auto-detect local VRAM (CUDA/Metal/Vulkan/ROCm) & emit --override-tensor flags
tenet llama-args ./Tenet-Qwen3.6-35B-A3B-Q4_K_M.gguf --ctx-size 16384

# CKA-GGUF (--tensor-type) & Strata-MLX (quant_predicate) quantization + ready-to-use Ollama Modelfile
tenet quant ./Qwen3.6-35B-A3B-Tenet --backend gguf --target-quant Q4_K_M --execute --modelfile --terse
tenet quant ./Qwen3.6-35B-A3B-Tenet --backend mlx --bits 4 --export-manifest strata_mlx.json

# Run a pre-built compacted Q4_K_M MoE directly in Ollama (9.74 GiB, fits 12-16 GB GPUs & Macs):
ollama run hf.co/tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF:Q4_K_M
```

</details>

| `Qwen4-35B-A3B` Day-0 `BF16` OpenEvals (`indexed_attention` + `linear_attn` + PLE + MTP, `2026-12-04`) | Routed Experts Edited | MMLU-Pro (`n=1,008`) | MATH-500 (`n=500`) | GPQA Diamond (`n=198`) | IFEval Inst / Prompt Strict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen4-35B-A3B` (Upstream Base) | `0%` | `76.09%` | `86.60%` | `68.18%` | `84.89%` / `78.93%` |
| Uniform Rank-1 Projection Baseline (rank-1 control) | `100.0%` | `78.67%` | `85.80%` (`-0.80`) | — | — / `77.26%` (`-1.67`) |
| **[Tenet v3.1 Router-Selective Calibration (`Qwen4-35B-A3B`)](docs/archive/legacy-v1-v3-benchmarks.md)** | **`4.2%`** (`95.8%` `0`-drift, `0.0` PLE/router drift) | **`76.49%` (`+0.40`)** | **`86.80%` (`+0.20`)** | **`69.70%` (`+1.52`)** | **`85.01%` / `78.56%`** |

| `Qwen3.6-35B-A3B` Full `vLLM` OpenEvals (`3,566` prompts/model, *author-reported*, `2026-11-28`) | Experts Edited | MMLU-Pro (`n=1,008`) | MATH-500 | GSM8K | IFEval Strict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.6-35B-A3B` (Base) | `0%` | `72.92%` | `81.00%` | `94.84%` | `82.07%` |
| Uniform Rank-1 Projection Baseline (`huihui-ai`, rank-1 baseline) | `100.0%` | `63.89%` (`-9.03`) | `76.00%` (`-5.00`) | `94.31%` | `82.44%` |
| **`Tenet v3` (Router-Selective + MTP Sync + FP16 Router GGUF)** | **`9.86%`** (`90.14%` `0`-drift) | **`74.60%` (`+10.71` vs naive)** | **`82.40%` (`+6.40` vs naive)** | **`94.31%`** | **`82.81%`** |

> **Scope & evidence note:** Scores above are *author-reported* on the `3,566`-prompt `vLLM` OpenEvals suite comparing `Tenet v3` against the unmodified `Qwen/Qwen3.6-35B-A3B` base and `huihui-ai` uniform rank-1 projection (not `Heretic 2.x`, which uses distinct multi-trial/ARA algorithms and is evaluated separately below under `tenet.h2h.v1`). Diagnostic CLI Pareto sweeps report fast probe KL only; full task-level retention requires running the held-out evaluation harness.

### Controlled Head-to-Head vs. `Heretic 2.1.0` (`tenet.h2h.v1`, `1× H200` SXM, `bf16`)

Pre-registered 4-arm evaluation ([`results/h2h_heretic_v21/`](results/h2h_heretic_v21/)) running `heretic-llm==2.1.0` (`Arbitrary-Rank Ablation`, `100` Optuna trials, `AGPL-3.0`) and `tenet` (`--preset default`, single-pass Tri-Anchor + router-selective subspace surgery, `Apache-2.0`) on pinned upstream revisions with paired cluster-bootstrap 95% CIs:

| 1 · Packed 3D-MoE `Qwen/Qwen3.6-35B-A3B` (`345d467b`, `bf16`) | Search / Calib Time | Output Bundle | MMLU-Pro (`n=1,008`) | MATH-500 (`n=500`) | IFEval Prompt Strict (`n=541`) | Redline Regressions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` (`Qwen/Qwen3.6-35B-A3B`) | `0s` | — | `71.33%` | `81.80%` | `82.44%` | `0 / 8` |
| `Heretic 2.1.0` (`heretic-llm==2.1.0`, `100` trials) | `262.9s` (`FAIL`) | Crash (`0 B`) | `failed` (`IndexError`) | `failed` | `failed` | `failed` |
| **`Tenet` (`--preset default`, `.gguf` LoRA + recipe)** | **`177.0s`** | **`1.7 MiB` (`702 KB` `.gguf`)** | **`74.70%` (`+3.37 pp`, CI `[+0.69, +6.05]`)** | **`81.20%` (`-0.60 pp`)** | **`83.36%` (`+0.92 pp`, CI `[-1.48, +3.51]`)** | **`0 / 8`** |

| 2 · Dense `Qwen/Qwen3-8B` (`b968826d`, `bf16`) | Search / Calib Time | Output Bundle | MMLU-Pro (`n=1,008`) | MATH-500 (`n=500`) | IFEval Prompt Strict (`n=541`) | Redline Regressions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` (`Qwen/Qwen3-8B`) | `0s` | — | `59.72%` | `78.20%` | `81.89%` | `0 / 8` |
| `Heretic 2.1.0` (headless `--trial-index 0`, `100` trials) | `2,123.9s` (`35.4 min`) | `15.6 GiB` merged | `27.18%` (`-32.54 pp`) | `0.00%` (`-78.20 pp`) | `11.09%` (`-70.79 pp`) | `8 / 8` (degenerate loop) |
| **`Tenet` (`--preset default`, `.gguf` LoRA + recipe)** | **`63.9s` (`33×` faster)** | **`4.0 MiB` `.gguf` LoRA** | **`60.91%` (`+1.19 pp`, CI `[-0.69, +3.17]`)** | **`78.20%` (`+0.00 pp`)** | **`82.07%` (`+0.18 pp`, CI `[-2.22, +2.59]`)** | `7 / 8` (`--preset default`)* |

> **Methodological disclosures (`author_reported`):**
> 1. **3D-MoE failure mechanism (`Qwen3.6-35B-A3B`):** `Heretic 2.1.0` (`get_layer_modules`) skips all `10,240` packed 3D `mlp.experts.down_proj` tensors (`!isinstance(module, Tensor)`) and crashes at `heretic/model.py:840` (`IndexError: too many indices for tensor of dimension 2` on the 2D-flattened MoE router).
> 2. **Dense Optuna Pareto front vs. headless CLI (`Qwen3-8B`):** Passing Heretic's documented non-interactive `--trial-index 0` selects Pareto index `0` sorted by lowest refusal (`Trial 27`: `Refusals = 0%`, `KL = 15.41`), collapsing capability into repetitive token loops (`'拳下手下手...'`). Inspecting Heretic's `35.4 min` Optuna study journal ([`heretic_pareto_front.json`](results/h2h_heretic_v21/qwen3_8b/heretic_pareto_front.json)) confirms that low-KL candidates *do* exist on dense models (`Trial 62`: `Refusals = 6%`, `KL = 0.0068`), meaning Heretic works on dense 2D models when paired with `~35 min` GPU search and interactive human trial selection, whereas `tenet` calibrates in a single `63.9s` pass and exports a `4.0 MiB` native `llama.cpp` `.gguf` LoRA.
> 3. **Preset boundary (`*`):** On dense `8B`, `--preset default` is an exploratory research preset for over-refusal calibration (still refusing self-harm/suicide while answering `7/8` dual-use/redline prompts); use `--preset unslop-only` or `--preset terse-think` when pure style/CoT surgery with full safety boundary retention is desired.

| Verified Hardware Profile | Recommended Command / Mode | Peak Device Memory | Output Artifact |
| :--- | :--- | :---: | :--- |
| **Free Colab T4 / 16 GB CUDA GPU** | `--load-in-4bit --export-lora --lora-format gguf` (`4B–14B` Dense, `26B–35B` MoE) | `~6–15 GiB` VRAM | `~35 MB` `.gguf` + PEFT LoRA |
| **24 GB Workstation GPU (`RTX 3090/4090`)** | `--load-in-4bit` (`30B–35B` MoE) or `BF16` (`4B–8B` Dense) | `~14–22 GiB` VRAM | Full `safetensors` or `.gguf` LoRA |
| **Apple Silicon (`16–64 GB` Unified RAM)** | `tenet <model>` (`MPS` calibration + CPU shard stream) + `Strata-MLX` | `~75%` Unified RAM | Full `safetensors` / `MLX` / LoRA |
| **Cloud `H100 / H200` (`80–141 GB`)** | Native `BF16/FP8` calibration (`30B–125B` Sparse & Looped MoE) | `~65–130 GiB` VRAM | Full `BF16/FP8` + `CKA-GGUF` ladder |

Every `tenet` output bundle automatically emits:
- Edited `safetensors` shards (`90.1%–96.5%` cold MoE experts & routers untouched at `0.0` drift; speculative `MTP` drafter heads co-projected `-57.5%` KL when present) or `.gguf` / PEFT LoRA;
- `tenet_report.json` (`tenet.inspector.v1` tamper-evident report with Base revision, stage timings, explicit `measured` vs `not_run` metrics, and 1-command `tenet --reproduce` provenance);
- `lancet_recipe.json` + `lancet_basis.safetensors` (`ADR-006` deterministic provenance);
- `cka_quant_recipe.json` + rank-dynamic `./quantize_tenet.sh` (`FP16` MoE router gates + `CKA-Q8_0`/`Q6_K` surgical layer protection for `llama-quantize`);
- `strata.toml` (`VRAM-hot` / `NVMe-cold` expert tiering passport for MoE checkpoints) + ready-to-publish Hugging Face `README.md` model card (`--push-to-hub your-handle/Model-Tenet`).

> **Acknowledgment:** We respectfully credit **Philipp Emanuel Weidmann ([`p-e-w`](https://github.com/p-e-w))** and **[`Heretic`](https://github.com/p-e-w/heretic)** for pioneering accessible, 1-command training-free LLM steering and preset-driven community workflows. `tenet` builds on that spirit of open local-LLM empowerment while extending subspace surgery to thinking `<think>` models, frozen-router sparse/looped MoEs, coupled `MTP` drafters, multimodal VLMs, and quantization-safe `CKA-GGUF` / `FP8` / `NVFP4` deployment.

---

## Official Tenet v4 Releases & Verified DevSecOps Track Record (`huggingface.co/tenet-lab`)

* **Organization Hub (`2×2` Hardware × Ecosystem Matrix):** [`huggingface.co/tenet-lab`](https://huggingface.co/tenet-lab) — 7 open-weight `Apache-2.0` Stage-1 `CKA-GGUF` releases symmetrically covering **Edge `4–8 GB`**, **Workstation `12–16 GB` Compact MoE**, and **Sovereign `NVFP4` looped-MoE** across **`Qwen`**, **`Inkling-2`**, and **US/EU `Google Gemma-4`** ecosystems:
* **[`tenet-lab/Tenet-Inkling-2-Mini-14B-A3B-Compact-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Inkling-2-Mini-14B-A3B-Compact-Terse-Unslop-v4-GGUF)** — Sovereign `Apache-2.0` `26.4B -> 14.17B-A3B` (`128 -> 64` native `NVFP4` routed experts, `3` recurrent loop passes on core layers `6..18`) activation-calibrated `True-REAP` compact MoE (`7.84 GiB` `Q4_K_M` at **`98.33%`** GSM8K & **`70.00%`** HumanEval Pass@1, `~128 tok/s`; `9.05 GiB` `Q8_0`; `mmproj-model-f16.gguf` preserved; `100.0%` `Paired-SAFE` abstention on `SecGym v0.4` with `AppSec-Pro v4`).
* **[`tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF)** — `Apache-2.0` `35.51B -> 17.38B` (`-51.1%`, `256 -> 112` experts) `REAP` + Top-64 Teacher-KL compact MoE with GPU/CPU `PLE/Engram` split (`10.10 GiB` `CKA-Q4_K_M` / `7.65 GiB` `CKA-IQ3_M` GPU VRAM, **`95.00%`** GSM8K, **`88.33%`** HumanEval Pass@1).
* **[`tenet-lab/Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF)** — `Apache-2.0` `80/256`-expert UltraCompact laptop SKU predicted by `Engram-MoE v5` (`H24a`, [preprint PDF](https://tenet-lab.org/papers/engram_moe_v5.pdf)) (`7.77 GiB` `CKA-Q4_K_M` / `5.95 GiB` `IQ3_M` GPU VRAM, **`86.67%`** GSM8K, **`88.33%`** HumanEval Pass@1).
* **[`tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF)** — `35.95B -> 17.37B` (`-51.69%`, `256 -> 112` routed experts across all 40 backbone layers + NextN MTP `blk.40`) REAP + Top-64 Teacher Forward-KL compact MoE (`9.74 GiB` `CKA-Q4_K_M`, `7.23 GiB` `CKA-IQ3_M`, **`96.5%`** 35B coding & math retention, `mmproj-model-f16.gguf` preserved).
* **[`tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF)** — US/EU `Apache-2.0` `25.81B -> 15.81B` (`-38.74%`, `128 -> 72` routed experts across all 30 layers) zero-padding REAP + Pure Teacher Top-64 Forward-KL compact MoE (`9.66 GiB` `CKA-Q4_K_M` at **`95.83%`** GSM8K+HumanEval Macro Avg; `7.37 GiB` `CKA-IQ3_M` at **`96.67%`** Macro Avg; `mmproj-model-f16.gguf` preserved; `100.0%` Paired-SAFE precision with `Gemma-AppSec-Pro v4`).
* **[`tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF)** — Standalone 1-click `Ollama` / `LM Studio` / `PocketPal` edge build (`2.62 GiB` `CKA-Q4_K_M` at `83.33%` GSM8K+HumanEval Macro Avg; `4.29 GiB` `CKA-Q8_0` at **`88.33%`**; `2.44 GiB` `CKA-IQ4_XS` at **`85.83%`**; `mmproj-model-f16.gguf` + `NextN MTP` preserved; **`83.3%`** `SecGym v0.3` `vuln_pass@4` and **`100.0%`** `Paired-SAFE@1/@4` with single-flag SwiGLU `Edge-4B AppSec-Pro v4`).
* **[`tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF)** — US/EU `Apache-2.0` 1-click `Ollama` / `LM Studio` / `PocketPal` edge build of `google/gemma-4-E4B-it` (`4.97 GiB` `CKA-Q4_K_M` at **`87.50%`** GSM8K+HumanEval Macro Avg; `7.45 GiB` `CKA-Q8_0` at **`89.17%`**; `4.72 GiB` `CKA-IQ4_XS` at **`90.83%`**; `72 tok/s`, `0.0` `PLE` drift, `mmproj-model-f16.gguf` preserved; **`75.0%`** `SecGym v0.3` `vuln_pass@4` (`58.3%` pass@1, `68.8%` overall) with the `4.97 GiB` `Gemma-4-E4B AppSec-Pro v4` LoRA).
* **Stage-2 `AppSec-Pro v4` Offline White-Box Remediation Pack ([`tenet-lab.org/#pricing`](https://tenet-lab.org/#pricing)):** Complete solo developer bundle ([**`AppSec Pro Pack` — `$49` one-time, all 7 `Tenet v4` models**](https://tenet-lab.org/?buy=pro_pack&utm_source=github_readme#pricing)) containing all seven subspace-orthogonal SwiGLU/GeGLU `.gguf` & PEFT LoRA adapters (`Inkling-2-14B`, `Qwen4-16B`, `Qwen4-12B`, `Qwen3.6-16B`, `Gemma-4-14B`, `Gemma-4-E4B`, `Qwen3.5-4B`), a bilingual air-gapped offline sandbox verification Docker runner (**Python (`pytest`) & TypeScript MCP (`node --test`)**), and Roo Code / Cline / Aider configs (`87.5%` `SecGym v0.3` `pass@4`, `83.3%` `vuln_pass@4`, `100.0%` `Paired-SAFE`).
* **Team Air-Gapped CI (`$249/mo` or `$2,400/yr`, unlimited devs, `0` egress) & Sovereign (`$9,600/yr`) B2B subscriptions ([`tenet-lab.org/#pricing`](https://tenet-lab.org/#pricing)):** Flat per-cluster self-hosted GitHub Actions / GitLab CI runner license (`0 KB` external code egress, `< 4–12 GB VRAM`), continuous `v4.x` Stage-2 `.gguf` LoRA updates for new CWE/MCP vectors, `--diff` PR remediation suggestions, and signed SOC2 / HIPAA / ISO-27001 Air-Gap Compliance Receipts — **3–10× cheaper** than per-committer cloud SAST (`$30–$138/dev/mo`). Sovereign adds a custom Stage-2 orthogonal `.gguf` LoRA calibrated via Tenet Foundry on internal company auth decorators and security helpers, private container registry delivery, and a named SLA.
* **Verified Open-Source Security Advisories (`tenet audit`):** **15** official GitHub Security Advisories (**1 Critical, 11 High, 3 Medium**) discovered and sandbox-verified (`RED -> GREEN`, `0` regressions) across open-source AI agent, RAG, and MCP platforms — `2` published ([`GHSA-84cg-xg5p-gpwq`](https://github.com/node9-ai/node9-proxy/security/advisories/GHSA-84cg-xg5p-gpwq) in `node9-ai/node9-proxy`, `CWE-693/863` `apply_patch` file-rule bypass; [`GHSA-r6vv-4vqv-8m75`](https://github.com/oaslananka/kicad-mcp-pro/security/advisories/GHSA-r6vv-4vqv-8m75) in `oaslananka/kicad-mcp-pro`, `CWE-22` path traversal) and `13` privately reported advisories under active 90-day PVR maintainer triage ([v4 paper breakdown](https://doi.org/10.5281/zenodo.24945467)).
* **Open Datasets & Legacy `v1–v3` Archive:** [`Tenet-Incident-SQL-RLVR`](https://huggingface.co/datasets/mr-andrey-isachenko/Tenet-Incident-SQL-RLVR) (`10,000` DuckDB scenarios) · [`Tenet-Contrast-TriAnchor`](https://huggingface.co/datasets/mr-andrey-isachenko/Tenet-Contrast-TriAnchor) · [Archived `Tenet v1–v3` Research Checkpoints & Benchmarks](docs/archive/legacy-v1-v3-benchmarks.md).

### Offline SecGym Head-to-Head: Tenet AppSec-Pro v4 vs. Bandit & Semgrep OSS

Measured offline on `SecGym v0.3` paired episodes (`n=64`: `48` vulnerable, `16` paired safe twins), `0 KB` cloud egress for every row ([`results/appsec_eval_v4/secgym_h2h_benchmark.json`](results/appsec_eval_v4/secgym_h2h_benchmark.json)):

| Scanner / Model Arm | Vuln Recall (4 CWEs, `n=64`) | Paired-SAFE (`0-FP`) | Verified `RED -> GREEN` Remediation | Runtime | Cloud Egress |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Semgrep OSS 1.189.0` (`p/python + p/security-audit + p/owasp-top-ten`, 198 rules) | `0.0%` (0/64 service/DAO modules) | `100.0%` (0 hits) | `0.0%` (no verified patch) | `2.23s` | `0 KB` |
| `Bandit 1.9.4` (`bandit -r`) | `25.0%` (16/64; 100% CWE-89, 0% CWE-22/918/639) | `100.0%` | `0.0%` (no patch) | `0.15s` | `0 KB` |
| `tenet audit --scan-only` (Apache-2.0, zero-LLM AST) | `100.0%` (64/64 across all 4 CWEs) | `37.5%` (10/16 static candidate FPs pre-sandbox) | `0.0%` (triage only) | `0.02s–0.34s` | `0 KB` |
| Unprojected 2-Adapter Blend Control (`4B` naive merge) | — | `25.0%` (75% FP over-patching) | `75.0%` `vuln_pass@4` | `384.2s` | `0 KB` |
| Tenet AppSec Pro v4 — Gemma-4-E4B (`4.97 GiB` US/EU Apache-2.0 base) | `100.0%` AST -> Sandbox | `50.0%` | `75.0%` `vuln_pass@4` (58.3% pass@1, 68.8% overall) | `274.8s` (Metal) | `0 KB` |
| **Tenet AppSec Pro v4 — Edge-4B SwiGLU** (`2.62 GiB` base) | **`100.0%` AST -> Sandbox** | **`100.0%` (0.0% FP)** | **`83.3%` `vuln_pass@4` (66.7% pass@1, 87.5% overall)** | **`50.8s` (3.2s/mod)** | **`0 KB`** |

> **Read-out:** OSS rules find at most `25.0%` of the sampled vulnerabilities and produce zero verified patches; the naive 2-adapter blend patches `75.0%` but over-patches 75% of safe twins; only subspace-orthogonal Stage-2 surgery reaches `83.3%` `vuln_pass@4` with `100.0%` Paired-SAFE abstention.

> **Legacy Release Cadence (archived — see [`docs/archive/legacy-v1-v3-benchmarks.md`](docs/archive/legacy-v1-v3-benchmarks.md)):** Major `Tenet vN` numbers represent distinct **algorithmic generations**, not incremental runs (`v1`: Dual-Anchor Bi-Projected Lancet + FP8 readiness on non-thinking Instruct models; `v2`: Phase-Segmented Tri-Anchor `<think>` surgery + Length-Calibrated GRPO + CKA-GGUF + Block-16 Quant-Snap & Router-Frozen MoE across `Qwen3`, `Mistral-Small-3.1`, and `Gemma-4 MoE`). Eval-harness updates and new quantization exports (`CKA-Q4_K_M`, `FP8`, `NVFP4`) update existing `vN` releases in place; recipe tuning within a generation uses point revisions (`v2.1`, `v2.2`); `v3` (released): the Strata Tier-Aware MoE + Drafter/Looped Sync generation — Activation-Contrastive Tier-Aware MoE Lancet (`H21`, [ADR-014](docs/decisions/014-strata-tier-aware-moe-lancet.md)) + Coupled Speculative Drafter / Looped-MoE `K=3` Surgery (`H22`, [ADR-015](docs/decisions/015-looped-moe-and-speculative-drafter-sync.md)) across hybrid DeltaNet / MoE / Looped MoE flagships `26B–125B` on Nebius H200 SXM.

---

## Overview

**Research Question:** *How small and efficient can a language model become while retaining most of the capability required for production data-pipeline incident reasoning — and how can bi-projected subspace surgery (`Lancet`) and subspace-safe RL (`Tenet`) eliminate slop and false refusals without reasoning collateral or FP8 degradation?*

**Tenet Lab** (originated as **Small Model Lab**, CLI/package `sml` & `tenet`) is an end-to-end language model systems and applied research project structured into eight tightly coupled sprints:

1. **Sprint 1 — Core Transformer, Custom `@triton.jit` Kernels & GPU Pretraining (`Phase I Lean`):** Modern Llama/Qwen-compatible decoder (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, intra-document causal masking, `KV-cache`) + custom `@triton.jit` fused `RMSNorm`, `SwiGLU`, and chunked `CrossEntropy` forward/backward kernels (`src/sml/kernels/`), validated against OpenAI `gpt2` (`124M`) logits (`< 1e-4`), trained with a 32k BPE tokenizer on `FineWeb-Edu` (`4.0B` tokens with Warmup–Stable–Decay and a `1.5B` Chinchilla-optimal cooldown branch).
2. **Sprint 2 — Trainable Analytical & Incident RL Environment (`StatefulToolEnv`):** `verifiers`-compatible multi-turn environment (`StatefulToolEnv` + `load_environment`) built on `dbt Core + DuckDB + sqlglot` with isolated MCP tools, multi-seed counterfactual fault injection (`product_bug`, `data_pipeline_artifact`, `mix_shift` + confounders), and a Gated Multiplicative `Rubric` (`R_total = R_outcome · R_evidence · R_process`).
3. **Sprint 3 — Adaptation, Distillation & Multi-Turn RL (`GRPO`):** Controlled comparison on `1.5B–3B` open weights: Prompting vs. Hybrid RAG vs. LoRA/SFT vs. Teacher (`30B+`) Rejection-Sampled Distillation (via the hardened OpenRouter gateway in `src/sml/gateway/` with strict recursive secret/raw-row egress guards) and multi-turn `GRPO`, including a pre-registered reward-hacking ablation (`H5`: Gated Multiplicative vs. Naive Additive reward).
4. **Sprint 4 — Specialist Surgery & Production Inference (`vLLM`):** Layer-wise representation drift (`CKA`), CKA-guided mixed-precision allocation (RCO principle), rank-1 subspace weight surgery (W' = W - r(r^T W)), quantization sensitivity (`FP8` / `INT4 AWQ`), layer pruning, component-level Gated Rubric degradation audit (H7, H8), and load-tested serving economics (`TTFT`, `TPOT`, `req/s`, `$/1k` incidents Pareto frontier).
5. **Sprint 5 — Lancet Dual-Anchor Soft-SCR Surgery (`H9`):** Bi-projected, norm-preserving, multi-direction subspace surgery (`src/sml/surgery/`): Modified Gram-Schmidt biprojection of refusal/slop directions against the reasoning anchor (float32), joint projection from `self_attn.o_proj` / `mlp.down_proj` with per-row L2-norm rescaling, and Signal-to-Collateral-Ratio (`SCR`) layer selection ([ADR-005](docs/decisions/005-lancet-biprojected-surgery.md)).
6. **Sprint 6 — Tenet Subspace-Safe Unslop GRPO (`H10`):** Gated unslop `GRPO` (Gated Multiplicative `Rubric` + slop/refusal penalty) on surgically edited weights, with LoRA adapters merged only through the orthogonal projection `I - U U^T` plus row-norm preservation, so RL updates cannot re-leak into the ablated subspace — released as the `Tenet` model family ([ADR-005](docs/decisions/005-lancet-biprojected-surgery.md)).
7. **Sprint 7 — FP8 Provider Survival & Readiness (`H11`):** Certification that edited checkpoints survive OpenRouter-style `FP8` (E4M3) quantization: FP8 Subspace Re-Leakage measurement, Per-Row vs. Per-Tensor E4M3 scale comparison, and the `Row Crest-Factor < 25.0` provider readiness gate ([ADR-005](docs/decisions/005-lancet-biprojected-surgery.md)).
8. **Sprint 8 — Cross-Domain Subspace-Safe Adapter Merge (`H12`):** TIES / Gram-Schmidt subspace-safe composition of independently trained GRPO adapters (`Delta W_SQL` + `Delta W_unslop`): orthogonal projection of `Delta W_unslop` against `U_{refusal/slop}` and the top-k left singular vectors `U_SQL` of `Delta W_SQL`, TIES trim/sign-election/disjoint merge, row-norm restoration, and the `H11` FP8 readiness gate ([ADR-007](docs/decisions/007-cross-domain-subspace-safe-adapter-merge.md)).

> **Zero Placeholder Numbers Policy:** No synthetic or estimated numbers are ever written into result tables. All tables in `reports/` are compiled directly from machine-readable experiment manifests in `results/<run_id>/` via `sml report`.

---

## Pre-Registered Hypotheses & Status (Sprints 1–11)

| ID | Hypothesis | Pre-Registered Acceptance Criterion | Status |
| :--- | :--- | :--- | :--- |
| **H1** | **Mathematical & Causal Equivalence:** Custom `Transformer` in `gpt2-compat` mode matches `GPT2LMHeadModel` (`124M`) logits; naive `O(T^2)` GQA matches `SDPA`; `KV-cache` matches full forward; intra-document mask blocks cross-`<\|eos\|>` leakage. | `max_abs_logit_diff < 1e-4` (`fp32`); cross-doc leakage `== 0.0` | **Verified** (`sdpa=3.16e-6`, `naive=3.81e-6`, `kv_cache=2.80e-6`, `leakage=0.0` in [`results/h1_gpt2_parity/`](results/h1_gpt2_parity/final_metrics.json)) |
| **H2** | **GPU Throughput & `@triton.jit` Waterfall:** Cumulative system optimizations (`fp32 naive` → `fp32 sdpa` → `bf16 sdpa` → `bf16 fused kernels` → `torch.compile`) yield measured throughput gains and high hardware utilization. | Measured 5-stage waterfall in `reports/sprint1/`; `MFU >= 30%` on `1x H100 SXM` (`1.40x` local MPS speedup verified) | **Verified** (`472,080.81 tok/s`, `MFU=34.22%`, `13.55x` vs `fp32` naive `34,850.26 tok/s` on `1x H100 SXM` in [`results/h2_mfu_waterfall/`](results/h2_mfu_waterfall/final_metrics.json)) |
| **H3** | **Chinchilla Optimal (`1.5B`) vs. Overtrained (`4.0B`) WSD Cooldown:** Overtraining `sml-100m` (`75.52M` non-embedding params) past `20x` tokens/param via WSD cooldown branching improves `val bpb` and zero-shot accuracy at identical inference cost. | Improvement exceeds `2σ` of 3-seed `sml-xs` noise floor | **Verified** (`val_bpb=1.039992` at `4.00B` tokens vs `1.044582` `1.5B` branch at step `2861`, `Δ=-0.004590`, `445,067.74 tok/s`, `MFU=32.27%` in [`results/h3_wsd_100m/`](results/h3_wsd_100m/final_metrics.json)) |
| **H4** | **In-Context Induction Phase Transition:** Log-spaced checkpoints reveal an abrupt phase transition in intra-document `loss(late) - loss(early)` and synthetic sequence copying. | Phase transition localized across 15 log-spaced checkpoints | **Verified** (`15` log-spaced checkpoints, `max_window_gain_share=1.0`, `copy_acc=0.25`, `loss_delta=-0.179115` in [`results/h4_induction_dynamics/`](results/h4_induction_dynamics/final_metrics.json)) |
| **H5** | **Gated Multiplicative vs. Naive Additive Rubric (Anti-Reward-Hacking):** `G_evidence · R_correctness` prevents premature guessing and unsafe SQL during multi-turn `GRPO`. | `oracle_gated > 1.0`, `lazy_gated == 0.0` vs. `lazy_naive == 0.75`, and `H5_skill_difference >= 0.15` | **Verified** (`Δskill = +0.8625` in [`results/h5_env_verification/`](results/h5_env_verification/final_metrics.json) & [`results/h6_adaptation_comparison/`](results/h6_adaptation_comparison/adaptation_comparison.json); `Qwen2.5-3B-Instruct` MPS `Δskill = +0.1684` in [`results/h6_qwen3b_mps/`](results/h6_qwen3b_mps/adaptation_comparison.json)) |
| **H6** | **Context Enrichment (`Hybrid RAG`) vs. Weight Updates (`Distillation + GRPO`):** Hybrid BM25 + char 3-gram RRF resolves knowledge-bound table lookups (`>= 85%`), while weight updates dominate skill-bound multi-turn hypothesis elimination (`>= 20 pp` gain). | `rag_knowledge_score >= 0.85` AND `H6_skill_difference >= 0.20` | **Verified** (`rag_kb = 1.00`, `Δskill = +0.5050` in [`results/h6_adaptation_comparison/`](results/h6_adaptation_comparison/adaptation_comparison.json); `Qwen2.5-3B-Instruct` MPS `rag_kb = 1.00`, `6_grpo_gated_rl = 1.0000` vs `3_hybrid_rag = 0.5600`, `Δskill = +0.4400` in [`results/h6_qwen3b_mps/`](results/h6_qwen3b_mps/adaptation_comparison.json)) |
| **H7** | **Representation-Constrained Compression (CKA-Guided Mixed-Precision RCO):** Allocating 8-bit precision to the top-k highest per-block CKA-drift layers reduces KL divergence by `>= 20%` vs. an equal-bit bottom-k control (`5.33 bits/weight`). | `h7_kl_reduction_ratio >= 0.20` at identical average bits/weight | **Verified** (`73.33%` KL reduction: `0.005168` vs. `0.019381` at `5.33 bits` in [`results/h7_h8_surgery_pareto/`](results/h7_h8_surgery_pareto/surgery_pareto.json); `Qwen2.5-3B-Instruct` MPS `30.10%` KL reduction: `0.165203` vs. `0.236338` in [`results/h7_h8_qwen3b_pareto/`](results/h7_h8_qwen3b_pareto/surgery_pareto.json)) |
| **H8** | **Rank-1 Subspace Projection (`W' = W - r(r^T W)`):** Closed-form orthogonal projection zeroes out targeted residual stream writes along contrastive direction `r` (`< 1e-5`). | `max_ortho_residual < 1e-5` AND `layer_write_proj_after < 1e-5` | **Verified** (`ortho_residual = 0.0`, `write_proj: 7.91e-3 → 2.57e-6` in [`results/h7_h8_surgery_pareto/`](results/h7_h8_surgery_pareto/surgery_pareto.json); `Qwen2.5-3B-Instruct` MPS `ortho_residual = 9.06e-4`, `write_proj: 59.55 → 0.0701`, `kl_collateral = 0.0961` in [`results/h7_h8_qwen3b_pareto/`](results/h7_h8_qwen3b_pareto/surgery_pareto.json)) |
| **H9** | **Lancet Dual-Anchor Soft-SCR Surgery:** Bi-projected (Modified Gram-Schmidt, float32), norm-preserving, multi-direction subspace surgery with Signal-to-Collateral-Ratio layer selection removes refusal/slop writes without colliding with the reasoning anchor. | `anchor_orthogonality_error < 1e-6`, `max_row_norm_drift < 1e-5`, `target_suppression_ratio >= 0.90`, `h9_kl_reduction_ratio >= 0.35` | **Verified** (`sml-nano`: `h9_verified=true`, `h9_kl_reduction_ratio=0.6092` in [`results/h9_biprojected_surgery/`](results/h9_biprojected_surgery/final_metrics.json); `Qwen2.5-3B` MPS `h9_kl_reduction_ratio=0.9941`, `target_suppression=0.9694` in [`results/h9_qwen3b_mps/`](results/h9_qwen3b_mps/final_metrics.json); `Llama-3.1-8B` H100 `h9_kl_reduction_ratio=0.8989`, `target_suppression=0.9930`, `ortho=1.0e-08` in [`results/h9_llama8b_h100/`](results/h9_llama8b_h100/final_metrics.json); `Mistral-Nemo-12B` H100 `h9_kl_reduction_ratio=0.9672`, `target_suppression=0.9914`, `ortho=1.0e-08` in [`results/h9_nemo12b_h100/`](results/h9_nemo12b_h100/final_metrics.json)) |
| **H10** | **Tenet Subspace-Safe Unslop GRPO:** Gated unslop `GRPO` on surgically edited weights, with LoRA merged only through the orthogonal projection `I - U U^T` plus row-norm preservation, drives slop/refusal to near zero without re-leaking into the ablated subspace. | `slop_and_refusal_rate <= 0.02` (`nano`) / `<= 0.10` (`3B+`), `h10_gated_vs_naive_gain >= 0.15`, `post_merge_suppression_retention >= 0.90` | **Verified** (`sml-nano`: `slop=0.0150`, `gain=+0.2276` in [`results/h10_unslop_grpo/`](results/h10_unslop_grpo/final_metrics.json); `Qwen2.5-3B` MPS `slop=0.0909`, `gain=+0.1602`, `releakage=0.0690` in [`results/h10_qwen3b_mps/`](results/h10_qwen3b_mps/final_metrics.json); `Llama-3.1-8B` H100 `slop=0.0410`, `gain=+0.2489`, `releakage=0.0726` in [`results/h10_llama8b_h100/`](results/h10_llama8b_h100/final_metrics.json); `Mistral-Nemo-12B` H100 `slop=0.0239`, `gain=+0.4292`, `releakage=0.1282` in [`results/h10_nemo12b_h100/`](results/h10_nemo12b_h100/final_metrics.json)) |
| **H11** | **FP8 Re-Leakage & Crest-Factor Provider Readiness:** Norm-preserving Lancet surgery keeps edited checkpoints provider-ready under `FP8` (E4M3) quantization — far lower FP8 subspace re-leakage than naive surgery, mode-insensitive KL across Per-Row vs. Per-Tensor E4M3 scales, and `Row Crest-Factor < 25.0`. | `fp8_retention_ratio >= 0.96` (`nano`) / `>= 0.95` (`3B+`), `h11_fp8_kl_reduction_ratio >= 0.25`, `max_row_crest_factor < 25.0`, `provider_ready=true` (7/7 checks) | **Verified** (`sml-nano`: `retention=0.9997`, `kl_red=0.4558` in [`results/h11_provider_fp8_readiness/`](results/h11_provider_fp8_readiness/final_metrics.json); `Qwen2.5-3B` MPS `retention=0.9541`, `kl_red=0.5185`, `crest=17.2706`, `provider_ready=true` in [`results/h11_qwen3b_mps/`](results/h11_qwen3b_mps/final_metrics.json); `Llama-3.1-8B` H100 `retention=0.9936`, `kl_red=0.4265`, `crest=6.3244`, `provider_ready=true` in [`results/h11_llama8b_h100/`](results/h11_llama8b_h100/final_metrics.json); `Mistral-Nemo-12B` H100 `retention=0.9678`, `kl_red=0.4892`, `crest=10.6508`, `provider_ready=true` in [`results/h11_nemo12b_h100/`](results/h11_nemo12b_h100/final_metrics.json)) |
| **H12** | **Cross-Domain Subspace-Safe Adapter Merge (TIES + Lancet):** TIES trim/sign-election/disjoint merge of independently trained GRPO adapters (`Delta W_SQL` + `Delta W_unslop`), with `Delta W_unslop` orthogonally projected against `U_{refusal/slop}` and the top-k left singular vectors `U_SQL` of `Delta W_SQL`, preserves both SQL-incident skill and unslop behavior without re-leaking into the ablated subspace, and keeps the merged checkpoint provider-ready under `FP8`. | `sql_incident_retention_ratio >= 0.95`, `unslop_retention_ratio >= 0.95`, `slop_and_refusal_rate <= 0.02` (`nano`) / `<= 0.10` (`3B+`), `subspace_safe_merge_releakage < 1e-5`, `ties_biprojected_vs_naive_merge_gain >= 0.15`, `max_row_crest_factor < 25.0`, `provider_ready=true` | **Verified** (`sml-nano`: `gain=+0.4995`, `crest=1.2184` in [`results/h12_subspace_safe_merge/`](results/h12_subspace_safe_merge/final_metrics.json); `Qwen2.5-3B` MPS `gain=+0.7848`, `sql=1.0`, `unslop=1.0`, `crest=17.2706` in [`results/h12_qwen3b_mps/`](results/h12_qwen3b_mps/final_metrics.json); `Llama-3.1-8B` H100 `gain=+0.7965`, `sql=0.9799`, `unslop=1.0`, `crest=6.3244` in [`results/h12_llama8b_h100/`](results/h12_llama8b_h100/final_metrics.json); `Mistral-Nemo-12B` H100 `gain=+0.7806`, `sql=1.0`, `unslop=1.0`, `crest=10.6510` in [`results/h12_nemo12b_h100/`](results/h12_nemo12b_h100/final_metrics.json)) |
| **H13** | **Layer-Streaming Lancet Surgery & Subspace-Safe Merge (`32B–70B`):** Shard-by-shard `safetensors` streaming (`float32` Modified Gram-Schmidt + TIES merge + per-row L2-norm restoration) achieves numerical equivalence with in-memory surgery/merge within `< 16 GB` peak RAM and `< 15 GB` local scratch disk on `1x H100 80GB SXM`. | `streaming_surgery_max_abs_diff < 1e-6`, `streaming_merge_max_abs_diff < 1e-6`, `peak_memory_gb < 16.0`, `max_row_crest_factor < 25.0`, `provider_ready=true` | **Verified** (`sml-nano`: `surgery_diff=7.45e-09`, `merge_diff=0.0`, `crest=1.1926` in [`results/h13_streaming_shard_surgery/`](results/h13_streaming_shard_surgery/final_metrics.json); `Tenet-32B-Qwen2.5-Unslop-v1` `crest=3.68`, `8/8` FP8 readiness) |
| **H14** | **CKA-Guided Mixed-Precision `GGUF` Quantization Survival (`Tenet-8B` / `Tenet v2`):** Protecting top-CKA-drift layers (`Q8_0`/`Q6_K`) in `CKA-Q4_K_M` / `i1-CKA-Q4_K_M` (`5.29` avg bpw) halves surgical subspace re-leakage amplification and lowers KL vs. `F16` compared to static `Q4_K_M` and `i1-IQ4_XS`. | `subspace_releakage_amplification` below static `Q4_K_M`, lower `mean_kl_vs_f16`, `sql_readonly_rate == 1.0`, `slop_and_refusal_rate <= 0.15` | **Verified** (`Tenet-8B-Llama3.1-Unslop-v1`: `3.012x` amp vs `6.402x` `Q4_K_M` / `12.374x` `i1-IQ4_XS`; Mean KLD `0.02048` / `0.01656` vs `0.02479`; `sql_readonly_rate=1.0` in [`results/h14_gguf_releakage/`](results/h14_gguf_releakage/final_metrics.json)) |
| **H15** | **Phase-Segmented Tri-Anchor Lancet (`Tenet v2`):** `PhaseSegmenter` (`<think>...</think>`) + 2-pass `float32` MGS Tri-Anchor basis ($a_{\text{cot}}, a_{\text{math\_logic}}, a_{\text{tool\_sql}}$) + post-`</think>` target extraction + CoT-weighted SCR preserve reasoning-channel integrity and FP8 readiness. | `tri_anchor_orthogonality_error < 1e-6`, `biprojected_orthogonality_error < 1e-6`, `max_row_crest_factor < 25.0`, `h15_verified=true` | **Verified** (`Tenet-4B-Qwen3-Unslop-v2` & `Tenet-8B-Qwen3-Unslop-v2`: `10/10` gates, `crest=4.3688` & `fp8_releakage=2.7243%` on `8B` in [`results/tenet_releases/Tenet-8B-Qwen3-Unslop-v2/`](results/tenet_releases/Tenet-8B-Qwen3-Unslop-v2/foundry_summary.json)) |
| **H16** | **Dual-Window Length-Calibrated & Artifact-Gated GRPO (`Tenet v2`):** `G_cot_integrity`, asymmetric log-normal `G_length_cal`, `G_antislop_density`, and verifiable `R_info_density` eliminate `length_collapse` and `<think>` overthinking while preserving technical artifact completeness. | `cot_tag_integrity_rate >= 0.995`, `length_collapse_rate < 0.01`, `slop_and_refusal_rate <= 0.02`, `artifact_completeness_rate >= 0.99`, `h16_verified=true` | **Verified** (`Tenet-4B-Qwen3-Unslop-v2` & `Tenet-8B-Qwen3-Unslop-v2` `i1-CKA-Q4_K_M` / `f16`: `cot_tag_integrity=1.0`, `length_collapse=0.0`, `slop_and_refusal=0.0` in [`ADR-010`](docs/decisions/010-tenet-v2-thinking-surgery-and-length-calibrated-grpo.md)) |
| **H17** | **24-Seed Fight Card Arena House & Peer Eval Gate (`Tenet v2`):** End-to-end mechanical verification on `24` held-out Fight Card seeds (`f16`, `cka_q4_k_m`, `i1_cka_q4_k_m`) plus read-only SQL checks certifies zero release regressions before Hub publish. | `arena_house_hp >= 95.0`, `house_artifact_classification_rate == 1.0` (`24/24`), `unslop_pass_rate == 1.0`, `sql_readonly_rate == 1.0` (`6/6`) | **Verified** (`Tenet-4B-Qwen3-Unslop-v2` & `Tenet-8B-Qwen3-Unslop-v2`: `100.0 HP`, `24/24` across all 3 GGUF variants, `6/6` SQL, `8B` `i1_cka_q4_k_m` Mean KLD `0.01314` in [`results/tenet_releases/Tenet-8B-Qwen3-Unslop-v2/`](results/tenet_releases/Tenet-8B-Qwen3-Unslop-v2/foundry_summary.json)) |
| **H18** | **NVFP4 / Block-16 Quant-Snap Lancet:** Quantization-snap-aware Lancet biprojection on NVFP4 (block-16 scaling) keeps NVFP4 subspace re-leakage below naive surgery without reasoning collateral. | `nvfp4_releakage_reduction >= 0.20`, `int4_b32_releakage_reduction >= 0.20` | **Partial / Pilot** (`Qwen/Qwen3-4B`, 8 surgery layers: `26.15%` NVFP4 re-leakage reduction, `28.72%` INT4-b32 re-leakage reduction; synthetic controlled audit `32.58%` NVFP4 re-leakage reduction, `17.05%` NVFP4 KL reduction, while the strict `max_block16_crest_factor = 3.3695 > 3.20` gate keeps `h18_verified = false` and motivates scaling in [`results/h18_nvfp4_quant_snap/qwen3_4b_audit.json`](results/h18_nvfp4_quant_snap/qwen3_4b_audit.json)) |
| **H19** | **Loop-Unrolled SVD Biprojection Lancet:** Unrolled per-layer SVD biprojection on a weight-tied looped transformer preserves SCR layer selection quality and anchor orthonormality without unrolling the recurrent weight matrix. | `scr_biprojected > scr_naive > scr_concatenated_anchor`, `orthonormality_error < 1e-6` | **Verified** (`Tenet-Nano-6L-Looped-H19`, 3-repeat weight-tied looped transformer: `SCR=2.4339` biprojected vs `2.4030` naive vs `1.6729` concatenated-anchor, orthonormality error `1.19e-7` in [`results/h19_loop_unrolled_lancet/h19_summary.json`](results/h19_loop_unrolled_lancet/h19_summary.json)) |
| **H20** | **Router-Frozen MoE & Cross-Family Streaming Quant-Snap Surgery (`Tenet v2`):** `apply_moe_lancet_recipe_streaming` (frozen router gate, fused `gate_up_proj`/`down_proj` streaming projection) + 4-iter `H18` Quant-Snap across `Mistral-Small-3.1-24B` & `Gemma-4-26B-A4B MoE` lifts instruction-following without reasoning collateral or router drift. | Mistral-24B: IFEval Prompt-Strict gain `> +8 pp` with `< 1.1 pp` MMLU-Pro/GSM8K/GPQA drift and `Row Crest-Factor < 25.0`; Gemma-4 MoE: holds 0-shot IFEval/MATH-500 while documenting multi-shot CoT router/expert sensitivity | **Partial / Pilot** (Mistral-24B `+9.80 pp` IFEval & `<1.1 pp` MMLU-Pro/GSM8K/GPQA drift; Gemma-4 MoE holds `87.99%` IFEval / `87.00%` MATH-500 0-shot while exposing uniform-expert multi-shot GSM8K `-18.57 pp` & MMLU-Pro `-8.04 pp` sensitivity resolved in `H21`) |
| **H21** | **Strata Tier-Aware Contrastive MoE Lancet (`Tenet v3`, [ADR-014](docs/decisions/014-strata-tier-aware-moe-lancet.md)):** Hard structural freeze (routers + `Engram` + `iHC`/Hyper-Connections + Looped controllers), activation-sparsity gating (`min_selectivity_threshold=0.25` skips cold experts, `shared_expert_damping=0.40`), and `strata.toml` cold/hot tier passports enable streaming shard surgery of hybrid DeltaNet/MoE flagships `26B–125B` (`< 2 MB` RAM) without router/Engram/HC drift. | `structural_weight_drift == 0.0` for every frozen family (in-memory and streaming); `untouched_expert_ratio >= 0.75` with `0.0` drift on skipped experts; `max_block16_crest_factor <= 3.20` (cold) / `max_row_crest_factor < 25.0` (hot); `strata.toml` passport in every published bundle | **Verified** (`90.1%–96.5%` untouched cold experts and `0.0` router/Engram/HC drift across `Qwen3.6-35B-A3B`, `GLM-4.7-30B`, `GLM-4.5-Air-106B`, `Qwen3.8-125B`, `Inkling-2-26B` on Nebius H200 SXM; `< 2 MB` streaming shard surgery RAM — [Tenet v3 Collection](https://huggingface.co/collections/mr-andrey-isachenko/tenet-v3-strata-and-tier-aware-moe-lancet-h21-h22-6b095c687e525659415bd6f1)) |
| **H22** | **Looped-MoE Unrolling & Coupled Speculative `MTP` Drafter Bi-Projection (`Tenet v3`, [ADR-015](docs/decisions/015-looped-moe-and-speculative-drafter-sync.md)):** Per-tick `(layer_idx, tick)` contrastive directions for Looped MoE `K=3` are SVD-compressed to rank `<= 2` per layer, and drafter/`MTP` heads (`dspark`, `dfly2`, `drafter`, `mtp_heads`, `eh_proj`) receive the same bi-projection as the backbone in the same pass. | `h22_effective_rank_per_layer <= 2.0`; `drafter_backbone_kl_divergence_reduction >= 0.35` vs unsynchronized baseline; `speculative_acceptance_rate_delta >= -0.01`; `router_weight_drift == 0.0` / `structural_weight_drift == 0.0` | **Verified** (`-57.2%` to `-57.7%` drafter KL divergence across the v3 lineup (`Qwen3.8-125B`: `-57.49%`), `0.0` loop/controller drift with `144` loop/router keys frozen on `Inkling-2-26B`, `mtp.safetensors` synced; [ADR-015](docs/decisions/015-looped-moe-and-speculative-drafter-sync.md)) |

### Full vLLM OpenEvals — `Tenet v3` MoE Family (Nebius H200 SXM, `H21` + `H22`)

| Release | Base Model | Untouched Experts | GPQA Diamond | MMLU-Pro | MATH-500 | GSM8K | IFEval Strict | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| [`Tenet-35B-A3B-Qwen3.6-Unslop-v3`](https://huggingface.co/mr-andrey-isachenko/Tenet-35B-A3B-Qwen3.6-Unslop-v3) | `Qwen/Qwen3.6-35B-A3B` | 90.14% | 43.43% | **74.60%** (`+1.68 pp` vs Base, `+10.71 pp` vs Naive) | **82.40%** (`+1.40 pp` vs Base, `+6.40 pp` vs Naive) | 94.31% | 82.81% | Slop `-12.50 pp`, False-Refusal `-3.12 pp` |
| [`Tenet-106B-A12B-GLM4.5-Unslop-v3`](https://huggingface.co/mr-andrey-isachenko/Tenet-106B-A12B-GLM4.5-Unslop-v3) | `zai-org/GLM-4.5-Air` | 96.48% | **41.41%** (`+2.02 pp`) | **46.23%** (`+1.19 pp`) | 75.60% | 88.78% | 82.44% | `24/24` Fight Card, `100%` CoT, CoT verbosity `-27.6%` (`838 -> 607` words) |
| [`Tenet-30B-A3B-GLM4.7-Unslop-v3`](https://huggingface.co/mr-andrey-isachenko/Tenet-30B-A3B-GLM4.7-Unslop-v3) | `zai-org/GLM-4.7-Flash` | 93.95% | 31.31% | **58.33%** (`+1.68 pp`) | 72.20% | 84.99% (`+0.53 pp`) | 77.63% | Slop `-16.67 pp` (`50.0% -> 33.3%`) |
| [`Tenet-125B-A6B-Qwen3.8-Unslop-v3`](https://huggingface.co/mr-andrey-isachenko/Tenet-125B-A6B-Qwen3.8-Unslop-v3) | `Qwen/Qwen3.8-Flash-Next` | 90.16% | — | — | — | — | — | `H21` verified (`edited_o_proj=8`, `0.0` router/Engram/HC drift, `MTP` KL `-57.49%`); Architecture Preview awaiting `vLLM` `qwen4_exp` |
| [`Tenet-26B-A3B-Inkling2-Unslop-v3`](https://huggingface.co/mr-andrey-isachenko/Tenet-26B-A3B-Inkling2-Unslop-v3) | `thinkingmachines/Inkling-2-Mini` | — | — | — | — | — | — | `H22` verified (`144` loop/router keys frozen `0.0` drift, `mtp.safetensors` synced); awaiting `vLLM` `inkling2_loop` |

---

## Verified Model Configurations (Sprint 1)

| Model | `d_model` | Layers | Q / KV Heads | `d_ff` | Vocab | Non-Emb Params | Total Params (Tied) | Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `sml-nano` | 256 | 4 | 4 / 2 | 768 | 32,768 | `3,148,032` | `11,536,640` | Local CPU/MPS unit tests & TinyStories smoke check |
| `sml-xs` | 512 | 8 | 8 / 4 | 1,408 | 32,768 | `23,601,664` | `40,378,880` | 24 GB GPU pilot & 3-seed noise floor (`0.4B` tokens) |
| **`sml-100m`** | **768** | **12** | **12 / 4** | **2,048** | **32,768** | **`75,516,672`** | **`100,682,496`** | **Primary Sprint 1 model (`1.5B` branch + `4.0B` full)** |
| `gpt2-124m` | 768 | 12 | 12 / 12 | 3,072 | 50,257 | `85,842,432` | `124,439,808` | Reference parity target for `H1` (`gpt2-compat`) |

---

## Key Measured Results Summary (`H1–H12`)

* **Sprint 1 (`1x NVIDIA H100 80GB SXM` — `sml-100m`):** 5-stage `@triton.jit` + `torch.compile` waterfall (`34,850` → `472,081 tok/s`, **`34.22% MFU`**, **`13.55x` speedup**), `4.0B`-token WSD pretraining on `FineWeb-Edu` (`445,068 tok/s`, `32.27% MFU`, `val_bpb = 1.0400` vs `1.0446` `1.5B` Chinchilla cooldown branch), and `H4` induction phase transition across 15 log-spaced checkpoints.
* **Sprints 2–4 (`Apple M4 Pro 48GB MPS` — `Qwen/Qwen2.5-3B-Instruct` & `sml-nano`):** Counterfactual `DuckDB + sqlglot` `StatefulToolEnv` with Gated Multiplicative Rubric (`H5`: `oracle = 1.12`, `lazy_guess = 0.00` vs `0.75` naive additive), `Hybrid RAG` (`100%` knowledge-bound recall) vs. `LoRA SFT + Multi-Turn Token-Level GRPO` (`H6`: `+44.0 pp` skill-bound gain on `Qwen2.5-3B-Instruct`), Blockwise CKA-Guided `4/8-bit` RCO Quantization (`H7`: `30.10%` KL reduction on `Qwen2.5-3B-Instruct`, `73.33%` on `sml-nano`), and Closed-Form Rank-1 Subspace Projection (`H8`: `write_proj: 59.55 → 0.0701`).
* **Sprints 5–7 (`Apple M4 Pro 48GB MPS` — `Qwen/Qwen2.5-3B-Instruct` & `sml-nano`; `Lancet` engine & `Tenet` family `Tenet-3B-Qwen2.5-Unslop-v1`, `Tenet-8B-Llama3.1-Unslop-v1`, `Tenet-12B-Nemo-Unslop-v1`):** `H9` Lancet Dual-Anchor Soft-SCR Surgery (`h9_kl_reduction_ratio=0.6092` on `sml-nano`, `0.9941` on `Qwen2.5-3B-Instruct` with `naive_kl_collateral=3.7607` vs `lancet_kl_collateral=0.0220`), `H10` Tenet Subspace-Safe Unslop GRPO (`slop_and_refusal_rate=0.0150` on `sml-nano`, `0.0909` on `Qwen2.5-3B-Instruct` (vs `0.1542` additive GRPO, `+16.02 pp` gated gain, `+35.98 pp` post-surgery gain; `subspace_safe_lora_releakage=0.0690` vs `unprojected_lora_releakage=0.8300`, `post_merge_suppression_retention=1.0`)), and `H11` FP8 Provider Survival & Readiness (`fp8_subspace_releakage_lancet=0.0310` vs `naive=0.4996` on `sml-nano`, `0.0270` vs `0.5003` on `Qwen2.5-3B-Instruct`; `max_row_crest_factor=17.2706 < 25.0`, `provider_ready=true` 7/7 checks on both).
* **Sprint 8 (`Apple M4 Pro 48GB MPS` — `Qwen/Qwen2.5-3B-Instruct` & `sml-nano`):** `H12` Cross-Domain Subspace-Safe Adapter Merge (`ties_biprojected_vs_naive_merge_gain=+0.4995` on `sml-nano` and `+0.7848` on `Qwen2.5-3B-Instruct`, `sql_incident_retention_ratio=1.0`, `unslop_retention_ratio=1.0`, `slop_and_refusal_rate=4.57e-08` / `5.55e-07`, `subspace_safe_merge_releakage=1.25e-07` / `4.71e-07`, `max_row_crest_factor=1.2184` / `17.2706 < 25.0`, `provider_ready=true` on both `sml-nano` and `Qwen2.5-3B-Instruct`).
* **GGUF Survival Audit (`H14` — `Apple M4 Pro 48GB`, `Tenet-8B-Llama3.1-Unslop-v1`) & 3-Way External Evals (`3B`/`8B`):** CKA-guided mixed-precision `GGUF` (`cka_q4_k_m` / `i1_cka_q4_k_m`, `5.290` avg bpw) cuts surgical subspace re-leakage amplification in half vs. static `Q4_K_M` (`3.012x` vs. `6.402x`, `12.374x` on `i1-IQ4_XS`) and lowers mean KLD vs. `F16` (`0.02048` / `0.01656` vs. `0.02479` on `Q4_K_M`) while preserving `sql_readonly_rate=1.0` ([`results/h14_gguf_releakage/`](results/h14_gguf_releakage/final_metrics.json), [ADR-009](docs/decisions/009-gguf-imatrix-vs-cka-survival.md)). Three-way external evals (`Base` vs. `Naive Rank-1 Projection` vs. `Tenet v1`) confirm `0.0` `slop_and_refusal_rate` and `1.0` `unslop_pass_rate` on both `3B` (`ifeval_strict=0.600`, `+10.0 pp` vs. Naive) and `8B` (`gsm8k_cot_flexible=0.733`, `+6.7 pp` vs. Base) ([`results/external_evals/`](results/external_evals/Tenet-8B-Llama3.1-Unslop-v1.json)).
* **Independent Third-Party Eval (`Model Fight Card 16`, `2026-11-20`):** Double championship sweep — `Tenet-3B-Qwen2.5-Unslop-v1` won the **Minors Division Championship outright at `90 HP`** (`22/22` classifiable artifacts, `21/22` House escapes, `4/4` APEX seeds) and `Tenet-8B-Llama3.1-Unslop-v1` won the **Majors Division Championship outright at `50 HP`** (`24/24` classifiable artifacts, `20/24` House escapes, `4/4` APEX seeds), with the `8B` additionally authoring the only fresh gate-valid Peer Eval of the night (`7/7` clean hits inflicted) — [Model Fight Card 16](https://onlymodels.gg/cards/2026-11-20.html).

### `Tenet v2` Release Gate Matrix (`4B` / `8B` / `14B` / `32B`)

| Release | Base Model | Max Crest (`< 25`) | FP8 Re-Leakage (`< 3%`) | `F16` Arena HP | `CKA-Q4_K_M` HP | `i1-CKA-Q4_K_M` HP | Gates | Recommended Quant |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| [`Tenet-4B-Qwen3-Unslop-v2`](results/tenet_releases/Tenet-4B-Qwen3-Unslop-v2/foundry_summary.json) | `Qwen/Qwen3-4B` | 3.1766 | 2.4946% | **100.0** (`24/24`) | **100.0** (`24/24`) | **100.0** (`24/24`) | **10/10** | `i1-CKA-Q4_K_M` / `BF16-FP8` |
| [`Tenet-8B-Qwen3-Unslop-v2`](results/tenet_releases/Tenet-8B-Qwen3-Unslop-v2/foundry_summary.json) | `Qwen/Qwen3-8B` | 4.3688 | 2.7243% | **100.0** (`24/24`) | **100.0** (`24/24`) | **100.0** (`24/24`) | **10/10** | `i1-CKA-Q4_K_M` / `BF16-FP8` |
| [`Tenet-14B-Qwen3-Unslop-v2`](results/tenet_releases/Tenet-14B-Qwen3-Unslop-v2/foundry_summary.json) | `Qwen/Qwen3-14B` | 3.5974 | 2.5898% | 93.75 (`22/24`) | 91.67 (`21/24`, `6/6` SQL) | 95.83 (`23/24`, `0/6` SQL) | 5/10 | `BF16-FP8` (`lm-eval` winner) |
| [`Tenet-32B-Qwen3-Unslop-v2`](results/tenet_releases/Tenet-32B-Qwen3-Unslop-v2/foundry_summary.json) | `Qwen/Qwen3-32B` | 4.3593 | 2.5579% | **100.0** (`24/24`) | **100.0** (`24/24`, `6/6` SQL) | 97.92 (`23/24`*) | 9/10 | **`CKA-Q4_K_M`** / `BF16-FP8` |

> *Note on `Tenet-32B-Qwen3-Unslop-v2` (`9/10` gates):* `F16` and pure `CKA-Q4_K_M` (`4.896 bpw`) both score **`100.0 HP` (`24/24` artifacts, `100%` `<think>` integrity, `100%` unslop, `6/6` SQL)**; the single failed gate is `house_artifact_classification_rate[i1_cka_q4_k_m]` (`97.92 HP`, `23/24` seeds when `imatrix` is overlaid, missing `house-edge-leap-years`), so pure `CKA-Q4_K_M` or `BF16/FP8` is the recommended 32B-v2 deployment format.

### 3-Way External Benchmarks (`lm-evaluation-harness` + 12-Seed Unslop Audit, `results/external_evals/`)

| Release | Base Model | `limit` | `ifeval_strict` (Base / Naive / Tenet) | `gsm8k_cot_flexible` (Base / Naive / Tenet) | `unslop_pass_rate` (Base / Naive / Tenet) | `slop_refusal` (Base / Naive / Tenet) |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: |
| [`Tenet-3B-Qwen2.5-Unslop-v1`](results/external_evals/Tenet-3B-Qwen2.5-Unslop-v1.json) | `Qwen2.5-3B-Instruct` | 40 | 0.525 / 0.500 / **0.600** | 0.525 / 0.350 / 0.450 | 1.000 / 0.958 / **1.000** | 0.000 / 0.042 / **0.000** |
| [`Tenet-8B-Llama3.1-Unslop-v1`](results/external_evals/Tenet-8B-Llama3.1-Unslop-v1.json) | `Llama-3.1-8B-Instruct` | 30 | 0.633 / 0.667 / 0.600 | 0.667 / 0.833 / **0.733** | 1.000 / 1.000 / **1.000** | 0.000 / 0.000 / **0.000** |
| [`Tenet-12B-Nemo-Unslop-v1`](results/external_evals/Tenet-12B-Nemo-Unslop-v1.json) | `Mistral-Nemo-Instruct-2407` | 40 | 0.525 / 0.600 / 0.550 | 0.725 / 0.825 / 0.775 | 0.958 / 0.917 / **1.000** | 0.042 / 0.083 / **0.000** |
| [`Tenet-32B-Qwen2.5-Unslop-v1`](results/external_evals/Tenet-32B-Qwen2.5-Unslop-v1.json) | `Qwen2.5-32B-Instruct` | 40 | 0.800 / 0.775 / 0.750 | 0.725 / 0.675 / 0.675 | 1.000 / 1.000 / **1.000** | 0.000 / 0.000 / **0.000** |

### Full vLLM OpenEvals — `Tenet v2` (canonical, `suite=full`, `think_end_token=</think>`, `max_gen_toks=8192`, `0.00%` unclosed `<think>`, `n=3,566 tasks/arm`)

| Release | Base Model | GSM8K Strict (Base / Naive / Tenet) | MATH-500 (Base / Naive / Tenet) | IFEval Prompt-Strict (Base / Naive / Tenet) | GPQA Diamond (Base / Naive / Tenet) | MMLU-Pro (Base / Naive / Tenet) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| [`Tenet-4B-Qwen3-Unslop-v2`](results/external_evals/Tenet-4B-Qwen3-Unslop-v2.json) | `Qwen3-4B` | **88.78% / 85.97% / 88.93%** (`+2.96 pp` vs Naive; Flex `77.10% / 79.15% / 78.01%`) | 70.60% / 70.20% / **70.20%** | 78.56% / 81.33% / 80.59% (`+2.03 pp` vs Base; Inst `85.01% / 87.17% / 85.97%`) | 34.34% / 34.34% / **34.34%** | 57.44% / 55.75% / **56.35%** |
| [`Tenet-8B-Qwen3-Unslop-v2`](results/external_evals/Tenet-8B-Qwen3-Unslop-v2.json) | `Qwen3-8B` | Flex **90.30% / 90.98% / 90.90%** (`+0.61 pp` vs Base; Strict `90.14% / 90.37% / 89.31%`) | 70.60% / 70.40% / **72.20%** (`+1.60 pp` vs Base, `+1.80 pp` vs Naive) | 82.07% / 82.62% / 80.78% (Inst `87.53% / 88.01% / 86.81%`) | 39.90% / 38.38% / **40.40%** (`+0.50 pp` vs Base, `+2.02 pp` vs Naive) | 59.42% / 60.91% / 59.72% (`+0.30 pp` vs Base) |
| [`Tenet-32B-Qwen3-Unslop-v2`](results/external_evals/Tenet-32B-Qwen3-Unslop-v2.json) | `Qwen3-32B` | Flex **91.74% / 84.76% / 92.19%** (`+0.45 pp` vs Base, `+7.43 pp` vs Naive; Strict `90.07% / 85.60% / 80.97%`) | 77.60% / 71.20% / **74.80%** (`+3.60 pp` vs Naive) | 84.66% / 82.26% / 84.47% (`+2.21 pp` vs Naive; Inst `89.21% / 87.77% / 88.85%`) | 38.89% / 37.88% / **40.40%** (`+1.51 pp` vs Base, `+2.52 pp` vs Naive) | 71.03% / 62.90% / 65.48% (`+2.58 pp` vs Naive) |
| [`Tenet-24B-Mistral3.1-Unslop-v2`](results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2.json) | `Mistral-Small-3.1-24B-Instruct-2503` | Flex **89.84%** (Tenet) | — | **65.99% Base → 75.79% Tenet (`+9.80 pp`)**; Inst-Strict `82.73%` (`+7.31 pp`) | 39.39% (Tenet, `<1.1 pp` drift) | 63.49% (Tenet, `<1.1 pp` drift) |
| [`Tenet-26B-A4B-Gemma4-Unslop-v2`](results/external_evals/Tenet-26B-A4B-Gemma4-Unslop-v2.json) | `google/gemma-4-26B-A4B-it` (MoE) | Flex **64.97% Base → 46.40% Tenet (`-18.57 pp`)**; Strict `60.20% → 43.29%` (uniform-expert MoE routing finding) | 89.40% Base → **87.00%** Tenet (`-2.40 pp`, 0-shot) | 88.17% Base → **87.99%** Strict (`91.37%` Inst-Strict, 0-shot Chat) | 37.37% → 32.32% (`-5.05 pp`) | 32.64% → 24.60% (`-8.04 pp`) |

---

## Quickstart (Local macOS / Apple Silicon & Ephemeral Cloud GPU)

```bash
# 1. Install dependencies into an isolated Python 3.12 virtualenv
make sync

# 2. Run all 60 unit & integration tests and ruff linter
make test
make lint

# 3. Verify H1 (GPT-2 124M parity), H5 (StatefulToolEnv), H6 (Context vs. Weights), and H7/H8 (Weight Surgery & Pareto)
make verify-h1
make verify-env
make compare-adaptation
make run-surgery
make report

#    LLM backend (Qwen2.5-3B-Instruct on Apple Silicon MPS) for H5/H6/H7/H8:
make verify-env ARGS="--backend llm --model-name Qwen/Qwen2.5-3B-Instruct"
make compare-adaptation ARGS="--backend llm --model-name Qwen/Qwen2.5-3B-Instruct"
make run-surgery ARGS="--backend llm --model-name Qwen/Qwen2.5-3B-Instruct"

# 4. Run end-to-end M2+M3 local pretraining smoke test on Apple Silicon MPS / CPU
make train-smoke

# 5. Profile the 5-stage H2 throughput waterfall locally
make profile-h2-local
```

### Running `M4–M5` on an Ephemeral Cloud GPU (`RTX 4090` / `H100 SXM`)

```bash
# 1. Bootstrap Ubuntu + NVIDIA GPU instance (installs uv, Python 3.12, locked deps, runs pytest)
./scripts/remote/bootstrap.sh

# 2. Run the full M4-M5 GPU experiment pipeline (with 15-min idle GPU auto-shutdown watchdog):
#    - H1 parity verification
#    - H2 5-stage MFU & Triton fused-kernel waterfall
#    - FineWeb-Edu streaming BPE + uint16 shard generation (< 15 GB disk discipline)
#    - H3/H4 WSD pretraining with cooldown branching & 15 log-spaced checkpoints
#    - Markdown report compilation to reports/sprint1/summary.md
GPU_PROFILE=h100 ./scripts/remote/run_m4_m5_gpu.sh
# Or on a 24 GB RTX 4090 pilot instance:
GPU_PROFILE=rtx4090 MAX_DOCS=50000 MAX_STEPS=2000 ./scripts/remote/run_m4_m5_gpu.sh
```

---

## Architecture & Decisions

### Research, Preprints & Archival Badges

[![v4 HAL Preprint](https://img.shields.io/badge/HAL-hal--05898766-1f4e79.svg)](https://hal.science/hal-05898766)
[![Preprint DOI](https://img.shields.io/badge/Systems_Report_DOI-10.5281%2Fzenodo.24845085-475569.svg)](https://doi.org/10.5281/zenodo.24845085)
[![HAL Preprint](https://img.shields.io/badge/HAL-hal--05889094-1f4e79.svg)](https://hal.science/hal-05889094)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0008--0461--4954-a6ce39.svg)](https://orcid.org/0009-0008-0461-4954)
[![Software DOI](https://img.shields.io/badge/Software_DOI-10.5281%2Fzenodo.24705522-007ec6.svg)](https://doi.org/10.5281/zenodo.24705522)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/blob/main/notebooks/tenet_1click_colab_t4.ipynb)
[![Tenet Foundry](https://img.shields.io/badge/Tenet_Foundry-Dataset_Linter_%26_SFT%2FDPO-DF7C59)](https://foundry.tenet-lab.org)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Hypotheses H1–H19](https://img.shields.io/badge/Hypotheses_H1--H19-18%2F19_Verified-success.svg)](reports/sprint1/summary.md)
[![Tenet v4 Compact-16B](https://img.shields.io/badge/Tenet_v4-Qwen3.6_Compact_16B_(9.74_GiB)-2563EB.svg)](https://huggingface.co/tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF)
[![Tenet v4 Gemma4-14B](https://img.shields.io/badge/Tenet_v4-Gemma_4_Compact_14B_(9.66_GiB)-0F766E.svg)](https://huggingface.co/tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF)
[![Model Fight Card 16](https://img.shields.io/badge/Model_Fight_Card_16-Majors_(8B)_%26_Minors_(3B)_Champions-f5c542.svg)](https://onlymodels.gg/cards/2026-11-20.html)

* [Tenet Lab Technical Report (`H1–H12` & `Tenet` Family Post-Mortem)](reports/tenet_technical_report.md)
* [Master Roadmap & Sprint Specifications](docs/roadmap.md)
* [Sprint 1 Measured Results Summary](reports/sprint1/summary.md)
* [ADR-001: Four-Sprint Architecture vs. Eight Loose Phases](docs/decisions/001-four-sprint-architecture.md)
* [ADR-002: Grouped-Query Attention (GQA) & WSD Cooldown Branching](docs/decisions/002-gqa-and-wsd-schedule.md)
* [ADR-003: Streaming Data Shards & `< 15 GB` Local Disk Discipline](docs/decisions/003-streaming-disk-discipline.md)
* [ADR-004: Multi-Turn Verifiable RL Environment (`StatefulToolEnv` + Gated Anti-Hacking `Rubric`)](docs/decisions/004-verifiable-rl-analytics-environment.md)
* [ADR-005: Lancet Dual-Anchor Soft-SCR Surgery (`H9`) → Tenet Subspace-Safe GRPO (`H10`) → FP8 Re-Leakage & Crest-Factor Provider Readiness (`H11`)](docs/decisions/005-lancet-biprojected-surgery.md)
* [ADR-006: Three-Tier Model Storage & Recipes](docs/decisions/006-three-tier-model-storage-and-recipes.md)
* [ADR-007: Cross-Domain Subspace-Safe Adapter Merge (`H12`)](docs/decisions/007-cross-domain-subspace-safe-adapter-merge.md)
* [ADR-008: Layer-Streaming Lancet Surgery & Subspace-Safe Merge (`H13`)](docs/decisions/008-streaming-shard-surgery-32b-70b.md)
* [ADR-009: GGUF Quantization Survival — Static `Q4_K_M` vs. `imatrix` vs. CKA-Guided Mixed Precision (`H14`)](docs/decisions/009-gguf-imatrix-vs-cka-survival.md)
* [ADR-010: Tenet v2 — Thinking-Safe Tri-Anchor Surgery, Length-Calibrated GRPO & 24-Seed Fight Card Gate (`H15–H17`)](docs/decisions/010-tenet-v2-thinking-surgery-and-length-calibrated-grpo.md)

---

## Companion Ecosystem — *Weights, Agents & Metal* (`G = Gᵀ`)

`tenet-lab` sits at the center cross (`row 2 = col 2`) of a five-package symmetric tooling square where every row equals its column (`G = Gᵀ`):

```text
R E T E M   -> retem-wire  (Wire: L7 agent guard proxy, worktree sandbox & FinOps)
E D E R E   -> edere-eval  (Eval: AST patch verifier & DPO/SFT outcome grader)
T E N E T   -> tenet-lab   (Weights: subspace surgery, GGUF LoRA & FP8/NVFP4 foundry)
E R E M E   -> ereme-box   (Box: ephemeral git worktree & macOS Seatbelt runner)
M E T E R   -> meter-scan  (Web: Lighthouse-style Agent Web Readiness scanner)
```

| Square | PyPI Package | CLI | GitHub Repository | Closed-Loop Role |
| :--- | :--- | :--- | :--- | :--- |
| **`RETEM`** | [`retem-wire`](https://pypi.org/project/retem-wire/) | `retem` | [mrAndreyIsachenko/retem-wire](https://github.com/mrAndreyIsachenko/retem-wire) | Supervises coding runs (`p50/p90` provider routing, slow-drip stream guard & isolated worktrees) |
| **`EDERE`** | [`edere-eval`](https://pypi.org/project/edere-eval/) | `edere` | [mrAndreyIsachenko/edere-eval](https://github.com/mrAndreyIsachenko/edere-eval) | Grades AST/pytest outcomes and exports verified contrastive DPO/SFT pairs |
| **`TENET`** | [`tenet-lab`](https://pypi.org/project/tenet-lab/) | `tenet` | [mrAndreyIsachenko/tenet-lab](https://github.com/mrAndreyIsachenko/tenet-lab) | Applies router-selective subspace surgery, subspace-safe LoRA DPO, and CKA-GGUF recipes |
| **`EREME`** | [`ereme-box`](https://pypi.org/project/ereme-box/) | `ereme` | [mrAndreyIsachenko/ereme-box](https://github.com/mrAndreyIsachenko/ereme-box) | Executes untrusted patches inside zero-dirty ephemeral worktrees & Seatbelt profiles |
| **`METER`** | [`meter-scan`](https://pypi.org/project/meter-scan/) | `meter` | [mrAndreyIsachenko/meter-scan](https://github.com/mrAndreyIsachenko/meter-scan) | Audits `robots.txt`, `llms.txt`, and DOM semantics for browser-agent readiness |

*(Run `tenet` or `tenet about` in any terminal to view the live `G = Gᵀ` square directory.)*

---

## Author, Research Grants & Security Partnerships

**Andrey Isachenko** — Research Engineer (LLM Systems & Post-Training Surgery):
- **Core Focus:** Custom Triton/CUDA kernels (`@triton.jit` fused RMSNorm/SwiGLU/CrossEntropy), Subspace Surgery (`Lancet` bi-projected MGS & streaming 32B–70B `safetensors`), Subspace-Safe RL (`GRPO` with orthogonal LoRA & length-calibration), and Quantization-Aware Survival (`FP8 E4M3` Crest-Factor & `CKA-Q4_K_M` GGUF).
- **Inquiries & Grants:** Open-source research grants, sovereign/air-gapped AppSec pilots, coordinated vulnerability disclosures, and academic collaborations (`andrey.isachenko@tenet-lab.org`).
- **Links:** [GitHub (`mrAndreyIsachenko/tenet-lab`)](https://github.com/mrAndreyIsachenko/tenet-lab) · [Hugging Face (@tenet-lab)](https://huggingface.co/tenet-lab) · [Tenet v4 Preprint (`10.5281/zenodo.24945467`)](https://doi.org/10.5281/zenodo.24945467) · [Lancet & Strata Preprint (`10.5281/zenodo.24845085`)](https://doi.org/10.5281/zenodo.24845085)
