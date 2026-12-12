---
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
  - tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF
  - tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF
  - tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF
  - tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF
  - tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF
  - tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF
tags: ["moe", "gguf", "llama.cpp", "model-compression", "appsec", "devsecops", "edge-ai"]
---

# Tenet v4 VRAM Sizer & Air-Gapped SecGym Explorer

Fully client-side, zero-cold-start static Space: no backend, no external CDN script, no telemetry.

## Tab 1 — VRAM & PLE-Split Sizer (`tenet fit`)

Pick a hardware preset (8 GB laptop, 12 GB RTX 3060/4070, 16 GB RTX 4060 Ti / Mac M3, 24 GB RTX 3090/4090, 36 GB Mac M3/M4 Pro), then tune GPU VRAM, host RAM, backend, quant, context and KV-cache quantization. The estimate uses the exact `tenet fit` constants (`BPW_BY_QUANT`, `KV_BYTES_PER_ELEM`, `RUNTIME_OVERHEAD_GIB=0.65`, memory-bandwidth table, `0.58` kernel efficiency) and emits a copy-ready `llama-server` plus `tenet fit` command.

## Tab 2 — Air-Gapped SecGym & 11-GHSA Explorer

Compare Bandit, Semgrep OSS, the Tenet AST scanner and the closed-loop AppSec-Pro v4 adapter on the 8 embedded cleanroom episodes (`CWE-22 / 918 / 89 / 639`, each with a paired-safe twin). Vulnerable episodes require a RED->GREEN patch; paired-safe twins must be abstained with zero false-positive diff. The advisory table renders all `11` tracked GHSAs (`1` published, `10` in 90-day PVR triage).

## Install

```bash
pip install -U "tenet-lab>=0.3.11"
tenet fit tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF --vram 16 --quant Q4_K_M
tenet audit ./my-service --scan-only --sarif-out audit.sarif.json
```

- PyPI [`tenet-lab`](https://pypi.org/project/tenet-lab/) (`v0.3.11+`) · GitHub [https://github.com/mrAndreyIsachenko/tenet-lab](https://github.com/mrAndreyIsachenko/tenet-lab) · Website [https://tenet-lab.org](https://tenet-lab.org)
- Zenodo v4 [`10.5281/zenodo.24945467`](https://doi.org/10.5281/zenodo.24945467) · Zenodo v3 [`10.5281/zenodo.24845085`](https://doi.org/10.5281/zenodo.24845085) · [Tenet v4 Collection](https://huggingface.co/collections/tenet-lab/tenet-v4-compact-moe-edge-cka-gguf-and-air-gapped-appsec-6b19215fdd229aa9a132f55c)
- SecGym `16` episodes · `87.5%` overall pass@4 · `100.0%` Paired-SAFE abstention

## Official Tenet v4 releases

- **[Qwen4-16B-A3B Compact v4](https://huggingface.co/tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF)** — `256->112 REAP+KL Compact Qwen4 MoE with GPU Backbone + CPU PLE/Engram Split` (`Apache-2.0`, GSM8K `95.0%` / HumanEval `88.3%`, retention `95.7%`).
- **[Qwen3.6-16B-A3B Compact v4](https://huggingface.co/tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF)** — `35.95B->17.37B (-51.7%) REAP Compact MoE with NextN MTP + mmproj VLM` (`Apache-2.0`, GSM8K `91.7%` / HumanEval `90.0%`, retention `96.5%`).
- **[Gemma-4-14B-A4B Compact v4](https://huggingface.co/tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF)** — `25.81B->15.81B (-38.7%) US/EU Apache-2.0 Compact Gemma-4 MoE + mmproj VLM` (`Apache-2.0`, GSM8K `95.0%` / HumanEval `96.7%`, retention `95.8%`).
- **[Qwen4-35B-A3B Full v4](https://huggingface.co/tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF)** — `Full 256-expert Qwen4-35B-A3B with GPU Backbone + Host-RAM PLE Split & MTP` (`Apache-2.0`, GSM8K `100.0%` / HumanEval `91.7%`, retention `100.0%`).
- **[Gemma-4-E4B Edge v4](https://huggingface.co/tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF)** — `<5 GiB US/EU Apache-2.0 Edge VLM (0.0 PLE drift, AppSec-Pro v4 ready)` (`Apache-2.0`, GSM8K `86.7%` / HumanEval `88.3%`, retention `99.1%`).
- **[Qwen3.5-4B Edge v4](https://huggingface.co/tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF)** — `2.4-4.3 GiB Terse-Reasoning Edge GGUF (20.6-word CoT, 83.3% SecGym vuln_pass@4)` (`Apache-2.0`, GSM8K `85.0%` / HumanEval `86.7%`, retention `98.8%`).
