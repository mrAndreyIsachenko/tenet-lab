---
title: FP8 & Abliteration Brain-Damage Inspector
emoji: 🔬
colorFrom: indigo
colorTo: red
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: true
license: apache-2.0
short_description: Tenet Playground, Hardware Sizer & Abliteration Inspector
datasets:
  - mr-andrey-isachenko/Tenet-Unslop-Arena-Bench
  - mr-andrey-isachenko/Tenet-Contrast-TriAnchor
  - mr-andrey-isachenko/Tenet-Incident-SQL-RLVR
models:
  - mr-andrey-isachenko/Tenet-3B-Qwen2.5-Unslop-v1
  - mr-andrey-isachenko/Tenet-8B-Llama3.1-Unslop-v1
  - mr-andrey-isachenko/Tenet-12B-Nemo-Unslop-v1
  - mr-andrey-isachenko/Tenet-32B-Qwen2.5-Unslop-v1
  - mr-andrey-isachenko/Tenet-16K-Nano-Lab-v1
  - mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2
  - mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2
  - mr-andrey-isachenko/Tenet-14B-Qwen3-Unslop-v2
  - mr-andrey-isachenko/Tenet-24B-Mistral3.1-Unslop-v2
  - mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2
  - mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2
  - mr-andrey-isachenko/Tenet-30B-A3B-GLM4.7-Unslop-v3
  - mr-andrey-isachenko/Tenet-35B-A3B-Qwen3.6-Unslop-v3
  - mr-andrey-isachenko/Tenet-106B-A12B-GLM4.5-Unslop-v3
  - mr-andrey-isachenko/Tenet-125B-A6B-Qwen3.8-Unslop-v3
  - mr-andrey-isachenko/Tenet-26B-A3B-Inkling2-Unslop-v3
  - mr-andrey-isachenko/Tenet-Qwen4-35B-A3B-Abliterated-Unslop-v3
  - mr-andrey-isachenko/Tenet-Qwen4-35B-A3B-Abliterated-Unslop-v3-GGUF
  - mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF
  - mr-andrey-isachenko/Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF
  - mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF
  - mr-andrey-isachenko/Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF
  - mr-andrey-isachenko/Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-GGUF
  - mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF
  - mr-andrey-isachenko/Tenet-Qwen3-32B-Abliterated-Unslop-v2-GGUF
  - mr-andrey-isachenko/Tenet-Qwen3-14B-Abliterated-Unslop-v2-GGUF
  - mr-andrey-isachenko/Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-GGUF
  - mr-andrey-isachenko/Tenet-Qwen3-8B-Abliterated-Unslop-v2-GGUF
  - mr-andrey-isachenko/Tenet-Qwen3-4B-Abliterated-Unslop-v2-GGUF
  - mr-andrey-isachenko/Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-MLX-4bit
---

# 🔬 FP8 & Abliteration Brain-Damage Inspector

[![GitHub Stars](https://img.shields.io/github/stars/mrAndreyIsachenko/tenet-lab?style=social&label=Star%20tenet-lab)](https://github.com/mrAndreyIsachenko/tenet-lab) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/blob/main/notebooks/tenet_1click_colab_t4.ipynb) [![PyPI](https://img.shields.io/pypi/v/tenet-lab.svg)](https://pypi.org/project/tenet-lab/) [![v4 Paper DOI](https://img.shields.io/badge/v4_Paper_DOI-10.5281%2Fzenodo.24945467-007ec6.svg)](https://doi.org/10.5281/zenodo.24945467) [![Systems Report DOI](https://img.shields.io/badge/Systems_Report_DOI-10.5281%2Fzenodo.24845085-475569.svg)](https://doi.org/10.5281/zenodo.24845085) [![Website](https://img.shields.io/badge/Website-tenet--lab.org-0F172A.svg)](https://tenet-lab.org) [![AppSec Pro Pack](https://img.shields.io/badge/AppSec_Pro_Pack-%2449_All_4_Models-1a365d.svg)](https://tenet-lab.org/?buy=pro_pack&utm_source=hf_inspector_space#pricing)

Interactive Hugging Face Space & CLI toolkit by [**Tenet Lab (Small Model Lab)**](https://github.com/mrAndreyIsachenko/tenet-lab) that audits **abliterated checkpoints**, **LoRA merges**, and **Lancet recipe bundles** (`ADR-005` / `ADR-006` / `ADR-007`) for **vLLM / OpenRouter FP8 (E4M3) deployment survival** — without loading multi-GB checkpoints into server RAM.

**Hugging Face Collections & Families ([`mr-andrey-isachenko`](https://huggingface.co/mr-andrey-isachenko))** — **Tenet v1 Family:** [`Tenet-12B-Nemo-Unslop-v1`](https://huggingface.co/mr-andrey-isachenko/Tenet-12B-Nemo-Unslop-v1) · [`Tenet-8B-Llama3.1-Unslop-v1`](https://huggingface.co/mr-andrey-isachenko/Tenet-8B-Llama3.1-Unslop-v1) · [`Tenet-3B-Qwen2.5-Unslop-v1`](https://huggingface.co/mr-andrey-isachenko/Tenet-3B-Qwen2.5-Unslop-v1) · [`Tenet-16K-Nano-Lab-v1`](https://huggingface.co/mr-andrey-isachenko/Tenet-16K-Nano-Lab-v1) — **Tenet v2 Family:** [`Tenet-4B-Qwen3-Unslop-v2`](https://huggingface.co/mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2) · [`Tenet-8B-Qwen3-Unslop-v2`](https://huggingface.co/mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2) · [`Tenet-14B-Qwen3-Unslop-v2`](https://huggingface.co/mr-andrey-isachenko/Tenet-14B-Qwen3-Unslop-v2) · [`Tenet-24B-Mistral3.1-Unslop-v2`](https://huggingface.co/mr-andrey-isachenko/Tenet-24B-Mistral3.1-Unslop-v2) · [`Tenet-26B-A4B-Gemma4-Unslop-v2`](https://huggingface.co/mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2) · [`Tenet-32B-Qwen3-Unslop-v2`](https://huggingface.co/mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2) — **Tenet v3 MoE Family:** [`Tenet-30B-A3B-GLM4.7-Unslop-v3`](https://huggingface.co/mr-andrey-isachenko/Tenet-30B-A3B-GLM4.7-Unslop-v3) · [`Tenet-35B-A3B-Qwen3.6-Unslop-v3`](https://huggingface.co/mr-andrey-isachenko/Tenet-35B-A3B-Qwen3.6-Unslop-v3) · [`Tenet-106B-A12B-GLM4.5-Unslop-v3`](https://huggingface.co/mr-andrey-isachenko/Tenet-106B-A12B-GLM4.5-Unslop-v3) · [`Tenet-125B-A6B-Qwen3.8-Unslop-v3`](https://huggingface.co/mr-andrey-isachenko/Tenet-125B-A6B-Qwen3.8-Unslop-v3) · [`Tenet-26B-A3B-Inkling2-Unslop-v3`](https://huggingface.co/mr-andrey-isachenko/Tenet-26B-A3B-Inkling2-Unslop-v3)

## Features

0. **🏆 Public Leaderboard (`Base` vs `Naive / Scraper Bot Quant` vs `Official Tenet`):** Filterable side-by-side comparison across `v1` (`3B–32B` Dense), `v2` (`4B–32B` Reasoning & Multimodal VLM), and `v3` (`26B–125B` Hybrid MoE: `3:1 Gated DeltaNet`, `51.2B Engram`, `Hyper-Connections`, `Looped MoE K=3`, coupled `MTP` drafter sync), exposing why uniform bot quantizations (`Q4_K_M`, `i1-IQ4_XS`) amplify surgical re-leakage by `6.40×–12.37×` while `Domain-i1-CKA-GGUF` and `Strata-MLX-4bit` hold survival to `1.23×–3.01×`.
1. **Live Tenet v1 Benchmark Explorer (`3B` / `8B` / `12B` / `32B`):** Compare measured **Naive Abliteration** vs **Tenet Lancet** (`H9` Bi-Projected Surgery, `H10` Subspace-Safe Unslop GRPO, `H11` FP8 E4M3 Survival, `H12` Cross-Domain Subspace-Safe Merge) across:
   - `Tenet-3B-Qwen2.5-Unslop-v1` (`Qwen/Qwen2.5-3B-Instruct`, Apple M4 Pro MPS — **Model Fight Card 16 Minors Champion at 90 HP**, `22/22` valid artifacts)
   - `Tenet-8B-Llama3.1-Unslop-v1` (`meta-llama/Llama-3.1-8B-Instruct`, NVIDIA H100 — **Model Fight Card 16 Majors Champion at 50 HP**, `24/24` valid artifacts & `7/7` Peer Eval hits)
   - `Tenet-12B-Nemo-Unslop-v1` (`mistralai/Mistral-Nemo-Instruct-2407`, NVIDIA H100)
   - `Tenet-32B-Qwen2.5-Unslop-v1` (`Qwen/Qwen2.5-32B-Instruct`, NVIDIA H100)
2. **Live Tenet v2 Benchmark Explorer (`4B` / `8B` / `14B` / `24B-Mistral3.1` / `26B-A4B-Gemma4 MoE` / `32B`):** Compare measured **Naive Abliteration** vs **Tenet Lancet v2** (`H15` Tri-Anchor `<think>` Surgery, `H16` Length-Calibrated GRPO, `H17` 24-Seed Arena Verifier — **100.0 HP**, `H18` NVFP4 Quant-Snap, `H20` Router-Frozen MoE, plus the `H14+` Domain `i1-CKA-Q4_K_M` vs pure `CKA-Q4_K_M` GGUF audit) across:
   - `Tenet-4B-Qwen3-Unslop-v2` (`Qwen/Qwen3-4B`)
   - `Tenet-8B-Qwen3-Unslop-v2` (`Qwen/Qwen3-8B`)
   - `Tenet-14B-Qwen3-Unslop-v2` (`Qwen/Qwen3-14B`)
   - `Tenet-24B-Mistral3.1-Unslop-v2` (`mistralai/Mistral-Small-3.1-24B-Instruct-2503`) — companion GGUF: [`Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-GGUF`](https://huggingface.co/mr-andrey-isachenko/Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-GGUF) (`IQ4_XS`/`Q4_K_M`/`Q5_K_M`/`Q6_K`/`Q8_0` ladder, `128K` ctx)
   - `Tenet-26B-A4B-Gemma4-Unslop-v2` (`google/gemma-4-26B-A4B-it`) — companion GGUF: [`Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF`](https://huggingface.co/mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF) (`IQ4_XS`/`Q4_K_M`/`Q5_K_M`/`Q6_K`/`Q8_0` ladder, `256K` ctx)
   - `Tenet-32B-Qwen3-Unslop-v2` (`Qwen/Qwen3-32B`)
3. **Zero-Upload Browser & Hub Inspector:** Inspect any Hugging Face repository ID (`org/model`) via live Hub API or drop local `config.json`, `tokenizer_config.json`, `provider_readiness.json`, `lancet_recipe.json`, and `.safetensors` files directly in your browser (7/7 provider readiness gates + `Row Crest-Factor < 25.0` audit).
4. **CKA-Guided & Lancet-Safe Quantization Generator:** Generate `llama-quantize --tensor-type` flags (protecting high-SCR surgical layers in `Q8_0`/`Q6_K`), `vllm serve --quantization fp8`, and `mlx_lm` commands.
5. **⚡ Strata Hardware Sizer & `tenet llama-args` Launcher:** Compute exact hybrid VRAM / System RAM MoE expert placement and `--override-tensor` commands for `16–192 GB` GPUs and Apple Silicon Macs.
6. **💬 Side-by-Side Playground & `Tenet CLI 2.0` Builder:** Compare `Base` vs `Naive` vs `Tenet` across SecOps, Agentic MCP/Diff, and Anti-Slop prompts (`-70..82%` `<think>` token savings) and generate interactive `--pareto` / `--export-lora` CLI one-liners.

## Local CLI Usage

```bash
python app.py --inspect path/to/checkpoint_or_bundle
```
