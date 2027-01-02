---
title: 'Tenet Lab: Reproducible Local LLM Subspace Surgery, Streaming MoE Compaction, CKA-Guided Quantization, and Air-Gapped Vulnerability Auditing'
tags:
  - Python
  - large language models
  - mixture of experts
  - model compression
  - quantization
  - static analysis
  - cybersecurity
authors:
  - name: Andrey Isachenko
    orcid: 0009-0008-0461-4954
    corresponding: true
    affiliation: 1
affiliations:
  - name: Tenet Lab, Independent Researcher, Dubai, United Arab Emirates
    index: 1
date: 10 December 2026
bibliography: paper.bib
---

# Summary

Tenet Lab (`tenet-lab` `v0.4.5`, `Apache-2.0`) is an open-source Python toolkit and research framework for adapting, compressing, quantizing, and evaluating open-weight language models on local hardware [@isachenko2026tenet_software]. It ships two equivalent command-line entry points, `tenet` and `sml`, that wrap the same `sml` library (with optional zero-dependency Sator Square companion extras `tenet-lab[audit]` and `tenet-lab[sator]` linking `ereme-box`, `edere-eval`, `retem-wire`, and `meter-scan`), so a researcher can move from an unmodified checkpoint to a deployable artifact without sending proprietary code, prompts, or evaluation corpora to a hosted API. The project targets a concrete hardware reality: most academic groups and defensive security teams operate workstations with 8-16 GiB of accelerator memory, not clusters of datacenter GPUs. Tenet Lab therefore treats memory as a first-class constraint. Every subcommand, from `tenet build`, `tenet fit`, and `tenet compact` to `tenet quant`, `tenet audit`, `tenet inspect`, `tenet doctor`, and `tenet lint`, runs offline by default, emits deterministic manifests, and produces native artifacts for established inference engines rather than a new runtime. The result is a reproducible pipeline for low-resource model customization that a reviewer can re-execute end to end from a versioned manifest.

# Statement of need

Two practical gaps motivate Tenet Lab. First, sparse Mixture-of-Experts (MoE) models deliver strong quality per unit of compute [@fedus2022switch], but their parameter counts place them out of reach of the 8-16 GiB workstations that dominate academic and small-team settings; structured expert pruning [@lasby2025reap] can close that gap, yet the tooling to do it reproducibly, with pinned numeric anchors and verified behavioral parity, is scattered across bespoke scripts. Second, defensive security teams increasingly need local models for code review and patch generation, but they cannot route confidential repositories through hosted APIs. Tenet Lab unifies four workflows that are usually separate projects: false-refusal calibration on benign dual-use security workloads, using a single-direction intervention validated through representation similarity [@arditi2024refusal; @kornblith2019similarity]; memory-bounded MoE compaction; post-training quantization that preserves accuracy at 3-4 bits per weight [@frantar2023gptq; @lin2024awq]; and sandbox-verified vulnerability patching in which every proposed fix must turn a failing reproducer green. The unifying requirement is reproducibility [@isachenko2026tenet_software]: each stage writes a deterministic manifest, so a reviewer can rebuild an artifact and compare it against the published numbers.

# State of the field

Tenet Lab does not re-implement inference. It emits native artifacts for the engines practitioners already run: quantized GGUF files with per-tensor `--tensor-type` overrides and hybrid GPU/CPU offload flags for `llama.cpp` [@gerganov2023llamacpp]; MLX arrays whose `quant_predicate` encodes a mixed-precision policy per module [@hannun2023mlx]; and standard PEFT LoRA adapters [@hu2022lora]. Compression research is served by LLM Compressor [@llmcompressor2024], model merging by MergeKit with TIES-style interference resolution [@yadav2023ties; @goddard2024mergekit], and evaluation by lm-evaluation-harness [@gao2024lmeval]. Researchers should contribute upstream to those projects rather than duplicate them, and Tenet Lab's own tests assert compatibility with their on-disk formats.

Three capabilities are absent from any single-purpose tool above, and they are where Tenet Lab contributes. (i) Anchor-orthogonal subspace projection: `Lancet` removes or re-weights a target direction while `Strata` applies tier-aware surgery across MoE experts, both composing exactly as rank-r QR-SVD adapters, with coupled Multi-Token Prediction (MTP) speculative drafter synchronization so drafter and target stay aligned [@arditi2024refusal; @gloeckle2024better; @isachenko2026tenet_v3]. (ii) Streaming REAP compaction: expert importance is scored shard by shard in constant memory, pruned against pinned numeric anchor tiers, and followed by speculative-head parity checks [@lasby2025reap; @isachenko2026tenet_v4]. (iii) Execution-gated remediation: `tenet audit` and the SecGym harness train patch policies with Paired-SAFE preference optimization and RLVR calibration, accepting a patch only when an offline reproducer transitions from red to green [@rafailov2023dpo; @shao2024deepseekmath]. Each is a research contribution with a reference implementation, not a wrapper.

# Software design

Architectural choices follow from the memory constraint. The core installs only `numpy`, `gguf`, `huggingface-hub`, `pyyaml`, and `rich`; GPU kernels, surgery paths, and evaluation harnesses live in optional dependency groups, so `tenet fit`, `tenet inspect`, `tenet llama-args`, and `tenet lint` run on a laptop without downloading multi-gigabyte weights.

`tenet compact` streams `safetensors` shard by shard in constant memory. Applied to a 35.95B-parameter MoE, it produces a 17.37B-parameter model (-51.69% parameters), pruning 256 to 112 routed experts across 40 backbone blocks plus the `blk.40` NextN MTP head. The resulting CKA-Q4_K_M build is 9.74 GiB and the CKA-IQ3_M build is 7.23 GiB, both retaining 96.5% of baseline coding and math accuracy. Mixed-precision assignment is guided by centered kernel alignment [@kornblith2019similarity], which identifies layers whose representations tolerate lower precision with the least distortion.

Subspace surgery composes exactly: adapters are formed as rank-r QR-SVD factors whose measured subspace releakage stays at or below 5.21e-9, so a projected direction does not silently return after merging. Every stage writes a `tenet.inspector.v1` JSON manifest recording hashes, shapes, seeds, and dependency versions, and `tenet lint` and `tenet doctor` validate those manifests and the local toolchain before expensive work begins.

# Research impact statement

Tenet Lab has produced artifacts beyond the package itself. Companion systems and AppSec preprints are archived on Zenodo and HAL [@isachenko2026tenet_v3; @isachenko2026tenet_v4]. The audit pipeline has yielded 21 coordinated upstream security disclosures, 1 Critical, 12 High, and 8 Medium, each verified by an air-gapped red-to-green reproducer transition with zero regressions; 6 are public as advisories GHSA-r6vv-4vqv-8m75 on oaslananka/kicad-mcp-pro, GHSA-84cg-xg5p-gpwq on node9-ai/node9-proxy, GHSA-fgqh-p4hj-c77j, GHSA-7m9v-8239-vr8w, and GHSA-rffh-2qh9-g6m6 on haris-musa/excel-mcp-server, and GHSA-8j96-42rf-pxww on zzet/gortex, while 15 remain in 90-day GitHub Private Vulnerability Reporting triage.

On the benchmark side, SecGym contains 16 episodes: 12 vulnerable and 4 paired-SAFE twins. The reference configuration reaches 87.5% overall `pass@4`, 83.3% vulnerable `pass@4`, and 66.7% vulnerable `pass@1`, while paired-SAFE abstention is 100.0% at a mean chain-of-thought length of 25.3 words. External adoption is measurable on Hugging Face: more than 290,000 direct 30-day checkpoint downloads across the Tenet model family, plus 29 independent third-party community quantizations exceeding 185,000 additional downloads.

# AI usage disclosure

Generative AI tools assisted this project and this manuscript. Anthropic Claude, Google Gemini, and DeepSeek coding assistants, each operating under transactional worktree supervision with human review gates, contributed boilerplate scaffolding, test-harness generation, documentation refactoring, and copy-editing of the manuscript. The human author conceived all algorithms and mathematical formulations, designed every experiment and security verification protocol, and manually verified all code, benchmark numbers, disclosures, and text. No AI system is an author, and every claim in this paper was checked against a reproducible artifact.

# Acknowledgements

Tenet Lab is independently developed and self-funded, with no institutional or industry sponsorship. The author thanks the maintainers of `llama.cpp`, MLX, LLM Compressor, MergeKit, and lm-evaluation-harness, the wider open-weight community whose released checkpoints made this work possible, and the upstream security maintainers who engaged with coordinated disclosures.

Conflict of interest: the `tenet-lab` software package and all Stage-1 community artifacts described here are 100% open source under Apache-2.0 and are complete without any commercial component. Tenet Lab separately offers optional commercial Stage-2 `AppSec-Pro` domain adapter weights; no commercial add-on is required to install, test, or reproduce any feature of `tenet-lab`.

# References
