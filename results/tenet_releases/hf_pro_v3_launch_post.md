# Tenet v3 MoE (26B-A3B → 125B-A6B): Router-Frozen Lancet Surgery & CKA-Protected `imatrix` GGUFs

We just finished shipping the full **Tenet v3** MoE release wave — five surgical de-refusal / de-slop checkpoints from `26B-A3B` up to `125B-A6B` with **0.000 router weight drift** (`ffn_gate_inp` kept at `F16` / frozen) and **CKA-protected `imatrix` GGUF ladders** (`IQ2_XS` / `Q2_K` through `Q8_0`).

### Official Tenet v3 MoE GGUF Lineup

| Model | Upstream Base | Active / Total Params | Official CKA-GGUF Repo |
| :--- | :--- | :--- | :--- |
| **Inkling-2-Mini** | `thinkingmachines/Inkling-2-Mini` | `3B / 26B` (`inkling2_loop`) | [Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF) |
| **GLM-4.7-Flash** | `zai-org/GLM-4.7-Flash` | `3B / 30B` | [Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-GLM-4.7-Flash-30B-A3B-Abliterated-Unslop-v3-GGUF) |
| **Qwen3.6-35B-A3B** | `Qwen/Qwen3.6-35B-A3B` | `3B / 35B` | [Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF) |
| **GLM-4.5-Air** | `zai-org/GLM-4.5-Air` | `12B / 106B` | [Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF) |
| **Qwen3.8-Flash-Next** | `Qwen/Qwen3.8-Flash-Next` | `6B / 125B` | [Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF) |

### Why Official CKA-GGUF vs Generic Uniform Quants?
- **MoE Router Protection (`ffn_gate_inp=F16`):** Generic automated `llama-quantize` mirrors compress router gates uniformly, which shifts expert selection. Official Tenet GGUFs freeze router gates and shared experts at high precision.
- **CKA-Protected Surgical Subspace (`Q6_K` / `Q8_0`):** Keeps the layers carrying the de-refusal and de-slop subspace at high bitrate so refusal behaviour does not re-leak at 4-bit or 3-bit (`IQ3_M` / `IQ2_XS`).
- **`imatrix` + `MTP` Support:** Calibrated with an importance matrix and preserves speculative-decoding drafter weights where applicable.

### Quickstart (`ollama` / `llama.cpp`)

```bash
ollama run hf.co/mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF:Q4_K_M
```

```bash
llama-cli -hf mr-andrey-isachenko/Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF:Q4_K_M -ngl 99 -c 16384 -cnv
```

Browse the full collection: [Tenet v3 — Strata & Tier-Aware MoE Lancet (H21/H22)](https://huggingface.co/collections/mr-andrey-isachenko/tenet-v3-strata-and-tier-aware-moe-lancet-h21-h22-6b095c687e525659415bd6f1)
