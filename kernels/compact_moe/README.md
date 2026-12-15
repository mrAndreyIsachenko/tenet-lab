# `tenet-lab/compact-moe` — Fused Gather-GEMV & Grouped-MM MoE Inference Kernel for Non-Power-of-2 Compacted MoEs (`CUDA` + `Metal`)

Hugging Face [`kernel-builder`](https://github.com/huggingface/kernels) (`edition = 6`) inference kernel accelerating packed 3D Mixture-of-Experts (`Qwen3MoeExperts`, `Qwen3NextExperts` / `Qwen3.6`, `Qwen3VLMoeTextExperts`, `Gemma4TextExperts`) across arbitrary **non-power-of-2 expert counts** produced by `tenet compact` (e.g., `E = 76` or `E = 92` compacted from `128` / `256` experts).

In default `transformers` eager execution on Apple Silicon `MPS` and consumer GPUs, `@use_experts_implementation` runs `one_hot(...).nonzero()` (forcing a blocking GPU-to-CPU synchronization stall on every MoE layer) followed by a Python `for expert_idx in expert_hit:` loop, while `batched_mm` materializes `(T * top_k, 2 * I, H)` duplicate weight copies in memory.

`tenet-lab/compact-moe` eliminates both bottlenecks:

1. **Zero-sync, zero-weight-copy Decode & Speculative/MTP Gather-GEMV (`T * top_k <= 96`):**
   - **Stage 1 (`moe_gate_up_act`):** Vectorized 8-warp / 8-SIMD-group Gather-GEMV streams `gate` and `up` rows directly from `(E, 2 * I, H)` in-place (`0 B` weight duplication) and fuses `SiLU` (`Qwen3` / `Qwen3.6`) or `GELU-tanh` (`Gemma-4`) activation in `fp32` registers.
   - **Stage 2 (`moe_down_reduce`):** Accumulates `down_proj` across all `top_k` routed experts per token in `fp32` registers (**`FP16/FP32` router precision guard**, zero `atomicAdd`, zero `index_add_`).
2. **Zero-copy Device-Sorted Grouped-MM Prefill (`T * top_k > 96`):**
   - Sorts routed token slots purely on GPU (`torch.sort` + `torch.histc`, zero `.nonzero()` CPU sync) and dispatches strided `torch._grouped_mm` without `.transpose(1, 2).contiguous()` weight copies.

## Usage

### 1. One-line `transformers` model acceleration via `tenet-lab`

```python
from transformers import AutoModelForCausalLM
from sml.kernels import kernelize_compact_moe

model = AutoModelForCausalLM.from_pretrained(
    "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4",
    torch_dtype="bfloat16",
    device_map="auto",
)
kernelize_compact_moe(model)  # registers ALL_EXPERTS_FUNCTIONS["tenet_compact_moe"]
```

### 2. Direct loading from Hugging Face Kernel Hub

```python
import torch
from kernels import get_kernel

cmoe = get_kernel("tenet-lab/compact-moe", version=1, trust_remote_code=True)

E, H, I, K = 76, 2048, 768, 8
gate_up = torch.randn(E, 2 * I, H, device="mps", dtype=torch.bfloat16) * 0.02
down = torch.randn(E, H, I, device="mps", dtype=torch.bfloat16) * 0.02
x = torch.randn(1, H, device="mps", dtype=torch.bfloat16)
topk_idx = torch.randint(0, E, (1, K), device="mps")
topk_w = torch.softmax(torch.randn(1, K, device="mps"), dim=-1).to(torch.bfloat16)

out = cmoe.compact_moe_forward(x, gate_up, down, topk_idx, topk_w, act_kind="silu")
```

## Benchmark Summary

Measured on **Apple M4 Pro (`48 GB` Unified Memory, PyTorch `2.15.0` `mps`, `bfloat16`)** on a compacted non-power-of-2 3D-MoE layer (`E = 76, H = 2048, I = 768, top_k = 8`) with `torch.mps.synchronize()` barriers around every timed iteration:

| Workload (`E = 76, H = 2048, I = 768, K = 8`) | Vanilla Eager (`one_hot` + loop) | Batched-MM (`expert gather`) | **`tenet-lab/compact-moe`** | Speedup vs Eager | Mean Abs Diff vs FP32 Ref |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Single-Token Decode (`T = 1`)** | `4.580 ms` (`8.028 ms` full HF block) | `4.302 ms` | **`0.524 ms`** | **`8.74x` (`15.3x` HF)** | **`1.531e-04`** |
| **Speculative / MTP Decode (`T = 8`)** | `28.632 ms` (`35.694 ms` full HF block) | `31.203 ms` | **`2.102 ms`** | **`13.62x` (`17.0x` HF)** | **`1.478e-04`** |
| **Prefill (`T = 64`)** | `222.413 ms` | `242.710 ms` | **`4.348 ms`** | **`51.15x`** | **`3.778e-04`** |

### Reproduce

```bash
pytest -q tests/test_compact_moe.py
python kernels/compact_moe/benchmarks/benchmark.py --device auto --dtype bfloat16 --experts 76 --hidden 2048 --inter 768 --top-k 8 --tokens 1,8,64
```
