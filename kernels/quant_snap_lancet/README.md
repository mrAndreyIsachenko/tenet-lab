# `tenet-lab/quant-snap-lancet` — Fused In-Place 3D-MoE Subspace Projection & Block-16 Quant-Snap (`CUDA` + `Metal`)

Hugging Face [`kernel-builder`](https://github.com/huggingface/kernels) (`edition = 6`) package providing `quant_snap_lancet_inplace` for CUDA (`cpp-cuda`) and Apple Silicon Metal (`cpp-metal`, plus zero-Xcode `torch.mps.compile_shader` runtime fallback).

During router-selective Mixture-of-Experts calibration (`Tenet v3` / `v4` on `Qwen3.6-35B-A3B`, `Qwen4-35B-A3B`, `Gemma-4-26B-A4B`), eager PyTorch subspace projection and block-16 `NVFP4 (E2M1)` / crest clamping materialize multi-gigabyte intermediate `fp32` buffers across packed 3D expert tensors `(E, R, C)`. `quant_snap_lancet_inplace` fuses four passes in threadgroup shared memory with **zero intermediate global-memory tensor allocations**:

1. **Router-selective hardware early-exit:** Threadgroups assigned to unselected experts (`expert_scales[e] <= 0`) exit immediately without reading or mutating `weights[e]`, guaranteeing bit-exact `0.0` weight drift on untouched experts (`90%–96%` of MoE experts).
2. **Norm-preserving rank-`K` orthogonal subspace projection (`1 <= K <= 8`):** Projects row `w` onto `w_p = w - alpha * (w @ U.T) @ U` in `fp32` and restores original row L2 norm `eta = ||w||_2 / ||w_p||_2`.
3. **Block-16 crest-factor clamp (`H18`):** Clamps each 16-element microblock `b` to `[-max_crest * rms(b), +max_crest * rms(b)]` (default `max_crest = 3.20`) and records per-row post-clamp max crest in `crest_out`.
4. **In-register `NVFP4 (E2M1)` quant-snap (`snap_nvfp4=True`):** Computes per-16-element microblock scale `clamp(absmax / 6.0, 1e-6, 448.0)` and snaps weights in-place to `{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} * scale`.

## Project Layout

```text
kernels/quant_snap_lancet/
├── build.toml                                    # HF kernel-builder (edition = 6, cuda + metal)
├── flake.nix                                     # Determinate Nix flake for kernel-builder
├── CARD.md                                       # Hub kernel card metadata & mathematical spec
├── quant_snap_lancet_cuda/quant_snap_lancet.cu   # CUDA C++ kernel (fp32 / fp16 / bf16)
├── quant_snap_lancet_metal/quant_snap_lancet.metal # Apple Metal compute shader (fp32 / fp16 / bf16)
├── quant_snap_lancet_metal/quant_snap_lancet.mm  # Objective-C++ AOT MPS dispatcher
├── torch-ext/
│   ├── torch_binding.h
│   ├── torch_binding.cpp                         # TORCH_LIBRARY_EXPAND + REGISTER_EXTENSION
│   └── quant_snap_lancet/__init__.py             # Python API, runtime Metal compiler & reference op
└── benchmarks/benchmark.py                       # Synchronized latency & peak memory benchmark
```

## Usage

```python
import torch
from kernels import get_kernel

qsl = get_kernel("tenet-lab/quant-snap-lancet")

weights = torch.randn(128, 2048, 768, device="cuda", dtype=torch.bfloat16)
directions = torch.linalg.qr(torch.randn(768, 3, device="cuda"))[0].T.contiguous()
expert_scales = torch.zeros(128, device="cuda")
expert_scales[:13] = 0.85

crest = qsl.quant_snap_lancet_inplace(
    weights, directions, expert_scales, max_crest=3.20, snap_nvfp4=True
)
```

## Benchmark Summary

Measured on **Apple M4 Pro (`48 GB` Unified Memory, PyTorch `2.15.0` `mps`, `bfloat16`, `rank K = 3`, `max_crest = 3.20`, `snap_nvfp4 = True`)** with `torch.mps.synchronize()` barriers around every timed iteration:

### 1. `E = 128, R = 2048, C = 768` (`384 MiB` packed `bf16` 3D-MoE layer, `9.86%` router-selected experts)

| Implementation | Median (ms) | Speedup vs Unmasked | Speedup vs Masked | Extra Tensor Alloc (MiB) | Mean Abs Diff vs Ref |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Eager Unmasked PyTorch 3D-MoE | `394.31` | `1.00x` | `0.11x` | `+7,202.00` | `0.000e+00` |
| Eager Masked PyTorch Fancy-Indexing | `41.44` | `9.51x` | `1.00x` | `+114.00` (slice `fp32` copy) | `0.000e+00` |
| **Fused In-Place Metal Kernel (`quant_snap_lancet_inplace`)** | **`16.04`** | **`24.58x`** | **`2.58x`** | **`0.00`** | **`8.707e-09`** |

### 2. `E = 256, R = 2048, C = 768` (`768 MiB` packed `bf16` 3D-MoE layer, `4.20%` router-selected experts)

| Implementation | Median (ms) | Speedup vs Unmasked | Speedup vs Masked | Extra Tensor Alloc (MiB) | Mean Abs Diff vs Ref |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Eager Unmasked PyTorch 3D-MoE | `788.49` | `1.00x` | `0.04x` | `+14,873.98` | `0.000e+00` |
| Eager Masked PyTorch Fancy-Indexing | `35.28` | `22.35x` | `1.00x` | `+96.00` (slice `fp32` copy) | `0.000e+00` |
| **Fused In-Place Metal Kernel (`quant_snap_lancet_inplace`)** | **`28.95`** | **`27.24x`** | **`1.22x`** | **`0.00`** | **`1.198e-09`** |

### Reproduce

```bash
pytest -q tests/test_quant_snap_lancet.py
python kernels/quant_snap_lancet/benchmarks/benchmark.py --device auto --dtype bfloat16 --experts 128 --rows 2048 --cols 768 --rank 3 --active-ratio 0.0986
python kernels/quant_snap_lancet/benchmarks/benchmark.py --device auto --dtype bfloat16 --experts 256 --rows 2048 --cols 768 --rank 3 --active-ratio 0.042
```
