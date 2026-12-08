---
license: apache-2.0
tags:
  - kernels
  - moe
  - quantization
  - cuda
  - metal
---

# quant-snap-lancet

Fused in-place pruning and snapping for Mixture-of-Experts (MoE) expert
weights. `tenet-lab/quant-snap-lancet` projects each expert row onto a
low-rank subspace of learned `directions`, restores the original row norm,
clamps every 16-element microblock to a crest-factor budget, and optionally
rounds to the NVFP4 (E2M1) grid.

Backends: CUDA (`quant_snap_lancet_cuda`) and Metal
(`quant_snap_lancet_metal`). The Python package also ships an exact PyTorch
reference and a runtime-compiled Metal fallback.

## Usage

```python
import torch
from kernels import get_kernel

kernel = get_kernel("tenet-lab/quant-snap-lancet")

E, R, C, K = 64, 128, 4096, 4
weights = torch.randn(E, R, C, device="cuda", dtype=torch.bfloat16)
directions = torch.randn(K, C, device="cuda")  # orthonormal rows
expert_scales = torch.zeros(E, device="cuda")
expert_scales[:8] = 1.0
crest_out = torch.empty(E, R, device="cuda", dtype=torch.float32)

kernel.quant_snap_lancet_inplace(
    weights,  # (E, R, C) contiguous, mutated in place
    directions,  # (K, C) contiguous, 1 <= K <= 8
    expert_scales,  # (E,) contiguous; 0 disables an expert
    crest_out,  # (E, R) float32, optional
    max_crest=3.20,  # block crest-factor budget
    snap_nvfp4=True,  # snap to the E2M1 grid
)
```

Python signature:

```python
quant_snap_lancet_inplace(
    weights, directions, expert_scales, crest_out=None,
    *, max_crest=3.20, snap_nvfp4=True,
) -> torch.Tensor  # crest_out
```

Only experts with `expert_scales[e] > 0` are touched; the rest are
bit-exact unchanged and report `crest_out[e] == 0`.

## Equations

For an active expert `e` with row `w` and directions `D` (`K x C`), with
`alpha = max(expert_scales[e], 0)`:

```
w_p = w - alpha * (w @ D.T) @ D
eta = ||w||_2 / ||w_p||_2
w_s = eta * w_p
```

Each 16-wide block `b` is clamped to `max_crest * rms(w_s[b])`:

```
rms_b = sqrt(mean(w_s[b]^2) + 1e-8)
w_c[b] = clamp(w_s[b], -max_crest * rms_b, max_crest * rms_b)
```

The per-row crest factor is `max|w_c| / rms(w_c)`.

With `snap_nvfp4=True`, every 16-element microblock gets its own scale
`s_b = clamp(max|w_c[b]| / 6, 1e-6, 448)` and each value is rounded to the
E2M1 grid `{0, 0.5, 1, 1.5, 2, 3, 4, 6} * s_b` with midpoints rounding away
from zero.
