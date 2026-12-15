---
license: apache-2.0
tags:
  - kernels
  - moe
  - transformers
  - cuda
  - metal
---

# compact_moe

Fused **Gather-GEMV grouped-MoE** kernels for *compacted* (dense-packed) expert
weights: `gate_up_proj` / `down_proj` stored as single stacked tensors with no
expert padding, so arbitrary expert counts (`E = 13, 19, 37, ...`) and
non-power-of-2 tile shapes are first-class citizens.

Kernel Hub repository: **`tenet-lab/compact-moe`** (version `1`, `edition = 6`).

## Backends

| Backend | Implementation | Used for |
| --- | --- | --- |
| `metal` | AOT Metal (`cpp-metal`) + runtime-compiled Metal shader (`torch.mps.compile_shader`) | Decode (`T * K <= 96` slots) on Apple Silicon |
| `cuda` | Triton `@triton.jit` Gather-GEMV pair, optional AOT `compact_moe_decode_inplace` | Decode on NVIDIA GPUs |
| `torch` | `torch._grouped_mm` grouped GEMM | Prefill (`T * K > 96` slots, bf16) |
| `torch` | `ref_compact_moe_forward` | Numerical reference / CPU fallback |

## Two-stage decode pipeline

1. `moe_gate_up_act_*` — one SIMD-group per output column gathers the routed
   expert gate/up rows, dots them with the token row, applies the activation on
   the gate branch and stores `act(gate) * up` as fp32.
2. `moe_down_reduce_*` — walks the `K` routed experts of each token, dots the
   fp32 intermediate row with the down-projection row and accumulates with the
   fp32 router weight.

No weight copies: expert rows are gathered directly from the packed tensors.

## API

### `compact_moe_forward`

```python
from kernels import get_kernel

compact_moe = get_kernel("tenet-lab/compact-moe", version=1)
out = compact_moe.compact_moe_forward(
    hidden_states,  # (T, H) or (B, S, H)
    gate_up_proj,  # (E, 2I, H) row-major, or (E, H, 2I) when transposed
    down_proj,  # (E, H, I) row-major, or (E, I, H) when transposed
    top_k_index,  # (T, K) int expert ids; id == E is a dropped sentinel
    top_k_weights,  # (T, K) router weights
    act_kind="silu",  # "silu" | "gelu_tanh" | "gelu_erf"
    is_transposed=False,
    decode_max_slots=96,
)
```

Dispatches to the fused decode kernel when `T * K <= decode_max_slots`, to the
`torch._grouped_mm` prefill path above it, and to the pure-`torch` reference
otherwise. Output dtype and shape always match `hidden_states`.

### `compact_moe_experts_forward`

Drop-in `transformers` `ALL_EXPERTS_FUNCTIONS` handler:

```python
compact_moe_experts_forward(experts_module, hidden_states, top_k_index, top_k_weights)
```

Reads `gate_up_proj`, `down_proj`, `act_fn` and `is_transposed` straight off the
`transformers` experts module.

### `kernelize_compact_moe`

```python
from sml.kernels import kernelize_compact_moe

info = kernelize_compact_moe(model, prefer_hub=True)
# {"patched_modules": 2, "expert_counts": [13], "backend": "tenet_compact_moe", "configs": 3}
```

Registers the kernel in `transformers.integrations.moe.ALL_EXPERTS_FUNCTIONS`
under `tenet_compact_moe`, points `config._experts_implementation` (root,
`text_config`, `language_config`) at it, and monkey-patches every module owning
3D `gate_up_proj` / `down_proj` tensors. Modules that already declare
`is_transposed` are left to the backend registry and not patched.

## Validation

- Parity against a vanilla `transformers`-style `one_hot + nonzero` loop for
  `E = 19 / 37`, odd (`H = 38, I = 22`) and vectorized (`H = 64, I = 32`) tiles,
  `silu` (Qwen3 / Qwen3.6) and `gelu_tanh` (Gemma-4), sentinel ids and the
  transposed (Gemma) layout.
- Live Apple Silicon parity in fp32 / fp16 / bf16 for both the decode
  Gather-GEMV path and the `S = 128 > 96` grouped-MM prefill path.

Test suite: `tests/test_compact_moe.py`.

## License

Apache-2.0.
