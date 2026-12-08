#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark for ``quant_snap_lancet``.

Compares three implementations on the same synthetic MoE weights:

* Eager Unmasked PyTorch 3D-MoE (``eager_unmasked=True``).
* Eager Masked PyTorch Fancy-Indexing (``eager_unmasked=False``).
* Fused In-Place Kernel (``quant_snap_lancet_inplace``).

For each it reports the median latency, effective speedup vs the masked
baseline, peak extra device memory and the max absolute diff against the
reference implementation.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

# Make the torch-ext package importable when run from a source checkout.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_TORCH_EXT = _REPO_ROOT / "torch-ext"
if str(_TORCH_EXT) not in sys.path:
    sys.path.insert(0, str(_TORCH_EXT))

from quant_snap_lancet import (  # noqa: E402
    quant_snap_lancet_inplace,
    ref_quant_snap_lancet,
)

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _reset_peak(device: torch.device) -> int:
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
        return int(torch.mps.driver_allocated_memory())
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        return int(torch.cuda.memory_allocated())
    return 0


def _peak_bytes(device: torch.device, baseline: int) -> int:
    if device.type == "mps":
        torch.mps.synchronize()
        peak = int(torch.mps.driver_allocated_memory())
    elif device.type == "cuda":
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated())
    else:
        return 0
    return max(0, peak - baseline)


def _median_ms(
    prepare: Callable[[], None],
    fn: Callable[[], None],
    device: torch.device,
    warmup: int,
    iters: int,
) -> float:
    for _ in range(warmup):
        prepare()
        _sync(device)
        fn()
        _sync(device)
    samples = []
    for _ in range(iters):
        prepare()
        _sync(device)
        start = time.perf_counter()
        fn()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


def _make_inputs(
    E: int,
    R: int,
    C: int,
    K: int,
    active_ratio: float,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(0)
    weights = torch.randn(E, R, C, generator=generator, dtype=torch.float32)
    q, _ = torch.linalg.qr(torch.randn(C, K, generator=generator))
    directions = q.t().contiguous()

    scales = torch.zeros(E, dtype=torch.float32)
    n_active = max(1, int(round(E * active_ratio)))
    scales[:n_active] = 0.5 + 0.5 * torch.rand(n_active, generator=generator)
    scales = scales[torch.randperm(E, generator=generator)]

    return (
        weights.to(device=device, dtype=dtype),
        directions.to(device=device, dtype=torch.float32),
        scales.to(device=device, dtype=torch.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="bfloat16", choices=sorted(_DTYPES))
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--cols", type=int, default=768)
    parser.add_argument("--rank", type=int, default=3)
    parser.add_argument("--active-ratio", type=float, default=0.0986)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--max-crest", type=float, default=3.20)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    device = _resolve_device(args.device)
    dtype = _DTYPES[args.dtype]
    E, R, C, K = args.experts, args.rows, args.cols, args.rank

    weights, directions, scales = _make_inputs(E, R, C, K, args.active_ratio, dtype, device)

    # Reference output used for the accuracy column.
    ref_weights = weights.clone()
    ref_weights, ref_crest = ref_quant_snap_lancet(
        ref_weights,
        directions,
        scales,
        max_crest=args.max_crest,
        snap_nvfp4=True,
    )
    _sync(device)

    work = torch.empty_like(weights)
    crest_buf = torch.empty((E, R), device=device, dtype=torch.float32)

    def prepare() -> None:
        work.copy_(weights)

    def eager_unmasked() -> None:
        ref_quant_snap_lancet(
            work,
            directions,
            scales,
            max_crest=args.max_crest,
            snap_nvfp4=True,
            eager_unmasked=True,
        )

    def eager_masked() -> None:
        ref_quant_snap_lancet(
            work,
            directions,
            scales,
            max_crest=args.max_crest,
            snap_nvfp4=True,
            eager_unmasked=False,
        )

    def fused() -> None:
        quant_snap_lancet_inplace(
            work,
            directions,
            scales,
            crest_out=crest_buf,
            max_crest=args.max_crest,
            snap_nvfp4=True,
        )

    # Pre-compile Metal shader before measuring memory/latency.
    prepare()
    fused()
    _sync(device)

    variants: list[tuple[str, Callable[[], None], Callable[[], torch.Tensor]]] = [
        (
            "Eager Unmasked PyTorch 3D-MoE",
            eager_unmasked,
            lambda: ref_quant_snap_lancet(
                weights.clone(),
                directions,
                scales,
                max_crest=args.max_crest,
                snap_nvfp4=True,
                eager_unmasked=True,
            )[0],
        ),
        (
            "Eager Masked PyTorch Fancy-Indexing",
            eager_masked,
            lambda: ref_quant_snap_lancet(
                weights.clone(),
                directions,
                scales,
                max_crest=args.max_crest,
                snap_nvfp4=True,
                eager_unmasked=False,
            )[0],
        ),
        (
            "Fused In-Place Kernel",
            fused,
            lambda: _fused_output(weights, directions, scales, args.max_crest),
        ),
    ]

    results = []
    baseline_ms = None
    for name, run, produce in variants:
        prepare()
        base = _reset_peak(device)
        run()
        peak_extra = _peak_bytes(device, base)

        latency = _median_ms(prepare, run, device, args.warmup, args.iters)

        out = produce()
        abs_err = (out.to(torch.float32) - ref_weights.to(torch.float32)).abs()
        mean_diff = float(abs_err.mean().item())
        max_diff = float(abs_err.max().item())
        del out, abs_err

        if baseline_ms is None:
            baseline_ms = latency
        results.append(
            {
                "name": name,
                "median_ms": latency,
                "speedup": baseline_ms / latency if latency > 0 else 0.0,
                "peak_extra_mib": peak_extra / (1024.0 * 1024.0),
                "mean_abs_diff": mean_diff,
                "max_abs_diff": max_diff,
            }
        )

    print(
        f"Device: {device} | dtype: {args.dtype} | "
        f"E={E} R={R} C={C} K={K} | active ratio: {args.active_ratio:.4f}"
    )
    print()
    print("| Implementation | Median (ms) | Speedup | Peak extra (MiB) | Mean abs diff |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for row in results:
        print(
            f"| {row['name']} | {row['median_ms']:.3f} | "
            f"{row['speedup']:.2f}x | {row['peak_extra_mib']:.2f} | "
            f"{row['mean_abs_diff']:.3e} |"
        )

    if args.json_out:
        payload = {
            "device": str(device),
            "dtype": args.dtype,
            "experts": E,
            "rows": R,
            "cols": C,
            "rank": K,
            "active_ratio": args.active_ratio,
            "results": results,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _fused_output(
    weights: torch.Tensor,
    directions: torch.Tensor,
    scales: torch.Tensor,
    max_crest: float,
) -> torch.Tensor:
    out = weights.clone()
    quant_snap_lancet_inplace(
        out,
        directions,
        scales,
        max_crest=max_crest,
        snap_nvfp4=True,
    )
    return out


if __name__ == "__main__":
    main()
