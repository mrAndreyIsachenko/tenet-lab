# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark: vanilla transformers MoE loop vs batched-MM vs compact-moe.

Usage:
    python kernels/compact_moe/benchmarks/benchmark.py --device auto --dtype bfloat16
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "torch-ext"))

from compact_moe import compact_moe_forward, ref_compact_moe_forward  # noqa: E402

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _act(g: torch.Tensor) -> torch.Tensor:
    return F.silu(g)


def vanilla_forward(
    hidden_states: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Eager per-token loop with one_hot / nonzero routing (transformers style)."""
    tokens, hidden_dim = hidden_states.shape
    num_experts, two_i, _ = gate_up_proj.shape
    inter_dim = two_i // 2
    out = torch.zeros((tokens, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device)
    for t in range(tokens):
        token = hidden_states[t]
        for k in range(top_k_index.shape[1]):
            expert = int(top_k_index[t, k])
            if expert < 0 or expert >= num_experts:
                continue
            weight = float(top_k_weights[t, k])
            gate = gate_up_proj[expert, :inter_dim] @ token
            up = gate_up_proj[expert, inter_dim:] @ token
            fused = _act(gate.float()) * up.float()
            out[t] += (down_proj[expert].float() @ fused) * weight
    return out.to(hidden_states.dtype)


def batched_mm_forward(
    hidden_states: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Gather the routed expert weights and run one batched matmul per stage."""
    tokens, hidden_dim = hidden_states.shape
    top_k = top_k_index.shape[1]
    num_experts = gate_up_proj.shape[0]
    inter_dim = gate_up_proj.shape[1] // 2

    expert_ids = top_k_index.reshape(-1)
    valid = (expert_ids >= 0) & (expert_ids < num_experts)
    safe_ids = torch.where(valid, expert_ids, torch.zeros_like(expert_ids))

    x = hidden_states.repeat_interleave(top_k, dim=0)
    gate_up = gate_up_proj[safe_ids]
    gate = torch.bmm(gate_up[:, :inter_dim], x.unsqueeze(-1)).squeeze(-1)
    up = torch.bmm(gate_up[:, inter_dim:], x.unsqueeze(-1)).squeeze(-1)
    fused = (_act(gate.float()) * up.float()).to(hidden_states.dtype)

    down = down_proj[safe_ids]
    proj = torch.bmm(down, fused.unsqueeze(-1)).squeeze(-1).float()
    proj = proj * top_k_weights.reshape(-1).float().unsqueeze(1) * valid.unsqueeze(1)

    return proj.reshape(tokens, top_k, hidden_dim).sum(1).to(hidden_states.dtype)


def _time(fn, warmup: int, iters: int, device: torch.device) -> list[float]:
    for _ in range(warmup):
        fn()
    _sync(device)
    timings: list[float] = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        _sync(device)
        timings.append((time.perf_counter() - start) * 1e3)
    return timings


def _table(rows: list[tuple[str, float, float, float, float]]) -> str:
    lines = [
        "| Implementation | Median (ms) | Speedup | Max abs diff | Mean abs diff |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, median, speedup, max_diff, mean_diff in rows:
        lines.append(
            f"| {name} | {median:.3f} | {speedup:.2f}x | {max_diff:.3e} | {mean_diff:.3e} |"
        )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> None:
    device = _resolve_device(args.device)
    dtype = DTYPES[args.dtype]
    torch.manual_seed(0)

    num_experts = args.experts
    hidden_dim = args.hidden
    inter_dim = args.inter
    top_k = args.top_k

    gate_up_proj = (torch.randn(num_experts, 2 * inter_dim, hidden_dim) * 0.02).to(
        device=device, dtype=dtype
    )
    down_proj = (torch.randn(num_experts, hidden_dim, inter_dim) * 0.02).to(
        device=device, dtype=dtype
    )

    for token_count in [int(t) for t in args.tokens.split(",") if t.strip()]:
        hidden_states = torch.randn(token_count, hidden_dim, device=device, dtype=dtype)
        top_k_index = torch.randint(0, num_experts, (token_count, top_k), device=device)
        top_k_weights = torch.softmax(
            torch.randn(token_count, top_k, device=device, dtype=torch.float32), dim=-1
        )

        reference = ref_compact_moe_forward(
            hidden_states.float(),
            gate_up_proj.float(),
            down_proj.float(),
            top_k_index,
            top_k_weights,
        )

        candidates = [
            ("Vanilla eager (one_hot + loop)", vanilla_forward),
            ("Batched MM (expert gather)", batched_mm_forward),
            ("compact_moe_forward", compact_moe_forward),
        ]

        rows: list[tuple[str, float, float, float, float]] = []
        baseline = None
        for name, fn in candidates:
            result = fn(hidden_states, gate_up_proj, down_proj, top_k_index, top_k_weights).float()
            diff = (result - reference).abs()
            timings = _time(
                lambda fn=fn, hs=hidden_states, ti=top_k_index, tw=top_k_weights: fn(
                    hs, gate_up_proj, down_proj, ti, tw
                ),
                args.warmup,
                args.iters,
                device,
            )
            median = statistics.median(timings)
            if baseline is None:
                baseline = median
            rows.append(
                (
                    name,
                    median,
                    baseline / median if median > 0 else 0.0,
                    float(diff.max()),
                    float(diff.mean()),
                )
            )
            del result, diff

        print(
            f"\n### tokens={token_count} E={num_experts} H={hidden_dim} "
            f"I={inter_dim} K={top_k} ({device.type}/{args.dtype})\n"
        )
        print(_table(rows))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPES))
    parser.add_argument("--experts", type=int, default=76)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--inter", type=int, default=768)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tokens", default="1,8,64")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
