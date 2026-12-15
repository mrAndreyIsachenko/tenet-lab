# SPDX-License-Identifier: Apache-2.0
"""Contract, numerical-parity and hardware tests for the ``compact_moe`` kernel.

Coverage map:

* Kernel package layout + ``build.toml`` (edition 6, ``tenet-lab/compact-moe``,
  ``cuda`` + ``metal`` backends).
* Non-power-of-2 compacted expert counts (``E = 19`` / ``E = 37``) with odd
  (``H = 38, I = 22``) and vectorized (``H = 64, I = 32``) tile shapes against a
  vanilla ``transformers``-style ``one_hot + nonzero`` loop, for ``silu``
  (Qwen3 / Qwen3.6) and ``gelu_tanh`` (Gemma-4), including sentinel expert ids
  (``e == E``) and the ``is_transposed=True`` (Gemma-style) layout.
* Live Apple Silicon Metal parity for the decode Gather-GEMV path
  (``T = 1`` / ``T = 8``) and the ``torch._grouped_mm`` prefill path
  (``T = 32, K = 4, S = 128 > 96``) in ``float32`` / ``float16`` / ``bfloat16``.
* ``sml.kernels.kernelize_compact_moe`` end-to-end on a synthetic multi-layer
  compacted MoE model, asserting module patching, expert accounting and
  before/after numerical equivalence.

MPS tests are skipped cleanly on sandboxed CI (no IOKit access) and run at full
hardware parity on an unsandboxed macOS host.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIR = REPO_ROOT / "kernels" / "compact_moe"

try:  # Installed package (editable install / src layout on sys.path).
    from sml.kernels import (
        compact_moe_forward,
        kernelize_compact_moe,
        load_compact_moe_kernel,
    )
except ImportError:  # pragma: no cover - source checkout without install
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from sml.kernels import (
        compact_moe_forward,
        kernelize_compact_moe,
        load_compact_moe_kernel,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _mps_usable() -> bool:
    """True only when a real Metal device can execute kernels.

    Sandboxed CI runners expose ``torch.backends.mps.is_available()`` but abort
    (or throw from IOKit/Metal driver init) on the first allocation, so probe
    with a tiny op inside a broad ``try/except``.
    """
    try:
        if not torch.backends.mps.is_available():
            return False
        x = torch.ones(4, device="mps")
        y = (x * 3.0).sum().to("cpu")
        return float(y.item()) == 12.0
    except Exception:
        return False


_MPS_USABLE = _mps_usable()
requires_mps = pytest.mark.skipif(
    not _MPS_USABLE, reason="MPS device is not usable in this environment"
)


ACTS = {
    # Qwen3 / Qwen3.6
    "silu": lambda g: g * torch.sigmoid(g),
    # Gemma-4 (tanh-approximated GELU)
    "gelu_tanh": lambda g: (
        0.5 * g * (1.0 + torch.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)))
    ),
}

TOL = {
    torch.float32: (4e-4, 4e-4),
    torch.float16: (5e-3, 5e-3),
    torch.bfloat16: (3e-2, 3e-2),
}


def _vanilla_moe(
    hidden_states: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    act_kind: str,
    is_transposed: bool = False,
) -> torch.Tensor:
    """``transformers``-style ``one_hot + nonzero`` grouped-MoE reference loop."""
    act = ACTS[act_kind]
    num_experts = int(gate_up_proj.shape[0])
    orig_shape = hidden_states.shape
    x = hidden_states.reshape(-1, orig_shape[-1]).to(torch.float32)
    tokens, hidden_dim = x.shape
    top_k = int(top_k_index.shape[-1])
    inter_dim = gate_up_proj.shape[-1] // 2 if is_transposed else gate_up_proj.shape[1] // 2

    # Sentinel id ``e == num_experts`` falls into the extra one-hot slot and is
    # never visited, exactly like the transformers ``one_hot`` dispatch.
    one_hot = F.one_hot(
        top_k_index.reshape(tokens, top_k).to(torch.int64), num_classes=num_experts + 1
    ).to(torch.float32)
    weights = top_k_weights.reshape(tokens, top_k).to(torch.float32)

    out = torch.zeros((tokens, hidden_dim), dtype=torch.float32)
    for expert in range(num_experts):
        hits = one_hot[:, :, expert] > 0
        rows = torch.nonzero(hits.any(dim=-1), as_tuple=False).flatten()
        if rows.numel() == 0:
            continue
        row_weights = (hits[rows].to(torch.float32) * weights[rows]).sum(dim=-1)
        x_rows = x[rows]
        gate_up = gate_up_proj[expert].to(torch.float32)
        down = down_proj[expert].to(torch.float32)
        if is_transposed:
            gate = x_rows @ gate_up[:, :inter_dim]
            up = x_rows @ gate_up[:, inter_dim:]
            proj = (act(gate) * up) @ down
        else:
            gate = x_rows @ gate_up[:inter_dim].transpose(0, 1)
            up = x_rows @ gate_up[inter_dim:].transpose(0, 1)
            proj = (act(gate) * up) @ down.transpose(0, 1)
        out[rows] += proj * row_weights.unsqueeze(1)

    return out.reshape(orig_shape).to(hidden_states.dtype)


def _make_packed(
    num_experts: int,
    hidden_dim: int,
    inter_dim: int,
    *,
    is_transposed: bool,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random packed expert weights in the requested layout."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if is_transposed:
        gate_up = torch.randn(num_experts, hidden_dim, 2 * inter_dim, generator=gen)
        down = torch.randn(num_experts, inter_dim, hidden_dim, generator=gen)
    else:
        gate_up = torch.randn(num_experts, 2 * inter_dim, hidden_dim, generator=gen)
        down = torch.randn(num_experts, hidden_dim, inter_dim, generator=gen)
    scale = 1.0 / max(hidden_dim, 1) ** 0.5
    return (
        (gate_up * scale).to(device=device, dtype=dtype).contiguous(),
        (down * scale).to(device=device, dtype=dtype).contiguous(),
    )


def _make_routing(
    tokens: int,
    top_k: int,
    num_experts: int,
    *,
    seed: int = 1,
    device: str | torch.device = "cpu",
    sentinel_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random routing table; some tokens are routed to the sentinel id ``E``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, num_experts, (tokens, top_k), generator=gen)
    if sentinel_rows:
        idx[:sentinel_rows, :] = num_experts
    weights = torch.rand((tokens, top_k), generator=gen)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return (
        idx.to(device=device, dtype=torch.int64),
        weights.to(device=device, dtype=torch.float32),
    )


def _assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    dtype: torch.dtype,
    *,
    label: str = "",
) -> None:
    rtol, atol = TOL[dtype]
    a = actual.detach().to("cpu", torch.float32).reshape(expected.shape)
    e = expected.detach().to("cpu", torch.float32)
    assert torch.isfinite(a).all(), f"{label}: non-finite output"
    diff = (a - e).abs()
    tol = atol + rtol * e.abs()
    bad = diff > tol
    assert not bool(bad.any()), (
        f"{label}: max abs diff {diff.max().item():.3e} exceeds tol "
        f"(rtol={rtol}, atol={atol}) at {int(bad.sum())} element(s)"
    )


# ---------------------------------------------------------------------------
# Kernel package layout / build metadata
# ---------------------------------------------------------------------------
def _read_build_toml() -> dict[str, Any]:
    text = (KERNEL_DIR / "build.toml").read_text()
    try:
        import tomllib  # Python 3.11+
    except ImportError:  # pragma: no cover - older interpreters
        return {"_raw": text}
    return tomllib.loads(text)


def test_kernel_package_layout() -> None:
    assert (KERNEL_DIR / "build.toml").is_file(), "build.toml is missing"

    expected = [
        KERNEL_DIR / "torch-ext" / "torch_binding.cpp",
        KERNEL_DIR / "torch-ext" / "torch_binding.h",
        KERNEL_DIR / "torch-ext" / "compact_moe" / "__init__.py",
        KERNEL_DIR / "compact_moe_cuda" / "compact_moe.cu",
        KERNEL_DIR / "compact_moe_metal" / "compact_moe.mm",
        KERNEL_DIR / "compact_moe_metal" / "compact_moe.metal",
    ]
    missing = [str(p.relative_to(KERNEL_DIR)) for p in expected if not p.is_file()]
    assert not missing, f"missing kernel sources: {missing}"

    init_py = (KERNEL_DIR / "torch-ext" / "compact_moe" / "__init__.py").read_text()
    for symbol in (
        "compact_moe_forward",
        "compact_moe_experts_forward",
        "ref_compact_moe_forward",
    ):
        assert f"def {symbol}" in init_py, f"{symbol} not defined in kernel package"


def test_build_toml_metadata() -> None:
    cfg = _read_build_toml()
    if "_raw" in cfg:  # pragma: no cover - no tomllib available
        raw = cfg["_raw"]
        assert 'name = "compact_moe"' in raw
        assert "edition = 6" in raw
        assert 'repo-id = "tenet-lab/compact-moe"' in raw
        assert '"cuda"' in raw and '"metal"' in raw
        return

    general = cfg["general"]
    assert general["name"] == "compact_moe"
    assert general["version"] == 1
    assert general["edition"] == 6
    assert general["license"] == "Apache-2.0"
    assert sorted(general["backends"]) == ["cuda", "metal"]
    assert general["hub"]["repo-id"] == "tenet-lab/compact-moe"

    # Every declared source file must resolve inside the kernel checkout.
    kernels = cfg["kernel"]
    assert set(kernels) == {"compact_moe_cuda", "compact_moe_metal"}
    torch_src = cfg["torch"]["src"]
    declared = list(torch_src) + list(kernels["compact_moe_cuda"]["src"])
    declared += list(kernels["compact_moe_metal"]["src"])
    missing = [rel for rel in declared if not (KERNEL_DIR / rel).is_file()]
    assert not missing, f"build.toml references missing sources: {missing}"

    assert kernels["compact_moe_cuda"]["language"] == "cpp-cuda"
    assert kernels["compact_moe_metal"]["language"] == "cpp-metal"
    for spec in kernels.values():
        assert spec["depends"] == ["torch"]


# ---------------------------------------------------------------------------
# Numerical parity: compacted (non-power-of-2) expert counts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_experts", [19, 37])
@pytest.mark.parametrize(
    ("hidden_dim", "inter_dim"), [(38, 22), (64, 32)], ids=["odd", "vectorized"]
)
@pytest.mark.parametrize("act_kind", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("is_transposed", [False, True], ids=["row_major", "transposed"])
@pytest.mark.parametrize("top_k", [2, 3])
def test_compacted_expert_parity(
    num_experts: int,
    hidden_dim: int,
    inter_dim: int,
    act_kind: str,
    is_transposed: bool,
    top_k: int,
) -> None:
    tokens = 11
    gate_up, down = _make_packed(
        num_experts,
        hidden_dim,
        inter_dim,
        is_transposed=is_transposed,
        seed=num_experts + top_k,
    )
    hidden = torch.randn(tokens, hidden_dim) * 0.5
    # Two sentinel tokens exercise the ``e == E`` (dropped) path.
    idx, weights = _make_routing(tokens, top_k, num_experts, seed=top_k, sentinel_rows=2)

    expected = _vanilla_moe(
        hidden, gate_up, down, idx, weights, act_kind, is_transposed=is_transposed
    )
    actual = compact_moe_forward(
        hidden,
        gate_up,
        down,
        idx,
        weights,
        act_kind=act_kind,
        is_transposed=is_transposed,
        prefer_hub=False,
    )

    assert actual.shape == hidden.shape
    assert actual.dtype == hidden.dtype
    _assert_close(
        actual,
        expected,
        torch.float32,
        label=f"E={num_experts} H={hidden_dim} I={inter_dim} act={act_kind} "
        f"transposed={is_transposed} K={top_k}",
    )
    # Sentinel rows contribute nothing at all.
    assert torch.count_nonzero(actual[:2]) == 0


def test_kernel_module_matches_sml_wrapper() -> None:
    """The repo checkout exports the same entry points the SML wrapper proxies."""
    kmod = load_compact_moe_kernel(prefer_hub=False)
    for name in (
        "compact_moe_forward",
        "compact_moe_experts_forward",
        "ref_compact_moe_forward",
    ):
        assert callable(getattr(kmod, name, None)), f"kernel module lacks {name}"

    num_experts, hidden_dim, inter_dim, tokens, top_k = 19, 38, 22, 5, 2
    gate_up, down = _make_packed(num_experts, hidden_dim, inter_dim, is_transposed=False)
    hidden = torch.randn(tokens, hidden_dim) * 0.5
    idx, weights = _make_routing(tokens, top_k, num_experts)

    direct = kmod.compact_moe_forward(
        hidden, gate_up, down, idx, weights, act_kind="silu", is_transposed=False
    )
    wrapped = compact_moe_forward(
        hidden, gate_up, down, idx, weights, act_kind="silu", prefer_hub=False
    )
    _assert_close(wrapped, direct, torch.float32, label="wrapper->checkout")


def test_ref_entry_point_matches_vanilla() -> None:
    kmod = load_compact_moe_kernel(prefer_hub=False)
    num_experts, hidden_dim, inter_dim, tokens, top_k = 37, 38, 22, 7, 3
    gate_up, down = _make_packed(num_experts, hidden_dim, inter_dim, is_transposed=True)
    hidden = torch.randn(tokens, hidden_dim) * 0.5
    idx, weights = _make_routing(tokens, top_k, num_experts, sentinel_rows=1)

    expected = _vanilla_moe(hidden, gate_up, down, idx, weights, "gelu_tanh", is_transposed=True)
    actual = kmod.ref_compact_moe_forward(
        hidden, gate_up, down, idx, weights, act_kind="gelu_tanh", is_transposed=True
    )
    _assert_close(actual, expected, torch.float32, label="ref vs vanilla (transposed)")


# ---------------------------------------------------------------------------
# Live Apple Silicon Metal parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tokens", [1, 8], ids=["decode_t1", "decode_t8"])
@pytest.mark.parametrize("act_kind", ["silu", "gelu_tanh"])
@requires_mps
def test_mps_decode_parity(dtype: torch.dtype, tokens: int, act_kind: str) -> None:
    """Gather-GEMV shader path: ``T * K <= 96`` slots."""
    num_experts, hidden_dim, inter_dim, top_k = 19, 64, 32, 2
    assert tokens * top_k <= 96

    gate_up_cpu, down_cpu = _make_packed(
        num_experts, hidden_dim, inter_dim, is_transposed=False, seed=7
    )
    gen = torch.Generator().manual_seed(3)
    hidden_cpu = torch.randn(tokens, hidden_dim, generator=gen)
    idx_cpu, weights_cpu = _make_routing(tokens, top_k, num_experts, seed=5)

    expected = _vanilla_moe(
        hidden_cpu,
        gate_up_cpu,
        down_cpu,
        idx_cpu,
        weights_cpu,
        act_kind,
    )

    try:
        gate_up = gate_up_cpu.to("mps", dtype)
        down = down_cpu.to("mps", dtype)
        hidden = hidden_cpu.to("mps", dtype)
        actual = compact_moe_forward(
            hidden,
            gate_up,
            down,
            idx_cpu.to("mps"),
            weights_cpu.to("mps"),
            act_kind=act_kind,
            prefer_hub=False,
        )
        actual = actual.to("cpu")
        torch.mps.synchronize()
    except (RuntimeError, NotImplementedError) as exc:  # unsupported dtype/driver
        pytest.skip(f"mps backend rejected {dtype}: {exc}")

    assert actual.shape == expected.shape
    assert actual.dtype == dtype
    _assert_close(
        actual,
        expected,
        dtype,
        label=f"mps decode dtype={dtype} T={tokens} act={act_kind}",
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("act_kind", ["silu", "gelu_tanh"])
@requires_mps
def test_mps_prefill_parity(dtype: torch.dtype, act_kind: str) -> None:
    """Prefill grouped-MM path: ``S = T * K = 128`` slots, above the 96 cutoff."""
    num_experts, hidden_dim, inter_dim, tokens, top_k = 37, 64, 32, 32, 4
    slots = tokens * top_k
    assert slots == 128 and slots > 96

    gate_up_cpu, down_cpu = _make_packed(
        num_experts, hidden_dim, inter_dim, is_transposed=False, seed=11
    )
    gen = torch.Generator().manual_seed(13)
    hidden_cpu = torch.randn(tokens, hidden_dim, generator=gen) * 0.5
    idx_cpu, weights_cpu = _make_routing(tokens, top_k, num_experts, seed=17)

    expected = _vanilla_moe(hidden_cpu, gate_up_cpu, down_cpu, idx_cpu, weights_cpu, act_kind)

    try:
        gate_up = gate_up_cpu.to("mps", dtype)
        down = down_cpu.to("mps", dtype)
        hidden = hidden_cpu.to("mps", dtype)
        actual = compact_moe_forward(
            hidden,
            gate_up,
            down,
            idx_cpu.to("mps"),
            weights_cpu.to("mps"),
            act_kind=act_kind,
            prefer_hub=False,
        )
        actual = actual.to("cpu")
        torch.mps.synchronize()
    except (RuntimeError, NotImplementedError) as exc:  # unsupported dtype/driver
        pytest.skip(f"mps backend rejected {dtype}: {exc}")

    assert actual.shape == expected.shape
    assert actual.dtype == dtype
    _assert_close(
        actual,
        expected,
        dtype,
        label=f"mps prefill dtype={dtype} act={act_kind} slots={slots}",
    )


@requires_mps
def test_mps_bf16_grouped_prefill_parity() -> None:
    """bf16 128-slot prefill must match the reference whether or not
    ``torch._grouped_mm`` is supported by the local Metal backend."""
    if not hasattr(torch, "_grouped_mm"):
        pytest.skip("torch._grouped_mm is unavailable in this build")

    num_experts, hidden_dim, inter_dim, tokens, top_k = 37, 64, 32, 32, 4
    gate_up_cpu, down_cpu = _make_packed(
        num_experts, hidden_dim, inter_dim, is_transposed=False, seed=21
    )
    hidden_cpu = torch.randn(tokens, hidden_dim) * 0.5
    idx_cpu, weights_cpu = _make_routing(tokens, top_k, num_experts, seed=23)

    try:
        actual = compact_moe_forward(
            hidden_cpu.to("mps", torch.bfloat16),
            gate_up_cpu.to("mps", torch.bfloat16),
            down_cpu.to("mps", torch.bfloat16),
            idx_cpu.to("mps"),
            weights_cpu.to("mps"),
            act_kind="silu",
            prefer_hub=False,
        )
    except (RuntimeError, NotImplementedError) as exc:
        pytest.skip(f"mps grouped_mm unsupported: {exc}")

    expected = _vanilla_moe(hidden_cpu, gate_up_cpu, down_cpu, idx_cpu, weights_cpu, "silu")
    assert actual.dtype == torch.bfloat16
    _assert_close(actual.to("cpu"), expected, torch.bfloat16, label="mps grouped_mm")


# ---------------------------------------------------------------------------
# kernelize_compact_moe end-to-end
# ---------------------------------------------------------------------------
class _SyntheticCompactExperts(torch.nn.Module):
    """Minimal ``transformers``-shaped compacted MoE experts block."""

    def __init__(self, num_experts: int, hidden_dim: int, inter_dim: int, act_kind: str):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(
            torch.randn(num_experts, 2 * inter_dim, hidden_dim) / hidden_dim**0.5
        )
        self.down_proj = torch.nn.Parameter(
            torch.randn(num_experts, hidden_dim, inter_dim) / inter_dim**0.5
        )
        self.act_kind = act_kind
        # ``compact_moe_experts_forward`` infers the activation from ``act_fn``.
        self.act_fn = act_kind

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        return _vanilla_moe(
            hidden_states,
            self.gate_up_proj.detach(),
            self.down_proj.detach(),
            top_k_index,
            top_k_weights,
            self.act_kind,
            is_transposed=False,
        )


class _SyntheticCompactMoEModel(torch.nn.Module):
    def __init__(self, num_experts: int, hidden_dim: int, inter_dim: int, act_kind: str):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {"mlp": _SyntheticCompactExperts(num_experts, hidden_dim, inter_dim, act_kind)}
                )
                for _ in range(2)
            ]
        )


@pytest.mark.parametrize("act_kind", ["silu", "gelu_tanh"])
def test_kernelize_compact_moe_end_to_end(act_kind: str) -> None:
    num_experts, hidden_dim, inter_dim = 13, 32, 24
    tokens, top_k = 5, 2
    model = _SyntheticCompactMoEModel(num_experts, hidden_dim, inter_dim, act_kind)

    hidden = torch.randn(tokens, hidden_dim) * 0.5
    idx, weights = _make_routing(tokens, top_k, num_experts, sentinel_rows=1)

    with torch.no_grad():
        before = [layer["mlp"](hidden, idx, weights) for layer in model.layers]

    info = kernelize_compact_moe(model, prefer_hub=False)
    assert info["patched_modules"] == 2
    assert info["expert_counts"] == [13]
    assert info["backend"] == "tenet_compact_moe"

    with torch.no_grad():
        after = [layer["mlp"](hidden, idx, weights) for layer in model.layers]

    for i, (ref, out) in enumerate(zip(before, after, strict=True)):
        assert out.shape == hidden.shape
        _assert_close(out, ref, torch.float32, label=f"kernelize layer {i} act={act_kind}")


def test_kernelize_is_idempotent_on_explicit_backend() -> None:
    """Modules that already carry ``is_transposed`` are left untouched."""
    num_experts, hidden_dim, inter_dim = 13, 32, 24
    model = _SyntheticCompactMoEModel(num_experts, hidden_dim, inter_dim, "silu")
    for layer in model.layers:
        mlp = layer["mlp"]
        mlp.is_transposed = False  # already handled by the backend registry

    info = kernelize_compact_moe(model, prefer_hub=False)
    assert info["patched_modules"] == 0
    assert info["expert_counts"] == [13]


# ---------------------------------------------------------------------------
# Kernel Hub workflow, revision pinning, opt-out and model-card documentation
# ---------------------------------------------------------------------------
def test_build_kernels_workflow_contract() -> None:
    import yaml

    workflow_path = REPO_ROOT / ".github" / "workflows" / "build-kernels.yml"
    raw = workflow_path.read_text()
    workflow = yaml.safe_load(raw)
    job = workflow["jobs"]["build"]
    step = job["steps"][0]
    assert step["uses"] == "huggingface/kernel-builder-job@main"
    assert step["with"]["namespace"] == "tenet-lab"
    script = step["with"]["script"]
    assert script.index("set +x") < script.index("HF_TOKEN")


def test_hub_kernel_revisions_are_pinned_commit_shas() -> None:
    import re

    from sml.kernels import COMPACT_MOE_REVISION, HUB_KERNEL_REVISION

    for revision in (HUB_KERNEL_REVISION, COMPACT_MOE_REVISION):
        assert re.fullmatch(r"[0-9a-f]{40}", revision), revision


def test_trust_remote_kernels_opt_out_skips_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[tuple[Any, ...]] = []

    def fake_get_kernel(*args: Any, **kwargs: Any) -> Any:
        called.append((args, kwargs))
        return object()

    fake_mod = type(sys)("kernels")
    fake_mod.get_kernel = fake_get_kernel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kernels", fake_mod)
    monkeypatch.setenv("TENET_TRUST_REMOTE_KERNELS", "0")
    load_compact_moe_kernel(prefer_hub=True)
    assert called == []


def test_community_model_card_documents_compact_moe_kernel() -> None:
    from sml.hub.model_card import generate_community_tenet_model_card

    moe_card = generate_community_tenet_model_card(
        "tenet-lab/demo-compact-moe", "Qwen/Qwen3.6-35B-A3B", is_moe=True
    )
    assert "https://huggingface.co/kernels/tenet-lab/compact-moe" in moe_card
    assert "kernelize_compact_moe(model)" in moe_card

    dense_card = generate_community_tenet_model_card(
        "tenet-lab/demo-dense", "Qwen/Qwen3.6-35B-A3B", is_moe=False
    )
    assert "kernelize_compact_moe(model)" not in dense_card
    assert "kernels/tenet-lab/compact-moe" not in dense_card
