"""Zero-download hardware fit planner for Tenet / upstream model releases.

Answers "will this model fit in my VRAM, and how many experts do I need to
compact away?" by reading only ``config.json`` (local file, local directory,
or a single remote ``hf_hub_download``). No weights are ever downloaded and
``torch`` is never imported at module scope.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from sml.hub.validator import resolve_text_config
from sml.surgery.llama_args import detect_local_vram_gib

__all__ = [
    "BPW_BY_QUANT",
    "KV_BYTES_PER_ELEM",
    "QUANT_LADDER",
    "RUNTIME_OVERHEAD_GIB",
    "build_fit_parser",
    "estimate_decode_tok_s",
    "estimate_dense_and_kv_topology",
    "load_model_config_zero_download",
    "plan_hardware_fit",
    "render_fit_plan_table",
]

_GIB = float(1024**3)
QUANT_LADDER = ("BF16", "Q8_0", "Q6_K", "Q4_K_M", "IQ3_M")
BPW_BY_QUANT: dict[str, float] = {
    "BF16": 16.0,
    "F16": 16.0,
    "Q8_0": 8.5,
    "Q6_K": 6.56,
    "Q5_K_M": 5.69,
    "Q4_K_M": 4.85,
    "IQ4_XS": 4.30,
    "Q3_K_M": 3.91,
    "IQ3_M": 3.70,
    "IQ2_M": 2.70,
}
KV_BYTES_PER_ELEM: dict[str, float] = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}
RUNTIME_OVERHEAD_GIB = 0.65

_BW_VRAM_GBS: dict[str, float] = {
    "cuda": 420.0,
    "rocm": 380.0,
    "metal": 240.0,
    "mlx": 240.0,
    "vulkan": 280.0,
    "cpu": 48.0,
}
_DEFAULT_BW_VRAM_GBS = 320.0
_KERNEL_EFFICIENCY = 0.58


def estimate_decode_tok_s(
    *,
    active_weights_gib: float,
    total_footprint_gib: float,
    vram_gib: float,
    backend: str = "auto",
) -> float:
    """Estimate deterministic decode tokens/s from memory bandwidth and VRAM spills."""
    key = str(backend).strip().lower()
    eff_vram_bw = _BW_VRAM_GBS.get(key, _DEFAULT_BW_VRAM_GBS) * _KERNEL_EFFICIENCY
    if key in ("metal", "mlx"):
        eff_spill_bw = 4.5
    elif key == "cpu":
        eff_spill_bw = 48.0 * _KERNEL_EFFICIENCY
    else:
        eff_spill_bw = 14.0

    active_gib = max(0.05, float(active_weights_gib))
    tot_gib = max(active_gib, float(total_footprint_gib))

    if key == "cpu" or vram_gib <= 0:
        time_s = active_gib / eff_spill_bw
    elif tot_gib <= vram_gib:
        time_s = active_gib / eff_vram_bw
    else:
        spill_ratio = min(1.0, (tot_gib - vram_gib) / tot_gib)
        resident_active = active_gib * (1.0 - spill_ratio)
        spilled_active = active_gib * spill_ratio
        spilled_active = max(spilled_active, min(tot_gib - vram_gib, active_gib * 1.5) * 0.5)
        time_s = (resident_active / eff_vram_bw) + (spilled_active / eff_spill_bw)

    return round(1.0 / max(time_s, 1e-4), 1)


def build_fit_parser() -> argparse.ArgumentParser:
    """Build the ``tenet fit`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="tenet fit",
        description="Plan VRAM fit (and MoE expert compaction) without downloading weights.",
    )
    parser.add_argument(
        "model_or_path",
        nargs="?",
        default=None,
        help=(
            "HF repo id, config.json, or checkpoint directory (omit for auto-VRAM Qwen4 MoE fit)"
        ),
    )
    parser.add_argument("--vram", type=float, default=None, help="Override detected VRAM in GiB")
    parser.add_argument("--quant", default="Q4_K_M", help="Primary quant for the plan")
    parser.add_argument("--ctx-size", type=int, default=16384, help="Target context length")
    parser.add_argument(
        "--kv-quant",
        choices=("f16", "q8_0", "q4_0"),
        default="q8_0",
        help="KV-cache quantization",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cuda", "metal", "vulkan", "rocm", "mlx", "cpu"),
        default="auto",
        help="Backend used for VRAM auto-detection",
    )
    parser.add_argument(
        "--revision", default=None, help="Optional HF revision when fetching config"
    )
    parser.add_argument(
        "--concurrency",
        "--slots",
        dest="concurrency",
        type=int,
        default=1,
        help=(
            "Parallel request/agent slots for KV-cache sizing "
            "(llama-server -np / vLLM max_num_seqs; default: 1)"
        ),
    )
    parser.add_argument("--json", action="store_true", help="Emit the plan as JSON")
    return parser


def _lookup_builtin_config(raw: str) -> tuple[dict[str, Any], str] | None:
    """Return a zero-download Qwen4 MoE config for known built-in identifiers."""
    clean_raw = re.sub(r"^hf://", "", raw.strip(), flags=re.IGNORECASE).strip("/")
    key = clean_raw.lower()
    canonical_12b = "tenet-lab/Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF"
    canonical_16b = "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF"
    canonical_35b = "tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF"
    if key in {
        "qwen4-12b",
        "qwen4-12b-a3b",
        "tenet-qwen4-12b-a3b-ultracompact-terse-unslop-v4-gguf",
        "tenet-lab/tenet-qwen4-12b-a3b-ultracompact-terse-unslop-v4-gguf",
    }:
        num_experts = 80
        label = clean_raw if "/" in clean_raw else canonical_12b
    elif key in {
        "qwen4-16b",
        "qwen4-16b-a3b",
        "tenet-qwen4-16b-a3b-compact-terse-unslop-v4-gguf",
        "tenet-lab/tenet-qwen4-16b-a3b-compact-terse-unslop-v4-gguf",
    }:
        num_experts = 112
        label = raw if "/" in raw else canonical_16b
    elif key in {
        "qwen4-35b",
        "qwen4-35b-a3b",
        "tenet-qwen4-35b-a3b-terse-unslop-v4-gguf",
        "tenet-lab/tenet-qwen4-35b-a3b-terse-unslop-v4-gguf",
    }:
        num_experts = 256
        label = raw if "/" in raw else canonical_35b
    else:
        return None

    text_cfg: dict[str, Any] = {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "mtp_num_hidden_layers": 1,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "tie_word_embeddings": False,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
        "ple_embed_dim": 2048,
        "ngram_vocab_size_base": 10000000,
        "make_ngram_vocab_size_divisible_by": 512,
        "ple_layer_ids": [2],
        "num_experts_per_tok": 8,
        "num_experts": num_experts,
    }
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "num_experts": num_experts,
        "text_config": text_cfg,
    }
    return cfg, label


def load_model_config_zero_download(
    model_or_path: str | Path, *, revision: str | None = None
) -> tuple[dict[str, Any], str]:
    """Load ``config.json`` without downloading weights; return ``(config, label)``."""
    raw = str(model_or_path).strip()
    if raw.startswith("hf://"):
        raw = raw[5:].strip("/")
    path = Path(raw).expanduser()
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")), path.parent.name or raw
    if path.is_dir() and (path / "config.json").is_file():
        payload = (path / "config.json").read_text(encoding="utf-8")
        return json.loads(payload), path.name or raw

    builtin = _lookup_builtin_config(raw)
    if builtin is not None:
        return builtin

    segments = [part for part in raw.split("/") if part]
    is_repo_id = len(segments) == 2 and not raw.startswith((".", "/", "~")) and "\\" not in raw
    if is_repo_id:
        import huggingface_hub

        kwargs: dict[str, Any] = {"revision": revision} if revision else {}
        try:
            local_path = huggingface_hub.hf_hub_download(
                repo_id=raw, filename="config.json", **kwargs
            )
        except Exception as exc:
            if not raw.lower().endswith("-gguf"):
                raise exc
            readme_path = huggingface_hub.hf_hub_download(
                repo_id=raw, filename="README.md", **kwargs
            )
            readme = Path(readme_path).read_text(encoding="utf-8")
            match = re.search(r"^base_model:\s*([^\s]+)", readme, re.MULTILINE)
            if match:
                base_model = match.group(1).strip().strip("\"'")
            else:
                candidates = re.findall(
                    r"https://huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", readme
                )
                base_model = ""
                for candidate in candidates:
                    slug = candidate.rstrip(").,;")
                    if slug.lower() != raw.lower() and not slug.lower().endswith("-gguf"):
                        base_model = slug
                        break
                if not base_model:
                    raise exc
            base_kwargs: dict[str, Any] = {"revision": revision} if revision else {}
            base_path = huggingface_hub.hf_hub_download(
                repo_id=base_model, filename="config.json", **base_kwargs
            )
            cfg = json.loads(Path(base_path).read_text(encoding="utf-8"))
            target_experts: int | None = None
            try:
                report_path = huggingface_hub.hf_hub_download(
                    repo_id=raw, filename="compact_report.json", **kwargs
                )
                report = json.loads(Path(report_path).read_text(encoding="utf-8"))
                target_experts = int(report["target_experts"])
            except Exception:
                pass
            if target_experts is not None:
                cfg["num_experts"] = target_experts
                text_cfg = cfg.get("text_config")
                if isinstance(text_cfg, dict):
                    text_cfg["num_experts"] = target_experts
            return cfg, raw
        return json.loads(Path(local_path).read_text(encoding="utf-8")), raw

    raise FileNotFoundError(f"cannot resolve model config for {raw!r}")


def _max_int_setting(keys: tuple[str, ...], *configs: dict[str, Any]) -> int:
    best = 0
    for cfg in configs:
        if not isinstance(cfg, dict):
            continue
        for key in keys:
            try:
                value = int(cfg.get(key))
            except (TypeError, ValueError):
                continue
            if value > best:
                best = value
    return best


def _int_setting(cfg: dict[str, Any], key: str, default: int) -> int:
    try:
        value = int(cfg.get(key))
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _first_int(configs: tuple[dict[str, Any], ...], keys: tuple[str, ...], default: int) -> int:
    for cfg in configs:
        if not isinstance(cfg, dict):
            continue
        for key in keys:
            try:
                value = int(cfg.get(key))
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
    return default


def estimate_dense_and_kv_topology(
    text_cfg: dict[str, Any], raw_cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Estimate dense-layer params and effective KV-cache layer topology."""
    rcfg = raw_cfg if isinstance(raw_cfg, dict) else {}
    hidden = _int_setting(text_cfg, "hidden_size", 4096)
    num_layers = _int_setting(text_cfg, "num_hidden_layers", 32)
    num_heads = _int_setting(text_cfg, "num_attention_heads", 32)
    num_kv_heads = _int_setting(text_cfg, "num_key_value_heads", num_heads)
    head_dim = int(
        text_cfg.get("head_dim")
        or text_cfg.get("kv_channels")
        or max(64, hidden // max(1, num_heads))
    )
    dense_inter = int(text_cfg.get("intermediate_size") or hidden * 4)

    num_loops = max(
        1,
        _first_int(
            (text_cfg, rcfg),
            (
                "num_loops",
                "n_recurrent_loops",
                "num_loop_steps",
                "loop_steps",
                "num_recurrent_steps",
            ),
            1,
        ),
    )
    kv_mode = (
        str(
            text_cfg.get("recurrent_kv_cache_mode")
            or rcfg.get("recurrent_kv_cache_mode")
            or "per_loop"
        )
        .strip()
        .lower()
    )
    kv_loops = 1 if kv_mode == "last_loop" else num_loops

    def _is_full_kv_layer(t: Any) -> bool:
        tag = str(t).strip().lower()
        return (
            bool(tag) and "linear" not in tag and tag not in {"mlp", "ffn", "mamba", "ssm", "conv"}
        )

    act = str(text_cfg.get("hidden_act") or rcfg.get("hidden_act") or "silu").strip().lower()
    ffn_mult = (
        2.0
        if act in {"relu", "relu2", "gelu", "gelu_new", "gelu_fast", "gelu_pytorch_tanh"}
        else 3.0
    )
    attn_per_layer = 2.0 * hidden * (num_heads * head_dim + num_kv_heads * head_dim)
    layer_types = text_cfg.get("layer_types")
    if not isinstance(layer_types, list):
        layer_types = rcfg.get("layer_types")
    is_split = isinstance(layer_types, list) and any(
        str(t).strip().lower() in {"mlp", "ffn", "mamba", "ssm", "conv"} for t in layer_types
    )

    if is_split:
        assert isinstance(layer_types, list)
        mlp_cnt = sum(1 for t in layer_types if str(t).strip().lower() in {"mlp", "ffn"})
        full_cnt = sum(1 for t in layer_types if _is_full_kv_layer(t))
        lin_cnt = sum(1 for t in layer_types if "linear" in str(t).strip().lower())
        n_v = _int_setting(text_cfg, "linear_num_value_heads", num_heads)
        d_v = _int_setting(text_cfg, "linear_value_head_dim", head_dim)
        n_k = _int_setting(text_cfg, "linear_num_key_heads", num_kv_heads)
        d_k = _int_setting(text_cfg, "linear_key_head_dim", max(1, head_dim // 2))
        hh = _int_setting(text_cfg, "linear_num_householder", 1)
        conv_k = _int_setting(text_cfg, "linear_conv_kernel_dim", 4)
        v_dim, k_dim = float(n_v * d_v), float(n_k * d_k)
        lin_per_layer = float(hidden) * (
            k_dim * (1.0 + hh) + v_dim * (2.0 + hh) + float(n_v) * (1.0 + hh)
        ) + (k_dim * (1.0 + hh) + hh * v_dim) * float(conv_k)
        dense_layer_params = (
            mlp_cnt * ffn_mult * hidden * dense_inter
            + full_cnt * attn_per_layer
            + lin_cnt * lin_per_layer
        )
        cond_h = _first_int((text_cfg, rcfg), ("loop_conditioning_hidden_size",), 0)
        if cond_h > 0:
            rank = _first_int((text_cfg, rcfg), ("loop_adapter_rank",), cond_h)
            n_in = _first_int((text_cfg, rcfg), ("n_input_layers", "input_layer_count"), 0)
            cond_layers = max(0, num_layers - n_in)
            dense_layer_params += cond_layers * (
                3.0 * hidden * cond_h + 2.0 * hidden * rank + rank * cond_h
            )
    else:
        dense_layer_params = float(num_layers) * (attn_per_layer + ffn_mult * hidden * dense_inter)

    rec_start = _first_int((text_cfg, rcfg), ("n_input_layers", "input_layer_count"), 0)
    rec_count = _first_int((text_cfg, rcfg), ("n_recurrent_layers", "recurrent_layer_count"), 0)
    if isinstance(layer_types, list) and layer_types:
        if len(layer_types) == num_layers and 0 < rec_count <= num_layers:
            rec_end = min(num_layers, rec_start + rec_count)
            non_rec_kv = sum(
                1
                for idx, t in enumerate(layer_types)
                if (idx < rec_start or idx >= rec_end) and _is_full_kv_layer(t)
            )
            rec_kv = sum(1 for t in layer_types[rec_start:rec_end] if _is_full_kv_layer(t))
            effective_kv_layers = max(1, non_rec_kv + rec_kv * kv_loops)
            kv_layer_ratio = 1.0
        elif is_split:
            effective_kv_layers = max(
                1, sum(1 for t in layer_types if _is_full_kv_layer(t)) * kv_loops
            )
            kv_layer_ratio = 1.0
        else:
            effective_kv_layers = int(num_layers) * int(kv_loops)
            kv_layer_ratio = max(
                0.1, sum(1 for t in layer_types if _is_full_kv_layer(t)) / len(layer_types)
            )
    else:
        effective_kv_layers = int(num_layers) * int(kv_loops)
        kv_layer_ratio = (
            0.25
            if ("linear_conv_kernel_dim" in text_cfg or "linear_key_head_dim" in text_cfg)
            else 1.0
        )

    return {
        "dense_layer_params": dense_layer_params,
        "num_loops": num_loops,
        "kv_loops": kv_loops,
        "effective_kv_layers": effective_kv_layers,
        "kv_layer_ratio": kv_layer_ratio,
    }


def plan_hardware_fit(
    model_or_path: str | Path | None = None,
    *,
    vram_gib: float | None = None,
    backend: str = "auto",
    quant: str = "Q4_K_M",
    ctx_size: int = 16384,
    kv_quant: str = "q8_0",
    concurrency: int = 1,
    revision: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic ``tenet.fit.v1`` VRAM fit plan."""
    vram_auto_detected = vram_gib is None
    if vram_gib is None:
        eff_vram, resolved_backend = detect_local_vram_gib(backend)
    else:
        eff_vram, resolved_backend = float(vram_gib), backend

    if eff_vram <= 0:
        raise ValueError("effective VRAM must be positive")
    if model_or_path is None or not str(model_or_path).strip():
        model_or_path = "qwen4-16b-a3b" if eff_vram <= 16.5 else "qwen4-35b-a3b"
    if ctx_size <= 0:
        raise ValueError("ctx_size must be positive")
    if kv_quant not in KV_BYTES_PER_ELEM:
        raise ValueError(f"unsupported kv_quant {kv_quant!r}")
    slots = int(concurrency)
    if slots < 1:
        raise ValueError("concurrency must be >= 1")

    raw_cfg, model_label = load_model_config_zero_download(model_or_path, revision=revision)
    try:
        text_cfg = resolve_text_config(raw_cfg)
    except TypeError:  # pragma: no cover - defensive against signature drift
        text_cfg = raw_cfg
    if isinstance(text_cfg, tuple):
        text_cfg = text_cfg[0]
    if not isinstance(text_cfg, dict):
        text_cfg = raw_cfg

    ple_embed_dim = _first_int((text_cfg, raw_cfg), ("ple_embed_dim",), 0)
    ngram_base = _first_int((text_cfg, raw_cfg), ("ngram_vocab_size_base",), 0)
    if ple_embed_dim > 0 and ngram_base > 0:
        ple_div = _first_int((text_cfg, raw_cfg), ("make_ngram_vocab_size_divisible_by",), 512)
        ple_layers = max(
            1, len(text_cfg.get("ple_layer_ids") or raw_cfg.get("ple_layer_ids") or [0])
        )
        ple_params = float(math.ceil(ngram_base / ple_div) * ple_div * ple_embed_dim * ple_layers)
        ple_host_ram_gib = round((ple_params * 4.5 / 8.0) / (1024.0**3), 2)
    else:
        ple_params = 0.0
        ple_host_ram_gib = 0.0

    hidden = _int_setting(text_cfg, "hidden_size", 4096)
    num_layers = _int_setting(text_cfg, "num_hidden_layers", 32)
    num_heads = _int_setting(text_cfg, "num_attention_heads", 32)
    num_kv_heads = _int_setting(text_cfg, "num_key_value_heads", num_heads)
    topo = estimate_dense_and_kv_topology(text_cfg, raw_cfg)
    num_loops = int(topo["num_loops"])
    effective_kv_layers = int(topo["effective_kv_layers"])
    head_dim = int(
        text_cfg.get("head_dim")
        or text_cfg.get("kv_channels")
        or max(64, hidden // max(1, num_heads))
    )
    vocab = _int_setting(text_cfg, "vocab_size", 151936)
    tie_word_embeddings = bool(
        text_cfg.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", False))
    )
    num_experts = _max_int_setting(
        ("num_experts", "num_local_experts", "n_routed_experts"), raw_cfg, text_cfg
    )
    num_experts_per_tok = _first_int(
        (text_cfg, raw_cfg),
        ("num_experts_per_tok", "top_k_experts", "num_selected_experts", "top_k"),
        8 if num_experts > 1 else 0,
    )
    mtp_cfg = text_cfg.get("mtp") if isinstance(text_cfg.get("mtp"), dict) else {}
    num_mtp_layers = int(
        text_cfg.get("num_nextn_predict_layers")
        or raw_cfg.get("num_nextn_predict_layers")
        or text_cfg.get("mtp_num_hidden_layers")
        or raw_cfg.get("mtp_num_hidden_layers")
        or mtp_cfg.get("num_hidden_layers")
        or 0
    )
    moe_inter = int(
        text_cfg.get("moe_intermediate_size") or text_cfg.get("intermediate_size") or hidden * 4
    )
    shared_inter = int(
        text_cfg.get("shared_expert_intermediate_size")
        or (int(text_cfg.get("n_shared_experts") or 0) * moe_inter)
    )
    dense_inter = int(text_cfg.get("intermediate_size") or hidden * 4)

    is_moe = num_experts > 1
    moe_block_count = (num_layers + num_mtp_layers) if is_moe else 0
    embd_params = (1.0 if tie_word_embeddings else 2.0) * vocab * hidden
    attn_per_layer = 2.0 * hidden * hidden + 2.0 * hidden * num_kv_heads * head_dim

    if is_moe:
        non_routed_params = embd_params + float(moe_block_count) * (
            attn_per_layer + 3.0 * hidden * float(shared_inter)
        )
        parallel_dense = bool(text_cfg.get("enable_moe_block") or raw_cfg.get("enable_moe_block"))
        if parallel_dense and dense_inter > 0 and shared_inter == 0:
            non_routed_params += float(moe_block_count) * 3.0 * hidden * float(dense_inter)
        per_expert_params = float(moe_block_count) * (
            3.0 * hidden * float(moe_inter) + float(hidden)
        )
    else:
        non_routed_params = embd_params + float(topo["dense_layer_params"])
        per_expert_params = 0.0

    def _weights_gib(k: int, q: str) -> float:
        bpw = BPW_BY_QUANT.get(q.upper(), 4.85)
        if is_moe and bpw < 8.0:
            bits = non_routed_params * max(bpw, 6.0) + float(k) * per_expert_params * bpw
        else:
            bits = (non_routed_params + float(k) * per_expert_params) * bpw
        return bits / 8.0 / _GIB

    kv_layer_ratio = float(topo["kv_layer_ratio"])

    kv_cache_per_slot_gib = (
        2.0
        * float(effective_kv_layers)
        * kv_layer_ratio
        * float(num_kv_heads)
        * float(head_dim)
        * float(ctx_size)
        * KV_BYTES_PER_ELEM[kv_quant]
    ) / _GIB
    kv_cache_gib = kv_cache_per_slot_gib * float(slots)

    norm_quant = quant.strip().upper()
    budget = eff_vram - kv_cache_gib - RUNTIME_OVERHEAD_GIB

    if not is_moe:
        recommended_experts = 0
        fits_unpruned = _weights_gib(0, norm_quant) <= budget
        fits_after_compact = fits_unpruned
    else:
        min_exp = min(num_experts, max(num_experts_per_tok, 8))
        step = 8 if num_experts >= 32 else max(1, num_experts_per_tok)
        candidates = [num_experts]
        candidates.extend(range((num_experts // step) * step, min_exp - 1, -step))
        candidates.append(min_exp)
        seen: set[int] = set()
        ordered: list[int] = []
        for candidate in candidates:
            if candidate >= min_exp and candidate not in seen:
                seen.add(candidate)
                ordered.append(candidate)
        ordered.sort(reverse=True)
        recommended_experts = min_exp
        fits_after_compact = False
        for candidate in ordered:
            if _weights_gib(candidate, norm_quant) <= budget:
                recommended_experts = candidate
                fits_after_compact = True
                break
        fits_unpruned = _weights_gib(num_experts, norm_quant) <= budget

    if is_moe:
        active_params = (
            non_routed_params
            + min(num_experts_per_tok, max(1, recommended_experts)) * per_expert_params
        )
        unpruned_active_params = non_routed_params + num_experts_per_tok * per_expert_params
    else:
        active_params = non_routed_params
        unpruned_active_params = non_routed_params

    ladder = list(QUANT_LADDER)
    if norm_quant not in ladder:
        ladder.append(norm_quant)

    quant_table: list[dict[str, Any]] = []
    for tier in ladder:
        bpw = BPW_BY_QUANT.get(tier, 4.85)
        unpruned_weights = _weights_gib(num_experts if is_moe else 0, tier)
        compacted_weights = _weights_gib(recommended_experts, tier)
        unpruned_total = unpruned_weights + kv_cache_gib + RUNTIME_OVERHEAD_GIB
        compacted_total = compacted_weights + kv_cache_gib + RUNTIME_OVERHEAD_GIB
        active_gib = (active_params * bpw / 8.0) / _GIB
        unpruned_active_gib = (unpruned_active_params * bpw / 8.0) / _GIB
        est_unpruned_tok_s = estimate_decode_tok_s(
            active_weights_gib=unpruned_active_gib,
            total_footprint_gib=unpruned_total,
            vram_gib=eff_vram,
            backend=resolved_backend,
        )
        est_compacted_tok_s = estimate_decode_tok_s(
            active_weights_gib=active_gib,
            total_footprint_gib=compacted_total,
            vram_gib=eff_vram,
            backend=resolved_backend,
        )
        quant_table.append(
            {
                "quant": tier,
                "bpw": round(bpw, 2),
                "unpruned_weights_gib": round(unpruned_weights, 2),
                "unpruned_total_gib": round(unpruned_total, 2),
                "compacted_weights_gib": round(compacted_weights, 2),
                "compacted_total_gib": round(compacted_total, 2),
                "fits_unpruned": unpruned_total <= eff_vram,
                "fits_compacted": compacted_total <= eff_vram,
                "est_unpruned_tok_s": est_unpruned_tok_s,
                "est_compacted_tok_s": est_compacted_tok_s,
                "speedup_vs_unpruned_x": round(
                    est_compacted_tok_s / max(est_unpruned_tok_s, 0.1), 2
                ),
            }
        )

    recommended_commands: list[str] = []
    if is_moe and recommended_experts < num_experts:
        recommended_commands.append(
            f"tenet compact {model_or_path} --target-experts {recommended_experts} "
            "--output-dir ./compact-out --modelfile"
        )
    recommended_commands.append(
        f"tenet llama-args {model_or_path} --vram {round(eff_vram, 2)} --quant {norm_quant}"
    )
    if slots > 1:
        recommended_commands.append(
            f"# Parallel slots: add -np {slots} -c {ctx_size * slots} in llama-server"
        )

    return {
        "schema": "tenet.fit.v1",
        "model_label": model_label,
        "model_input": str(model_or_path),
        "is_moe": is_moe,
        "vram_gib": round(eff_vram, 2),
        "vram_auto_detected": vram_auto_detected,
        "backend": resolved_backend,
        "primary_quant": norm_quant,
        "ctx_size": ctx_size,
        "kv_quant": kv_quant,
        "concurrency": slots,
        "kv_cache_gib": round(kv_cache_gib, 2),
        "kv_cache_per_slot_gib": round(kv_cache_per_slot_gib, 2),
        "runtime_overhead_gib": RUNTIME_OVERHEAD_GIB,
        "has_ple_engram": ple_params > 0,
        "ple_params_b": round(ple_params / 1e9, 2),
        "ple_host_ram_gib": ple_host_ram_gib,
        "num_layers": num_layers,
        "num_loops": int(num_loops),
        "effective_kv_layers": int(effective_kv_layers),
        "num_mtp_layers": num_mtp_layers,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "recommended_experts": recommended_experts,
        "fits_unpruned": fits_unpruned,
        "fits_after_compact": fits_after_compact,
        "active_params_b": round(active_params / 1e9, 2),
        "params_before_b": round((non_routed_params + num_experts * per_expert_params) / 1e9, 2),
        "params_after_b": round(
            (non_routed_params + recommended_experts * per_expert_params) / 1e9, 2
        ),
        "quant_table": quant_table,
        "recommended_commands": recommended_commands,
    }


def render_fit_plan_table(plan: dict[str, Any], console: Any) -> None:
    """Render a Rich table of quant tiers followed by the recommended commands."""
    from rich.markup import escape
    from rich.table import Table

    backend_tag = str(plan.get("backend", "auto")).upper()
    slots = int(plan.get("concurrency", 1) or 1)
    vram_note = f"{plan.get('vram_gib', 0):.2f} GiB {backend_tag}"
    kv_desc = (
        f"KV ctx={plan.get('ctx_size')} ({plan.get('kv_quant')}, slots={slots}): "
        f"{plan.get('kv_cache_gib', 0):.2f} GiB"
    )
    if slots > 1:
        per_slot = plan.get("kv_cache_per_slot_gib", 0.0)
        kv_desc += f" ({per_slot:.2f} GiB/slot)"
    if plan.get("is_moe"):
        caption = (
            f"MoE experts: {plan.get('num_experts')} -> {plan.get('recommended_experts')} "
            f"({plan.get('params_before_b', 0):.2f}B -> "
            f"{plan.get('params_after_b', 0):.2f}B params) "
            f"| {kv_desc}"
        )
    else:
        caption = f"Dense {plan.get('params_before_b', 0):.2f}B params | {kv_desc}"
    if slots > 1:
        caption += f" | llama-server: -np {slots} -c {int(plan.get('ctx_size', 0)) * slots}"
    if int(plan.get("num_loops", 1) or 1) > 1:
        caption += f" | loops={plan['num_loops']}x ({plan['effective_kv_layers']} KV layers)"
    if plan.get("has_ple_engram"):
        caption += (
            f" | CPU PLE (-ot per_layer_token_embd=CPU): +{plan['ple_host_ram_gib']:.2f} GiB RAM"
        )

    table = Table(
        title=f"Tenet Fit Plan — {escape(str(plan.get('model_label', '?')))} ({vram_note})",
        caption=caption,
    )
    table.add_column("Quant", style="bold")
    table.add_column("BPW", justify="right")
    if plan.get("is_moe"):
        table.add_column("Unpruned GiB", justify="right")
    table.add_column("Weights GiB", justify="right")
    table.add_column("Total GiB", justify="right")
    table.add_column("Fits VRAM", justify="center")
    table.add_column("Est. tok/s", justify="right")

    for row in plan.get("quant_table", []):
        fit = "yes" if row.get("fits_compacted") else "no"
        style = "green" if row.get("fits_compacted") else "red"
        cells = [
            str(row.get("quant")),
            f"{row.get('bpw', 0):.2f}",
        ]
        if plan.get("is_moe"):
            cells.append(f"{row.get('unpruned_total_gib', 0):.2f}")
        speedup = row.get("speedup_vs_unpruned_x", 1.0)
        if (
            plan.get("is_moe")
            and row.get("fits_compacted")
            and not row.get("fits_unpruned")
            and speedup >= 1.25
        ):
            tok_s = (
                f"{row['est_unpruned_tok_s']:.0f}->{row['est_compacted_tok_s']:.0f} "
                f"({speedup:.1f}x)"
            )
        else:
            tok_s = f"{row.get('est_compacted_tok_s', 0.0):.0f}"
        cells.extend(
            [
                f"{row.get('compacted_weights_gib', 0):.2f}",
                f"{row.get('compacted_total_gib', 0):.2f}",
                f"[{style}]{fit}[/{style}]",
                tok_s,
            ]
        )
        table.add_row(*cells)

    console.print(table)
    for command in plan.get("recommended_commands", []):
        console.print(f"[bold cyan]$[/bold cyan] {escape(str(command))}")
