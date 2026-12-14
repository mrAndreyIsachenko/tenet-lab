"""Native VLM-safe & GDN V-head-permuted GGUF LoRA converter.

Converts a PEFT LoRA adapter directory into a single llama.cpp-compatible
GGUF adapter file, without going through ``convert_lora_to_gguf.py``.

Key behaviors:

- VLM-safe architecture resolution: top-level ``model_type`` /
  ``architectures`` are checked *before* ``text_config`` so composite
  configs such as ``Mistral-Small-3.1`` (``model_type='mistral3'`` with a
  nested ``text_config.model_type='mistral'``) resolve to ``mistral3``.
- GDN V-head permutation: for hybrid GDN models (qwen35 / qwen35moe /
  qwen4exp) where the value-head count differs from the key-head count,
  ``lora_a`` tensors targeting ``.ssm_out`` are column-permuted to match
  llama.cpp's packed V-head layout.
- Optional base-GGUF cross-check: when ``base_gguf_path`` is given, every
  mapped LoRA module is verified to exist in the base model tensors
  (100% coverage required).
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import gguf
import numpy as np

from sml.hub.validator import resolve_text_config, strip_layer_prefix

__all__ = [
    "export_peft_lora_to_gguf",
    "resolve_gguf_arch_from_config",
    "permute_gdn_ssm_out_lora_a",
    "_iter_gguf_shards",
]

# Arch strings that use grouped GDN layouts in llama.cpp. Explicitly
# excludes 'qwen3next', which keeps the unpacked layout.
_GDN_PERMUTE_ARCHES = frozenset({"qwen35", "qwen35moe", "qwen4exp", "qwen4", "qwen4moe"})

# model_type / architectures -> (arch_str, gguf MODEL_ARCH enum name)
_ARCH_MAP: dict[str, tuple[str, str]] = {
    "qwen3_5": ("qwen35", "QWEN35"),
    "qwen3_5_text": ("qwen35", "QWEN35"),
    "qwen3_5_moe": ("qwen35moe", "QWEN35MOE"),
    "qwen3_5_moe_text": ("qwen35moe", "QWEN35MOE"),
    "qwen3_6_moe": ("qwen35moe", "QWEN35MOE"),
    "qwen3_6_moe_text": ("qwen35moe", "QWEN35MOE"),
    "qwen4": ("qwen4exp", "QWEN4EXP"),
    "qwen4_text": ("qwen4exp", "QWEN4EXP"),
    "qwen4_moe": ("qwen4exp", "QWEN4EXP"),
    "qwen4_moe_text": ("qwen4exp", "QWEN4EXP"),
    "qwen4_exp": ("qwen4exp", "QWEN4EXP"),
    "qwen4_exp_text": ("qwen4exp", "QWEN4EXP"),
    "Qwen4ForCausalLM": ("qwen4exp", "QWEN4EXP"),
    "Qwen4ForConditionalGeneration": ("qwen4exp", "QWEN4EXP"),
    "Qwen4MoeForCausalLM": ("qwen4exp", "QWEN4EXP"),
    "Qwen4MoeForConditionalGeneration": ("qwen4exp", "QWEN4EXP"),
    "Qwen4ExpForCausalLM": ("qwen4exp", "QWEN4EXP"),
    "Qwen4ExpForConditionalGeneration": ("qwen4exp", "QWEN4EXP"),
    "qwen3": ("qwen3", "QWEN3"),
    "qwen3_moe": ("qwen3moe", "QWEN3MOE"),
    "qwen3_next": ("qwen3next", "QWEN3NEXT"),
    "qwen2": ("qwen2", "QWEN2"),
    "qwen2_moe": ("qwen2moe", "QWEN2MOE"),
    "mistral3": ("mistral3", "MISTRAL3"),
    "mistral": ("llama", "LLAMA"),
    "llama": ("llama", "LLAMA"),
    "gemma4": ("gemma4", "GEMMA4"),
    "gemma4_text": ("gemma4", "GEMMA4"),
    "glm4_moe": ("glm4moe", "GLM4_MOE"),
    "Glm4MoeForCausalLM": ("glm4moe", "GLM4_MOE"),
    "glm4_moe_lite": ("deepseek2", "DEEPSEEK2"),
    "Glm4MoeLiteForCausalLM": ("deepseek2", "DEEPSEEK2"),
    "glm_moe_dsa": ("glm-dsa", "GLM_DSA"),
    "GlmMoeDsaForCausalLM": ("glm-dsa", "GLM_DSA"),
    "inkling2_loop": ("inkling2_loop", "INKLING2_LOOP"),
    "inkling2_loop_text": ("inkling2_loop", "INKLING2_LOOP"),
    "Inkling2LoopForConditionalGeneration": ("inkling2_loop", "INKLING2_LOOP"),
    "Inkling2LoopForCausalLM": ("inkling2_loop", "INKLING2_LOOP"),
    "inkling2": ("inkling2", "INKLING2"),
    "inkling2_text": ("inkling2", "INKLING2"),
    "Inkling2ForConditionalGeneration": ("inkling2", "INKLING2"),
    "Inkling2ForCausalLM": ("inkling2", "INKLING2"),
}

# Stem-only fallbacks for module leaves whose llama.cpp naming is not
# derivable mechanically from the HF leaf name.
_STEM_FALLBACK: dict[str, str] = {
    "self_attn.o_proj": "attn_output",
    "linear_attn.out_proj": "ssm_out",
    "self_attn.linear_attn.out_proj": "ssm_out",
    "gdn.out_proj": "ssm_out",
    "mlp.down_proj": "ffn_down",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
    "mlp.shared_experts.down_proj": "ffn_down_shexp",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_experts.gate_proj": "ffn_gate_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_experts.up_proj": "ffn_up_shexp",
    "self_attn.o_proj.linear": "attn_output",
    "attn.wo_ud": "attn_output",
    "self_attn.o_proj.gate_proj": "attn_gate",
    "attn.gate_attn": "attn_gate",
    "self_attn.q_proj.linear": "attn_q",
    "self_attn.q_proj": "attn_q",
    "attn.wq_du": "attn_q",
    "self_attn.k_proj.linear": "attn_k",
    "self_attn.k_proj": "attn_k",
    "attn.wk_dv": "attn_k",
    "self_attn.v_proj.linear": "attn_v",
    "self_attn.v_proj": "attn_v",
    "attn.wv_dv": "attn_v",
}

_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")

_OUT_DTYPES = {
    "f16": np.float16,
    "f32": np.float32,
}


def resolve_gguf_arch_from_config(config: dict[str, Any]) -> tuple[str, Any, int, dict[str, Any]]:
    """Resolve ``(arch_str, model_arch, num_layers, text_cfg)`` from a HF config.

    Top-level ``model_type`` / ``architectures`` take priority over the
    nested ``text_config`` so composite VLM configs (e.g. ``mistral3``)
    resolve to their multimodal architecture rather than the inner text
    one.
    """
    model_type = config.get("model_type")
    if not model_type:
        architectures = config.get("architectures")
        if isinstance(architectures, (list, tuple)) and architectures:
            model_type = architectures[0]

    text_cfg = resolve_text_config(config)
    if model_type not in _ARCH_MAP:
        model_type = text_cfg.get("model_type")

    if model_type not in _ARCH_MAP:
        raise ValueError(
            f"Unsupported model_type for GGUF LoRA export: {model_type!r} "
            f"(known: {sorted(_ARCH_MAP)})"
        )

    arch_str, enum_name = _ARCH_MAP[model_type]
    # Dynamic lookup so older gguf versions without newer arches never
    # raise AttributeError.
    model_arch = getattr(gguf.MODEL_ARCH, enum_name, None)
    num_layers = int(text_cfg.get("num_hidden_layers") or config.get("num_hidden_layers") or 64)
    return arch_str, model_arch, num_layers, text_cfg


def _iter_gguf_shards(base_gguf_path: Path) -> list[Path]:
    """Enumerate GGUF shards for a base model path.

    - Directory: sorted ``*.gguf`` files, excluding ``*mmproj*``.
    - File matching ``<name>-NNNNN-of-NNNNN.gguf``: all sibling shards
      ``1..N`` (must all be present when siblings exist).
    - Otherwise: the single file itself.
    """
    path = Path(base_gguf_path)
    if path.is_dir():
        return sorted(p for p in path.glob("*.gguf") if "mmproj" not in p.name)

    match = _SHARD_RE.match(path.name)
    if match is None:
        return [path]

    prefix, _, total = match.groups()
    n_total = int(total)
    siblings = []
    for idx in range(1, n_total + 1):
        candidate = path.parent / f"{prefix}-{idx:05d}-of-{total}.gguf"
        if candidate.exists():
            siblings.append(candidate)
    if siblings:
        if len(siblings) != n_total:
            missing = [
                path.parent / f"{prefix}-{idx:05d}-of-{total}.gguf"
                for idx in range(1, n_total + 1)
                if (path.parent / f"{prefix}-{idx:05d}-of-{total}.gguf") not in siblings
            ]
            raise FileNotFoundError(
                f"Missing GGUF shards of {n_total}: {[str(m) for m in missing]}"
            )
        return siblings
    return [path]


def permute_gdn_ssm_out_lora_a(
    lora_a: np.ndarray,
    *,
    arch_str: str,
    text_cfg: dict[str, Any],
    hadamard_grouped_gdn: bool = False,
) -> np.ndarray:
    """Column-permute a GDN ``ssm_out`` ``lora_a`` to llama.cpp's V-head layout.

    Applies only when the architecture uses grouped GDN (qwen35 /
    qwen35moe / qwen4exp, excluding ``qwen3next``), Hadamard folding is
    not active, the value-head count differs from the key-head count and
    divides the input columns cleanly.
    """
    if arch_str not in _GDN_PERMUTE_ARCHES:
        return lora_a
    if hadamard_grouped_gdn:
        return lora_a

    num_k = int(text_cfg.get("linear_num_key_heads") or 0)
    num_v = int(text_cfg.get("linear_num_value_heads") or 0)
    if num_k <= 0 or num_v <= 0:
        return lora_a
    if num_k == num_v:
        return lora_a
    if num_v % num_k != 0:
        return lora_a
    if lora_a.ndim != 2 or lora_a.shape[1] % num_v != 0:
        return lora_a

    # Regroup: [num_k, num_v // num_k, cols_per_v_head] -> transpose the
    # head-group axis with the V-head axis so llama.cpp's packed layout
    # is matched.
    cols_per_v = lora_a.shape[1] // num_v
    col_perm = (
        np.arange(lora_a.shape[1])
        .reshape(num_k, num_v // num_k, cols_per_v)
        .transpose(1, 0, 2)
        .reshape(-1)
    )
    return np.ascontiguousarray(lora_a[:, col_perm])


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _load_config(config_or_dir: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(config_or_dir, dict):
        return config_or_dir
    path = Path(config_or_dir)
    if path.is_dir():
        return _load_json(path / "config.json")
    return _load_json(path)


def _read_gguf_field_value(reader: Any, field_name: str) -> Any:
    """Safely extract a scalar value from a ``gguf.GGUFReader`` field."""
    field = reader.get_field(field_name)
    if field is None:
        return None
    contents_fn = getattr(field, "contents", None)
    if callable(contents_fn):
        return contents_fn()
    if getattr(field, "parts", None) and getattr(field, "data", None):
        part = field.parts[field.data[0]]
        if hasattr(part, "tobytes"):
            raw = part.tobytes()
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError:
                return bool(raw[0]) if raw else None
    return None


def _map_module_name(
    mod_name: str,
    model_arch: Any,
    num_layers: int,
    layer_idx: int,
    suffix: str,
) -> str:
    """Map one PEFT module name to its GGUF tensor stem (no ``.weight``)."""
    leaf = suffix.removesuffix(".weight")
    stem = f"model.layers.{layer_idx}.{leaf}"

    if model_arch is not None:
        name_map = gguf.get_tensor_name_map(model_arch, max(num_layers, layer_idx + 1))
        mapped = name_map.get_name(stem, try_suffixes=()) if name_map is not None else None
        if mapped:
            clean_mapped = mapped.removesuffix(".weight")
            return (
                clean_mapped
                if clean_mapped.startswith(f"blk.{layer_idx}.")
                else f"blk.{layer_idx}.{clean_mapped}"
            )

    gguf_leaf = _STEM_FALLBACK.get(leaf, leaf)
    return f"blk.{layer_idx}.{gguf_leaf}"


def export_peft_lora_to_gguf(
    peft_dir: str | Path,
    config_or_dir: dict[str, Any] | str | Path,
    out_gguf_path: str | Path,
    *,
    base_gguf_path: str | Path | None = None,
    out_dtype: str = "f16",
) -> dict[str, Any]:
    """Export a PEFT LoRA adapter directory to a llama.cpp GGUF adapter.

    Args:
        peft_dir: Directory containing ``adapter_config.json`` and
            ``adapter_model.safetensors``.
        config_or_dir: HF config dict, a ``config.json`` file path, or a
            model directory containing ``config.json``.
        out_gguf_path: Output ``.gguf`` adapter path (written atomically).
        base_gguf_path: Optional base model GGUF (file, shard file, or
            directory of shards) used to override the architecture and to
            verify 100% tensor coverage of mapped modules.
        out_dtype: ``'f16'`` or ``'f32'`` tensor dtype.

    Returns:
        Summary dict with ``arch``, ``num_modules``, ``permuted_ssm_out_count``,
        ``lora_alpha`` and ``out_gguf_path``.
    """
    if out_dtype not in _OUT_DTYPES:
        raise ValueError(f"Unsupported out_dtype {out_dtype!r}; expected 'f16' or 'f32'")

    peft_dir = Path(peft_dir)
    adapter_config = _load_json(peft_dir / "adapter_config.json")

    target_parameters = adapter_config.get("target_parameters")
    if target_parameters:
        raise ValueError(
            "GGUF LoRA export does not support 'target_parameters' "
            f"(found: {sorted(target_parameters)})"
        )

    from safetensors.torch import load_file  # local import: heavy dep

    tensors = load_file(str(peft_dir / "adapter_model.safetensors"))

    config = _load_config(config_or_dir)
    arch_str, model_arch, num_layers, text_cfg = resolve_gguf_arch_from_config(config)

    hadamard_grouped_gdn = False
    base_gguf_tensors: set[str] | None = None
    if base_gguf_path is not None:
        shards = _iter_gguf_shards(Path(base_gguf_path))
        if not shards:
            raise FileNotFoundError(f"No GGUF shards found for {base_gguf_path}")
        reader = gguf.GGUFReader(str(shards[0]))
        base_arch_field = _read_gguf_field_value(reader, gguf.Keys.General.ARCHITECTURE)
        if isinstance(base_arch_field, str) and base_arch_field:
            if base_arch_field != arch_str:
                arch_str = base_arch_field
            model_arch = {v: k for k, v in gguf.MODEL_ARCH_NAMES.items()}.get(arch_str, model_arch)
        for field_name in (
            f"{arch_str}.hadamard_grouped_gdn",
            "qwen35.hadamard_grouped_gdn",
            "hadamard_grouped_gdn",
        ):
            flag_val = _read_gguf_field_value(reader, field_name)
            if flag_val is not None:
                hadamard_grouped_gdn = bool(flag_val)
                break

        base_gguf_tensors = {
            t.name for shard in shards for t in gguf.GGUFReader(str(shard)).tensors
        }

    # Pair lora_A / lora_B per module.
    modules: dict[str, dict[str, Any]] = {}
    for key, value in tensors.items():
        if key.endswith(".lora_A.weight"):
            mod = key[: -len(".lora_A.weight")]
            modules.setdefault(mod, {})["a"] = value
        elif key.endswith(".lora_B.weight"):
            mod = key[: -len(".lora_B.weight")]
            modules.setdefault(mod, {})["b"] = value
        else:
            continue

    missing_sides = [mod for mod, pair in modules.items() if "a" not in pair or "b" not in pair]
    if missing_sides:
        raise ValueError(f"Unpaired LoRA modules (missing A or B): {sorted(missing_sides)}")

    use_rslora = bool(adapter_config.get("use_rslora"))
    raw_alpha = adapter_config.get("lora_alpha", 1.0)
    rank = adapter_config.get("r", adapter_config.get("rank", None))
    effective_alpha = float(raw_alpha)
    if use_rslora and rank:
        # rslora scales alpha by sqrt(r); llama.cpp divides alpha / r, so
        # compensate so that llama.cpp sees alpha / sqrt(r).
        effective_alpha = float(raw_alpha) * math.sqrt(int(rank))

    dtype = _OUT_DTYPES[out_dtype]
    permuted_ssm_out_count = 0
    entries: list[tuple[str, np.ndarray, np.ndarray]] = []
    for mod, pair in modules.items():
        clean_mod = mod
        if clean_mod.startswith("base_model.model."):
            clean_mod = clean_mod[len("base_model.model.") :]
        stripped = strip_layer_prefix(f"{clean_mod}.weight")
        if stripped is None:
            raise ValueError(f"Cannot map LoRA module to a transformer layer: {mod!r}")
        layer_idx, suffix = stripped
        gguf_tensor = _map_module_name(clean_mod, model_arch, num_layers, layer_idx, suffix)

        lora_a = pair["a"].detach().to("cpu").float().numpy().astype(dtype)
        lora_b = pair["b"].detach().to("cpu").float().numpy().astype(dtype)

        if gguf_tensor.endswith(".ssm_out"):
            lora_a_f32 = lora_a.astype(np.float32)
            new_a = permute_gdn_ssm_out_lora_a(
                lora_a_f32,
                arch_str=arch_str,
                text_cfg=text_cfg,
                hadamard_grouped_gdn=hadamard_grouped_gdn,
            )
            if new_a is not lora_a_f32:
                permuted_ssm_out_count += 1
            lora_a = new_a.astype(dtype)

        if base_gguf_tensors is not None and f"{gguf_tensor}.weight" not in base_gguf_tensors:
            raise ValueError(
                f"LoRA target {gguf_tensor}.weight (from {mod!r}) not found "
                "in the base GGUF tensors"
            )

        entries.append((gguf_tensor, lora_a, lora_b))

    if base_gguf_tensors is not None and not entries:
        raise ValueError("No LoRA modules found; nothing to export")

    out_gguf_path = Path(out_gguf_path)
    out_gguf_path.parent.mkdir(parents=True, exist_ok=True)

    import tempfile

    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_gguf_path.parent), prefix=out_gguf_path.name, suffix=".tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        writer = gguf.GGUFWriter(str(tmp_path), arch=arch_str)
        writer.add_type(gguf.GGUFType.ADAPTER)
        writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
        writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(effective_alpha))
        for gguf_tensor, lora_a, lora_b in entries:
            writer.add_tensor(f"{gguf_tensor}.weight.lora_a", np.ascontiguousarray(lora_a))
            writer.add_tensor(f"{gguf_tensor}.weight.lora_b", np.ascontiguousarray(lora_b))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        os.replace(tmp_path, out_gguf_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "arch": arch_str,
        "num_modules": len(entries),
        "permuted_ssm_out_count": permuted_ssm_out_count,
        "lora_alpha": effective_alpha,
        "out_gguf_path": str(out_gguf_path),
    }
