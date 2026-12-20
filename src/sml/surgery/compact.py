"""Streaming REAP/HOPE MoE expert pruning and router-slicing engine."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "CompactPlan",
    "plan_moe_compaction",
    "compact_moe_checkpoint_streaming",
    "build_compact_parser",
]

_EXPORT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts")
_LAYER_RE = re.compile(
    r"^(?:model\.language_model\.model\.|model\.language_model\.|language_model\.model\.|"
    r"language_model\.|model\.llm\.|llm\.|model\.)?layers\.(\d+)\."
)
_MTP_LAYER_RE = re.compile(
    r"^(?:model\.language_model\.|language_model\.|model\.)?mtp\.layers\.(\d+)\."
)
_ROUTER_RE = re.compile(
    r"^(?P<base>.*\.(?:mlp\.)?(?:gate|router)(?:\.proj)?)\.(?P<kind>weight|bias)$"
)
_BIAS_RE = re.compile(r"^.*\.(?:mlp\.)?gate\.(?:e_score_correction_bias|bias)$")
_PER_EXPERT_SCALE_RE = re.compile(r"^.*\.(?:mlp\.)?router\.per_expert_scale$")
_EXPERT_2D_RE = re.compile(r"^(?P<base>.*\.(?:mlp\.)?experts)\.(?P<e>\d+)\.(?P<rest>.+)$")
_EXPERT_3D_RE = re.compile(
    r"^(?P<base>.*\.(?:mlp\.)?experts)\.(?P<proj>[^.]+)(?:\.(?P<kind>weight|scales|biases))?$"
)
_GATES = (
    ".mlp.gate.weight",
    ".mlp.router.weight",
    ".mlp.router.proj.weight",
    ".router.proj.weight",
    ".router.weight",
    ".gate.weight",
)
_DOWNS = ("down_proj", "w2_weight")
_FROZEN = (
    "shared_expert",
    "shared_experts",
    "shared_expert_gate",
    "ple",
    "ngram_embedding",
    "visual",
    "vision_tower",
    "self_attn",
    "linear_attn",
)
_INDEX = "model.safetensors.index.json"
_SCHEMA = "tenet.compact.v1"


class CompactPlan(dict):
    """Dict-compatible compaction plan payload."""


def _is_frozen(key: str) -> bool:
    padded = f".{key}."
    return any(f".{token}." in padded for token in _FROZEN)


def _layer_of(key: str) -> str | None:
    if match := _LAYER_RE.match(key):
        return str(int(match.group(1)))
    if mtp_match := _MTP_LAYER_RE.match(key):
        return f"mtp.{int(mtp_match.group(1))}"
    return None


def _layer_sort_key(layer_id: str) -> tuple[int, int]:
    if layer_id.startswith("mtp."):
        return (1, int(layer_id.split(".", 1)[1]))
    return (0, int(layer_id))


def _configs(config: dict[str, Any]) -> list[dict[str, Any]]:
    nested = config.get("text_config")
    return [config, nested] if isinstance(nested, dict) else [config]


def _read_config(model_dir: Path) -> dict[str, Any]:
    path = model_dir / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("config.json must contain a JSON object")
    return data


def _expert_count(config: dict[str, Any]) -> int:
    found = [
        v
        for section in _configs(config)
        for name in _EXPORT_KEYS
        for v in [section.get(name)]
        if isinstance(v, int) and not isinstance(v, bool)
    ]
    if not found:
        raise ValueError("could not resolve expert count from config.json")
    experts = max(found)
    if experts <= 1:
        raise ValueError(f"model has no routed experts (resolved num_experts={experts})")
    return experts


def _shard_files(model_dir: Path) -> list[str]:
    index_path = model_dir / _INDEX
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        return [str(name) for name in sorted(set(index.get("weight_map", {}).values()))]
    return sorted(p.name for p in model_dir.glob("*.safetensors") if "mtp" not in p.name)


def _inspect(
    model_dir: Path, shards: list[str]
) -> tuple[dict[str, tuple[int, ...]], dict[str, str]]:
    from safetensors import safe_open

    shapes: dict[str, tuple[int, ...]] = {}
    where: dict[str, str] = {}
    for shard in shards:
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as handle:
            for name in handle.keys():  # noqa: SIM118
                shapes[name], where[name] = tuple(handle.get_slice(name).get_shape()), shard
    return shapes, where


def _get(model_dir: Path, where: dict[str, str], name: str):
    from safetensors import safe_open

    with safe_open(str(model_dir / where[name]), framework="pt", device="cpu") as handle:
        return handle.get_tensor(name).float()


def _get_raw(model_dir: Path, where: dict[str, str], name: str):
    from safetensors import safe_open

    with safe_open(str(model_dir / where[name]), framework="pt", device="cpu") as handle:
        return handle.get_tensor(name)


def _nvfp4_expert_l2_norms(model_dir: Path, where: dict[str, str], key: str, raw_u8, experts: int):
    """Dequantize a packed NVFP4 3D expert tensor and return per-expert L2 norms."""
    import torch

    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
    )
    low = (raw_u8 & 0x0F).long()
    high = ((raw_u8 >> 4) & 0x0F).long()
    weights = torch.stack([lut[low], lut[high]], dim=-1).reshape(
        raw_u8.shape[0], raw_u8.shape[1], -1
    )
    rows, cols = int(weights.shape[1]), int(weights.shape[2])
    scale = _get(model_dir, where, f"{key}_scale").to(torch.float32)
    groups = int(scale.shape[-1])
    if groups <= 0 or cols % groups != 0:
        groups, group_size = cols, 1
    else:
        group_size = cols // groups
    weights = weights.reshape(int(weights.shape[0]), rows, groups, group_size)
    scale = scale.reshape(int(scale.shape[0]), rows, groups, 1)
    norms = (weights * scale).flatten(start_dim=1).norm(dim=1)
    if f"{key}_amax" in where:
        amax = _get(model_dir, where, f"{key}_amax").to(torch.float32).abs()
        if tuple(amax.shape) == (experts,):
            denom = 1.0
            denominator_key = f"{key}_outer_scale_denominator"
            if denominator_key in where:
                denom = float(_get(model_dir, where, denominator_key).abs().clamp_min(1e-8).item())
            norms = norms * (amax / denom)
    return norms.to(torch.float32)


def _layer_ids(shapes: dict[str, tuple[int, ...]], experts: int) -> list[str]:
    ids = set()
    for key, shape in shapes.items():
        if not _is_frozen(key) and _ROUTER_RE.match(key) and shape and shape[0] == experts:
            layer = _layer_of(key)
            if layer is not None:
                ids.add(layer)
    return sorted(ids, key=_layer_sort_key)


def _layer_weights(model_dir: Path, where, shapes, layer: str, experts: int):
    import torch

    keys = [k for k in shapes if _layer_of(k) == layer and not _is_frozen(k)]
    candidates = [
        k for k in keys if _ROUTER_RE.match(k) and shapes.get(k) and shapes[k][0] == experts
    ]
    gate_key = None
    for suffix in sorted(_GATES, key=len, reverse=True):
        hit = next((k for k in candidates if k.endswith(suffix)), None)
        if hit is not None:
            gate_key = hit
            break
    if gate_key is None and candidates:
        gate_key = candidates[0]
    if gate_key is None:
        raise ValueError(f"layer {layer}: router gate weight not found")
    gate = _get(model_dir, where, gate_key)
    if tuple(gate.shape)[0] != experts:
        raise ValueError(f"layer {layer}: gate rows != num_experts {experts}")
    g_norm = gate.norm(dim=1)
    g_hat = gate / g_norm.clamp_min(1e-8).unsqueeze(1)
    bias_key = next((k for k in keys if _BIAS_RE.match(k)), None)
    if bias_key is not None:
        g_norm = g_norm + _get(model_dir, where, bias_key).to(torch.float32)
    scale_key = next(
        (k for k in keys if _PER_EXPERT_SCALE_RE.match(k) and shapes.get(k) == (experts,)),
        None,
    )
    if scale_key is not None:
        g_norm = g_norm * _get(model_dir, where, scale_key).abs().clamp_min(1e-6)
    w_norm = torch.zeros(experts, dtype=torch.float32)
    packed = False
    for key, shape in shapes.items():
        if _layer_of(key) != layer or _is_frozen(key):
            continue
        match2d = _EXPERT_2D_RE.match(key)
        if match2d and match2d.group("rest").removesuffix(".weight") in _DOWNS:
            expert = int(match2d.group("e"))
            if expert < experts:
                w_norm[expert] = _get(model_dir, where, key).flatten().norm()
            continue
        match3d = _EXPERT_3D_RE.match(key)
        if (
            match3d
            and match3d.group("proj") in _DOWNS
            and len(shape) == 3
            and f"{key}_scale" in where
        ):
            raw = _get_raw(model_dir, where, key)
            if raw.dtype == torch.uint8:
                w_norm = _nvfp4_expert_l2_norms(model_dir, where, key, raw, experts)
                packed = True
                continue
        if (
            match3d
            and match3d.group("proj") in _DOWNS
            and match3d.group("kind") in (None, "weight")
            and len(shape) == 3
            and shape[0] == experts
        ):
            w_norm = _get(model_dir, where, key).flatten(start_dim=1).norm(dim=1)
            packed = True
    if not packed and not w_norm.any():
        w_norm = torch.ones(experts, dtype=torch.float32)
    return g_norm, g_hat, w_norm


def _activity(profile: Any, layer: str, experts: int):
    import torch

    if profile is None:
        return None
    values: list[float] | None = None
    if isinstance(profile, dict):
        lookup_keys: tuple[Any, ...] = (
            (f"layer_{layer}", layer, int(layer)) if layer.isdigit() else (f"layer_{layer}", layer)
        )
        for key in lookup_keys:
            raw = profile.get(key)
            if isinstance(raw, dict):
                raw = [raw.get(f"expert_{e}", raw.get(str(e), 0.0)) for e in range(experts)]
            if isinstance(raw, (list, tuple)) and len(raw) == experts:
                values = [float(v) for v in raw]
                break
        if values is None:
            values = []
            for e in range(experts):
                entry = profile.get(f"layer_{layer}.expert_{e}", 0.0)
                values.append(
                    float(entry.get("activity", 0.0)) if isinstance(entry, dict) else float(entry)
                )
    tensor = torch.tensor(values, dtype=torch.float32)
    return tensor / tensor.mean().clamp_min(1e-6)


def _scores(g_norm, g_hat, w_norm, activity):
    import torch

    norm_gate = g_norm / g_norm.mean().clamp_min(1e-6)
    router_mass = (
        0.7 * activity + 0.3 * norm_gate
        if activity is not None
        else torch.softmax(norm_gate, dim=0)
    )
    return router_mass * (w_norm / w_norm.mean().clamp_min(1e-6)), router_mass


def _select(
    score,
    g_hat,
    keep: int,
    penalty: float,
    pinned_experts: Sequence[int] | None = None,
) -> list[int]:
    import torch

    similarity = (g_hat @ g_hat.T).clamp(0.0, 1.0)
    penalty = min(max(float(penalty), 0.0), 0.95)
    chosen: list[int] = []
    max_sim = torch.zeros_like(score)
    available = score.clone()
    if pinned_experts is not None:
        for candidate in pinned_experts:
            index = int(candidate)
            if len(chosen) >= keep:
                break
            if 0 <= index < score.numel() and index not in chosen:
                chosen.append(index)
                available[index] = float("-inf")
                max_sim = torch.maximum(max_sim, similarity[index])
    for _ in range(keep - len(chosen)):
        index = int(torch.argmax(available * (1.0 - penalty * max_sim)).item())
        chosen.append(index)
        available[index] = float("-inf")
        max_sim = torch.maximum(max_sim, similarity[index])
    return sorted(chosen)


def _numel(shape) -> int:
    total = 1
    for dimension in shape:
        total *= int(dimension)
    return total


def _resolve_model_dir(model_dir: Path | str, *, revision: str | None = None) -> Path:
    candidate = Path(model_dir).expanduser()
    if candidate.exists():
        return candidate
    raw = str(model_dir).strip()
    parts = raw.split("/")
    if not raw.startswith((".", "/", "~")) and len(parts) == 2 and all(p.strip() for p in parts):
        from huggingface_hub import snapshot_download

        dl_kwargs: dict[str, Any] = {
            "repo_id": raw,
            "ignore_patterns": ["*.gguf", "*.bin", "*.pth", "*.h5", "*.msgpack", "original/*"],
        }
        if revision:
            dl_kwargs["revision"] = revision
        try:
            return Path(snapshot_download(**dl_kwargs))
        except Exception as exc:
            raise FileNotFoundError(
                f"Failed to download Hugging Face checkpoint {raw!r}: {exc}"
            ) from exc
    return candidate


def plan_moe_compaction(
    model_dir: Path | str,
    *,
    target_experts: int,
    diversity_penalty: float = 0.15,
    activity_profile: Any = None,
    revision: str | None = None,
    pinned_experts: Sequence[int] | Mapping[str | int, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Compute a per-layer REAP/HOPE routing plan without mutating the checkpoint."""
    model_path = _resolve_model_dir(model_dir, revision=revision)
    experts = _expert_count(_read_config(model_path))
    if target_experts < 1:
        raise ValueError("target_experts must be >= 1")
    if target_experts >= experts:
        raise ValueError(f"target_experts ({target_experts}) must be < num_experts ({experts})")
    shards = _shard_files(model_path)
    shapes, where = _inspect(model_path, shards)
    ids = _layer_ids(shapes, experts)
    if not ids:
        raise ValueError("no MoE router layers found in checkpoint")
    layers: dict[str, Any] = {}
    keep_all: dict[str, set[int]] = {}
    for layer in ids:
        g_norm, g_hat, w_norm = _layer_weights(model_path, where, shapes, layer, experts)
        score, router_mass = _scores(
            g_norm, g_hat, w_norm, _activity(activity_profile, layer, experts)
        )
        if isinstance(pinned_experts, Mapping):
            layer_pins = pinned_experts.get(str(layer))
            if layer_pins is None and str(layer).isdigit():
                layer_pins = pinned_experts.get(int(layer))
        else:
            layer_pins = pinned_experts
        keep = _select(score, g_hat, target_experts, diversity_penalty, pinned_experts=layer_pins)
        keep_all[str(layer)] = set(keep)
        layers[str(layer)] = {
            "keep_indices": keep,
            "reap_scores": [round(float(v), 6) for v in score.tolist()],
            "router_mass": [round(float(v), 6) for v in router_mass.tolist()],
            "weight_norm": [round(float(v), 6) for v in w_norm.tolist()],
        }
    before = sum(_numel(shape) for shape in shapes.values())
    after = 0
    for key, shape in shapes.items():
        layer = _layer_of(key)
        if layer is None or str(layer) not in keep_all or _is_frozen(key):
            after += _numel(shape)
        elif match2d := _EXPERT_2D_RE.match(key):
            if int(match2d.group("e")) in keep_all[str(layer)]:
                after += _numel(shape)
        elif (
            shape
            and shape[0] == experts
            and (
                _ROUTER_RE.match(key)
                or _BIAS_RE.match(key)
                or _EXPERT_3D_RE.match(key)
                or (len(shape) == 1 and _PER_EXPERT_SCALE_RE.match(key))
            )
        ):
            after += _numel((target_experts, *shape[1:]))
        else:
            after += _numel(shape)
    reduction = 1.0 - (after / before) if before else 0.0
    return CompactPlan(
        schema_version=_SCHEMA,
        model_dir=str(model_path),
        num_experts=experts,
        target_experts=target_experts,
        diversity_penalty=diversity_penalty,
        layer_count=len(ids),
        layers=layers,
        params_before=before,
        params_after=after,
        reduction_ratio=round(reduction, 6),
    )


def _transform(name: str, tensor, keep_map: dict[str, set[int]], experts: int) -> list:
    if _is_frozen(name):
        return [(name, tensor)]
    layer = _layer_of(name)
    if layer is None or str(layer) not in keep_map:
        return [(name, tensor)]
    ordered = sorted(keep_map[str(layer)])
    if match2d := _EXPERT_2D_RE.match(name):
        old = int(match2d.group("e"))
        if old not in keep_map[str(layer)]:
            return []
        return [(f"{match2d.group('base')}.{ordered.index(old)}.{match2d.group('rest')}", tensor)]
    if (
        _ROUTER_RE.match(name)
        or _BIAS_RE.match(name)
        or (len(tensor.shape) == 1 and _PER_EXPERT_SCALE_RE.match(name))
    ):
        return (
            [(name, tensor[ordered].contiguous())]
            if tensor.shape and tensor.shape[0] == experts
            else [(name, tensor)]
        )
    if _EXPERT_3D_RE.match(name) and tensor.shape and tensor.shape[0] == experts:
        return [(name, tensor[ordered].contiguous())]
    return [(name, tensor)]


def compact_moe_checkpoint_streaming(
    model_dir: Path | str,
    output_dir: Path | str,
    *,
    target_experts: int,
    diversity_penalty: float = 0.15,
    activity_profile: Any = None,
    revision: str | None = None,
    pinned_experts: Sequence[int] | Mapping[str | int, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Stream-prune routed experts shard-by-shard into a new checkpoint directory."""
    from safetensors.torch import load_file, save_file

    model_path = _resolve_model_dir(model_dir, revision=revision)
    out_path = Path(output_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)
    plan = plan_moe_compaction(
        model_path,
        target_experts=target_experts,
        diversity_penalty=diversity_penalty,
        activity_profile=activity_profile,
        pinned_experts=pinned_experts,
    )
    experts = plan["num_experts"]
    keep_map = {layer: set(data["keep_indices"]) for layer, data in plan["layers"].items()}
    shards = _shard_files(model_path)
    shard_set = set(shards)
    weight_map: dict[str, str] = {}
    total_size = 0
    written: list[str] = []
    dropped = 0
    for shard in shards:
        transformed: dict[str, Any] = {}
        for name, tensor in load_file(str(model_path / shard), device="cpu").items():
            before = len(transformed)
            for new_name, payload in _transform(name, tensor, keep_map, experts):
                transformed[new_name] = payload
            if len(transformed) == before:
                dropped += 1
        if not transformed:
            continue
        save_file(transformed, str(out_path / shard))
        written.append(shard)
        for name, tensor in transformed.items():
            weight_map[name] = shard
            total_size += int(tensor.numel()) * int(tensor.element_size())
    for entry in model_path.iterdir():
        if entry.is_dir():
            if entry.name not in {".git", "__pycache__"}:
                shutil.copytree(entry, out_path / entry.name, dirs_exist_ok=True)
            continue
        if (
            not entry.is_file()
            or entry.name in shard_set
            or entry.name in {_INDEX, "config.json", "compact_report.json"}
        ):
            continue
        shutil.copy2(entry, out_path / entry.name)
    if (model_path / _INDEX).exists():
        (out_path / _INDEX).write_text(
            json.dumps(
                {"metadata": {"total_size": total_size}, "weight_map": weight_map},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    config = _read_config(model_path)
    for section in _configs(config):
        for name in _EXPORT_KEYS:
            if name in section:
                section[name] = target_experts
        for key_tok in ("num_experts_per_tok", "top_k_experts"):
            if key_tok in section and section[key_tok] is not None:
                section[key_tok] = min(int(section[key_tok]), target_experts)
    (out_path / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = dict(plan)
    report.update(
        {
            "output_dir": str(out_path),
            "shards_written": written,
            "dropped_tensors": dropped,
            "index_written": (model_path / _INDEX).exists(),
        }
    )
    (out_path / "compact_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def build_compact_parser() -> argparse.ArgumentParser:
    """Build the ``tenet compact`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="tenet compact", description="Streaming REAP/HOPE MoE expert pruning."
    )
    parser.add_argument(
        "model_dir",
        help="Local checkpoint directory or Hugging Face 'namespace/repo' ID",
    )
    parser.add_argument("--target-experts", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--diversity-penalty", type=float, default=0.15)
    parser.add_argument("--profile-json", default=None)
    parser.add_argument(
        "--fit-vram",
        default=None,
        help="Auto-solve target experts for VRAM budget in GiB (e.g. 12, 16, or 'auto')",
    )
    parser.add_argument(
        "--quant",
        default="Q4_K_M",
        help="Target GGUF quant for --fit-vram / --export-gguf (default: Q4_K_M)",
    )
    parser.add_argument(
        "--ctx-size",
        type=int,
        default=16384,
        help="Context window for --fit-vram / Modelfile (default: 16384)",
    )
    parser.add_argument(
        "--modelfile",
        action="store_true",
        help="Write an Ollama Modelfile into --output-dir",
    )
    parser.add_argument(
        "--export-gguf",
        nargs="?",
        const="AUTO",
        default=None,
        help="Convert & quantize compacted checkpoint to CKA-GGUF (e.g. Q4_K_M)",
    )
    parser.add_argument(
        "--ollama",
        default=None,
        help="Create local Ollama model with this tag (implies --export-gguf if not set)",
    )
    parser.add_argument(
        "--terse",
        action="store_true",
        help="Include concise anti-slop SYSTEM prompt in generated Ollama Modelfile",
    )
    parser.add_argument(
        "--convert-script",
        default=None,
        help="Explicit path to llama.cpp convert_hf_to_gguf.py",
    )
    parser.add_argument("--quantize-bin", default="llama-quantize", help="llama-quantize binary")
    parser.add_argument(
        "--imatrix", default=None, help="Optional imatrix file for GGUF quantization"
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional Hugging Face Hub revision when model_dir is a repo ID",
    )
    parser.add_argument(
        "--ple-split",
        action="store_true",
        help=("Split exported Qwen4 GGUF into 00001 (GPU MoE backbone) + 00002 (CPU PLE) shards"),
    )
    parser.add_argument(
        "--sanitize-imatrix",
        action="store_true",
        help=(
            "Strip incompatible 1D conv1d imatrix descriptors before quantization "
            "(llama.cpp #34062)"
        ),
    )
    parser.add_argument(
        "--kd-steps",
        type=int,
        default=0,
        help="Optional Qwen4 Subspace-Safe Top-64 Teacher KL distillation steps (e.g. 200)",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help="Optional surgical preset label (e.g. terse-think)",
    )
    parser.add_argument(
        "--verify-ple",
        action="store_true",
        help=(
            "Verify Host-PLE precision (>= Q8_0), zero-copy mmap page alignment/PSS, "
            "and mtp.0 expert parity (Paper A)"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser
