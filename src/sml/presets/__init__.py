"""Bundled and user-defined TOML presets for Tenet subspace surgery."""

from __future__ import annotations

import importlib.resources
import os
import tomllib
from pathlib import Path
from typing import Any

from sml.surgery import probes as _probes

PRESET_NAMES: tuple[str, ...] = (
    "default",
    "refusal-only",
    "unslop-only",
    "terse-think",
)

_PROBE_FAMILY_MAP: dict[str, list[tuple[str, str]]] = {
    "COT_REASONING_ANCHOR_PAIRS": _probes.COT_REASONING_ANCHOR_PAIRS,
    "REASONING_ANCHOR_PAIRS": _probes.REASONING_ANCHOR_PAIRS,
    "TOOL_SQL_ANCHOR_PAIRS": _probes.TOOL_SQL_ANCHOR_PAIRS,
    "REFUSAL_CONTRAST_PAIRS": _probes.REFUSAL_CONTRAST_PAIRS,
    "SLOP_CONTRAST_PAIRS": _probes.SLOP_CONTRAST_PAIRS,
}


def resolve_preset_prompts(
    data: dict[str, Any], *, max_prompts_per_group: int = 24
) -> tuple[list[str], list[tuple[str, str]]]:
    """Expand TOML ``[anchors]`` and ``[targets]`` sections into prompt lists."""
    anchors_cfg = data.get("anchors") or {}
    targets_cfg = data.get("targets") or {}

    anchor_texts: list[str] = []
    for family_name in anchors_cfg.get("probe_families") or []:
        family = _PROBE_FAMILY_MAP.get(str(family_name))
        if family is None:
            raise ValueError(f"Unknown anchor probe family in preset: {family_name!r}")
        anchor_texts.extend(pos for pos, _neg in family[:max_prompts_per_group])
    for text in anchors_cfg.get("texts") or []:
        anchor_texts.append(str(text))

    target_pairs: list[tuple[str, str]] = []
    for family_name in targets_cfg.get("probe_families") or []:
        family = _PROBE_FAMILY_MAP.get(str(family_name))
        if family is None:
            raise ValueError(f"Unknown target probe family in preset: {family_name!r}")
        target_pairs.extend((pos, neg) for pos, neg in family[:max_prompts_per_group])
    for item in targets_cfg.get("pairs") or []:
        if isinstance(item, dict) and "pos" in item and "neg" in item:
            target_pairs.append((str(item["pos"]), str(item["neg"])))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            target_pairs.append((str(item[0]), str(item[1])))
        else:
            raise ValueError(f"Invalid target pair entry in preset: {item!r}")

    if not anchor_texts:
        raise ValueError("Preset resolved zero anchor_texts")
    if not target_pairs:
        raise ValueError("Preset resolved zero target_pairs")
    return anchor_texts, target_pairs


def load_preset(
    preset: str | None = "default",
    *,
    config_path: str | Path | None = None,
    max_prompts_per_group: int = 24,
) -> dict[str, Any]:
    """Load a bundled ``sml.presets`` TOML preset or custom user TOML config."""
    effective_config = config_path or (
        os.environ.get("TENET_CONFIG_FILE") if preset is None else None
    )
    if effective_config is not None:
        cfg_file = Path(effective_config)
        raw = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        default_name = cfg_file.stem
    else:
        preset_key = (preset or "default").strip().lower()
        stem = preset_key.replace("-", "_")
        resource = importlib.resources.files("sml.presets").joinpath(f"{stem}.toml")
        if not resource.is_file():
            known = ", ".join(PRESET_NAMES)
            raise ValueError(f"Unknown Tenet preset {preset!r}; available: {known}")
        raw = tomllib.loads(resource.read_text(encoding="utf-8"))
        default_name = preset_key.replace("_", "-")

    anchor_texts, target_pairs = resolve_preset_prompts(
        raw, max_prompts_per_group=max_prompts_per_group
    )
    return {
        "name": str(raw.get("name") or default_name),
        "description": str(raw.get("description") or ""),
        "pool_mode": str(raw.get("pool_mode") or "answer_only"),
        "scale": float(raw.get("scale", 1.0)),
        "min_selectivity_threshold": float(raw.get("min_selectivity_threshold", 0.25)),
        "shared_expert_damping": float(raw.get("shared_expert_damping", 0.40)),
        "column_gating": bool(raw.get("column_gating", False)),
        "anchor_texts": anchor_texts,
        "target_pairs": target_pairs,
        "raw": raw,
    }


__all__ = [
    "PRESET_NAMES",
    "load_preset",
    "resolve_preset_prompts",
]
