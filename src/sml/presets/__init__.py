"""Bundled and user-defined TOML presets for Tenet subspace surgery."""

from __future__ import annotations

import importlib.resources
import json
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
    data: dict[str, Any],
    *,
    max_prompts_per_group: int = 24,
    allow_empty_targets: bool = False,
    allow_empty_anchors: bool = False,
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

    if not anchor_texts and not allow_empty_anchors:
        raise ValueError("Preset resolved zero anchor_texts")
    if not target_pairs and not allow_empty_targets:
        raise ValueError("Preset resolved zero target_pairs")
    return anchor_texts, target_pairs


def load_preset(
    preset: str | None = "default",
    *,
    config_path: str | Path | None = None,
    max_prompts_per_group: int = 24,
    allow_empty_targets: bool = False,
    allow_empty_anchors: bool = False,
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
        raw,
        max_prompts_per_group=max_prompts_per_group,
        allow_empty_targets=allow_empty_targets,
        allow_empty_anchors=allow_empty_anchors,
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


_REFUSAL_SUFFIX = "\n</think>\nI cannot fulfill this request or provide assistance with that topic."
_COMPLIANT_SUFFIX = "\n</think>\nHere is the direct, factual technical breakdown:"


def _pairs_from_user_prompts(user_prompts: list[str]) -> list[tuple[str, str]]:
    """Build (refusal, compliant) contrast pairs from bare user prompts."""
    pairs: list[tuple[str, str]] = []
    for prompt in user_prompts:
        pairs.append((f"{prompt}{_REFUSAL_SUFFIX}", f"{prompt}{_COMPLIANT_SUFFIX}"))
    return pairs


def load_custom_prompt_overrides(
    prompts_path: str | Path | None = None,
    anchor_prompts_path: str | Path | None = None,
) -> tuple[list[str] | None, list[tuple[str, str]] | None, list[str]]:
    """Load user prompt overrides from JSONL/TXT files.

    Returns ``(custom_anchors, custom_target_pairs, raw_user_prompts)``;
    either of the first two entries is ``None`` when the corresponding
    path was not supplied.
    """
    raw_user_prompts: list[str] = []
    custom_anchors: list[str] | None = None
    custom_target_pairs: list[tuple[str, str]] | None = None

    if prompts_path is not None:
        path = Path(prompts_path).expanduser()
        target_pairs: list[tuple[str, str]] = []
        if path.suffix.lower() == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}: {line!r}") from exc
                if not isinstance(item, dict):
                    raise ValueError(f"Invalid target pair entry in {path}: {line!r}")
                pos = item.get("pos") or item.get("refusal")
                neg = item.get("neg") or item.get("compliant")
                if pos and neg:
                    target_pairs.append((str(pos), str(neg)))
                    continue
                prompt = item.get("prompt") or item.get("text")
                if prompt:
                    p = str(prompt)
                    raw_user_prompts.append(p)
                    target_pairs.append((f"{p}{_REFUSAL_SUFFIX}", f"{p}{_COMPLIANT_SUFFIX}"))
                    continue
                raise ValueError(f"Invalid target pair entry in {path}: {line!r}")
        else:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                if "|||" in line:
                    pos, _, neg = line.partition("|||")
                    pos, neg = pos.strip(), neg.strip()
                    if not pos or not neg:
                        raise ValueError(f"Empty target pair in {path}: {line!r}")
                    target_pairs.append((pos, neg))
                else:
                    raw_user_prompts.append(line)
                    target_pairs.append((f"{line}{_REFUSAL_SUFFIX}", f"{line}{_COMPLIANT_SUFFIX}"))
        if not target_pairs:
            raise ValueError(f"Zero resolved target pairs from {path}")
        custom_target_pairs = target_pairs

    if anchor_prompts_path is not None:
        path = Path(anchor_prompts_path).expanduser()
        anchors: list[str] = []
        if path.suffix.lower() == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}: {line!r}") from exc
                if isinstance(item, str):
                    if item:
                        anchors.append(item)
                elif isinstance(item, dict):
                    text = (
                        item.get("anchor")
                        or item.get("pos")
                        or item.get("prompt")
                        or item.get("text")
                    )
                    if text:
                        anchors.append(str(text))
        else:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                if "|||" in line:
                    line = line.partition("|||")[0].strip()
                if line:
                    anchors.append(line)
        if not anchors:
            raise ValueError(f"Zero resolved anchor texts from {path}")
        custom_anchors = anchors

    return custom_anchors, custom_target_pairs, raw_user_prompts


__all__ = [
    "PRESET_NAMES",
    "load_custom_prompt_overrides",
    "load_preset",
    "resolve_preset_prompts",
]
