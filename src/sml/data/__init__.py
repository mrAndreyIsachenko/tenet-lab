"""Streaming dataset downloader, deterministic hash splitter, uint16 sharder, and dataloader.

Torch/numpy-backed sharding helpers are lazy-loaded via PEP 562 ``__getattr__``
so ``sml.data.phase_segmenter`` and ``sml.data.contrastive_gate`` remain 100%
importable on zero-GPU / zero-``torch`` environments.
"""

from __future__ import annotations

import importlib
from typing import Any

from sml.data.contrastive_gate import (
    FOUNDRY_PARQUET_SCHEMA_FIELDS,
    RU_REFUSAL_DISCLAIMERS,
    RU_SLOP_PHRASES,
    TENET_FOUNDRY_DATASETS,
    get_foundry_parquet_schema,
    inspect_response_defects,
    lint_dataset_jsonl,
    normalize_opened_think,
    normalize_text,
    render_foundry_dataset_card,
    select_contrastive_pair,
    unicode_words,
    write_foundry_parquet_splits,
)
from sml.data.phase_segmenter import PhaseSegmenter, PhaseSpan

_LAZY_DATA_EXPORTS: dict[str, tuple[str, str]] = {
    "DecontaminationIndex": ("sml.data.decontamination", "DecontaminationIndex"),
    "DecontaminationReport": ("sml.data.decontamination", "DecontaminationReport"),
    "extract_word_ngrams": ("sml.data.decontamination", "extract_word_ngrams"),
    "normalize_words": ("sml.data.decontamination", "normalize_words"),
    "prepare_dataset_shards": ("sml.data.prepare", "prepare_dataset_shards"),
    "ShardedDataset": ("sml.data.sharding", "ShardedDataset"),
    "ShardInfo": ("sml.data.sharding", "ShardInfo"),
    "ShardManifest": ("sml.data.sharding", "ShardManifest"),
    "SplitName": ("sml.data.sharding", "SplitName"),
    "StreamingShardWriter": ("sml.data.sharding", "StreamingShardWriter"),
    "assign_split_by_doc_id": ("sml.data.sharding", "assign_split_by_doc_id"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_DATA_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


__all__ = [
    "DecontaminationIndex",
    "DecontaminationReport",
    "FOUNDRY_PARQUET_SCHEMA_FIELDS",
    "PhaseSegmenter",
    "PhaseSpan",
    "RU_REFUSAL_DISCLAIMERS",
    "RU_SLOP_PHRASES",
    "ShardInfo",
    "ShardManifest",
    "ShardedDataset",
    "SplitName",
    "StreamingShardWriter",
    "TENET_FOUNDRY_DATASETS",
    "assign_split_by_doc_id",
    "extract_word_ngrams",
    "get_foundry_parquet_schema",
    "inspect_response_defects",
    "lint_dataset_jsonl",
    "normalize_opened_think",
    "normalize_text",
    "normalize_words",
    "prepare_dataset_shards",
    "render_foundry_dataset_card",
    "select_contrastive_pair",
    "unicode_words",
    "write_foundry_parquet_splits",
]
