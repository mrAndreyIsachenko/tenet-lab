"""Streaming dataset downloader, deterministic hash splitter, uint16 sharder, and dataloader."""

from sml.data.contrastive_gate import (
    FOUNDRY_PARQUET_SCHEMA_FIELDS,
    RU_REFUSAL_DISCLAIMERS,
    RU_SLOP_PHRASES,
    TENET_FOUNDRY_DATASETS,
    get_foundry_parquet_schema,
    inspect_response_defects,
    normalize_opened_think,
    normalize_text,
    render_foundry_dataset_card,
    select_contrastive_pair,
    unicode_words,
    write_foundry_parquet_splits,
)
from sml.data.decontamination import (
    DecontaminationIndex,
    DecontaminationReport,
    extract_word_ngrams,
    normalize_words,
)
from sml.data.prepare import prepare_dataset_shards
from sml.data.sharding import (
    ShardedDataset,
    ShardInfo,
    ShardManifest,
    SplitName,
    StreamingShardWriter,
    assign_split_by_doc_id,
)

__all__ = [
    "DecontaminationIndex",
    "DecontaminationReport",
    "FOUNDRY_PARQUET_SCHEMA_FIELDS",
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
    "normalize_opened_think",
    "normalize_text",
    "normalize_words",
    "prepare_dataset_shards",
    "render_foundry_dataset_card",
    "select_contrastive_pair",
    "unicode_words",
    "write_foundry_parquet_splits",
]
