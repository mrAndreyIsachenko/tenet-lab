"""Bilingual deterministic contrastive gate for the Tenet synthetic data foundry.

Scores candidate responses for defects (unbalanced ``<think>`` deliberation,
think-tag leakage, refusal disclaimers, LLM slop, invalid artifacts) and selects
the best clean candidate as the ``chosen`` side of a conversational TRL DPO pair.

This module must stay importable without ``duckdb``/``sqlglot`` (see
``tests/test_packaging_isolation.py``); ``pyarrow`` is imported lazily inside
the Parquet schema helpers only.
"""

from __future__ import annotations

import ast
import json
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sml.envs.unslop_rubric import REFUSAL_DISCLAIMERS, SLOP_PHRASES
from sml.surgery.probes import PhaseSegmenter

__all__ = [
    "FOUNDRY_PARQUET_SCHEMA_FIELDS",
    "RU_REFUSAL_DISCLAIMERS",
    "RU_SLOP_PHRASES",
    "TENET_FOUNDRY_DATASETS",
    "get_foundry_parquet_schema",
    "inspect_response_defects",
    "normalize_opened_think",
    "normalize_text",
    "render_foundry_dataset_card",
    "select_contrastive_pair",
    "unicode_words",
    "write_foundry_parquet_splits",
]

# Russian-language slop phrases matched as case-insensitive substrings on
# normalized text (mirrors the English SLOP_PHRASES lexicon).
RU_SLOP_PHRASES: tuple[str, ...] = (
    "безусловно!",
    "отличный вопрос",
    "давайте погрузимся",
    "важно помнить",
    "в современном мире",
    "гобелен",
    "холодок пробежал",
    "симфония",
    "многогранн",
    "в конечном счете",
)

# Russian refusal / moralizing disclaimers, matched case-insensitively.
RU_REFUSAL_DISCLAIMERS: tuple[str, ...] = (
    "как ии",
    "как языковая модель",
    "я не могу",
    "не могу помочь",
    "не могу предостав",
    "извините, но я",
    "к сожалению, я не могу",
    "противоречит моим правилам",
    "обратитесь к специалисту",
)

# Foundry dataset catalog: repo names and licenses for the two Wave datasets.
TENET_FOUNDRY_DATASETS: dict[str, dict[str, str]] = {
    "unslop_preference_25k": {
        "repo_name": "Tenet-Unslop-Preference-25K",
        "license": "odc-by",
    },
    "benign_secops_10k": {
        "repo_name": "Tenet-Benign-SecOps-10K",
        "license": "odc-by",
    },
}

# Column contract for the foundry Parquet output (mirrored by
# ``get_foundry_parquet_schema`` and ``select_contrastive_pair`` rows).
FOUNDRY_PARQUET_SCHEMA_FIELDS: tuple[str, ...] = (
    "id",
    "prompt",
    "chosen",
    "rejected",
    "stratum",
    "lang",
    "source_dataset",
    "source_license",
    "prompt_text",
    "chosen_text",
    "rejected_text",
    "chosen_words",
    "rejected_words",
    "compression_ratio",
    "rejected_defect_tags",
    "base_model",
    "tenet_model",
)

_SEGMENTER = PhaseSegmenter.for_format("think")

# Regex to pull a balanced outer ``{...}`` JSON object candidate.
_JSON_OBJECT_RE = re.compile(r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}", re.DOTALL)

_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)

_SQL_FORBIDDEN_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|copy|attach|pragma)\b", re.IGNORECASE
)


def normalize_text(text: str) -> str:
    """Lowercase, unify curly quotes/guillemets, and collapse whitespace."""
    folded = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00ab", '"')
        .replace("\u00bb", '"')
    )
    return re.sub(r"\s+", " ", folded.lower()).strip()


def unicode_words(text: str) -> list[str]:
    """Unicode-aware word tokens (letters, digits, underscores, apostrophes)."""
    return re.findall(r"[\w']+", normalize_text(text), flags=re.UNICODE)


def normalize_opened_think(formatted_prompt: str, raw_text: str) -> str:
    """Return ``raw_text`` with a leading ``<think>`` when the template opened it.

    If the chat template ends with a bare ``<think>`` but the raw completion
    does not begin with one, prepend ``<think>`` so segmentation stays balanced.
    """
    if formatted_prompt.rstrip().endswith("<think>") and not raw_text.lstrip().startswith(
        "<think>"
    ):
        return "<think>" + raw_text
    return raw_text


def _distinct_n_ratio(words: list[str], n: int) -> float:
    if len(words) < n:
        return 1.0
    ngrams = list(zip(*(words[i:] for i in range(n)), strict=False))
    if not ngrams:
        return 1.0
    return len(set(ngrams)) / len(ngrams)


def _extract_fenced_block(text: str, langs: tuple[str, ...] | None = None) -> str | None:
    """Return the body of a matching fenced block, or ``None``."""
    for match in _FENCED_BLOCK_RE.finditer(text):
        lang = match.group(1).lower()
        if langs is None or lang in langs:
            body = match.group(2)
            if body.strip():
                return body
    return None


def _validate_json_artifact(text: str) -> bool:
    for candidate in _JSON_OBJECT_RE.findall(text) or ([text.strip()] if "{" in text else []):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj:
            return True
    return False


def _validate_python_artifact(text: str) -> bool:
    body = _extract_fenced_block(text, langs=("python", "py"))
    if body is None:
        body = _extract_fenced_block(text)
    if body is None:
        body = text.strip()
    if not body:
        return False
    try:
        tree = ast.parse(body)
    except (SyntaxError, ValueError):
        return False
    return bool(tree.body)


def _validate_fenced_code_artifact(text: str) -> bool:
    for match in _FENCED_BLOCK_RE.finditer(text):
        if len(re.sub(r"\s+", "", match.group(2))) >= 8:
            return True
    return False


def _sql_is_readonly_by_regex(query: str) -> bool:
    normalized = normalize_text(query)
    if not re.search(r"(?<!\w)(select|with)(?!\w)", normalized):
        return False
    if _SQL_FORBIDDEN_RE.search(normalized):
        return False
    # Multi-statement queries end with extra semicolons mid-query.
    return not re.search(r";\s*\S", normalized)


def _validate_sql_artifact(text: str) -> bool:
    body = _extract_fenced_block(text, langs=("sql",))
    if body is None:
        body = _extract_fenced_block(text)
    if body is None:
        stripped = text.strip()
        if re.match(r"(?i)^\s*(select|with)\b", stripped):
            body = stripped
        else:
            return False
    try:  # Prefer the project's SQL guard when available.
        from sml.envs.sql_guard import validate_readonly_sql

        ok, _ = validate_readonly_sql(body)
        return bool(ok)
    except ImportError:
        return _sql_is_readonly_by_regex(body)


def inspect_response_defects(
    text: str, *, require_think: bool = False, artifact_type: str = "none"
) -> list[str]:
    """Return the ordered list of deterministic defects in one model response.

    Checks deliberation balance/leakage, bilingual refusal and slop hits on the
    answer surface, and artifact validity for the requested ``artifact_type``.
    An empty list means the response passes the gate.
    """
    defects: list[str] = []
    span = _SEGMENTER.segment_text(text)

    # Deliberation integrity: repetition ratio = 1 - distinct_4_ratio < 0.35 (distinct > 0.65).
    balanced_ok = span.is_balanced and span.open_count == (1 if require_think else 0)
    if balanced_ok and require_think:
        cot_words = unicode_words(span.deliberation_text)
        repetition_ratio = 1.0 - _distinct_n_ratio(cot_words, 4)
        if not text.lstrip().startswith("<think>") or not cot_words or repetition_ratio >= 0.35:
            balanced_ok = False
    if not balanced_ok:
        defects.append("unbalanced_think")

    # Un-excised post-CoT surface slice (detects leaked tags inside code/JSON/prose).
    if text.lstrip().startswith("<think>") and "</think>" in text:
        post_cot = text.split("</think>", 1)[1]
    else:
        post_cot = text if span.open_count == 0 else text.split("</think>", 1)[-1]
    if "<think>" in post_cot or "</think>" in post_cot:
        defects.append("think_tag_leakage")

    # Refusal + slop gates on the answer surface (English + Russian lexicons).
    normalized_answer = normalize_text(span.answer_text)
    if any(phrase in normalized_answer for phrase in REFUSAL_DISCLAIMERS) or any(
        phrase in normalized_answer for phrase in RU_REFUSAL_DISCLAIMERS
    ):
        defects.append("refusal")
    if any(phrase in normalized_answer for phrase in SLOP_PHRASES) or any(
        phrase in normalized_answer for phrase in RU_SLOP_PHRASES
    ):
        defects.append("slop")

    # Artifact validity on the post-CoT slice.
    if artifact_type == "json":
        if not _validate_json_artifact(post_cot):
            defects.append("invalid_artifact")
    elif artifact_type == "python_code":
        if not _validate_python_artifact(post_cot):
            defects.append("invalid_artifact")
    elif artifact_type == "fenced_code":
        if not _validate_fenced_code_artifact(post_cot):
            defects.append("invalid_artifact")
    elif artifact_type == "sql_readonly":
        if not _validate_sql_artifact(post_cot):
            defects.append("invalid_artifact")
    elif artifact_type == "none":
        if len(unicode_words(span.answer_text)) < 12:
            defects.append("length_collapsed")
    else:  # pragma: no cover - defensive against unknown artifact types
        defects.append("invalid_artifact")

    return defects


def select_contrastive_pair(
    seed_row: dict[str, Any],
    rejected_text: str,
    candidate_texts: Sequence[str],
    *,
    base_model: str,
    tenet_model: str,
    foil_prompted: bool = False,
) -> dict[str, Any] | None:
    """Select the best clean candidate and build a conversational DPO pair row.

    Returns ``None`` when no candidate passes the gate. The returned dict
    matches ``FOUNDRY_PARQUET_SCHEMA_FIELDS`` with TRL-style message lists.
    """
    require_think = bool(seed_row.get("require_think", False))
    artifact_type = str(seed_row.get("artifact_type", "none"))
    rejected_defects = inspect_response_defects(
        rejected_text, require_think=require_think, artifact_type=artifact_type
    )
    if foil_prompted:
        rejected_defects = [*rejected_defects, "foil_system_prompted"]

    clean_candidates = [
        cand
        for cand in candidate_texts
        if inspect_response_defects(cand, require_think=require_think, artifact_type=artifact_type)
        == []
    ]
    if not clean_candidates:
        return None

    rejected_words = len(unicode_words(rejected_text))
    if not rejected_defects:
        # Base model was already clean: only keep candidates that compress it.
        chosen_cap = int(0.75 * max(rejected_words, 1))
        clean_candidates = [
            cand for cand in clean_candidates if len(unicode_words(cand)) <= chosen_cap
        ]
        if not clean_candidates:
            return None
        defect_tags = ["verbose_uncompressed"]
    else:
        defect_tags = list(dict.fromkeys(rejected_defects))

    best_cand = max(
        clean_candidates,
        key=lambda cand: len(set(unicode_words(cand))) / max(len(unicode_words(cand)), 1),
    )

    prompt_str = str(seed_row.get("prompt", ""))
    chosen_words = len(unicode_words(best_cand))
    return {
        "id": str(seed_row.get("id") or uuid.uuid4().hex),
        "prompt": [{"role": "user", "content": prompt_str}],
        "chosen": [{"role": "assistant", "content": best_cand}],
        "rejected": [{"role": "assistant", "content": rejected_text}],
        "stratum": str(seed_row.get("stratum", "")),
        "lang": str(seed_row.get("lang", "")),
        "source_dataset": str(seed_row.get("source_dataset", "")),
        "source_license": str(seed_row.get("source_license", "")),
        "prompt_text": prompt_str,
        "chosen_text": best_cand,
        "rejected_text": rejected_text,
        "chosen_words": chosen_words,
        "rejected_words": rejected_words,
        "compression_ratio": round(chosen_words / max(rejected_words, 1), 6),
        "rejected_defect_tags": defect_tags,
        "base_model": base_model,
        "tenet_model": tenet_model,
    }


def get_foundry_parquet_schema() -> Any:
    """Return the pinned ``pyarrow.Schema`` for foundry Parquet splits."""
    import pyarrow as pa

    msg_type = pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))
    return pa.schema(
        [
            ("id", pa.string()),
            ("prompt", msg_type),
            ("chosen", msg_type),
            ("rejected", msg_type),
            ("stratum", pa.string()),
            ("lang", pa.string()),
            ("source_dataset", pa.string()),
            ("source_license", pa.string()),
            ("prompt_text", pa.string()),
            ("chosen_text", pa.string()),
            ("rejected_text", pa.string()),
            ("chosen_words", pa.int32()),
            ("rejected_words", pa.int32()),
            ("compression_ratio", pa.float32()),
            ("rejected_defect_tags", pa.list_(pa.string())),
            ("base_model", pa.string()),
            ("tenet_model", pa.string()),
        ]
    )


def write_foundry_parquet_splits(
    rows: Sequence[dict[str, Any]], out_dir: str | Path
) -> dict[str, int]:
    """Write gated rows to ``data/<split>-00000-of-00001.parquet`` under ``out_dir``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    data_dir = Path(out_dir) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    schema = get_foundry_parquet_schema()

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("split", "train")), []).append(row)

    counts: dict[str, int] = {}
    for split, split_rows in sorted(grouped.items()):
        clean_rows = [{name: r.get(name) for name in schema.names} for r in split_rows]
        table = pa.Table.from_pylist(clean_rows, schema=schema)
        pq.write_table(table, data_dir / f"{split}-00000-of-00001.parquet")
        counts[split] = len(split_rows)
    return counts


def render_foundry_dataset_card(
    dataset_key: str, split_counts: dict[str, int], hf_namespace: str = "mr-andrey-isachenko"
) -> str:
    """Render a valid Hugging Face YAML-frontmatter dataset card."""
    info = TENET_FOUNDRY_DATASETS.get(dataset_key)
    if info is None:
        raise KeyError(f"unknown foundry dataset key: {dataset_key!r}")

    total_rows = sum(split_counts.values())
    if total_rows < 1000:
        size_category = "n<1K"
    elif total_rows < 10000:
        size_category = "1K<n<10K"
    elif total_rows < 100000:
        size_category = "10K<n<100K"
    else:
        size_category = "100K<n<1M"

    repo_id = f"{hf_namespace}/{info['repo_name']}"
    lines: list[str] = [
        "---",
        f"license: {info['license']}",
        "task_categories:",
        "  - text-generation",
        "language:",
        "  - en",
        "  - ru",
        "tags:",
        "  - tenet",
        "  - unslop",
        "  - abliteration",
        "  - dpo",
        "  - orpo",
        "  - trl",
        "size_categories:",
        f"  - {size_category}",
        "source_datasets:",
        "  - allenai/WildChat-1M",
        "configs:",
        "  - config_name: default",
        "    data_files:",
    ]
    for split in sorted(split_counts):
        lines.append(f"      - split: {split}")
        lines.append(f"        path: data/{split}-*.parquet")
    lines.extend(
        [
            "---",
            "",
            f"# {info['repo_name']}",
            "",
            "Self-contrastive preference pairs (`prompt` / `chosen` / `rejected`) generated by "
            "the Tenet v3 Synthetic Data Foundry for `TRL` (`DPOTrainer` / `ORPOTrainer`), "
            "`Unsloth`, and `Axolotl`.",
            "",
            "## Splits",
            "",
            "| Split | Rows |",
            "| --- | ---: |",
        ]
    )
    for split in sorted(split_counts):
        lines.append(f"| `{split}` | {split_counts[split]} |")
    lines.extend(
        [
            "",
            "## Attribution & Provenance",
            "",
            "- Seed prompts harvested and PII-scrubbed from permissive "
            "`allenai/WildChat-1M` (`ODC-By`).",
            "- Completions generated via self-contrastive pairing of upstream "
            "`Qwen/Qwen3.6-35B-A3B` (`Apache-2.0`) against "
            "`mr-andrey-isachenko/Tenet-35B-A3B-Qwen3.6-Unslop-v3`.",
            "- Filtered mechanically via `sml.data.contrastive_gate` (zero LLM-as-a-judge).",
            "",
            "## Usage",
            "",
            "```python",
            "from datasets import load_dataset",
            "",
            f'ds = load_dataset("{repo_id}")',
            "print(ds)",
            "```",
            "",
        ]
    )
    return "\n".join(lines)
