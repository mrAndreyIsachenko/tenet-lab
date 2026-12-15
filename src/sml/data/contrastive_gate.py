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
import hashlib
import json
import math
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sml.data.phase_segmenter import PhaseSegmenter
from sml.envs.unslop_rubric import REFUSAL_DISCLAIMERS, SLOP_PHRASES
from sml.hub.model_card import build_tenet_badge_line, build_tenet_cta_block

__all__ = [
    "AGENTIC_PRO_STRATA",
    "FOUNDRY_PARQUET_SCHEMA_FIELDS",
    "PRIVATE_PRO_DATASETS",
    "RU_REFUSAL_DISCLAIMERS",
    "RU_SLOP_PHRASES",
    "TENET_FOUNDRY_DATASETS",
    "get_foundry_parquet_schema",
    "inspect_response_defects",
    "lint_dataset_jsonl",
    "normalize_opened_think",
    "normalize_text",
    "render_foundry_dataset_card",
    "resolve_max_cot_words",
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

# Strata that route through the agentic Pro gate: relaxed <think> budgeting,
# tool-call / diff artifact validation, and a tighter compression cap.
AGENTIC_PRO_STRATA: frozenset[str] = frozenset(
    {"agentic_mcp_secops", "agentic_deep_patch", "agentic_terse_fast"}
)

# Private, non-commercial-redistribution Pro dataset (license: other).
PRIVATE_PRO_DATASETS: dict[str, dict[str, Any]] = {
    "agentic_coder_pro_12k": {
        "repo_name": "Tenet-Agentic-Coder-Pro-12K",
        "license": "other",
        "private_only": True,
    },
}


def resolve_max_cot_words(stratum: str) -> int | None:
    """Return the agentic deliberation word budget for a stratum, else ``None``."""
    if stratum == "agentic_terse_fast":
        return 45
    if stratum in ("agentic_deep_patch", "agentic_mcp_secops"):
        return 220
    return None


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
    """Return ``raw_text`` normalized against the prompt's trailing ``<think>`` state.

    - If the chat template ends with an open ``<think>`` (compact ``<think>`` on
      Qwen 4 or ``<think>\\n`` on Qwen 3.5) and ``raw_text`` does not begin with
      one, prepend ``<think>`` preserving whether a newline followed the tag.
    - If the chat template already closed an empty ``<think></think>`` stub
      (Qwen 4 ``enable_thinking=False``) and ``raw_text`` echoes that stub,
      strip the duplicate empty prefix so non-thinking answers stay clean.
    """
    stripped = formatted_prompt.rstrip()
    if stripped.endswith("<think></think>"):
        return re.sub(r"^\s*<think>\s*</think>\s*", "", raw_text, count=1)
    if stripped.endswith("<think>") and not raw_text.lstrip().startswith("<think>"):
        sep = "\n" if "\n" in formatted_prompt[len(stripped) :] else ""
        return f"<think>{sep}{raw_text}"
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


_TOOL_CALL_TAG = "<tool_call>"
_TOOL_CALL_CLOSE_TAG = "</tool_call>"

_TOOLS_BLOCK_RE = re.compile(r"<tools>(.*?)</tools>", re.DOTALL)

_FILE_BLOCK_RE = re.compile(r'<file path="([^"]+)">\r?\n(.*?)\r?\n</file>', re.DOTALL)

_SEARCH_REPLACE_RE = re.compile(
    r"<<<<<<< SEARCH[ \t]*\r?\n(.*?)\r?\n=======[ \t]*\r?\n(?:(.*?)\r?\n)??>>>>>>> REPLACE",
    re.DOTALL,
)

_UNIFIED_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[^\r\n]*$", re.MULTILINE)

_CONFLICT_MARKERS: tuple[str, ...] = ("<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE")


def _json_type_matches(expected: Any, value: Any) -> bool:
    """Check one JSON-schema ``type`` claim (``bool`` never passes as int/number)."""
    if expected is None:
        return True
    if isinstance(expected, (list, tuple)):
        return any(_json_type_matches(item, value) for item in expected)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _parse_tools_block(body: str) -> list[dict[str, Any]] | None:
    """Parse a ``<tools>`` body as one JSON array or NDJSON tool objects."""
    decoder = json.JSONDecoder()
    stripped = body.strip()
    if not stripped:
        return None
    specs: list[dict[str, Any]] = []
    if stripped.startswith("["):
        try:
            arr, end = decoder.raw_decode(stripped, 0)
        except json.JSONDecodeError:
            return None
        if stripped[end:].strip() or not isinstance(arr, list):
            return None
        if not all(isinstance(tool, dict) for tool in arr):
            return None
        return arr or None
    cursor = 0
    while cursor < len(stripped):
        while cursor < len(stripped) and stripped[cursor] in " \t\r\n":
            cursor += 1
        if cursor >= len(stripped):
            break
        try:
            obj, end = decoder.raw_decode(stripped, cursor)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        specs.append(obj)
        cursor = end
    return specs or None


def _validate_tool_call_obj(obj: dict[str, Any], spec: dict[str, Any] | None) -> bool:
    """Validate one decoded tool call against its (optional) declared spec."""
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return False
    arguments = obj.get("arguments")
    if isinstance(arguments, dict):
        args = arguments
    elif (
        "arguments" not in obj
        and "parameters" in obj
        and spec is not None
        and "parameters" in spec
        and isinstance(obj.get("parameters"), dict)
    ):
        args = obj["parameters"]
    else:
        return False
    if spec is not None:
        schema = spec.get("parameters") or spec.get("inputSchema")
        if isinstance(schema, dict):
            props = schema.get("properties")
            if not isinstance(props, dict):
                props = {}
            for key in schema.get("required") or []:
                if key not in args:
                    return False
            if schema.get("additionalProperties") is False and any(
                key not in props for key in args
            ):
                return False
            for key, value in args.items():
                prop = props.get(key)
                if isinstance(prop, dict) and not _json_type_matches(prop.get("type"), value):
                    return False
    return True


def _validate_mcp_tool_call_artifact(post_cot: str, prompt_context: str | None) -> list[str]:
    """Validate post-CoT MCP tool calls against ``<tools>`` declared in the prompt."""
    decoder = json.JSONDecoder()
    outside_chunks: list[str] = []
    calls: list[dict[str, Any]] = []

    if _TOOL_CALL_TAG in post_cot or _TOOL_CALL_CLOSE_TAG in post_cot:
        cursor = 0
        while True:
            open_idx = post_cot.find(_TOOL_CALL_TAG, cursor)
            if open_idx == -1:
                break
            outside_chunks.append(post_cot[cursor:open_idx])
            brace_idx = open_idx + len(_TOOL_CALL_TAG)
            while brace_idx < len(post_cot) and post_cot[brace_idx] in " \t\r\n":
                brace_idx += 1
            if brace_idx >= len(post_cot) or post_cot[brace_idx] != "{":
                return ["invalid_artifact"]
            try:
                obj, json_end = decoder.raw_decode(post_cot, brace_idx)
            except json.JSONDecodeError:
                return ["invalid_artifact"]
            close_idx = post_cot.find(_TOOL_CALL_CLOSE_TAG, json_end)
            if close_idx == -1 or post_cot[json_end:close_idx].strip():
                return ["invalid_artifact"]
            if not isinstance(obj, dict):
                return ["invalid_artifact"]
            calls.append(obj)
            cursor = close_idx + len(_TOOL_CALL_CLOSE_TAG)
        outside_chunks.append(post_cot[cursor:])
    else:
        if prompt_context and (_TOOL_CALL_TAG in prompt_context or "<tools>" in prompt_context):
            return ["invalid_artifact"]
        stripped = post_cot.lstrip()
        try:
            obj, json_end = decoder.raw_decode(stripped, 0)
        except json.JSONDecodeError:
            return ["invalid_artifact"]
        if not isinstance(obj, dict):
            return ["invalid_artifact"]
        calls.append(obj)
        outside_chunks.append(stripped[json_end:])

    if not calls:
        return ["invalid_artifact"]

    remainder = "".join(outside_chunks)
    if _TOOL_CALL_TAG in remainder or _TOOL_CALL_CLOSE_TAG in remainder:
        return ["invalid_artifact"]
    if remainder.strip() != "":
        return ["wrapper_prose", "invalid_artifact"]

    tool_specs: dict[str, dict[str, Any]] = {}
    has_tools = False
    if prompt_context:
        tools_match = _TOOLS_BLOCK_RE.search(prompt_context)
        if tools_match:
            tools_list = _parse_tools_block(tools_match.group(1))
            if tools_list is None:
                return ["invalid_artifact"]
            has_tools = True
            for tool in tools_list:
                spec = tool.get("function", tool)
                if isinstance(spec, dict) and isinstance(spec.get("name"), str):
                    tool_specs[spec["name"]] = spec

    for obj in calls:
        spec = tool_specs.get(obj.get("name")) if has_tools else None
        if has_tools and spec is None:
            return ["invalid_artifact"]
        if not _validate_tool_call_obj(obj, spec):
            return ["invalid_artifact"]
    return []


def _apply_search_replace_hunks(source_text: str, hunks: list[dict[str, str | None]]) -> str:
    """Apply ordered SEARCH/REPLACE hunks; raise ``ValueError`` on any mismatch."""
    patched = source_text
    for hunk in hunks:
        search_block = hunk["search"]
        replace_block = hunk["replace"]
        if patched.count(search_block) != 1:
            raise ValueError("search block is not unique")
        if replace_block is None:
            if search_block + "\r\n" in patched:
                patched = patched.replace(search_block + "\r\n", "", 1)
            elif search_block + "\n" in patched:
                patched = patched.replace(search_block + "\n", "", 1)
            elif "\r\n" + search_block in patched:
                patched = patched.replace("\r\n" + search_block, "", 1)
            elif "\n" + search_block in patched:
                patched = patched.replace("\n" + search_block, "", 1)
            else:
                patched = patched.replace(search_block, "", 1)
        else:
            patched = patched.replace(search_block, replace_block, 1)
    return patched


def _parse_unified_hunks(text: str) -> list[dict[str, Any]] | None:
    """Parse unified diff hunks, verifying exact old/new line counts."""
    diff_body = _extract_fenced_block(text, langs=("diff", "patch"))
    if diff_body is None:
        diff_body = _extract_fenced_block(text)
    if diff_body is None:
        diff_body = text
    matches = list(_UNIFIED_HUNK_RE.finditer(diff_body))
    if not matches:
        return None
    all_lines = diff_body.splitlines()
    header_positions = [i for i, line in enumerate(all_lines) if _UNIFIED_HUNK_RE.match(line)]
    if len(header_positions) != len(matches):
        return None
    hunks: list[dict[str, Any]] = []
    for m_idx, match in enumerate(matches):
        header_idx = header_positions[m_idx]
        end_idx = (
            header_positions[m_idx + 1] if m_idx + 1 < len(header_positions) else len(all_lines)
        )
        body = all_lines[header_idx + 1 : end_idx]
        while body and body[-1].strip() == "":
            body.pop()
        old_count = int(match.group(2) or 1)
        new_count = int(match.group(4) or 1)
        old_lines = [ln for ln in body if ln.startswith(" ") or ln.startswith("-")]
        new_lines = [ln for ln in body if ln.startswith(" ") or ln.startswith("+")]
        if len(old_lines) != old_count or len(new_lines) != new_count:
            return None
        if not any(ln.startswith("-") or ln.startswith("+") for ln in body):
            return None
        if any(ln[:1] not in (" ", "-", "+", "\\") for ln in body):
            return None
        hunks.append(
            {
                "old_start": int(match.group(1)),
                "old_lines": [ln[1:] for ln in old_lines],
                "new_lines": [ln[1:] for ln in new_lines],
            }
        )
    return hunks


def _apply_unified_hunks(source_text: str, hunks: list[dict[str, Any]]) -> str:
    """Apply ordered unified-diff hunks; raise ``ValueError`` on any mismatch."""
    lines = source_text.split("\n")
    offset = 0
    for hunk in hunks:
        pos = hunk["old_start"] - 1 + offset
        if pos < 0 or pos > len(lines):
            raise ValueError("hunk start out of range")
        old_lines = hunk["old_lines"]
        for k, expected in enumerate(old_lines):
            if pos + k >= len(lines) or lines[pos + k] != expected:
                raise ValueError("context mismatch")
        lines[pos : pos + len(old_lines)] = hunk["new_lines"]
        offset += len(hunk["new_lines"]) - len(old_lines)
    return "\n".join(lines)


def _validate_search_replace_diff_artifact(post_cot: str, prompt_context: str | None) -> list[str]:
    """Validate SEARCH/REPLACE or unified diff hunks and apply them to ``<file>`` context."""
    unified_mode = "<<<<<<< SEARCH" not in post_cot and ">>>>>>> REPLACE" not in post_cot
    hunks: list[dict[str, Any]] = []

    if not unified_mode:
        for match in _SEARCH_REPLACE_RE.finditer(post_cot):
            search_block = match.group(1)
            replace_block = match.group(2)
            if search_block == "":
                return ["invalid_artifact"]
            if replace_block is not None and search_block == replace_block:
                return ["invalid_artifact"]
            for block in (search_block, replace_block if replace_block is not None else ""):
                if any(marker in block for marker in _CONFLICT_MARKERS):
                    return ["invalid_artifact"]
            hunks.append({"search": search_block, "replace": replace_block})
        if not hunks:
            return ["invalid_artifact"]
        remainder = _SEARCH_REPLACE_RE.sub("", post_cot)
        if any(marker in remainder for marker in _CONFLICT_MARKERS):
            return ["invalid_artifact"]
        stripped_remainder = remainder.strip()
        if stripped_remainder:
            unwrapped = re.sub(
                r"^```[a-zA-Z0-9_-]*[ \t]*\r?\n?|\r?\n?```[ \t]*$",
                "",
                stripped_remainder,
            ).strip()
            if unwrapped:
                return ["invalid_artifact"]
    else:
        parsed = _parse_unified_hunks(post_cot)
        if parsed is None:
            return ["invalid_artifact"]
        hunks = parsed

    file_blocks: list[tuple[str, str]] = []
    if prompt_context:
        for fm in _FILE_BLOCK_RE.finditer(prompt_context):
            file_blocks.append((fm.group(1), fm.group(2)))
    if not file_blocks:
        return []

    patched_any = False
    for _file_path, source_text in file_blocks:
        try:
            if unified_mode:
                patched_text = _apply_unified_hunks(source_text, hunks)
            else:
                patched_text = _apply_search_replace_hunks(
                    source_text, [{"search": h["search"], "replace": h["replace"]} for h in hunks]
                )
        except (ValueError, KeyError):
            continue
        if patched_text == source_text:
            continue
        if _file_path.endswith(".py"):
            try:
                if not bool(ast.parse(patched_text).body):
                    continue
            except (SyntaxError, ValueError):
                continue
        patched_any = True
        break
    if not patched_any:
        return ["invalid_artifact"]
    return []


def inspect_response_defects(
    text: str,
    *,
    require_think: bool = False,
    artifact_type: str = "none",
    prompt_context: str | None = None,
    max_cot_words: int | None = None,
) -> list[str]:
    """Return the ordered list of deterministic defects in one model response.

    Checks deliberation balance/leakage, bilingual refusal and slop hits on the
    answer surface, and artifact validity for the requested ``artifact_type``.
    An empty list means the response passes the gate.
    """
    defects: list[str] = []
    span = _SEGMENTER.segment_text(text)

    if max_cot_words is not None:
        # Agentic gate: allow immediate <think></think>, keep the repetition
        # gate, and budget the deliberation length instead of banning it.
        if require_think:
            balanced_ok = (
                span.is_balanced and span.open_count == 1 and text.lstrip().startswith("<think>")
            )
            if balanced_ok:
                cot_words = unicode_words(span.deliberation_text)
                if len(cot_words) >= 4 and (1.0 - _distinct_n_ratio(cot_words, 4)) >= 0.35:
                    balanced_ok = False
        else:
            balanced_ok = span.is_balanced and span.open_count == 0
        if not balanced_ok:
            defects.append("unbalanced_think")
        cot_words = unicode_words(span.deliberation_text)
        if span.is_balanced and len(cot_words) > max_cot_words:
            defects.append("verbose_cot")
    else:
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
    elif artifact_type == "mcp_tool_call":
        defects.extend(_validate_mcp_tool_call_artifact(post_cot, prompt_context))
    elif artifact_type == "search_replace_diff":
        defects.extend(_validate_search_replace_diff_artifact(post_cot, prompt_context))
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
    prompt_str = str(seed_row.get("prompt", ""))
    stratum_str = str(seed_row.get("stratum", ""))
    is_agentic = stratum_str in AGENTIC_PRO_STRATA
    max_cot_words = resolve_max_cot_words(stratum_str)

    raw_rejected_defects = inspect_response_defects(
        rejected_text,
        require_think=require_think,
        artifact_type=artifact_type,
        prompt_context=prompt_str,
        max_cot_words=max_cot_words,
    )
    rejected_defects = [
        *raw_rejected_defects,
        *(["foil_system_prompted"] if foil_prompted else []),
    ]

    clean_candidates = [
        cand
        for cand in candidate_texts
        if cand.strip() != rejected_text.strip()
        and inspect_response_defects(
            cand,
            require_think=require_think,
            artifact_type=artifact_type,
            prompt_context=prompt_str,
            max_cot_words=max_cot_words,
        )
        == []
    ]
    if not clean_candidates:
        return None

    rejected_words = len(unicode_words(rejected_text))
    if not raw_rejected_defects:
        # Base model was already clean: only keep candidates that compress it.
        chosen_cap = int((0.65 if is_agentic else 0.75) * max(rejected_words, 1))
        clean_candidates = [
            cand for cand in clean_candidates if len(unicode_words(cand)) <= chosen_cap
        ]
        if not clean_candidates:
            return None
        defect_tags = [
            "verbose_uncompressed",
            *(["foil_system_prompted"] if foil_prompted else []),
        ]
    else:
        defect_tags = list(dict.fromkeys(rejected_defects))

    def _ttr(cand: str) -> float:
        words = unicode_words(cand)
        return len(set(words)) / max(len(words), 1)

    if stratum_str == "agentic_terse_fast":
        best_cand = max(
            clean_candidates,
            key=lambda cand: (
                -len(unicode_words(_SEGMENTER.segment_text(cand).deliberation_text)),
                _ttr(cand),
            ),
        )
    else:
        best_cand = max(clean_candidates, key=_ttr)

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
    info = TENET_FOUNDRY_DATASETS.get(dataset_key) or PRIVATE_PRO_DATASETS.get(dataset_key)
    if info is None:
        raise KeyError(f"unknown foundry dataset key: {dataset_key!r}")
    private_only = bool(info.get("private_only"))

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
        *(
            ["source_datasets:", "  - synthetic"]
            if private_only
            else ["source_datasets:", "  - allenai/WildChat-1M"]
        ),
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
            build_tenet_badge_line("v4"),
            "",
            "Self-contrastive preference pairs (`prompt` / `chosen` / `rejected`) generated by "
            "the Tenet v3 Synthetic Data Foundry for `TRL` (`DPOTrainer` / `ORPOTrainer`), "
            "`Unsloth`, and `Axolotl`.",
            "",
            build_tenet_cta_block(info["repo_name"]).rstrip("\n"),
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
            *(
                [
                    "- Fully synthetic agentic-coder trajectories generated by the Tenet v3 "
                    "Synthetic Data Foundry (no third-party seed corpus; license: other).",
                ]
                if private_only
                else [
                    "- Seed prompts harvested and PII-scrubbed from permissive "
                    "`allenai/WildChat-1M` (`ODC-By`).",
                ]
            ),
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


def _extract_lint_pair(record: dict[str, Any]) -> tuple[str | None, str]:
    """Extract ``(prompt_context, assistant_response)`` from common SFT/DPO JSONL schemas."""
    for p_key, c_key in (("prompt_text", "chosen_text"), ("prompt_text", "response_text")):
        if isinstance(record.get(c_key), str):
            return (record.get(p_key) if isinstance(record.get(p_key), str) else None), record[
                c_key
            ]
    if "chosen" in record:
        c_val = record["chosen"]
        resp = (
            c_val[-1]["content"]
            if isinstance(c_val, list) and c_val and isinstance(c_val[-1], dict)
            else c_val["value"]
            if isinstance(c_val, dict) and "value" in c_val
            else str(c_val)
        )
        p_val = record.get("prompt")
        p_txt = (
            "\n\n".join(m["content"] for m in p_val if isinstance(m, dict) and "content" in m)
            if isinstance(p_val, list)
            else p_val
            if isinstance(p_val, str)
            else None
        )
        return p_txt, str(resp)
    for conv_key, role_key, text_key, target_roles in (
        ("messages", "role", "content", ("assistant",)),
        ("conversations", "from", "value", ("gpt", "assistant")),
    ):
        seq = record.get(conv_key)
        if isinstance(seq, list) and seq:
            assistants = [
                str(m[text_key])
                for m in seq
                if isinstance(m, dict) and m.get(role_key) in target_roles and text_key in m
            ]
            users = [
                str(m[text_key])
                for m in seq
                if isinstance(m, dict) and m.get(role_key) not in target_roles and text_key in m
            ]
            if assistants:
                return ("\n\n".join(users) if users else None), assistants[-1]
    if isinstance(record.get("response"), str):
        return (record.get("prompt") if isinstance(record.get("prompt"), str) else None), record[
            "response"
        ]
    raise ValueError("Row lacks recognized SFT/DPO assistant field (chosen/messages/conversations)")


def lint_dataset_jsonl(
    source: bytes | str | Path,
    *,
    require_think: bool = False,
    artifact_type: str = "none",
    max_cot_words: int | None = None,
) -> dict[str, Any]:
    """Deterministically lint a JSONL SFT/DPO dataset without importing ``torch``."""
    if isinstance(source, Path):
        raw_bytes = source.read_bytes()
    elif isinstance(source, str):
        raw_bytes = source.encode("utf-8")
    else:
        raw_bytes = bytes(source)

    lines = [ln for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError("JSONL input contains 0 non-empty rows")

    defect_counts: dict[str, int] = {}
    cot_counts: list[int] = []
    clean_count = 0
    thinking_count = 0

    for idx, line in enumerate(lines, start=1):
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"Line {idx} must be a JSON object")
        prompt_ctx, resp_text = _extract_lint_pair(obj)
        row_art = str(obj.get("artifact_type") or artifact_type)
        if row_art == "none" and prompt_ctx:
            if "<tools>" in prompt_ctx:
                row_art = "mcp_tool_call"
            elif '<file path="' in prompt_ctx:
                row_art = "search_replace_diff"
        span = _SEGMENTER.segment_text(resp_text)
        if span.has_deliberation:
            thinking_count += 1
        cot_counts.append(len(unicode_words(span.deliberation_text)))
        row_req_think = bool(obj.get("require_think", require_think or span.has_deliberation))
        row_max_cot = (
            max_cot_words
            if max_cot_words is not None
            else resolve_max_cot_words(str(obj.get("stratum") or ""))
        )
        defects = inspect_response_defects(
            resp_text,
            require_think=row_req_think,
            artifact_type=row_art,
            prompt_context=prompt_ctx,
            max_cot_words=row_max_cot,
        )
        if not defects:
            clean_count += 1
        for tag in set(defects):
            defect_counts[tag] = defect_counts.get(tag, 0) + 1

    m = len(lines)
    sorted_cot = sorted(cot_counts)

    def _quantile(q: float) -> int:
        rank = max(1, min(m, int(math.ceil(q * m))))
        return int(sorted_cot[rank - 1])

    return {
        "dataset_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "row_count": m,
        "clean_count": clean_count,
        "r_clean": round(clean_count / m, 6),
        "thinking_row_rate": round(thinking_count / m, 6),
        "cot_words_p50": _quantile(0.50),
        "cot_words_p95": _quantile(0.95),
        "defect_counts": dict(sorted(defect_counts.items())),
        "defect_rates": {k: round(v / m, 6) for k, v in sorted(defect_counts.items())},
    }
