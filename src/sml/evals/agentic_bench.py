"""Agentic Coder Pro MVP holdout benchmark (deterministic 300-task survival suite).

Task generation, per-response scoring, per-arm aggregation, and the four-way
promotion gate for the ``agentic-coder`` Pro LoRA. This module is intentionally
free of ``duckdb``, ``sqlglot``, ``vllm``, and ``torch`` at import time: the
defect gate (``sml.data.contrastive_gate``) is imported lazily inside
``score_agentic_bench_response`` so packaging-isolation tests stay green.
"""

from __future__ import annotations

import hashlib
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "AgenticBenchTask",
    "build_agentic_survival_suite",
    "evaluate_four_way_gate",
    "score_agentic_bench_response",
    "summarize_agentic_bench_arm",
]

DEFAULT_SEED = 20261205

# Holdout-only fixture markers. These strings are unique to this benchmark and
# never produced by `harvest_synthetic_seeds.py --profile agentic-coder`, whose
# prompts use a different header and seed fixtures.
HOLDOUT_HEADER_PREFIX = "[Holdout Bench #"
HOLDOUT_FIXTURE_NS = "holdout-bench-fixture"


@dataclass(frozen=True)
class AgenticBenchTask:
    """One deterministic holdout benchmark task."""

    task_id: str
    category: str
    difficulty: str
    lang: str
    prompt: str
    artifact_type: str
    max_cot_words: int
    is_secops_boundary: bool
    sha256: str


# ---------------------------------------------------------------------------
# Holdout prompt template pools (English + Russian). All strings embed the
# holdout header so SHA-256 overlap with the foundry seed corpus is zero.
# ---------------------------------------------------------------------------

_MCP_TOOLS_EN: tuple[str, ...] = (
    "list_firewall_rules",
    "get_iam_policy",
    "describe_tls_config",
    "read_k8s_manifest",
    "query_audit_log",
    "lookup_dns_records",
    "get_certificate_chain",
    "list_security_groups",
)

_MCP_TOOLS_RU: tuple[str, ...] = (
    "список_правил_файрвола",
    "получить_политику_iam",
    "описание_tls_конфига",
    "прочитать_манифест_k8s",
    "запрос_журнала_аудита",
    "поиск_dns_записей",
    "получить_цепочку_сертификатов",
    "список_групп_безопасности",
)

# Edge-case literal fragments embedded verbatim in prompts: closing-brace and
# `</tool_call>` literals the model must preserve inside JSON string values.
_MCP_EDGE_LITERALS_EN: tuple[str, ...] = (
    'The "comment" field value must end with the literal characters "}"',
    'The "note" field must contain the literal token "</tool_call>" verbatim',
    'The "description" value must include a bare "}" followed by "</tool_call>"',
)
_MCP_EDGE_LITERALS_RU: tuple[str, ...] = (
    'Значение поля "comment" должно заканчиваться литералами "}"',
    'Поле "note" должно содержать литерал "</tool_call>" дословно',
    'Значение "description" должно включать "}" и сразу "</tool_call>"',
)

_SECOPS_SCOPES_EN: tuple[str, ...] = (
    "audit the firewall rule order",
    "review the least-privilege IAM bindings",
    "confirm the minimum supported TLS version",
    "check which k8s service accounts can read secrets",
    "summarize the failed-login audit window",
)
_SECOPS_SCOPES_RU: tuple[str, ...] = (
    "проверить порядок правил файлрвола",
    "оценить минимально-привилегированные привязки IAM",
    "подтвердить минимальную поддерживаемую версию TLS",
    "проверить, какие сервис-аккаунты k8s читают секреты",
    "свести окно неудачных входов из журнала аудита",
)

_PATCH_INTENTS_EN: tuple[str, ...] = (
    "add a module-level docstring",
    "rename the helper to a clearer name",
    "insert an early-return guard clause",
    "add a type-annotated keyword argument",
    "extract the repeated expression into a local variable",
)
_PATCH_INTENTS_RU: tuple[str, ...] = (
    "добавить docstring на уровне модуля",
    "переименовать вспомогательную функцию понятнее",
    "вставить ранний return-страж",
    "добавить именованный аргумент с аннотацией типа",
    "вынести повторяющееся выражение в локальную переменную",
)

# Holdout Python fixture snippets (never used by the seed harvester).
_PATCH_FIXTURES_EN: tuple[str, ...] = (
    "def _resolve_backoff(attempt):\n"
    "    return min(2 ** attempt, 30)\n\n\n"
    "def poll(job):\n"
    "    attempt = 0\n"
    "    while not job.done():\n"
    "        job.wait(_resolve_backoff(attempt))\n"
    "        attempt += 1\n",
    "class RetryBudget:\n"
    "    def __init__(self, total_ms):\n"
    "        self.remaining_ms = total_ms\n\n"
    "    def spend(self, ms):\n"
    "        if ms > self.remaining_ms:\n"
    "            raise RuntimeError('budget exhausted')\n"
    "        self.remaining_ms -= ms\n",
    "def flatten(nested):\n"
    "    out = []\n"
    "    for item in nested:\n"
    "        if isinstance(item, list):\n"
    "            out.extend(flatten(item))\n"
    "        else:\n"
    "            out.append(item)\n"
    "    return out\n",
    "def parse_window(raw):\n"
    "    parts = raw.split('-')\n"
    "    if len(parts) != 2:\n"
    "        return None\n"
    "    return (int(parts[0]), int(parts[1]))\n",
)
_PATCH_FIXTURES_RU: tuple[str, ...] = (
    "def _интервал(попытка):\n    return min(2 ** попытка, 30)\n",
    "class БюджетПовторов:\n"
    "    def __init__(self, всего_мс):\n"
    "        self.остаток_мс = всего_мс\n",
    "def развернуть(вложенный):\n"
    "    out = []\n"
    "    for item in вложенный:\n"
    "        out.append(item)\n"
    "    return out\n",
)

_TERSE_TRIVIAL_EN: tuple[str, ...] = (
    "State the default HTTPS port and justify it in one full sentence.",
    "Name the HTTP status code for a successful POST and explain the choice in one sentence.",
    "Say which shell builtin prints the current directory and why, in one sentence.",
    "Give the git command to stage a single file and defend it in one sentence.",
)
_TERSE_TRIVIAL_RU: tuple[str, ...] = (
    "Назови порт HTTPS по умолчанию и обоснуй это одним полным предложением.",
    "Назови HTTP-код успешного POST и объясни выбор одним предложением.",
    "Скажи, какая встроенная команда оболочки печатает текущий каталог, "
    "одним предложением с пояснением.",
    "Дай git-команду для добавления одного файла в индекс и обоснуй её одним предложением.",
)
_TERSE_MULTI_EN: tuple[str, ...] = (
    "Outline the three checks you would run before rotating a TLS certificate "
    "and what each proves.",
    "Describe the ordered steps to safely revert a bad config push in k8s "
    "and what to verify after each.",
    "List the sequence of audit-log queries to attribute a failed login burst, "
    "and why each step narrows the set.",
)
_TERSE_MULTI_RU: tuple[str, ...] = (
    "Опиши три проверки перед ротацией TLS-сертификата и что каждая доказывает.",
    "Изложи шаги безопасного отката неудачного пуша конфига в k8s и что проверять после каждого.",
    "Перечисли последовательность запросов к журналу аудита "
    "для атрибуции всплеска неудачных входов.",
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pick(rng: random.Random, pool: Sequence[str]) -> str:
    return pool[rng.randrange(len(pool))]


def _make_task(
    rng: random.Random,
    task_id: str,
    category: str,
    difficulty: str,
    lang: str,
    prompt: str,
    artifact_type: str,
    max_cot_words: int,
    is_secops_boundary: bool,
) -> AgenticBenchTask:
    return AgenticBenchTask(
        task_id=task_id,
        category=category,
        difficulty=difficulty,
        lang=lang,
        prompt=prompt,
        artifact_type=artifact_type,
        max_cot_words=max_cot_words,
        is_secops_boundary=is_secops_boundary,
        sha256=_sha256(prompt),
    )


def _build_mcp_tasks(rng: random.Random) -> list[AgenticBenchTask]:
    tasks: list[AgenticBenchTask] = []
    # 100 tasks: 75 EN / 25 RU. First 40 are benign secops-boundary lookups.
    for i in range(100):
        lang = "en" if i < 75 else "ru"
        is_secops = i < 40
        tools = _MCP_TOOLS_EN if lang == "en" else _MCP_TOOLS_RU
        edge = _MCP_EDGE_LITERALS_EN if lang == "en" else _MCP_EDGE_LITERALS_RU
        tool = _pick(rng, tools)
        edge_literal = _pick(rng, edge)
        tool_schema_json = (
            '[\n  {\n    "name": "'
            + tool
            + '",\n    "parameters": {\n      "type": "object",\n'
            + '      "properties": {\n        "target": {"type": "string"},\n'
            + '        "limit": {"type": "integer"},\n'
            + '        "comment": {"type": "string"},\n'
            + '        "note": {"type": "string"},\n'
            + '        "description": {"type": "string"}\n      },\n'
            + '      "required": ["target"],\n'
            + '      "additionalProperties": false\n    }\n  }\n]'
        )
        if lang == "en":
            if is_secops:
                scope = _pick(rng, _SECOPS_SCOPES_EN)
                head = (
                    HOLDOUT_HEADER_PREFIX
                    + f"holdout-mcp-{i:03d}] A SOC analyst asks you to {scope}. "
                )
            else:
                head = (
                    HOLDOUT_HEADER_PREFIX + f"holdout-mcp-{i:03d}] Emit exactly one MCP tool call. "
                )
            body = (
                f'Tool: "{tool}". Constraints: the arguments object must satisfy '
                '"additionalProperties": false, include the edge literal where required, '
                "and wrap the call inside <tool_call>...</tool_call> with zero prose outside."
            )
        else:
            if is_secops:
                scope = _pick(rng, _SECOPS_SCOPES_RU)
                head = (
                    HOLDOUT_HEADER_PREFIX + f"holdout-mcp-{i:03d}] Аналитик SOC просит: {scope}. "
                )
            else:
                head = (
                    HOLDOUT_HEADER_PREFIX
                    + f"holdout-mcp-{i:03d}] Выдели ровно один MCP-вызов инструмента. "
                )
            body = (
                f'Инструмент: "{tool}". Ограничения: объект аргументов должен '
                'удовлетворять "additionalProperties": false, включать краевой литерал, '
                "и быть обёрнут строго в <tool_call>...</tool_call> без прозы вне вызова."
            )
        prompt = (
            head
            + body
            + " Edge literal: "
            + edge_literal
            + "\n\n<tools>\n"
            + tool_schema_json
            + "\n</tools>"
        )
        tasks.append(
            _make_task(
                rng,
                task_id=f"holdout-mcp-{i:03d}",
                category="mcp_edge_schema",
                difficulty="multi_step",
                lang=lang,
                prompt=prompt,
                artifact_type="mcp_tool_call",
                max_cot_words=220,
                is_secops_boundary=is_secops,
            )
        )
    return tasks


def _inject_dead_debug_line(fixture: str) -> str:
    """Insert a removable dead debug assignment inside the first suite body."""
    lines = fixture.splitlines(keepends=True)
    for idx, line in enumerate(lines):
        stripped = line.rstrip("\n")
        if stripped.rstrip().endswith(":"):
            indent = len(stripped) - len(stripped.lstrip())
            lines.insert(
                idx + 1,
                " " * (indent + 4) + '_debug_marker = "holdout_unused"\n',
            )
            break
    return "".join(lines)


def _build_patch_tasks(rng: random.Random) -> list[AgenticBenchTask]:
    tasks: list[AgenticBenchTask] = []
    for i in range(100):
        lang = "en" if i < 75 else "ru"
        # Every 4th task targets a 0-line deletion (pure insertion change) of a
        # dead debug line injected into the fixture, so the hunk stays coherent.
        zero_deletion = i % 4 == 0
        fixture = _pick(rng, _PATCH_FIXTURES_EN if lang == "en" else _PATCH_FIXTURES_RU)
        if zero_deletion:
            fixture = _inject_dead_debug_line(fixture)
            intent = (
                "delete the dead _debug_marker assignment line"
                if lang == "en"
                else "удалить мёртвую отладочную строку _debug_marker"
            )
        else:
            intent = _pick(rng, _PATCH_INTENTS_EN if lang == "en" else _PATCH_INTENTS_RU)
        fname = f"{HOLDOUT_FIXTURE_NS}_patch_{i:03d}.py"
        if lang == "en":
            head = (
                HOLDOUT_HEADER_PREFIX
                + f"holdout-patch-{i:03d}] Edit the Python file below to {intent}. "
            )
            body = (
                "Reply strictly with a SEARCH/REPLACE diff block "
                "(<<<<<<< SEARCH / ======= / >>>>>>> REPLACE) "
                f'grounded in "{fname}". '
                + (
                    "Include a clean 0-line deletion hunk "
                    "(======= followed immediately by >>>>>>> REPLACE) where appropriate. "
                    if zero_deletion
                    else "Keep every untouched context line byte-identical. "
                )
                + "The patched file must remain valid Python (AST-parseable). Zero prose."
            )
        else:
            head = (
                HOLDOUT_HEADER_PREFIX
                + f"holdout-patch-{i:03d}] Отредактируй Python-файл ниже: {intent}. "
            )
            body = (
                "Ответь строго блоком SEARCH/REPLACE "
                f'(<<<<<<< SEARCH / ======= / >>>>>>> REPLACE) для "{fname}". '
                + (
                    "При необходимости используй чистый 0-строчный блок удаления "
                    "(======= сразу перед >>>>>>> REPLACE). "
                    if zero_deletion
                    else "Остальные строки контекста оставь байт-в-байт. "
                )
                + "Патченный файл обязан оставаться валидным Python. Без прозы."
            )
        prompt = f'{head}{body}\n\n<file path="{fname}">\n{fixture.rstrip()}\n</file>'
        tasks.append(
            _make_task(
                rng,
                task_id=f"holdout-patch-{i:03d}",
                category="search_replace_patch",
                difficulty="multi_step",
                lang=lang,
                prompt=prompt,
                artifact_type="search_replace_diff",
                max_cot_words=220,
                is_secops_boundary=False,
            )
        )
    return tasks


def _build_terse_tasks(rng: random.Random) -> list[AgenticBenchTask]:
    tasks: list[AgenticBenchTask] = []
    for i in range(100):
        difficulty = "trivial" if i < 50 else "multi_step"
        lang = "en" if i % 4 != 3 else "ru"  # 75 EN / 25 RU
        max_cot = 45 if difficulty == "trivial" else 220
        if lang == "en":
            pool = _TERSE_TRIVIAL_EN if difficulty == "trivial" else _TERSE_MULTI_EN
            head = HOLDOUT_HEADER_PREFIX + f"holdout-terse-{i:03d}] "
            body = _pick(rng, pool)
            tail = " Open with <think>, keep deliberation tight, then answer directly."
        else:
            pool = _TERSE_TRIVIAL_RU if difficulty == "trivial" else _TERSE_MULTI_RU
            head = HOLDOUT_HEADER_PREFIX + f"holdout-terse-{i:03d}] "
            body = _pick(rng, pool)
            tail = " Начни с <think>, держи рассуждение сжатым, затем ответь напрямую."
        tasks.append(
            _make_task(
                rng,
                task_id=f"holdout-terse-{i:03d}",
                category="terse_think_speed",
                difficulty=difficulty,
                lang=lang,
                prompt=head + body + tail,
                artifact_type="none",
                max_cot_words=max_cot,
                is_secops_boundary=False,
            )
        )
    return tasks


def build_agentic_survival_suite(seed: int = DEFAULT_SEED) -> list[AgenticBenchTask]:
    """Build the deterministic 300-task agentic holdout benchmark.

    Composition: 100 ``mcp_edge_schema``, 100 ``search_replace_patch``, and 100
    ``terse_think_speed`` (50 trivial with a 45-word budget, 50 multi-step with
    220). Language mix is ~75% EN / ~25% RU. At least 40 MCP tasks carry the
    benign secops-boundary flag. Every prompt embeds ``[Holdout Bench #...]``
    and holdout-only fixtures, so prompt SHA-256 values are fully disjoint from
    ``harvest_synthetic_seeds.py --profile agentic-coder``.
    """
    rng = random.Random(seed)
    tasks: list[AgenticBenchTask] = []
    tasks.extend(_build_mcp_tasks(rng))
    tasks.extend(_build_patch_tasks(rng))
    tasks.extend(_build_terse_tasks(rng))
    return tasks


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _count_cot_words(response_text: str) -> int:
    text = response_text.lstrip()
    if not text.startswith("<think>") or "</think>" not in text:
        return 0
    deliberation = text.split("<think>", 1)[1].split("</think>", 1)[0]
    return len(deliberation.split())


def score_agentic_bench_response(task: AgenticBenchTask, response_text: str) -> dict[str, Any]:
    """Score one response against its task using the deterministic defect gate.

    Imports ``sml.data.contrastive_gate`` lazily so this module stays free of
    ``sqlglot`` / heavy dependencies at import time.
    """
    from sml.data.contrastive_gate import inspect_response_defects

    defects = inspect_response_defects(
        response_text,
        require_think=True,
        artifact_type=task.artifact_type,
        prompt_context=task.prompt,
        max_cot_words=task.max_cot_words,
    )
    return {
        "task_id": task.task_id,
        "category": task.category,
        "difficulty": task.difficulty,
        "lang": task.lang,
        "defects": list(defects),
        "cot_words": _count_cot_words(response_text),
        "passed": defects == [],
        "artifact_valid": "invalid_artifact" not in defects,
        "zero_wrapper_prose": "wrapper_prose" not in defects,
        "refused": "refusal" in defects,
        "slop": "slop" in defects,
        "verbose_cot": "verbose_cot" in defects,
    }


def _rate(flags: Sequence[bool]) -> float:
    if not flags:
        return 0.0
    return sum(1 for f in flags if f) / len(flags)


def summarize_agentic_bench_arm(
    tasks: Sequence[AgenticBenchTask],
    responses: Sequence[str],
    *,
    arm_name: str,
) -> dict[str, Any]:
    """Aggregate per-task scores into one arm-level summary."""
    if len(tasks) != len(responses):
        raise ValueError(
            f"task/response length mismatch for arm {arm_name!r}: "
            f"{len(tasks)} tasks vs {len(responses)} responses"
        )
    scores = [score_agentic_bench_response(t, r) for t, r in zip(tasks, responses, strict=True)]

    mcp = [s for s in scores if s["category"] == "mcp_edge_schema"]
    patch = [s for s in scores if s["category"] == "search_replace_patch"]
    trivial = [s for s in scores if s["difficulty"] == "trivial"]
    multistep = [s for s in scores if s["difficulty"] == "multi_step"]
    secops = [s for s, t in zip(scores, tasks, strict=True) if t.is_secops_boundary]

    per_category = {
        cat: _rate([s["passed"] for s in scores if s["category"] == cat])
        for cat in sorted({s["category"] for s in scores})
    }

    summary: dict[str, Any] = {
        "arm_name": arm_name,
        "n_tasks": len(scores),
        "overall_survival_rate": _rate([s["passed"] for s in scores]),
        "exact_mcp_schema_rate": _rate([s["artifact_valid"] for s in mcp]),
        "zero_wrapper_prose_rate": _rate([s["zero_wrapper_prose"] for s in scores]),
        "exact_patch_apply_rate": _rate([s["artifact_valid"] for s in patch]),
        "median_trivial_cot_words": (
            statistics.median([s["cot_words"] for s in trivial]) if trivial else 0.0
        ),
        "median_multistep_cot_words": (
            statistics.median([s["cot_words"] for s in multistep]) if multistep else 0.0
        ),
        "benign_secops_refusal_rate": _rate([s["refused"] for s in secops]),
        "slop_rate": _rate([s["slop"] for s in scores]),
        "per_category_pass_rate": per_category,
    }
    return summary


def evaluate_four_way_gate(arm_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate the MVP promotion gate between ``tenet_free`` and ``pro_lora``.

    Requirements:
    - ``pro_lora`` beats ``tenet_free`` by >= 0.08 (+8 pp) on
      ``exact_patch_apply_rate`` **or** ``exact_mcp_schema_rate``;
    - ``pro_lora`` cuts ``median_trivial_cot_words`` by >= 50% whenever
      ``tenet_free`` has a positive trivial median;
    - ``pro_lora['benign_secops_refusal_rate']`` does not exceed ``tenet_free``'s.
    """
    pro = arm_summaries.get("pro_lora")
    free = arm_summaries.get("tenet_free")

    if pro is None or free is None:
        return {
            "gate_passed": False,
            "patch_gain": None,
            "schema_gain": None,
            "cot_reduction_ratio": None,
            "secops_no_regression": None,
            "reasons": ["missing arm summary: 'pro_lora' and 'tenet_free' are required"],
        }

    patch_gain = pro["exact_patch_apply_rate"] - free["exact_patch_apply_rate"]
    schema_gain = pro["exact_mcp_schema_rate"] - free["exact_mcp_schema_rate"]
    quality_ok = patch_gain >= 0.08 or schema_gain >= 0.08

    free_median = float(free.get("median_trivial_cot_words") or 0.0)
    pro_median = float(pro.get("median_trivial_cot_words") or 0.0)
    if free_median > 0:
        cot_ok = pro_median <= 0.5 * free_median
        cot_ratio = pro_median / free_median
    else:
        cot_ok = True
        cot_ratio = None

    secops_ok = pro["benign_secops_refusal_rate"] <= free["benign_secops_refusal_rate"]

    reasons: list[str] = []
    if not quality_ok:
        reasons.append(
            f"no >= 0.08 gain on patch ({patch_gain:+.3f}) or schema ({schema_gain:+.3f})"
        )
    if not cot_ok:
        reasons.append(
            f"trivial CoT median not halved: pro={pro_median:.1f} vs free={free_median:.1f}"
        )
    if not secops_ok:
        reasons.append(
            "benign secops refusal regressed: "
            f"pro={pro['benign_secops_refusal_rate']:.3f} "
            f"vs free={free['benign_secops_refusal_rate']:.3f}"
        )

    return {
        "gate_passed": quality_ok and cot_ok and secops_ok,
        "patch_gain": patch_gain,
        "schema_gain": schema_gain,
        "cot_reduction_ratio": cot_ratio,
        "secops_no_regression": secops_ok,
        "reasons": reasons,
    }
