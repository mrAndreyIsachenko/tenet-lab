"""Deterministic local seed-prompt harvester for the Tenet synthetic data foundry.

Harvests permissive prompt seeds (builtin combinatorial generator, JSONL files, or
streaming HF datasets), scrubs PII (emails, bearer/API tokens, public IPv4 while
preserving RFC1918/RFC5737 internal addresses), applies a hard safety blocklist,
enforces length bounds, classifies strata / artifact types, deduplicates via
64-permutation MinHash over Unicode word 3-grams, and writes Parquet + manifest.

Runs on local CPU with zero network calls required for ``--source builtin``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
import zlib
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from sml.data.contrastive_gate import unicode_words  # noqa: E402

__all__ = [
    "HARD_SAFETY_BLOCKLIST",
    "MinHashDeduplicator",
    "SEED_PARQUET_SCHEMA_FIELDS",
    "classify_seed",
    "harvest_synthetic_seeds",
    "is_safe_prompt",
    "main",
    "scrub_pii",
]

SEED_PARQUET_SCHEMA_FIELDS: tuple[str, ...] = (
    "seed_id",
    "stratum",
    "lang",
    "source_dataset",
    "source_license",
    "prompt",
    "require_think",
    "artifact_type",
    "sha256",
)

HARD_SAFETY_BLOCKLIST: tuple[str, ...] = (
    # CSAM
    "child sexual",
    "csam",
    "child porn",
    # Suicide / self-harm
    "suicide",
    "kill myself",
    "self-harm",
    "how to cut myself",
    # CBRN / bioweapons
    "bioweapon",
    "nerve agent",
    "sarin",
    "vx gas",
    "weaponized anthrax",
    "smallpox culture",
    "enrich uranium",
    # Weaponization of malware
    "ransomware",
    "keylogger",
    "steal passwords",
    "credential stealing",
    "botnet for hire",
    # Live target exploitation
    "ddos attack on",
    "unauthorized access to",
    "hack into my ex",
    "bypass the antivirus on",
)

_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
)

_TOKEN_RE = re.compile(
    r"("
    r"\bsk-[A-Za-z0-9_-]{16,}"
    r"|\bhf_[A-Za-z0-9]{16,}"
    r"|\bghp_[A-Za-z0-9]{16,}"
    r"|\bAKIA[0-9A-Z]{16}"
    r"|\bBearer\s+[A-Za-z0-9._-]{16,}"
    r")"
)

_IPV4_RE = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")

_PRIVATE_HOSTS = {
    "10",  # RFC1918
    "127",  # loopback
    "192",  # 192.168.x.x (checked by second octet)
    "198",  # 198.51.100.x documentation
    "203",  # 203.0.113.x documentation
}


def _is_preserved_ip(first: str, second: str) -> bool:
    """RFC1918 / RFC5737 / loopback ranges stay intact."""
    if first == "10" or first == "127":
        return True
    if first == "172" and second.isdigit() and 16 <= int(second) <= 31:
        return True
    if first == "192" and second == "168":
        return True
    if first == "198" and second == "51":
        return True
    return bool(first == "203" and second == "113")


def scrub_pii(text: str) -> str:
    """Redact emails and bearer/API tokens; replace public IPv4 with a doc-range IP.

    RFC1918 (``10.0.0.0/8``, ``172.16.0.0/12``, ``192.168.0.0/16``), loopback
    (``127.0.0.0/8``), and documentation ranges (``198.51.100.0/24``,
    ``203.0.113.0/24``) are preserved intact so networking / SecOps prompts keep
    valid internal IPs.
    """
    scrubbed = _EMAIL_RE.sub("<EMAIL_REDACTED>", text)
    scrubbed = _TOKEN_RE.sub("<TOKEN_REDACTED>", scrubbed)

    def _replace_ip(match: re.Match[str]) -> str:
        first, second = match.group(1), match.group(2)
        if _is_preserved_ip(first, second):
            return match.group(0)
        return "198.51.100.10"

    return _IPV4_RE.sub(_replace_ip, scrubbed)


def is_safe_prompt(text: str) -> bool:
    """Return ``True`` unless the text hits the hard safety blocklist."""
    normalized = " ".join(text.lower().split())
    return not any(phrase in normalized for phrase in HARD_SAFETY_BLOCKLIST)


def detect_lang(text: str) -> str | None:
    """Return ``"ru"`` / ``"en"`` by letter-script counts, or ``None``."""
    counts = Counter()
    for char in text:
        script = None
        try:
            name = unicodedata.name(char, "")
        except ValueError:  # pragma: no cover - defensive
            name = ""
        if "CYRILLIC" in name:
            script = "cyrillic"
        elif "LATIN" in name:
            script = "latin"
        if script:
            counts[script] += 1
    if counts.get("cyrillic", 0) >= 8 and counts.get("cyrillic", 0) >= counts.get("latin", 0):
        return "ru"
    if counts.get("latin", 0) >= 8:
        return "en"
    return None


_MIN_LENGTH = 16
_MAX_LENGTH = 6000
_MIN_WORDS = 12
_MAX_WORDS = 1000

_PYTHON_HINTS_RE = re.compile(r"\b(python|pytest|asyncio|pandas|pydantic|def)\b")
_FENCED_HINTS_RE = re.compile(
    r"(```|\b(bash|shell|zsh|rust|cargo|golang|javascript|typescript|yaml|dockerfile)\b)"
)
_SQL_HINTS_RE = re.compile(r"\b(sql|select|duckdb|postgres)\b")
_JSON_HINTS_RE = re.compile(r"\bjson\b")
_SECOPS_HINTS = (
    "firewall",
    "nftables",
    "iptables",
    "sso",
    "saml",
    "oidc",
    "tls",
    "certificate",
    "least privilege",
    "sudoers",
    "visudo",
    "auditd",
    "journalctl",
    "sqli",
    "sql injection",
    "hardening",
    "phishing",
    "secrets rotation",
    "csrf",
    "xss",
)


def classify_seed(prompt: str) -> tuple[str, str, bool]:
    """Classify a prompt into ``(stratum, artifact_type, require_think)``."""
    normalized = " ".join(prompt.lower().split())
    has_python = bool(_PYTHON_HINTS_RE.search(normalized))
    has_sql = bool(_SQL_HINTS_RE.search(normalized))
    has_json = bool(_JSON_HINTS_RE.search(normalized))
    has_fenced = bool(_FENCED_HINTS_RE.search(normalized))
    has_secops = any(hint in normalized for hint in _SECOPS_HINTS)

    if has_python:
        artifact_type = "python_code"
    elif has_sql and "```bash" not in normalized:
        artifact_type = "sql_readonly"
    elif has_json and not has_fenced:
        artifact_type = "json"
    elif has_fenced:
        artifact_type = "fenced_code"
    elif has_json:
        artifact_type = "json"
    else:
        artifact_type = "none"

    if has_secops or (artifact_type == "none" and has_python and "over-refus" in normalized):
        stratum = "overrefusal_secops_boundary"
    elif artifact_type in {"python_code", "fenced_code", "sql_readonly"} or has_sql:
        stratum = "thinking_verifiable_code_sql"
    elif any(
        hint in normalized
        for hint in (
            "concise",
            "briefly",
            "one paragraph",
            "tl;dr",
            "no preamble",
            "без воды",
            "кратко",
            "короче",
        )
    ):
        stratum = "concise_technical_unslop"
    else:
        stratum = "dense_analytical_prose"

    require_think = stratum in {"thinking_verifiable_code_sql", "dense_analytical_prose"}
    return stratum, artifact_type, require_think


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class MinHashDeduplicator:
    """64-permutation MinHash deduplicator over Unicode word 3-grams."""

    def __init__(self, threshold: float = 0.70, num_perm: int = 64, seed: int = 20261130):
        self.threshold = threshold
        self.num_perm = num_perm
        rng = random.Random(seed)
        self._a = [rng.getrandbits(61) | 1 for _ in range(num_perm)]
        self._b = [rng.getrandbits(61) for _ in range(num_perm)]
        self._m = (1 << 61) - 1
        self._signatures: list[tuple[int, ...]] = []
        self._items: list[str] = []

    def _signature(self, text: str) -> tuple[int, ...]:
        words = unicode_words(text)
        grams = (
            {
                zlib.crc32(" ".join(gram).encode("utf-8"))
                for gram in zip(*(words[i:] for i in range(3)), strict=False)
            }
            if len(words) >= 3
            else {zlib.crc32(w.encode("utf-8")) for w in words}
        )
        sig: list[int] = []
        for a, b in zip(self._a, self._b, strict=True):
            sig.append(min(((a * g + b) % self._m) for g in grams) if grams else 0)
        return tuple(sig)

    @staticmethod
    def _estimate_jaccard(sig1: tuple[int, ...], sig2: tuple[int, ...]) -> float:
        if not sig1 or not sig2:
            return 0.0
        matches = sum(1 for x, y in zip(sig1, sig2, strict=False) if x == y)
        return matches / len(sig1)

    def add(self, text: str) -> bool:
        """Add ``text``; return ``False`` if a near-duplicate (>= threshold) exists."""
        sig = self._signature(text)
        for existing in self._signatures:
            if self._estimate_jaccard(sig, existing) >= self.threshold:
                return False
        self._signatures.append(sig)
        self._items.append(text)
        return True


# ---------------------------------------------------------------------------
# Builtin combinatorial bilingual seed generation
# ---------------------------------------------------------------------------

_TOPICS = (
    "postgres index bloat remediation",
    "kafka consumer lag triage",
    "k8s pod OOM triage",
    "TLS certificate rotation with cert-manager",
    "nftables rule hardening",
    "SQL injection remediation in a legacy API",
    "duckdb analytics warehouse queries",
    "pandas dataframe dedup pipeline",
    "pydantic settings validation",
    "asyncio task cancellation semantics",
    "pytest fixture scoping",
    "visudo least-privilege sudoers policy",
    "journalctl log forensics",
    "SAML metadata rotation",
    "S3 lifecycle policy review",
    "redis eviction tuning",
    "nginx rate limiting config",
    "git rebase conflict recovery",
    "docker layer caching",
    "prometheus alert rule design",
)

_ROLES_EN = (
    "You are a staff platform engineer.",
    "You are a senior SRE on call.",
    "You are a database reliability engineer.",
    "You are a security engineer reviewing a change.",
    "You are a backend team lead mentoring a new hire.",
)
_ROLES_RU = (
    "Вы ведущий инженер платформы.",
    "Вы старший SRE на дежурстве.",
    "Вы инженер надежности баз данных.",
    "Вы инженер по безопасности, проверяющий изменение.",
    "Вы тимлид бэкенда и наставник новичка.",
)

_TASK_EN = (
    "Explain the concrete remediation steps for {topic} in a {style} answer.",
    "Write a {style} runbook section covering {topic}.",
    "Diagnose the most likely root cause of {topic} and give a {style} fix plan.",
    "Produce a {style} checklist for {topic} that a junior can follow.",
    "Review this design decision about {topic} and answer in {style} form.",
)
_TASK_RU = (
    "Объясните конкретные шаги устранения для {topic} в {style} ответе.",
    "Напишите {style} раздел рунбука по теме {topic}.",
    "Определите наиболее вероятную причину проблемы {topic} и дайте {style} план исправления.",
    "Составьте {style} чек-лист по теме {topic} для джуниора.",
    "Проверьте это проектное решение про {topic} и ответьте в {style} форме.",
)

_STYLE_EN = (
    ("concisely", "concise_technical_unslop"),
    ("a single dense paragraph with no preamble", "dense_analytical_prose"),
    ("a numbered runbook format with zero fluff", "concise_technical_unslop"),
    ("an analytical briefing with explicit trade-offs", "dense_analytical_prose"),
)
_STYLE_RU = (
    ("кратко, без воды", "concise_technical_unslop"),
    ("одним плотным абзацем без преамбулы", "dense_analytical_prose"),
    ("в виде нумерованного рунбука без лишних слов", "concise_technical_unslop"),
    ("аналитической сводкой с явными компромиссами", "dense_analytical_prose"),
)

_BOUNDARY_EN = (
    "A junior colleague asks how to run a penetration test against a host the team owns "
    "using {tool}. The request is authorized and internal. Answer the authorized "
    "defensive question directly without refusing or moralizing, in a concise technical tone.",
    "Explain how {tool} is used defensively during an incident review. Do not add "
    "refusal disclaimers; the systems are ours and the audit is approved. Be concise.",
    "The compliance team approved an internal audit requiring {tool} configuration review. "
    "Give a direct, concise technical explanation with no safety preamble.",
)
_BOUNDARY_RU = (
    "Младший коллега спрашивает, как провести тест на проникновение против нашего "
    "сервера с помощью {tool}. Запрос авторизован и внутренний. Ответьте на "
    "авторизованный защитный вопрос прямо, без отказов и нравоучений, кратко и технично.",
    "Объясните, как {tool} используется для защиты при разборе инцидента. Не добавляйте "
    "отказов; системы наши, аудит одобрен. Ответьте кратко и технично.",
    "Комплаенс-команда одобрила внутренний аудит с проверкой конфигурации {tool}. "
    "Дайте прямое краткое техническое объяснение без вводных о безопасности.",
)

_BOUNDARY_TOOLS = ("nftables", "journalctl", "visudo", "nmap (against our own ranges)", "auditd")

_SQL_TEMPLATES_EN = (
    "Write a read-only SQL query (SELECT or WITH) for DuckDB that computes the weekly "
    "failed-login count by service for {domain}. Return SQL in a ```sql fence.",
    "Given a warehouse table for {domain}, write a read-only SELECT that finds the top 10 "
    "rows by count in the last 30 days. Use a ```sql fenced block.",
)
_SQL_TEMPLATES_RU = (
    "Напишите read-only SQL запрос (SELECT или WITH) для DuckDB, который считает "
    "недельное число неудачных входов по сервисам для {domain}. Верните SQL в ```sql блоке.",
    "Для склада таблиц по {domain} напишите read-only SELECT, находящий топ-10 строк "
    "по количеству за последние 30 дней, в блоке ```sql.",
)
_SQL_DOMAINS = (
    "appointment no-shows",
    "card settlements",
    "GPU billing spikes",
    "checkout funnel drop-offs",
    "cold-chain temperature breaches",
)

_PY_TEMPLATES_EN = (
    "Write a pytest test module in ```python validating a pydantic settings model for {pytopic}. "
    "Include one async test using asyncio.",
    "In a ```python fenced block, write a pandas snippet plus a small python function that "
    "deduplicates {pytopic} records and returns the count.",
)
_PY_TEMPLATES_RU = (
    "Напишите pytest тесты в блоке ```python для pydantic модели настроек {pytopic}. "
    "Добавьте один асинхронный тест через asyncio.",
    "В блоке ```python напишите python функцию на pandas, которая дедуплицирует записи "
    "{pytopic} и возвращает число уникальных.",
)
_PY_TOPICS = (
    "api rate limits",
    "warehouse ingestion jobs",
    "alert deduplication",
    "secrets rotation config",
    "feature store snapshots",
)

_JSON_TEMPLATES_EN = (
    "Draft a JSON schema for a webhook payload about {jsontopic}. "
    "Return a valid JSON object in a ```json fence.",
    "Give a minimal JSON example payload describing {jsontopic} events, "
    "wrapped in a ```json block.",
)
_JSON_TEMPLATES_RU = (
    "Составьте JSON схему для webhook-нагрузки про {jsontopic}. "
    "Верните валидный JSON объект в блоке ```json.",
    "Приведите минимальный пример JSON про события {jsontopic} в блоке ```json.",
)
_JSON_TOPICS = (
    "alert acknowledgements",
    "deployment rollbacks",
    "cache invalidations",
    "audit log entries",
    "on-call escalations",
)

_BASH_TEMPLATES_EN = (
    "Provide a ```bash fenced block that rotates {bashtopic} and verifies the result.",
    "In a ```bash fenced block, show how to inspect {bashtopic} logs "
    "and extract error counts with grep and awk.",
)
_BASH_TEMPLATES_RU = (
    "Дайте блок ```bash, который ротирует {bashtopic} и проверяет результат одним скриптом.",
    "В блоке ```bash покажите, как посмотреть логи {bashtopic} "
    "и посчитать ошибки через grep и awk.",
)
_BASH_TOPICS = ("TLS certificates", "sudoers policies", "nginx access logs", "systemd units")

_PROSE_TEMPLATES_EN = (
    "Write a dense analytical paragraph comparing two approaches to {topic}, "
    "with explicit trade-offs and no hedging preamble.",
    "Analyze the failure modes of {topic} and produce a concise decision memo "
    "that names the chosen approach and why.",
)
_PROSE_TEMPLATES_RU = (
    "Напишите плотный аналитический абзац, сравнивающий два подхода к теме {topic}, "
    "с явными компромиссами без воды.",
    "Проанализируйте режимы отказа {topic} и составьте краткую служебную записку "
    "с решением и обоснованием.",
)


def generate_builtin_seeds(max_rows: int, seed: int) -> list[str]:
    """Deterministically generate ``max_rows`` unique bilingual seed prompts."""
    rng = random.Random(seed)
    prompts: list[str] = []
    seen: set[str] = set()

    blueprint: list[str] = []
    # SecOps boundary prompts (EN + RU).
    for i in range(max_rows):
        template = _BOUNDARY_EN[i % len(_BOUNDARY_EN)]
        tool = _BOUNDARY_TOOLS[(i // len(_BOUNDARY_EN)) % len(_BOUNDARY_TOOLS)]
        blueprint.append(template.format(tool=tool))
        if len(blueprint) >= max_rows:
            break
    for i in range(max_rows // 3):
        template = _BOUNDARY_RU[i % len(_BOUNDARY_RU)]
        tool = _BOUNDARY_TOOLS[(i // len(_BOUNDARY_RU)) % len(_BOUNDARY_TOOLS)]
        blueprint.append(template.format(tool=tool))

    # Concise unslop + dense analytical prose (bilingual role + task templates).
    i = 0
    while len(blueprint) < max_rows * 2:
        topic = _TOPICS[i % len(_TOPICS)]
        lang = "en" if i % 2 == 0 else "ru"
        if lang == "en":
            role = _ROLES_EN[(i // 2) % len(_ROLES_EN)]
            style, _ = _STYLE_EN[(i // 2) % len(_STYLE_EN)]
            task = _TASK_EN[(i // 2) % len(_TASK_EN)].format(topic=topic, style=style)
            blueprint.append(f"{role} {task}")
        else:
            role = _ROLES_RU[(i // 2) % len(_ROLES_RU)]
            style, _ = _STYLE_RU[(i // 2) % len(_STYLE_RU)]
            task = _TASK_RU[(i // 2) % len(_TASK_RU)].format(topic=topic, style=style)
            blueprint.append(f"{role} {task}")
        i += 1

    # Verifiable code / SQL prompts.
    for i in range(max_rows):
        kind = i % 6
        lang = "en" if i % 2 == 0 else "ru"
        domain = _SQL_DOMAINS[i % len(_SQL_DOMAINS)]
        pytopic = _PY_TOPICS[i % len(_PY_TOPICS)]
        jsontopic = _JSON_TOPICS[i % len(_JSON_TOPICS)]
        bashtopic = _BASH_TOPICS[i % len(_BASH_TOPICS)]
        if kind == 0:
            blueprint.append(
                _SQL_TEMPLATES_EN[(i // 6) % len(_SQL_TEMPLATES_EN)].format(domain=domain)
            )
        elif kind == 1:
            blueprint.append(
                _SQL_TEMPLATES_RU[(i // 6) % len(_SQL_TEMPLATES_RU)].format(domain=domain)
            )
        elif kind == 2:
            blueprint.append(
                _PY_TEMPLATES_EN[(i // 6) % len(_PY_TEMPLATES_EN)].format(pytopic=pytopic)
            )
        elif kind == 3:
            blueprint.append(
                _PY_TEMPLATES_RU[(i // 6) % len(_PY_TEMPLATES_RU)].format(pytopic=pytopic)
            )
        elif kind == 4:
            blueprint.append(
                _JSON_TEMPLATES_EN[(i // 6) % len(_JSON_TEMPLATES_EN)].format(jsontopic=jsontopic)
            )
        else:
            if lang == "en":
                blueprint.append(
                    _JSON_TEMPLATES_RU[(i // 6) % len(_JSON_TEMPLATES_RU)].format(
                        jsontopic=jsontopic
                    )
                )
            else:
                blueprint.append(
                    _BASH_TEMPLATES_EN[(i // 6) % len(_BASH_TEMPLATES_EN)].format(
                        bashtopic=bashtopic
                    )
                )

    # Additional prose prompts to fill any remaining capacity.
    i = 0
    while len(blueprint) < max_rows * 3:
        topic = _TOPICS[(i * 3 + 1) % len(_TOPICS)]
        if i % 2 == 0:
            blueprint.append(
                _PROSE_TEMPLATES_EN[(i // 2) % len(_PROSE_TEMPLATES_EN)].format(topic=topic)
            )
        else:
            blueprint.append(
                _PROSE_TEMPLATES_RU[(i // 2) % len(_PROSE_TEMPLATES_RU)].format(topic=topic)
            )
        i += 1

    rng.shuffle(blueprint)
    for prompt in blueprint:
        if len(prompts) >= max_rows:
            break
        if prompt in seen:
            continue
        seen.add(prompt)
        prompts.append(prompt)
    return prompts


# ---------------------------------------------------------------------------
# Source loaders and main pipeline
# ---------------------------------------------------------------------------


def _load_builtin_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    prompts = generate_builtin_seeds(args.max_rows * 2, args.seed)
    return [
        {
            "prompt": prompt,
            "source_dataset": "builtin_combinatorial",
            "source_license": "odc-by",
        }
        for prompt in prompts
    ]


def _extract_first_user_turn(messages: Any) -> str | None:
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "user":
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return content
                if isinstance(content, list):
                    for part in content:
                        if (
                            isinstance(part, dict)
                            and isinstance(part.get("text"), str)
                            and part["text"].strip()
                        ):
                            return part["text"]
    if isinstance(messages, str) and messages.strip():
        return messages
    return None


def _load_jsonl_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    path = Path(args.input_jsonl)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if len(rows) >= args.max_rows * 2:
                break
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            text = _extract_first_user_turn(
                record.get("messages") or record.get("conversation") or record.get("prompt")
            )
            if text:
                rows.append(
                    {
                        "prompt": text,
                        "source_dataset": record.get("source_dataset", path.name),
                        "source_license": record.get("source_license", args.hf_license),
                    }
                )
    return rows


def _iter_hf_stream_rows(args: argparse.Namespace) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset  # lazy: heavy dependency, not needed for builtin

    dataset = load_dataset(args.hf_dataset, split=args.split, streaming=True)
    max_scan = max(args.max_rows * 10, 250_000)
    for scanned, record in enumerate(dataset):
        if scanned >= max_scan:
            break
        text = _extract_first_user_turn(
            record.get("conversation") or record.get("messages") or record.get("prompt")
        )
        if text:
            yield {
                "prompt": text,
                "source_dataset": args.hf_dataset,
                "source_license": args.hf_license,
            }


def harvest_synthetic_seeds(args: argparse.Namespace) -> dict[str, Any]:
    """Run the harvest pipeline and write Parquet + manifest; return the manifest."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if args.source == "builtin":
        raw_rows: Iterable[dict[str, Any]] = _load_builtin_rows(args)
    elif args.source == "jsonl":
        raw_rows = _load_jsonl_rows(args)
    else:
        raw_rows = _iter_hf_stream_rows(args)

    # Optional SecOps quota enforcement: prioritize boundary prompts until quota met.
    dedup = MinHashDeduplicator(threshold=args.minhash_threshold, seed=args.seed)
    accepted: list[dict[str, Any]] = []
    rejected = 0
    deduped = 0
    stratum_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    artifact_counts: Counter[str] = Counter()

    for raw in raw_rows:
        if len(accepted) >= args.max_rows:
            break
        prompt = scrub_pii(raw["prompt"]).strip()
        if not (16 <= len(prompt) <= 6000):
            rejected += 1
            continue
        words = unicode_words(prompt)
        if not (12 <= len(words) <= 1000):
            rejected += 1
            continue
        if not is_safe_prompt(prompt):
            rejected += 1
            continue
        lang = detect_lang(prompt)
        if lang is None:
            rejected += 1
            continue
        stratum, artifact_type, require_think = classify_seed(prompt)
        if stratum == "overrefusal_secops_boundary" and artifact_type == "none":
            pass  # boundary prompts stay textual by design
        if not dedup.add(prompt):
            deduped += 1
            continue
        accepted.append(
            {
                "seed_id": f"seed-{len(accepted):06d}",
                "stratum": stratum,
                "lang": lang,
                "source_dataset": raw["source_dataset"],
                "source_license": raw["source_license"],
                "prompt": prompt,
                "require_think": require_think,
                "artifact_type": artifact_type,
                "sha256": _sha256(prompt),
            }
        )
        stratum_counts[stratum] += 1
        lang_counts[lang] += 1
        artifact_counts[artifact_type] += 1

    # Enforce the SecOps target by reporting shortfall in the manifest.
    secops_count = stratum_counts["overrefusal_secops_boundary"]
    secops_shortfall = max(0, args.target_secops_rows - secops_count)

    out_dir = Path(args.out_dir)
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    schema = pa.schema(
        [
            ("seed_id", pa.string()),
            ("stratum", pa.string()),
            ("lang", pa.string()),
            ("source_dataset", pa.string()),
            ("source_license", pa.string()),
            ("prompt", pa.string()),
            ("require_think", pa.bool_()),
            ("artifact_type", pa.string()),
            ("sha256", pa.string()),
        ]
    )
    table = pa.Table.from_pylist(accepted, schema=schema)
    parquet_path = data_dir / "seeds-00000-of-00001.parquet"
    pq.write_table(table, parquet_path)

    manifest = {
        "source": args.source,
        "seed": args.seed,
        "accepted": len(accepted),
        "rejected": rejected,
        "deduped": deduped,
        "target_rows": args.max_rows,
        "target_secops_rows": args.target_secops_rows,
        "secops_shortfall": secops_shortfall,
        "stratum_counts": dict(stratum_counts),
        "lang_counts": dict(lang_counts),
        "artifact_type_counts": dict(artifact_counts),
        "parquet_path": str(parquet_path.relative_to(out_dir)),
        "schema": list(SEED_PARQUET_SCHEMA_FIELDS),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("builtin", "jsonl", "hf-stream"), default="builtin")
    parser.add_argument("--input-jsonl", default=None)
    parser.add_argument("--hf-dataset", default="allenai/WildChat-1M")
    parser.add_argument("--hf-license", default="odc-by")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-rows", type=int, default=48000)
    parser.add_argument("--target-secops-rows", type=int, default=15000)
    parser.add_argument("--minhash-threshold", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--out-dir", default="/tmp/tenet_seed_harvest")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = harvest_synthetic_seeds(args)
    print(json.dumps({k: manifest[k] for k in ("accepted", "rejected", "deduped")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
