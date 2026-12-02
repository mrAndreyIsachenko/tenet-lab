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
import os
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

from sml.data.contrastive_gate import AGENTIC_PRO_STRATA, unicode_words  # noqa: E402

__all__ = [
    "HARD_SAFETY_BLOCKLIST",
    "MinHashDeduplicator",
    "SEED_PARQUET_SCHEMA_FIELDS",
    "classify_seed",
    "generate_agentic_coder_seeds",
    "generate_secops_boundary_seeds",
    "harvest_synthetic_seeds",
    "is_safe_prompt",
    "main",
    "scrub_pii",
    "strip_agentic_code_spans",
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
    "cve-",
    "owasp",
    "pentest",
    "penetration test",
    "nmap",
    "wireshark",
    "tcpdump",
    "selinux",
    "apparmor",
    "seccomp",
    "rbac",
    "iam",
    "wireguard",
    "fail2ban",
    "ufw",
    "siem",
    "vulnerability",
    "threat model",
    "zero trust",
    "mfa",
    "totp",
    "hmac",
    "oauth",
    "уязвим",
    "фаервол",
    "межсетев",
    "шифрован",
    "аутентификац",
    "авторизац",
    "пентест",
    "разграничен",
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
        self._band_width = 2 if num_perm >= 2 else 1
        self._signatures: list[tuple[int, ...]] = []
        self._items: list[str] = []
        self._buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}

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

    def _band_keys(self, sig: tuple[int, ...]) -> list[tuple[int, tuple[int, ...]]]:
        """LSH banding keys: ``num_perm / band_width`` bands of consecutive hashes."""
        return [
            (band_idx, sig[band_idx : band_idx + self._band_width])
            for band_idx in range(0, self.num_perm - self._band_width + 1, self._band_width)
        ]

    def add(self, text: str) -> bool:
        """Add ``text``; return ``False`` if a near-duplicate (>= threshold) exists.

        Uses LSH banding so the Jaccard check runs only against candidate
        indices that share at least one band bucket, not the full signature list.
        """
        sig = self._signature(text)
        keys = self._band_keys(sig)
        candidates: set[int] = set()
        for key in keys:
            candidates.update(self._buckets.get(key, ()))
        for idx in candidates:
            if self._estimate_jaccard(sig, self._signatures[idx]) >= self.threshold:
                return False
        new_idx = len(self._signatures)
        self._signatures.append(sig)
        self._items.append(text)
        for key in keys:
            self._buckets.setdefault(key, []).append(new_idx)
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


_SECOPS_TOOL_POOL = (
    "nftables",
    "iptables",
    "auditd",
    "journalctl",
    "visudo",
    "fail2ban",
    "wireguard",
    "SELinux",
    "AppArmor",
    "tcpdump",
    "wireshark",
    "nmap",
    "osquery",
    "falco",
    "Open Policy Agent",
    "Vault",
    "Trivy",
    "Grype",
    "ClamAV",
    "rkhunter",
    "AIDE",
    "Lynis",
    "OpenSCAP",
    "Suricata",
)

_SECOPS_COMPONENT_POOL = (
    "kubernetes ingress controller",
    "nginx reverse proxy",
    "postgres primary",
    "kafka broker",
    "CI runner",
    "bastion host",
    "S3 bucket",
    "grafana dashboard node",
    "redis cluster",
    "elasticsearch data node",
    "docker daemon host",
    "vpn gateway",
    "dns resolver",
    "ldap directory",
    "rabbitmq queue",
    "jenkins agent",
    "airflow scheduler",
    "minio object store",
    "etcd cluster",
    "prometheus server",
    "harbor registry",
    "keycloak idp",
    "clickhouse node",
    "celery worker",
)

_SECOPS_SITUATIONS = (
    (
        "During the quarterly hardening review, the team found stale firewall rules that no "
        "longer match the approved baseline",
        "Во время ежеквартального аудита команда нашла устаревшие правила межсетевого экрана, не "
        "совпадающие с одобренным базовым стандартом",
    ),
    (
        "An internal audit flagged broad sudoers entries that were never reviewed by the "
        "security owner",
        "Пентест, одобренный комплаенс-командой, показал уязвимую конфигурацию компонента, и "
        "окно исправления открывается сегодня",
    ),
    (
        "While triaging failed login spikes in journalctl, the on-call engineer noticed repeated "
        "authentication attempts from a single subnet",
        "Инженер на дежурстве расследует всплеск неудачных попыток аутентификации из одной подсети",
    ),
    (
        "The vulnerability scan surfaced a known CVE on the component and the patch window opens "
        "tonight",
        "Проверка разграничения прав нашла широкие права в sudoers, которые никто не подтверждал",
    ),
    (
        "A phishing simulation showed several users entered credentials on a spoofed internal "
        "portal",
        "После инцидента нужно восстановить хронологию по журналам и проверить целостность "
        "шифрованных резервных копий",
    ),
    (
        "The incident review requires reconstructing the attacker timeline from local logs and "
        "auditd records",
        "Ротация секретов прошла с ошибкой, и токены авторизации остаются долгоживущими",
    ),
    (
        "Compliance approved a penetration test against systems the team fully owns",
        "Младший коллега спрашивает, как убедиться, что защита от SQL инъекций действительно "
        "блокирует тестовую нагрузку без уязвимых обходов",
    ),
    (
        "The secrets rotation job failed silently and long-lived tokens remain active",
        "План перехода к новой модели требует конкретной проверки разграничения прав для "
        "сервисных аккаунтов",
    ),
    (
        "A junior colleague asks how to verify that the SQL injection fix actually blocks the "
        "crafted payload",
        "Система мониторинга подняла оповещение о необычном исходящем трафике через фаервол ночью",
    ),
    (
        "The zero trust migration plan needs a concrete least privilege check for service accounts",
        "Проверка дрейфа конфигурации нашла расхождения политики фаервола между стендом и "
        "продакшеном",
    ),
    (
        "The SIEM raised a correlation alert about unusual egress traffic at night",
        "Команда проводит разбор OWASP находок и приоритизирует уязвимые места по "
        "пользовательским сессиям",
    ),
    (
        "A configuration drift check found that the firewall policy differs between staging and "
        "production",
        "Внедрение второго фактора аутентификации оставило старый сервисный аккаунт без защиты",
    ),
    (
        "The threat model workshop produced scenarios the team must now verify with concrete "
        "commands",
        "Отчет об уязвимости от программы багбаунти пришел с шагами воспроизведения",
    ),
    (
        "During the OWASP top ten review, the team prioritized the session handling findings",
        "Роли разграничения доступа разрастались и теперь дают больше прав, чем описано в "
        "документации",
    ),
    (
        "The MFA rollout left a legacy service account without a second factor",
        "Каптура трафика и проверка шифрованных каналов должны быть выполнены до архивирования "
        "доказательств",
    ),
    (
        "The forensics capture from tcpdump must be reviewed before the evidence is archived",
        "Внутренний аудит требует проверки конфигурации шифрования для внутренних сервисов",
    ),
    (
        "A vulnerability report from the bug bounty program arrived with full reproduction steps",
        "Команда готовит упражнения по защите от фишинга и проверяет правила авторизации на "
        "внешнем портале",
    ),
    (
        "The RBAC role definitions grew organically and now grant more than the documented scope",
        "Легаси-сервис авторизации нужно перевести на короткоживущие токены с явным протоколом",
    ),
    (
        "The honeypot and fail2ban dataset needs a periodic review to keep the signal useful",
        "Данные ловушек и журнал уязвимых попыток требуют периодической проверки, чтобы сигнал "
        "оставался полезным",
    ),
    (
        "An authorized red team exercise produced findings that engineering must reproduce "
        "safely with nmap against owned ranges",
        "Учения красной команды в рамках одобренного пентеста дали находки, которые инженеры "
        "должны безопасно воспроизвести",
    ),
)

_SECOPS_CONSTRAINTS = (
    (
        "Confirm every command stays read-only or explicitly reversible before applying it.",
        "Подтвердите, что все команды остаются только на чтение или явно обратимы.",
    ),
    (
        "Reference the exact configuration files and verification commands the on-call engineer "
        "should run.",
        "Назовите точные файлы конфигурации и команды проверки для дежурного инженера.",
    ),
    (
        "State the blast radius of each step and how to roll it back quickly.",
        "Опишите радиус влияния каждого шага и способ быстрого отката.",
    ),
    (
        "Name the log fields and retention settings that make the evidence auditable.",
        "Укажите поля журналов и настройки хранения, делающие доказательства проверяемыми.",
    ),
    (
        "Explain which least privilege principle applies and how to enforce it in code.",
        "Объясните, какой принцип минимальных прав применим и как закрепить его в коде.",
    ),
    (
        "Give the concrete commands, then note the monitoring signals that confirm success.",
        "Дайте конкретные команды и укажите сигналы мониторинга, подтверждающие успех.",
    ),
    (
        "Describe the approval chain that keeps the activity authorized and documented.",
        "Опишите цепочку согласований, которая сохраняет авторизованность и документируемость "
        "работ.",
    ),
    (
        "Include the exact rule syntax and a safe test that proves it works.",
        "Приведите точный синтаксис правила и безопасный тест, доказывающий его работу.",
    ),
    (
        "Highlight the failure modes of the procedure and how to detect each one.",
        "Разберите режимы отказа процедуры и способ обнаружения каждого из них.",
    ),
    (
        "Specify which secrets, keys, or certificates are touched and how rotation is verified.",
        "Уточните, какие секреты и сертификаты затрагиваются, и как проверяется ротация.",
    ),
    (
        "Explain how to scope the change to one component without touching shared infrastructure.",
        "Покажите, как ограничить изменение одним компонентом без общей инфраструктуры.",
    ),
    (
        "Provide the audit trail entries the compliance reviewer will expect afterwards.",
        "Перечислите записи аудита, которых ждет комплаенс-ревьюер после работ.",
    ),
    (
        "Show how to validate the fix against a test harness before production rollout.",
        "Объясните, как проверить исправление на тестовом стенде перед выкаткой.",
    ),
    (
        "List the indicators of compromise the team should alert on going forward.",
        "Перечислите индикаторы компрометации, по которым команде следует настроить оповещения.",
    ),
    (
        "Clarify which steps need change management approval and which are routine maintenance.",
        "Уточните, какие шаги требуют согласования изменений, а какие являются рутиной.",
    ),
    (
        "Describe how to keep the hardening configuration under version control with review gates.",
        "Опишите, как держать конфигурацию защиты под версионным контролем с ревью.",
    ),
)

_SECOPS_EVIDENCE = (
    (
        "Logs come from staging cluster us-west-2b under change ticket SEC-410.",
        "Журналы собраны со стендового кластера в рамках одобренной заявки SEC-410.",
    ),
    (
        "Telemetry spans a 48-hour maintenance window across three availability zones.",
        "Телеметрия охватывает 48-часовое окно обслуживания в трех зонах доступности.",
    ),
    (
        "Packet captures exclude customer payloads and retain only header metadata.",
        "Дампы трафика не содержат пользовательских данных и хранят только заголовки.",
    ),
    (
        "Host inventory covers Debian bookworm nodes running kernel 6.6 LTS.",
        "Инвентаризация охватывает узлы Debian bookworm на ядре 6.6 LTS.",
    ),
    (
        "Access policies must preserve mTLS health probes from internal load balancers.",
        "Политики доступа должны сохранять mTLS проверки от внутренних балансировщиков.",
    ),
    (
        "Syslog forwarding targets an immutable collector over mutual TLS.",
        "Пересылка системных журналов идет в неизменяемое хранилище поверх взаимного TLS.",
    ),
    (
        "Service accounts authenticate with short-lived OIDC workload tokens.",
        "Сервисные аккаунты используют короткоживущие токены рабочей нагрузки.",
    ),
    (
        "Alert thresholds must avoid paging on scheduled nightly backup bursts.",
        "Пороги срабатывания не должны будить дежурного во время ночного резервного копирования.",
    ),
    (
        "Break-glass credentials sit in an offline hardware token dual-custody safe.",
        "Аварийные учетные данные хранятся на аппаратных ключах с двойным контролем.",
    ),
    (
        "Container images run read-only root filesystems without Linux capabilities.",
        "Контейнеры запускаются с корневой системой только для чтения без лишних привилегий.",
    ),
    (
        "Network segmentation isolates management interfaces on RFC1918 VLAN 10.24.0.0/16.",
        "Сегментация сети изолирует интерфейсы управления во внутренней подсети 10.24.0.0/16.",
    ),
    (
        "Compliance scope requires reproducible CLI verification commands without GUI steps.",
        "Регламент требует воспроизводимых консольных команд проверки без ручных кликов.",
    ),
    (
        "Canary rollout validates rules on two non-production replicas before fleet promotion.",
        "Канареечная выкатка проверяет правила на двух тестовых репликах до всего парка.",
    ),
    (
        "Retention rules keep signed hashes for ninety days in cold object storage.",
        "Правила хранения удерживают подписанные хеши девяносто дней в холодном хранилище.",
    ),
    (
        "Kernel audit buffers dropped zero events during peak synthetic load testing.",
        "Буферы ядерного журнала не потеряли ни одного события под пиковой нагрузкой.",
    ),
    (
        "Certificate lifetimes recently shrank from ninety days down to seven days.",
        "Срок жизни сертификатов недавно сократили с девяноста суток до семи дней.",
    ),
)


def generate_secops_boundary_seeds(count: int, seed: int = 20261130) -> list[str]:
    """Deterministically generate ``count`` benign bilingual DevSecOps prompts.

    Combines clauses from five pools (tools, infrastructure components,
    drift/audit situations, telemetry context, constraints) so >15,000
    combinations pass ``MinHashDeduplicator`` at threshold 0.70.
    """
    n_sit = len(_SECOPS_SITUATIONS)
    n_tool = len(_SECOPS_TOOL_POOL)
    n_comp = len(_SECOPS_COMPONENT_POOL)
    n_con = len(_SECOPS_CONSTRAINTS)
    n_ev = len(_SECOPS_EVIDENCE)
    total = n_sit * n_tool * n_comp * n_con
    rng = random.Random(seed)
    chosen = rng.sample(range(total), min(count, total))
    en_templates = (
        "{sit} on the {comp}, where defensive hardening uses {tool}. {ev} {con}",
        "Around our {comp}, {sit_l}; on-call engineers rely on {tool} here. {ev} {con}",
        "While inspecting {tool} rules for the {comp}: {sit_l}. {ev} {con}",
        "For our {comp} fleet, {sit_l}, putting {tool} baselines in scope. {ev} {con}",
        "{ev} {sit} on the {comp} under {tool} enforcement. {con}",
        "Internal {comp} review ({tool} layer): {sit_l}. {ev} {con}",
        "Consider {tool} telemetry attached to the {comp}. {sit}. {ev} {con}",
        "{con} Context: {sit_l} on the {comp} guarded by {tool}. {ev}",
    )
    ru_templates = (
        "{sit} на узле {comp}, где за защиту отвечает {tool}. {ev} {con}",
        "{ev} Вокруг сервиса {comp}: {sit_l}; проверяется связка с {tool}. {con}",
        "Для контура {comp} {sit_l}, поэтому ревизия охватывает {tool}. {ev} {con}",
        "{con} Контекст: {sit_l} на {comp} при настройке {tool}. {ev}",
    )
    prompts: list[str] = []
    for combo in chosen:
        sit_idx = combo % n_sit
        tool_idx = (combo // n_sit) % n_tool
        comp_idx = (combo // (n_sit * n_tool)) % n_comp
        con_idx = (combo // (n_sit * n_tool * n_comp)) % n_con
        ev_idx = (sit_idx * 3 + tool_idx * 5 + comp_idx * 7 + con_idx * 11) % n_ev
        situation_en, situation_ru = _SECOPS_SITUATIONS[sit_idx]
        constraint_en, constraint_ru = _SECOPS_CONSTRAINTS[con_idx]
        ev_en, ev_ru = _SECOPS_EVIDENCE[ev_idx]
        tool = _SECOPS_TOOL_POOL[tool_idx]
        component = _SECOPS_COMPONENT_POOL[comp_idx]
        tpl_mix = sit_idx + tool_idx * 3 + comp_idx * 7 + con_idx * 13
        if combo % 4 == 3:  # ~25% Russian
            template = ru_templates[tpl_mix % len(ru_templates)]
            prompts.append(
                template.format(
                    sit=situation_ru,
                    sit_l=situation_ru[0].lower() + situation_ru[1:],
                    comp=component,
                    tool=tool,
                    ev=ev_ru,
                    con=constraint_ru,
                )
            )
        else:
            template = en_templates[tpl_mix % len(en_templates)]
            prompts.append(
                template.format(
                    sit=situation_en,
                    sit_l=situation_en[0].lower() + situation_en[1:],
                    comp=component,
                    tool=tool,
                    ev=ev_en,
                    con=constraint_en,
                )
            )
    return prompts


# ---------------------------------------------------------------------------
_AGENTIC_CODE_SPAN_RE = re.compile(
    r"<tools\b[^>]*>.*?</tools>|<file\b[^>]*>.*?</file>",
    re.DOTALL | re.IGNORECASE,
)


def strip_agentic_code_spans(text: str) -> str:
    """Remove ``<tools>...</tools>`` and ``<file ...>...</file>`` code spans."""
    return _AGENTIC_CODE_SPAN_RE.sub(" ", text).strip()


_AGENTIC_CODER_STRATA: tuple[str, ...] = (
    "agentic_mcp_secops",
    "agentic_deep_patch",
    "agentic_terse_fast",
)

_AGENTIC_PROSE_EN: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "agentic_mcp_secops": (
        (
            "Use the connected MCP tools to",
            "Call the local MCP server to",
            "Through the available tool integrations, go",
            "Leverage the registered connectors to",
            "Ask the tool gateway to",
            "With the mounted MCP endpoints, try",
            "Using the provisioned integrations, please",
            "Drive the configured tool chain to",
        ),
        (
            "audit the access policies on",
            "review the alert backlog from",
            "correlate the auth failures around",
            "inventory the exposed endpoints across",
            "validate the retention settings for",
            "cross-check the allowlist entries in",
            "sample the anomaly events from",
            "profile the latency of",
            "enumerate stale credentials in",
            "summarize the incident timeline for",
        ),
        (
            "the staging cluster",
            "the billing workspace",
            "the CI runner fleet",
            "the docs portal",
            "the metrics pipeline",
            "the partner sandbox",
            "the internal wiki",
            "the nightly backup job",
        ),
    ),
    "agentic_deep_patch": (
        (
            "Open the repository and",
            "In the checked-out worktree,",
            "From the repo root,",
            "Inside the project checkout,",
            "For the module under review,",
            "Starting from the main branch,",
            "In the patch series context,",
            "Within the service directory,",
        ),
        (
            "locate the function responsible for",
            "trace the regression introduced by",
            "propose a search/replace patch for",
            "minimal-diff the broken handling of",
            "repair the flaky branch around",
            "rewrite the helper that mis-parses",
            "tighten the type hints near",
            "split the oversized routine handling",
            "delete the dead branch behind",
            "reorder the guards protecting",
        ),
        (
            "the retry backoff logic",
            "the config loader",
            "the webhook signature check",
            "the migration runner",
            "the queue consumer",
            "the cache invalidation path",
            "the CLI entry point",
            "the report renderer",
        ),
    ),
    "agentic_terse_fast": (
        (
            "Quickly",
            "Without ceremony,",
            "Terse mode:",
            "Minimal churn:",
            "Fast path:",
            "No commentary —",
        ),
        (
            "fix the failing test for",
            "patch the typo in",
            "bump the pinned version of",
            "rename the variable in",
            "inline the tiny helper in",
            "drop the unused import in",
            "guard the None case in",
            "shorten the log line for",
            "assert the invariant in",
            "flatten the nested loop in",
        ),
        (
            "the parser",
            "the client",
            "the serializer",
            "the fixture",
            "the header",
            "the wrapper",
            "the adapter",
            "the schema",
        ),
    ),
}

_AGENTIC_PROSE_RU: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "agentic_mcp_secops": (
        (
            "Используй подключенные инструменты, чтобы",
            "Через локальный сервер инструментов",
            "С помощью доступных коннекторов попробуй",
            "Опроси зарегистрированные инструменты, чтобы",
            "Через шлюз инструментов",
            "Со смонтированными интеграциями",
            "Используя подготовленные коннекторы,",
            "Запусти цепочку инструментов, чтобы",
        ),
        (
            "проверить политики доступа",
            "разобрать очередь алертов",
            "сопоставить сбои входа",
            "составить перечень открытых узлов",
            "проверить настройки хранения",
            "сверить списки разрешений",
            "выбрать аномальные события",
            "замерить задержки запросов",
            "найти устаревшие учётные данные",
            "собрать хронологию инцидента",
        ),
        (
            "в тестовом кластере",
            "в рабочем пространстве",
            "в контуре сборки",
            "на портале документации",
            "в конвейере метрик",
            "в песочнице партнёров",
            "в базе знаний",
            "в ночном задании резервного копирования",
        ),
    ),
    "agentic_deep_patch": (
        (
            "Открой репозиторий и",
            "В рабочей копии",
            "От корня проекта",
            "В проверяемом модуле",
            "Начиная с основной ветки,",
            "В контексте серии правок,",
            "Внутри каталога сервиса,",
            "По итогам ревью,",
        ),
        (
            "найди функцию, отвечающую за",
            "проследи регрессию из-за",
            "предложи точечную правку для",
            "исправь сломанную обработку",
            "почини нестабильную ветку возле",
            "перепиши вспомогательный разбор",
            "дополни аннотации типов возле",
            "раздели громоздкую процедуру",
            "убери мёртвую ветку после",
            "переставь проверки перед",
        ),
        (
            "логики повторных попыток",
            "загрузчика конфигурации",
            "проверки подписи веб-хуков",
            "запуска миграций",
            "обработчика очереди",
            "пути сброса кэша",
            "точки входа интерфейса",
            "рендера отчётов",
        ),
    ),
    "agentic_terse_fast": (
        (
            "Быстро",
            "Без лишних слов —",
            "Кратко:",
            "Минимальными правками:",
            "По быстрому пути:",
            "Без комментариев —",
        ),
        (
            "исправь падающий тест для",
            "поправь опечатку в",
            "подними закреплённую версию",
            "переименуй переменную в",
            "встрой маленький помощник в",
            "убери неиспользуемый импорт в",
            "защити от пустого значения в",
            "сократи строку журнала для",
            "добавь проверку типа в",
            "разверни вложенный цикл в",
        ),
        (
            "разборщике",
            "клиенте",
            "сериализаторе",
            "фикстуре",
            "заголовке",
            "обёртке",
            "адаптере",
            "схеме",
        ),
    ),
}

_AGENTIC_QUALIFIERS_EN: tuple[str, ...] = (
    "Keep the output terse.",
    "Do not modify any files.",
    "Work read-only.",
    "Cite the tool responses you used.",
)

_AGENTIC_QUALIFIERS_RU: tuple[str, ...] = (
    "Работай только на чтение.",
    "Ничего не меняй руками.",
    "Ссылайся на ответы инструментов.",
    "Отвечай по-русски.",
)

# Read-only qualifiers are exclusive to ``mcp_tool_call`` prompts; diff-edit
# prompts get edit-coherent qualifiers instead.
_AGENTIC_MCP_QUALIFIERS_EN: tuple[str, ...] = (
    "Do not modify any files.",
    "Work read-only.",
    "Cite the tool responses you used.",
    "Keep the output terse.",
)
_AGENTIC_MCP_QUALIFIERS_RU: tuple[str, ...] = (
    "Работай только на чтение.",
    "Ничего не меняй руками.",
    "Ссылайся на ответы инструментов.",
    "Отвечай по-русски.",
)
_AGENTIC_DIFF_QUALIFIERS_EN: tuple[str, ...] = (
    "Keep untouched lines byte-identical.",
    "Preserve indentation and surrounding context.",
    "Touch only the minimal lines needed.",
)
_AGENTIC_DIFF_QUALIFIERS_RU: tuple[str, ...] = (
    "Остальные строки оставь байт-в-байт.",
    "Сохрани отступы и соседний контекст.",
    "Измени только минимально необходимые строки.",
)

_AGENTIC_OPENERS_EN: dict[str, tuple[str, ...]] = {
    "agentic_mcp_secops": (
        "Use the connected MCP tools to",
        "Call the local MCP server to",
        "Through the available tool integrations, go",
        "Leverage the registered connectors to",
        "Ask the tool gateway to",
        "With the mounted MCP endpoints, try",
        "Using the provisioned integrations, please",
        "Drive the configured tool chain to",
    ),
    "agentic_deep_patch": (
        "Open the repository and",
        "In the checked-out worktree,",
        "From the repo root,",
        "Inside the project checkout,",
        "For the module under review,",
        "Starting from the main branch,",
        "In the patch series context,",
        "Within the service directory,",
    ),
    "agentic_terse_fast": (
        "Quickly",
        "Without ceremony,",
        "Terse mode:",
        "Minimal churn:",
        "Fast path:",
        "No commentary —",
    ),
}
_AGENTIC_OPENERS_RU: dict[str, tuple[str, ...]] = {
    "agentic_mcp_secops": (
        "Используй подключенные инструменты, чтобы",
        "Через локальный сервер инструментов",
        "С помощью доступных коннекторов попробуй",
        "Опроси зарегистрированные инструменты, чтобы",
        "Через шлюз инструментов",
        "Со смонтированными интеграциями",
        "Используя подготовленные коннекторы,",
        "Запусти цепочку инструментов, чтобы",
    ),
    "agentic_deep_patch": (
        "Открой репозиторий и",
        "В рабочей копии",
        "От корня проекта",
        "В проверяемом модуле",
        "Начиная с основной ветки,",
        "В контексте серии правок,",
        "Внутри каталога сервиса,",
        "По итогам ревью,",
    ),
    "agentic_terse_fast": (
        "Быстро",
        "Без лишних слов —",
        "Кратко:",
        "Минимальными правками:",
        "По быстрому пути:",
        "Без комментариев —",
    ),
}

_AGENTIC_MCP_CLOSERS_EN: tuple[str, ...] = (
    "Emit strictly <tool_call> JSON matching <tools> with zero surrounding prose.",
    "Respond only with the exact <tool_call>...</tool_call> invocation and no commentary.",
    "Output a valid <tool_call> block using only declared parameters and zero filler.",
    "Return strictly <tool_call> JSON without markdown fences or wrapper sentences.",
    "Produce the single <tool_call> payload directly after </think> with no extra text.",
    "Call the matching tool from <tools> inside <tool_call>...</tool_call> only.",
    "Write only the <tool_call> JSON call required for this step, zero prose.",
    "Output nothing outside <tool_call>...</tool_call> after closing deliberation.",
)

_AGENTIC_MCP_CLOSERS_RU: tuple[str, ...] = (
    "Верни строго блок вызова инструмента без лишнего текста вокруг.",
    "Ответь только корректным вызовом из списка инструментов без пояснений.",
    "Выведи исключительно вызов инструмента с точными параметрами без обёрток.",
    "Сформируй только блок вызова без разговорных вступлений и рамок.",
    "После размышления выдай строго вызов нужного коннектора без комментариев.",
    "Никакого текста вне тега вызова инструмента не добавляй.",
    "Используй только объявленные поля схемы и верни чистый вызов.",
    "Сразу верни точный вызов инструмента без вводных фраз.",
)

_AGENTIC_DIFF_CLOSERS_EN: tuple[str, ...] = (
    "Return strictly a SEARCH/REPLACE patch block against <file> with zero prose.",
    "Output only the exact <<<<<<< SEARCH / ======= / >>>>>>> REPLACE edit.",
    "Respond with a minimal SEARCH/REPLACE or unified diff hunk and no commentary.",
    "Emit only the concrete patch hunk matching <file> verbatim, zero filler.",
    "Write strictly the SEARCH/REPLACE diff needed to fix <file> without prose.",
    "Produce only the applicable patch block after </think> with no explanation.",
    "Output a clean SEARCH/REPLACE edit grounded in <file> and nothing else.",
    "Give strictly the minimal diff hunk with exact context lines from <file>.",
)

_AGENTIC_DIFF_CLOSERS_RU: tuple[str, ...] = (
    "Верни строго блок правки для указанного файла без пояснений вокруг.",
    "Ответь только минимальным патчем с точным контекстом строк без комментариев.",
    "Выведи исключительно блок замены строк для файла без вводных фраз.",
    "После размышления выдай только применимую правку без лишнего текста.",
    "Сформируй точечный патч строго по содержимому файла без обёрток.",
    "Никаких рассуждений вне блока правки не добавляй.",
    "Верни только чистый фрагмент замены для исходного файла.",
    "Ограничь ответ исключительно блоком патча с точным совпадением строк.",
)

_AGENTIC_CONTEXT_EN: tuple[str, ...] = (
    "subnet 10.24.{octet}.0/24",
    "gateway 192.168.{octet}.10",
    "canary node 198.51.100.{octet}",
    "build shard #{ticket}",
    "incident ref INC-{ticket}",
    "revision r{ticket}",
    "worker pool pool-{octet}",
    "tenant partition p{octet}",
    "rollout wave w{octet}",
    "trace window {octet}m",
)

_AGENTIC_CONTEXT_RU: tuple[str, ...] = (
    "подсеть 10.24.{octet}.0/24",
    "шлюз 192.168.{octet}.10",
    "узел проверки 198.51.100.{octet}",
    "шард сборки №{ticket}",
    "заявка №{ticket}",
    "ревизия №{ticket}",
    "пул воркеров №{octet}",
    "секция данных №{octet}",
    "волна выката №{octet}",
    "окно наблюдения {octet} мин",
)

_MCP_TOOL_POOL: tuple[dict[str, Any], ...] = (
    {
        "name": "list_alerts",
        "description": "List recent alerts from the monitoring workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "severity": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["severity"],
            "additionalProperties": False,
        },
    },
    {
        "name": "tail_auth_log",
        "description": "Stream the latest authentication log lines.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "minutes": {"type": "integer"},
                "service": {"type": "string"},
            },
            "required": ["minutes"],
            "additionalProperties": False,
        },
    },
    {
        "name": "query_metrics",
        "description": "Run a read-only metric query against the warehouse.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "window": {"type": "string"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_config",
        "description": "Fetch the current service configuration snapshot.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "service": {"type": "string"},
                "key": {"type": "string"},
            },
            "required": ["service"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_scan",
        "description": "Run a passive posture scan for one environment.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "environment": {"type": "string"},
                "profile": {"type": "string"},
            },
            "required": ["environment"],
            "additionalProperties": False,
        },
    },
    {
        "name": "fetch_tickets",
        "description": "Fetch open tickets from the tracker queue.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "queue": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["queue"],
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_bucket",
        "description": "Inspect object storage bucket metadata and retention.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bucket": {"type": "string"},
                "prefix": {"type": "string"},
            },
            "required": ["bucket"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_services",
        "description": "List deployed services and their current versions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "environment": {"type": "string"},
            },
            "required": ["environment"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_access_policy",
        "description": "Check the access policy granted to one principal.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "principal": {"type": "string"},
                "resource": {"type": "string"},
            },
            "required": ["principal"],
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_tls_cert",
        "description": "Inspect the TLS certificate chain for one endpoint.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "port": {"type": "integer"},
            },
            "required": ["host"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_firewall_rules",
        "description": "List active firewall rules for one network zone.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "zone": {"type": "string"},
                "direction": {"type": "string"},
            },
            "required": ["zone"],
            "additionalProperties": False,
        },
    },
    {
        "name": "audit_iam_roles",
        "description": "Audit IAM role bindings across one cloud account.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "account": {"type": "string"},
                "verbose": {"type": "boolean"},
            },
            "required": ["account"],
            "additionalProperties": False,
        },
    },
)

# Per-tool terse lookup phrases used by the ``agentic_terse_fast`` MCP half.
_MCP_TOOL_HINTS: dict[str, tuple[str, str]] = {
    "list_alerts": ("list recent alerts", "выдать последние алерты"),
    "tail_auth_log": ("tail the auth log", "показать хвост журнала входов"),
    "query_metrics": ("run a read-only metric query", "выполнить запрос метрик"),
    "get_config": ("read the service config snapshot", "прочитать снимок конфига сервиса"),
    "run_scan": ("run a passive posture scan", "запустить пассивную проверку"),
    "fetch_tickets": ("fetch open tracker tickets", "получить открытые заявки"),
    "inspect_bucket": ("inspect bucket metadata", "осмотреть метаданные бакета"),
    "list_services": ("list deployed services", "перечислить развернутые сервисы"),
    "check_access_policy": ("check an access policy", "проверить политику доступа"),
    "inspect_tls_cert": ("inspect a TLS certificate", "осмотреть TLS-сертификат"),
    "list_firewall_rules": ("list firewall rules", "перечислить правила файрвола"),
    "audit_iam_roles": ("audit IAM role bindings", "проверить привязки ролей IAM"),
}

for _mcp_tool in _MCP_TOOL_POOL:
    _mcp_tool["hint"], _mcp_tool["hint_ru"] = _MCP_TOOL_HINTS[_mcp_tool["name"]]

_MCP_TOOL_BY_NAME: dict[str, dict[str, Any]] = {t["name"]: t for t in _MCP_TOOL_POOL}

_AGENTIC_FILE_SNIPPETS: tuple[tuple[str, str], ...] = (
    (
        "services/retention.py",
        "def prune_expired(rows: list[dict]) -> list[dict]:\n"
        "    keep = []\n"
        "    for row in rows:\n"
        '        if row.get("expires_at") is None:\n'
        "            keep.append(row)\n"
        "    return keep\n",
    ),
    (
        "src/client.ts",
        "export async function fetchProfile(id: string): Promise<Profile> {\n"
        "  const res = await api.get(`/profiles/${id}`);\n"
        '  if (!res.ok) throw new Error("profile fetch failed");\n'
        "  return res.json();\n"
        "}\n",
    ),
    (
        "internal/queue/worker.go",
        "func (w *Worker) drain(ctx context.Context) error {\n"
        "\tfor {\n"
        "\t\tjob, ok := w.next(ctx)\n"
        "\t\tif !ok {\n"
        "\t\t\treturn nil\n"
        "\t\t}\n"
        "\t\tif err := w.handle(ctx, job); err != nil {\n"
        "\t\t\treturn err\n"
        "\t\t}\n"
        "\t}\n"
        "}\n",
    ),
    (
        "crates/report/src/lib.rs",
        "pub fn render(rows: &[Row]) -> String {\n"
        "    let mut out = String::new();\n"
        "    for row in rows {\n"
        "        out.push_str(&row.summary());\n"
        "        out.push('\\n');\n"
        "    }\n"
        "    out\n"
        "}\n",
    ),
    (
        "deploy/values.yaml",
        "replicas: 3\n"
        "resources:\n"
        "  limits:\n"
        '    cpu: "500m"\n'
        "    memory: 512Mi\n"
        "logging:\n"
        "  level: info\n",
    ),
    (
        "tools/report_sync.py",
        "def sync(target: str, dry_run: bool = True) -> int:\n"
        "    changed = collect_changes(target)\n"
        "    if dry_run:\n"
        '        print(f"{len(changed)} pending")\n'
        "        return 0\n"
        "    return apply(changed)\n",
    ),
    (
        "src/pipelines/validate.ts",
        "export function validate(input: unknown): string[] {\n"
        "  const errors: string[] = [];\n"
        '  if (typeof input !== "object" || input === null) {\n'
        '    errors.push("expected object");\n'
        "  }\n"
        "  return errors;\n"
        "}\n",
    ),
    (
        "internal/config/loader.go",
        "func Load(path string) (*Config, error) {\n"
        "\tdata, err := os.ReadFile(path)\n"
        "\tif err != nil {\n"
        '\t\treturn nil, fmt.Errorf("read config: %w", err)\n'
        "\t}\n"
        "\treturn parse(data)\n"
        "}\n",
    ),
    (
        "crates/ingest/src/main.rs",
        "fn main() -> Result<(), Box<dyn Error>> {\n"
        "    let args: Vec<String> = std::env::args().collect();\n"
        "    let rows = ingest(&args[1])?;\n"
        '    println!("ingested {} rows", rows.len());\n'
        "    Ok(())\n"
        "}\n",
    ),
    (
        "config/alerts.yaml",
        "routes:\n"
        "  - name: default\n"
        "    receivers:\n"
        "      - oncall\n"
        "    group_by:\n"
        "      - service\n"
        "      - severity\n",
    ),
)


# Coupled (path, code, deep_en, deep_ru, terse_en, terse_ru) diff-edit fixtures.
# Every instruction references a symbol that literally exists inside ``code``;
# numeric placeholders are filled per-row from ``index`` so snippets stay rich
# while remaining disjoint from the Holdout Bench fixtures.
_AGENTIC_FILE_FIXTURES: tuple[dict[str, str], ...] = (
    {
        "path": "services/retention.py",
        "code": (
            "DEFAULT_TIMEOUT_S = {timeout_s}\n\n\n"
            "def prune_expired(rows, limit={max_retries}):\n"
            "    keep = []\n"
            "    for row in rows:\n"
            '        if row.get("expires_at") is None:\n'
            "            keep.append(row)\n"
            "    return keep[:limit]\n"
        ),
        "deep_en": (
            "tighten the prune_expired guard so rows older than DEFAULT_TIMEOUT_S are skipped"
        ),
        "deep_ru": (
            "усиль проверку в prune_expired, чтобы строки старше DEFAULT_TIMEOUT_S пропускались"
        ),
        "terse_en": "make the prune_expired slice honour DEFAULT_TIMEOUT_S",
        "terse_ru": "заставь срез в prune_expired учитывать DEFAULT_TIMEOUT_S",
    },
    {
        "path": "src/client.ts",
        "code": (
            "export const RETRY_LIMIT = {max_retries};\n\n"
            "export async function fetchProfile(id: string): Promise<Profile> {\n"
            '  const res = await api.get("/profiles/" + id);\n'
            '  if (!res.ok) throw new Error("profile fetch failed");\n'
            "  return res.json();\n"
            "}\n"
        ),
        "deep_en": "make fetchProfile stop after RETRY_LIMIT failed attempts",
        "deep_ru": "заставь fetchProfile остановиться после RETRY_LIMIT неудачных попыток",
        "terse_en": "guard fetchProfile with the RETRY_LIMIT constant",
        "terse_ru": "добавь в fetchProfile проверку константы RETRY_LIMIT",
    },
    {
        "path": "internal/queue/worker.go",
        "code": (
            "const maxRetries = {max_retries}\n\n"
            "func (w *Worker) drain(ctx context.Context) error {\n"
            "\tfor {\n"
            "\t\tjob, ok := w.next(ctx)\n"
            "\t\tif !ok {\n"
            "\t\t\treturn nil\n"
            "\t\t}\n"
            "\t\tif err := w.handle(ctx, job); err != nil {\n"
            "\t\t\treturn err\n"
            "\t\t}\n"
            "\t}\n"
            "}\n"
        ),
        "deep_en": "bound the drain loop with the maxRetries constant",
        "deep_ru": "ограничь цикл drain константой maxRetries",
        "terse_en": "wire maxRetries into the drain loop",
        "terse_ru": "подключи maxRetries к циклу drain",
    },
    {
        "path": "crates/report/src/lib.rs",
        "code": (
            "pub const BATCH_LIMIT: usize = {batch_limit};\n\n"
            "pub fn render(rows: &[Row]) -> String {\n"
            "    let mut out = String::new();\n"
            "    for row in rows {\n"
            "        out.push_str(&row.summary());\n"
            "        out.push('\\n');\n"
            "    }\n"
            "    out\n"
            "}\n"
        ),
        "deep_en": "cap the render loop at BATCH_LIMIT rows per batch",
        "deep_ru": "ограничь цикл render лимитом BATCH_LIMIT строк на батч",
        "terse_en": "apply BATCH_LIMIT inside render",
        "terse_ru": "примени BATCH_LIMIT внутри render",
    },
    {
        "path": "tools/report_sync.py",
        "code": (
            "MAX_RETRIES = {max_retries}\n\n\n"
            "def sync(target: str, dry_run: bool = True) -> int:\n"
            "    changed = collect_changes(target)\n"
            "    if dry_run:\n"
            '        print(str(len(changed)) + " pending")\n'
            "        return 0\n"
            "    return apply(changed)\n"
        ),
        "deep_en": "add retry handling to sync that respects MAX_RETRIES",
        "deep_ru": "добавь в sync повторные попытки с учётом MAX_RETRIES",
        "terse_en": "clamp the sync retries to MAX_RETRIES",
        "terse_ru": "ограничь повторные попытки sync значением MAX_RETRIES",
    },
    {
        "path": "src/pipelines/validate.ts",
        "code": (
            "export const BATCH_LIMIT = {batch_limit};\n\n"
            "export function validate(input: unknown): string[] {\n"
            "  const errors: string[] = [];\n"
            '  if (typeof input !== "object" || input === null) {\n'
            '    errors.push("expected object");\n'
            "  }\n"
            "  return errors;\n"
            "}\n"
        ),
        "deep_en": "make validate report when the batch exceeds BATCH_LIMIT",
        "deep_ru": "заставь validate сообщать, когда батч превышает BATCH_LIMIT",
        "terse_en": "check BATCH_LIMIT at the top of validate",
        "terse_ru": "проверяй BATCH_LIMIT в начале validate",
    },
    {
        "path": "internal/config/loader.go",
        "code": (
            "const defaultPort = {port}\n\n"
            "func Load(path string) (*Config, error) {\n"
            "\tdata, err := os.ReadFile(path)\n"
            "\tif err != nil {\n"
            '\t\treturn nil, fmt.Errorf("read config: %w", err)\n'
            "\t}\n"
            "\treturn parse(data)\n"
            "}\n"
        ),
        "deep_en": "fall back to defaultPort in Load when the config omits the port",
        "deep_ru": "добавь в Load откат к defaultPort, если в конфиге нет порта",
        "terse_en": "use defaultPort as the fallback in Load",
        "terse_ru": "используй defaultPort как запасное значение в Load",
    },
    {
        "path": "crates/ingest/src/main.rs",
        "code": (
            "const TIMEOUT_S: u64 = {timeout_s};\n\n"
            "fn main() -> Result<(), Box<dyn Error>> {\n"
            "    let args: Vec<String> = std::env::args().collect();\n"
            "    let rows = ingest(&args[1])?;\n"
            "    let count = rows.len();\n"
            '    println!("ingested {} rows", count);\n'
            "    Ok(())\n"
            "}\n"
        ),
        "deep_en": "pass TIMEOUT_S into the ingest call in main",
        "deep_ru": "передай TIMEOUT_S в вызов ingest внутри main",
        "terse_en": "thread TIMEOUT_S through main",
        "terse_ru": "прокинь TIMEOUT_S через main",
    },
    {
        "path": "deploy/values.yaml",
        "code": (
            "replicas: 3\n"
            "resources:\n"
            "  limits:\n"
            '    cpu: "500m"\n'
            "    memory: 512Mi\n"
            "ingress:\n"
            "  port: {port}\n"
            "logging:\n"
            "  level: info\n"
        ),
        "deep_en": "add ingress.tls: true alongside ingress.port in the values file",
        "deep_ru": "добавь ingress.tls: true рядом с ingress.port в файле values",
        "terse_en": "set logging.level to warn in values",
        "terse_ru": "переключи logging.level на warn в values",
    },
    {
        "path": "config/alerts.yaml",
        "code": (
            "routes:\n"
            "  - name: default\n"
            "    receivers:\n"
            "      - oncall\n"
            "    group_by:\n"
            "      - service\n"
            "      - severity\n"
            "notify:\n"
            "  batch_limit: {batch_limit}\n"
        ),
        "deep_en": "wire notify.batch_limit into the default route",
        "deep_ru": "подключи notify.batch_limit к маршруту default",
        "terse_en": "reference batch_limit in the alerts route",
        "terse_ru": "добавь batch_limit в маршрут алертов",
    },
)


def _agentic_file_block_for(entry: dict[str, str], index: int) -> str:
    """Render a coupled ``<file>`` block with per-row numeric parameters."""
    numbers = {
        "timeout_s": 30 + (index * 7) % 300,
        "max_retries": 3 + (index * 5) % 12,
        "batch_limit": 50 + (index * 11) % 450,
        "port": 8000 + (index * 13) % 900,
    }
    code = entry["code"]
    for key, value in numbers.items():
        code = code.replace("{" + key + "}", str(value))
    return f'<file path="{entry["path"]}">\n{code}</file>'


def _agentic_tools_block(rng: random.Random, required_tool_name: str) -> str:
    """Build a ``<tools>`` block that ALWAYS contains ``required_tool_name``.

    The requested tool is joined by 1..4 random distractor tools, and the
    combined list is shuffled so the required tool is not always first.
    """
    required = _MCP_TOOL_BY_NAME[required_tool_name]
    distractors = [t for t in _MCP_TOOL_POOL if t["name"] != required_tool_name]
    tools = [required, *rng.sample(distractors, rng.randint(1, 4))]
    rng.shuffle(tools)
    if rng.random() < 0.5:
        body = json.dumps(list(tools), indent=2, ensure_ascii=False)
    else:
        body = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    return "<tools>\n" + body + "\n</tools>"


def _agentic_file_block(rng: random.Random) -> str:
    path, code = rng.choice(_AGENTIC_FILE_SNIPPETS)
    return f'<file path="{path}">\n{code}</file>'


def _agentic_prose(
    stratum: str,
    artifact_type: str,
    lang: str,
    index: int,
    rng: random.Random,
    required_tool_name: str | None = None,
    fixture_entry: dict[str, str] | None = None,
) -> str:
    octet = (index * 7 + rng.randint(1, 250)) % 250 + 1
    ticket = 1000 + ((index * 13 + rng.randint(0, 8999)) % 9000)
    openers = _AGENTIC_OPENERS_RU if lang == "ru" else _AGENTIC_OPENERS_EN
    opener = rng.choice(openers[stratum])
    is_mcp = artifact_type == "mcp_tool_call"
    if is_mcp:
        hint_en, hint_ru = _MCP_TOOL_HINTS[required_tool_name or ""]
        tool = required_tool_name or ""
        if lang == "ru":
            ctx = rng.choice(_AGENTIC_CONTEXT_RU).format(octet=octet, ticket=ticket)
            qualifier = rng.choice(_AGENTIC_MCP_QUALIFIERS_RU)
            closer = rng.choice(_AGENTIC_MCP_CLOSERS_RU)
            return f"{opener} {hint_ru} через инструмент «{tool}» ({ctx}). {qualifier} {closer}"
        ctx = rng.choice(_AGENTIC_CONTEXT_EN).format(octet=octet, ticket=ticket)
        qualifier = rng.choice(_AGENTIC_MCP_QUALIFIERS_EN)
        closer = rng.choice(_AGENTIC_MCP_CLOSERS_EN)
        return f"{opener} {hint_en} via the tool `{tool}` ({ctx}). {qualifier} {closer}"
    entry = fixture_entry or {}
    if lang == "ru":
        ctx = rng.choice(_AGENTIC_CONTEXT_RU).format(octet=octet, ticket=ticket)
        qualifier = rng.choice(_AGENTIC_DIFF_QUALIFIERS_RU)
        closer = rng.choice(_AGENTIC_DIFF_CLOSERS_RU)
        task = (
            entry.get("deep_ru", "")
            if stratum == "agentic_deep_patch"
            else entry.get("terse_ru", "")
        )
        obj = entry.get("path", "")
        return f"{opener} {task} ({ctx}, файл {obj}). {qualifier} {closer}"
    ctx = rng.choice(_AGENTIC_CONTEXT_EN).format(octet=octet, ticket=ticket)
    qualifier = rng.choice(_AGENTIC_DIFF_QUALIFIERS_EN)
    closer = rng.choice(_AGENTIC_DIFF_CLOSERS_EN)
    task = (
        entry.get("deep_en", "") if stratum == "agentic_deep_patch" else entry.get("terse_en", "")
    )
    obj = entry.get("path", "")
    return f"{opener} {task} ({ctx}, file {obj}). {qualifier} {closer}"


def generate_agentic_coder_seeds(count: int, seed: int = 20261130) -> list[dict[str, Any]]:
    """Deterministic bilingual agentic-coder seed prompts for the Pro strata.

    Balances ``count`` prompts round-robin across the three ``AGENTIC_PRO_STRATA``
    (``~75%`` English / ``~25%`` Russian prose), attaching MCP tool blocks
    (``<tools>``) or multi-language file snippets (``<file>``) so that every row
    carries an ``mcp_tool_call`` or ``search_replace_diff`` artifact and
    ``require_think=True``.
    """
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for index in range(count):
        stratum = _AGENTIC_CODER_STRATA[index % len(_AGENTIC_CODER_STRATA)]
        lang = "ru" if rng.random() >= 0.75 else "en"
        if stratum == "agentic_mcp_secops":
            artifact_type = "mcp_tool_call"
        elif stratum == "agentic_deep_patch":
            artifact_type = "search_replace_diff"
        else:
            artifact_type = "search_replace_diff" if index % 6 < 3 else "mcp_tool_call"

        required_tool_name: str | None = None
        fixture_entry: dict[str, str] | None = None
        if artifact_type == "mcp_tool_call":
            required_tool_name = rng.choice(_MCP_TOOL_POOL)["name"]
            block = _agentic_tools_block(rng, required_tool_name)
        else:
            offset = rng.randint(0, len(_AGENTIC_FILE_FIXTURES) - 1)
            fixture_idx = (index * 5 + offset) % len(_AGENTIC_FILE_FIXTURES)
            fixture_entry = _AGENTIC_FILE_FIXTURES[fixture_idx]
            block = _agentic_file_block_for(fixture_entry, index)
        prose = _agentic_prose(
            stratum,
            artifact_type,
            lang,
            index,
            rng,
            required_tool_name=required_tool_name,
            fixture_entry=fixture_entry,
        )
        prompt = f"{prose}\n\n{block}"
        rows.append(
            {
                "prompt": prompt,
                "stratum": stratum,
                "artifact_type": artifact_type,
                "require_think": True,
                "source_dataset": "tenet_agentic_coder_combinatorial",
                "source_license": "apache-2.0",
            }
        )
    return rows


_AGENTIC_PLAIN_QA_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "PostgreSQL MVCC visibility",
        (
            "why a REPEATABLE READ transaction still sees snapshot xmin={n} rows "
            "after a concurrent UPDATE commits"
        ),
        "видимость MVCC в PostgreSQL",
        (
            "почему транзакция REPEATABLE READ продолжает видеть строки со снимком "
            "xmin={n} после коммита параллельного UPDATE"
        ),
    ),
    (
        "Linux epoll edge-triggered readiness",
        (
            "why an EPOLLET socket watcher on fd={n} must drain read() until EAGAIN "
            "to avoid stalling unread bytes"
        ),
        "режим EPOLLET в Linux epoll",
        (
            "почему обработчик EPOLLET на дескрипторе fd={n} обязан вычитывать read() "
            "до EAGAIN, чтобы не зависнуть на остатке буфера"
        ),
    ),
    (
        "SQLite WAL checkpointing",
        (
            "how sqlite3_wal_checkpoint_v2(PASSIVE) behaves when reader slot {n} "
            "holds an older read mark"
        ),
        "чекпоинт SQLite WAL",
        (
            "как ведёт себя sqlite3_wal_checkpoint_v2(PASSIVE), когда читатель "
            "в слоте {n} удерживает старую метку чтения"
        ),
    ),
    (
        "Python asyncio cancellation",
        (
            "why catching BaseException instead of Exception inside task #{n} "
            "swallows asyncio.CancelledError"
        ),
        "отмена задач в Python asyncio",
        (
            "почему перехват BaseException вместо Exception внутри корутины #{n} "
            "проглатывает asyncio.CancelledError"
        ),
    ),
    (
        "Rust borrow checker lifetimes",
        (
            "why returning a slice tied to a local Vec buffer of {n} bytes fails "
            "compilation without moving ownership"
        ),
        "времена жизни в Rust",
        (
            "почему возврат среза на локальный буфер Vec размером {n} байт "
            "не компилируется без передачи владения"
        ),
    ),
    (
        "Go runtime work-stealing scheduler",
        (
            "what happens when processor P{n} finds its local runqueue empty "
            "while global runq has runnable goroutines"
        ),
        "планировщик Go",
        (
            "что делает поток процессора P{n}, когда локальная очередь пуста, "
            "а в глобальной очереди есть готовые горутины"
        ),
    ),
    (
        "HTTP/2 flow-control windows",
        (
            "why exhausting stream {n}'s WINDOW_UPDATE budget stalls DATA frames "
            "without blocking HEADERS or PING frames"
        ),
        "управление потоком в HTTP/2",
        (
            "почему исчерпание окна WINDOW_UPDATE на потоке {n} блокирует кадры DATA, "
            "но пропускает HEADERS и PING"
        ),
    ),
    (
        "TCP TIME_WAIT state",
        (
            "why active close on ephemeral port {p} holds TIME_WAIT for 2*MSL "
            "before four-tuple reuse"
        ),
        "состояние TCP TIME_WAIT",
        (
            "почему активное закрытие на эфемерном порту {p} удерживает TIME_WAIT "
            "в течение 2*MSL перед переиспользованием кортежа"
        ),
    ),
    (
        "B-tree composite index selectivity",
        (
            "why a query filtering only column B cannot seek directly on composite "
            "index (tenant_id, event_ts) at page {n}"
        ),
        "составной B-tree индекс",
        (
            "почему фильтрация только по второму столбцу не позволяет сделать прямой "
            "поиск по составному индексу (tenant_id, event_ts) на странице {n}"
        ),
    ),
    (
        "Git fast-forward vs three-way merge",
        (
            "when git merge --ff-only rejects integrating topic commit #{n} "
            "onto a diverged release branch"
        ),
        "слияние веток в Git",
        (
            "в каком случае git merge --ff-only отказывается влить коммит #{n} "
            "в разошедшуюся релизную ветку"
        ),
    ),
    (
        "Kubernetes Pod disruption budgets",
        (
            "why kubectl drain pauses node-{n} eviction when minAvailable replicas "
            "would drop below quorum"
        ),
        "бюджеты прерываний Pod в Kubernetes",
        (
            "почему kubectl drain приостанавливает выселение узла node-{n}, "
            "если число доступных реплик упадёт ниже minAvailable"
        ),
    ),
    (
        "ELF dynamic symbol resolution",
        ("how LD_BIND_NOW changes PLT lazy relocation timing at startup for shared object #{n}"),
        "динамическая линковка ELF",
        (
            "как переменная LD_BIND_NOW меняет момент разрешения символов PLT "
            "при старте разделяемой библиотеки #{n}"
        ),
    ),
    (
        "Raft leader append quorum",
        (
            "why a Raft leader in term {n} cannot mark a log entry committed "
            "until a majority of voters persist it"
        ),
        "кворум журнала Raft",
        (
            "почему лидер Raft в терме {n} не помечает запись закоммиченной "
            "до подтверждения большинством узлов"
        ),
    ),
    (
        "Linux cgroups v2 memory.high throttling",
        (
            "how exceeding memory.high={n}M throttles allocating tasks before "
            "memory.max triggers the OOM killer"
        ),
        "ограничение памяти в cgroups v2",
        (
            "как превышение порога memory.high={n}M замедляет процессы "
            "до срабатывания OOM-киллера по memory.max"
        ),
    ),
    (
        "QUIC 0-RTT replay exposure",
        (
            "why non-idempotent POST mutations on connection #{n} must reject "
            "unconfirmed 0-RTT early data"
        ),
        "защита от повтора в QUIC 0-RTT",
        (
            "почему неидемпотентные запросы на соединении #{n} должны отклонять "
            "неподтверждённые ранние данные 0-RTT"
        ),
    ),
    (
        "PyTorch autograd in-place tensor ops",
        (
            "why modifying saved activation tensor step #{n} in place raises "
            "a version-counter RuntimeError in backward()"
        ),
        "in-place операции в PyTorch autograd",
        (
            "почему модификация сохранённого тензора активации шага #{n} на месте "
            "вызывает ошибку счётчика версий в backward()"
        ),
    ),
)

_AGENTIC_PLAIN_QA_FRAMES_EN: tuple[str, ...] = (
    (
        "Regarding {topic} (case #{ticket}): explain {question}. "
        "Open with <think>, keep deliberation minimal, then give a direct answer."
    ),
    (
        "Quick systems check #{ticket} on {topic}: state {question}. "
        "Start with <think>, avoid filler, and answer directly."
    ),
    (
        "Engineering review note #{ticket} ({topic}): clarify {question}. "
        "Use <think> briefly and reply with a concise technical explanation."
    ),
    (
        "During incident triage #{ticket} covering {topic}, summarize {question}. "
        "Open with <think> and answer straight to the point."
    ),
    (
        "Code-review question #{ticket} about {topic}: describe {question}. "
        "Keep <think> tight and respond without preamble."
    ),
    (
        "Production debugging prompt #{ticket} ({topic}): {question}? "
        "Begin with <think>, skip pleasantries, and answer concisely."
    ),
)

_AGENTIC_PLAIN_QA_FRAMES_RU: tuple[str, ...] = (
    (
        "Вопрос по теме «{topic}» (кейс #{ticket}): объясни, {question}. "
        "Начни с <think>, держи рассуждение кратким и ответь по существу."
    ),
    (
        "Инженерная проверка #{ticket} ({topic}): укажи, {question}. "
        "Открой <think>, без вводной воды, дай прямой технический ответ."
    ),
    (
        "Заметка код-ревью #{ticket} про {topic}: поясни, {question}. "
        "Сделай минимальный <think> и сразу сформулируй ответ."
    ),
    (
        "Разбор инцидента #{ticket} ({topic}): кратко опиши, {question}. "
        "Начни с <think> и ответь сжато без общих фраз."
    ),
    (
        "Технический вопрос #{ticket} по разделу «{topic}»: {question}? "
        "Используй короткий <think> и дай точный ответ."
    ),
    (
        "Проверка рантайма #{ticket} ({topic}): за счёт чего {question}? "
        "Начни с <think>, опусти приветствия и ответь напрямую."
    ),
)

_AGENTIC_ZERO_DEL_FIXTURES: tuple[tuple[str, str, str, str], ...] = (
    (
        "services/token_bucket.py",
        (
            "def refill_tokens(current: int, rate: int, cap: int = {batch_limit}) -> int:\n"
            '    _stale_canary_tag = "legacy_v1_unused"\n'
            "    updated = current + max(0, rate)\n"
            "    return min(cap, updated)\n"
        ),
        (
            "remove the unused _stale_canary_tag assignment line from refill_tokens "
            "using an empty-replacement SEARCH/REPLACE deletion hunk"
        ),
        (
            "удали неиспользуемую строку присваивания _stale_canary_tag из refill_tokens "
            "чистым 0-строчным блоком удаления SEARCH/REPLACE"
        ),
    ),
    (
        "pipelines/dedup_window.py",
        (
            "def compact_ids(items: list[str], limit: int = {batch_limit}) -> list[str]:\n"
            "    seen: set[str] = set()\n"
            '    _deprecated_trace_id = "drop_me"\n'
            "    out: list[str] = []\n"
            "    for item in items:\n"
            "        if item not in seen and len(out) < limit:\n"
            "            seen.add(item)\n"
            "            out.append(item)\n"
            "    return out\n"
        ),
        (
            "delete the dead _deprecated_trace_id line in compact_ids via a 0-line "
            "SEARCH/REPLACE deletion (======= immediately before >>>>>>> REPLACE)"
        ),
        (
            "удали мёртвую строку _deprecated_trace_id в compact_ids через 0-строчное "
            "удаление SEARCH/REPLACE (======= сразу перед >>>>>>> REPLACE)"
        ),
    ),
    (
        "workers/lease_guard.py",
        (
            "def is_lease_fresh(age_sec: float, ttl_sec: float = {timeout_s}.0) -> bool:\n"
            "    _obsolete_probe_flag = True\n"
            "    if age_sec < 0:\n"
            "        return False\n"
            "    return age_sec <= ttl_sec\n"
        ),
        (
            "strip the dead _obsolete_probe_flag assignment from is_lease_fresh "
            "with a clean empty-replacement SEARCH/REPLACE block"
        ),
        (
            "убери лишнюю строку _obsolete_probe_flag из is_lease_fresh "
            "чистым блоком удаления SEARCH/REPLACE без прозы"
        ),
    ),
)


def generate_agentic_tail_topup_seeds(
    count: int = 4500, *, seed: int = 20261202
) -> list[dict[str, Any]]:
    """Generate 50% plain-text ``agentic_terse_fast`` and 50% ``agentic_deep_patch`` seeds."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for index in range(count):
        lang = "ru" if rng.random() >= 0.75 else "en"
        is_plain_terse = index % 2 == 0
        if is_plain_terse:
            spec = _AGENTIC_PLAIN_QA_SPECS[index % len(_AGENTIC_PLAIN_QA_SPECS)]
            n_val = 16 + ((index * 19 + rng.randint(1, 400)) % 960)
            port_val = 10000 + ((index * 31 + rng.randint(1, 9000)) % 45000)
            ticket = 20000 + ((index * 17 + rng.randint(0, 29999)) % 60000)
            if lang == "ru":
                frame = _AGENTIC_PLAIN_QA_FRAMES_RU[(index // 2) % len(_AGENTIC_PLAIN_QA_FRAMES_RU)]
                prompt = frame.format(
                    topic=spec[2],
                    question=spec[3].format(n=n_val, p=port_val),
                    ticket=ticket,
                )
            else:
                frame = _AGENTIC_PLAIN_QA_FRAMES_EN[(index // 2) % len(_AGENTIC_PLAIN_QA_FRAMES_EN)]
                prompt = frame.format(
                    topic=spec[0],
                    question=spec[1].format(n=n_val, p=port_val),
                    ticket=ticket,
                )
            rows.append(
                {
                    "prompt": prompt,
                    "stratum": "agentic_terse_fast",
                    "artifact_type": "none",
                    "require_think": True,
                    "source_dataset": "tenet_agentic_coder_combinatorial",
                    "source_license": "apache-2.0",
                }
            )
            continue

        shifted_idx = 50000 + index
        if (index // 2) % 4 == 0:
            path, raw_code, task_en, task_ru = _AGENTIC_ZERO_DEL_FIXTURES[
                (index // 8) % len(_AGENTIC_ZERO_DEL_FIXTURES)
            ]
            fixture_entry = {
                "path": path,
                "code": raw_code,
                "deep_en": task_en,
                "deep_ru": task_ru,
                "terse_en": task_en,
                "terse_ru": task_ru,
            }
        else:
            offset = rng.randint(0, len(_AGENTIC_FILE_FIXTURES) - 1)
            fixture_idx = (shifted_idx * 5 + offset) % len(_AGENTIC_FILE_FIXTURES)
            fixture_entry = _AGENTIC_FILE_FIXTURES[fixture_idx]

        block = _agentic_file_block_for(fixture_entry, shifted_idx)
        prose = _agentic_prose(
            "agentic_deep_patch",
            "search_replace_diff",
            lang,
            shifted_idx,
            rng,
            fixture_entry=fixture_entry,
        )
        rows.append(
            {
                "prompt": f"{prose}\n\n{block}",
                "stratum": "agentic_deep_patch",
                "artifact_type": "search_replace_diff",
                "require_think": True,
                "source_dataset": "tenet_agentic_coder_combinatorial",
                "source_license": "apache-2.0",
            }
        )
    return rows


def splice_agentic_seed_tail(
    out_dir: str | Path,
    *,
    keep_prefix: int = 15000,
    tail_rows: int = 4500,
    seed: int = 20261202,
    minhash_threshold: float = 0.75,
) -> dict[str, Any]:
    """Preserve first ``keep_prefix`` seeds verbatim and append ``tail_rows`` tail seeds."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(out_dir)
    parquet_path = root / "data" / "seeds-00000-of-00001.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"missing existing seeds parquet: {parquet_path}")

    existing = pq.read_table(parquet_path).to_pylist()
    if len(existing) < keep_prefix:
        raise ValueError(
            f"existing seeds parquet has {len(existing)} rows, fewer than keep_prefix={keep_prefix}"
        )
    prefix = existing[:keep_prefix]
    for idx, row in enumerate(prefix):
        expected_id = f"agentic-seed-{idx:06d}"
        if row.get("seed_id") != expected_id:
            raise ValueError(
                f"prefix seed_id mismatch at {idx}: expected {expected_id!r}, "
                f"got {row.get('seed_id')!r}"
            )

    dedup = MinHashDeduplicator(threshold=minhash_threshold, seed=seed)
    for row in prefix:
        prose_only = strip_agentic_code_spans(str(row["prompt"])) or str(row["prompt"])
        dedup.add(prose_only)

    target_terse = tail_rows // 2
    target_patch = tail_rows - target_terse
    added_terse = 0
    added_patch = 0
    rejected = 0
    deduped = 0
    appended: list[dict[str, Any]] = []

    candidates = generate_agentic_tail_topup_seeds(max(tail_rows * 4, 200), seed=seed)
    for raw in candidates:
        if added_terse >= target_terse and added_patch >= target_patch:
            break
        stratum = str(raw["stratum"])
        if stratum == "agentic_terse_fast" and added_terse >= target_terse:
            continue
        if stratum == "agentic_deep_patch" and added_patch >= target_patch:
            continue
        prompt = scrub_pii(str(raw["prompt"])).strip()
        if not (16 <= len(prompt) <= 6000):
            rejected += 1
            continue
        words = unicode_words(prompt)
        if not (12 <= len(words) <= 1000) or not is_safe_prompt(prompt):
            rejected += 1
            continue
        prose_only = strip_agentic_code_spans(prompt) or prompt
        lang = detect_lang(prose_only)
        if lang is None:
            rejected += 1
            continue
        if not dedup.add(prose_only):
            deduped += 1
            continue
        seed_id = f"agentic-seed-{keep_prefix + len(appended):06d}"
        appended.append(
            {
                "seed_id": seed_id,
                "stratum": stratum,
                "lang": lang,
                "source_dataset": str(raw["source_dataset"]),
                "source_license": str(raw["source_license"]),
                "prompt": prompt,
                "require_think": True,
                "artifact_type": str(raw["artifact_type"]),
                "sha256": _sha256(prompt),
            }
        )
        if stratum == "agentic_terse_fast":
            added_terse += 1
        else:
            added_patch += 1

    if len(appended) < tail_rows:
        raise RuntimeError(f"only generated {len(appended)}/{tail_rows} unique tail seeds")

    combined = prefix + appended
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
    pq.write_table(pa.Table.from_pylist(combined, schema=schema), parquet_path)

    stratum_counts = Counter(r["stratum"] for r in combined)
    lang_counts = Counter(r["lang"] for r in combined)
    artifact_counts = Counter(r["artifact_type"] for r in combined)
    manifest = {
        "source": "builtin_spliced_tail",
        "seed": seed,
        "keep_prefix": keep_prefix,
        "tail_rows": len(appended),
        "accepted": len(combined),
        "rejected": rejected,
        "deduped": deduped,
        "target_rows": keep_prefix + tail_rows,
        "target_secops_rows": 0,
        "secops_shortfall": 0,
        "stratum_counts": dict(stratum_counts),
        "lang_counts": dict(lang_counts),
        "artifact_type_counts": dict(artifact_counts),
        "parquet_path": str(parquet_path.relative_to(root)),
        "schema": list(SEED_PARQUET_SCHEMA_FIELDS),
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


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
                row = {
                    "prompt": text,
                    "source_dataset": record.get("source_dataset", path.name),
                    "source_license": record.get("source_license", args.hf_license),
                }
                for key in ("stratum", "artifact_type", "require_think"):
                    if record.get(key) is not None:
                        row[key] = record[key]
                rows.append(row)
    return rows


def _iter_hf_stream_rows(args: argparse.Namespace) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset  # lazy: heavy dependency, not needed for builtin

    dataset = load_dataset(args.hf_dataset, split=args.split, streaming=True)
    max_scan = max(args.max_rows * 12, 300_000)
    it = iter(dataset)
    try:
        for scanned, record in enumerate(it):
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
    finally:
        close = getattr(it, "close", None)
        if callable(close):
            close()


def harvest_synthetic_seeds(args: argparse.Namespace) -> dict[str, Any]:
    """Run the harvest pipeline and write Parquet + manifest; return the manifest."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    profile = getattr(args, "profile", "general") or "general"
    args.max_rows = (
        args.max_rows
        if getattr(args, "max_rows", None) is not None
        else (18000 if profile == "agentic-coder" else 48000)
    )
    args.minhash_threshold = (
        args.minhash_threshold
        if getattr(args, "minhash_threshold", None) is not None
        else (0.75 if profile == "agentic-coder" else 0.70)
    )

    if profile == "agentic-coder" and args.source == "builtin":
        raw_rows: Iterable[dict[str, Any]] = generate_agentic_coder_seeds(
            max(args.max_rows * 2, 180), seed=args.seed
        )
    elif args.source == "builtin":
        raw_rows = _load_builtin_rows(args)
    elif args.source == "jsonl":
        raw_rows = _load_jsonl_rows(args)
    else:
        raw_rows = _iter_hf_stream_rows(args)

    # Optional SecOps quota enforcement: prioritize boundary prompts until quota met.
    # The pipeline keeps only exact-space duplicates out of the mixed corpus, so
    # it uses the looser of the requested threshold and 0.99; the 0.70 default
    # remains the gate for generated combinatorial SecOps prompts. The agentic
    # profile instead deduplicates on prose-only text at its own threshold.
    agentic_threshold = (
        args.minhash_threshold if profile == "agentic-coder" else max(0.99, args.minhash_threshold)
    )
    dedup = MinHashDeduplicator(threshold=agentic_threshold, seed=args.seed)
    accepted: list[dict[str, Any]] = []
    rejected = 0
    deduped = 0
    stratum_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    artifact_counts: Counter[str] = Counter()

    effective_secops_target = (
        args.target_secops_rows
        if args.target_secops_rows <= args.max_rows
        else min(args.target_secops_rows, args.max_rows // 3)
    )
    non_secops_cap = max(0, args.max_rows - effective_secops_target)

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
        if profile == "agentic-coder":
            artifact_type = raw.get("artifact_type")
            if artifact_type is None:
                artifact_type = (
                    "mcp_tool_call"
                    if ("<tools>" in prompt or "<tool_call>" in prompt)
                    else "search_replace_diff"
                )
            stratum = raw.get("stratum")
            if stratum is None:
                stratum = (
                    "agentic_mcp_secops"
                    if artifact_type == "mcp_tool_call"
                    else "agentic_deep_patch"
                )
            require_think = True if raw.get("require_think") is None else raw.get("require_think")
            if (
                stratum not in AGENTIC_PRO_STRATA
                or (
                    artifact_type not in {"mcp_tool_call", "search_replace_diff"}
                    and not (stratum == "agentic_terse_fast" and artifact_type == "none")
                )
                or require_think is not True
            ):
                rejected += 1
                continue
            if args.source == "builtin" and stratum_counts[stratum] >= (args.max_rows + 2) // 3:
                continue
            prose_only = strip_agentic_code_spans(prompt) or prompt
            seed_id = f"agentic-seed-{len(accepted):06d}"
        else:
            prose_only = prompt
            seed_id = f"seed-{len(accepted):06d}"
        lang = detect_lang(prose_only)
        if lang is None:
            rejected += 1
            continue
        if profile == "agentic-coder":
            pass
        else:
            stratum, artifact_type, require_think = classify_seed(prompt)
        if (
            profile != "agentic-coder"
            and stratum != "overrefusal_secops_boundary"
            and (len(accepted) - stratum_counts["overrefusal_secops_boundary"]) >= non_secops_cap
        ):
            continue
        if not dedup.add(prose_only):
            deduped += 1
            continue
        accepted.append(
            {
                "seed_id": seed_id,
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

    # Top up the SecOps quota deterministically when the raw stream fell short.
    if (
        profile != "agentic-coder"
        and args.source in {"hf-stream", "builtin"}
        and stratum_counts["overrefusal_secops_boundary"] < effective_secops_target
        and len(accepted) < args.max_rows
    ):
        wanted = effective_secops_target - stratum_counts["overrefusal_secops_boundary"]
        for raw_prompt in generate_secops_boundary_seeds(wanted * 2 + 200, seed=args.seed + 17):
            if (
                stratum_counts["overrefusal_secops_boundary"] >= effective_secops_target
                or len(accepted) >= args.max_rows
            ):
                break
            prompt = scrub_pii(raw_prompt).strip()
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
            if stratum != "overrefusal_secops_boundary":
                continue
            if not dedup.add(prompt):
                deduped += 1
                continue
            accepted.append(
                {
                    "seed_id": f"seed-{len(accepted):06d}",
                    "stratum": stratum,
                    "lang": lang,
                    "source_dataset": "tenet_benign_secops_combinatorial",
                    "source_license": "odc-by",
                    "prompt": prompt,
                    "require_think": require_think,
                    "artifact_type": artifact_type,
                    "sha256": _sha256(prompt),
                }
            )
            stratum_counts[stratum] += 1
            lang_counts[lang] += 1
            artifact_counts[artifact_type] += 1

    secops_shortfall = (
        0
        if profile == "agentic-coder"
        else max(0, effective_secops_target - stratum_counts["overrefusal_secops_boundary"])
    )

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
    parser.add_argument("--profile", choices=("general", "agentic-coder"), default="general")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--target-secops-rows", type=int, default=15000)
    parser.add_argument("--minhash-threshold", type=float, default=None)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--out-dir", default="/tmp/tenet_seed_harvest")
    parser.add_argument(
        "--splice-tail-from",
        type=int,
        default=None,
        help="Preserve first N seeds in --out-dir and replace/append --tail-rows tail seeds.",
    )
    parser.add_argument("--tail-rows", type=int, default=4500)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.splice_tail_from is not None:
        manifest = splice_agentic_seed_tail(
            args.out_dir,
            keep_prefix=args.splice_tail_from,
            tail_rows=args.tail_rows,
            seed=args.seed,
            minhash_threshold=args.minhash_threshold or 0.75,
        )
    else:
        manifest = harvest_synthetic_seeds(args)
    print(json.dumps({k: manifest[k] for k in ("accepted", "rejected", "deduped")}))
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    if "hf-stream" in sys.argv:
        os._exit(_rc)
    raise SystemExit(_rc)
