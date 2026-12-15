"""Zero-LLM TypeScript/JavaScript sink triage for `tenet audit` (stdlib only)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .scanner import SKIP_DIR_NAMES, SinkCandidate, _is_low_priority_path

TS_EXTENSIONS: tuple[str, ...] = (".ts", ".tsx", ".js", ".mjs", ".cjs")
_SKIP_DIRS = SKIP_DIR_NAMES | {".next", "coverage", "out"}
_TEST_DIRS = {"__tests__", "test", "tests"}
_CLI_FILES = {"cli.ts", "cli.js"}
_HTTP_VERBS = {"GET", "POST", "PUT", "DELETE", "PATCH"}
_JS_KEYWORDS = {
    "catch",
    "do",
    "else",
    "for",
    "function",
    "if",
    "return",
    "switch",
    "try",
    "typeof",
    "while",
    "with",
}
_IO_NAMES = (
    "readFile",
    "readFileSync",
    "writeFile",
    "writeFileSync",
    "createReadStream",
    "createWriteStream",
    "unlink",
    "unlinkSync",
    "rm",
    "rmSync",
    "stat",
    "statSync",
    "readdir",
    "readdirSync",
)
_IO_CALL_RE = re.compile(r"\b(?:" + "|".join(_IO_NAMES) + r")\s*\(")
_PATH_GUARD_RE = re.compile(
    r"\.startsWith\(|path\.relative\(|resolveUnder|isSubpath|assertWithin|safeJoin"
)
_SSRF_GUARD_RE = re.compile(
    r"allowedHosts|allowlist|isPrivate|169\.254\.169\.254|127\.0\.0\.1|"
    r"\.hostname\s*===|ALLOWED_"
)
_SQL_CALL_RE = re.compile(
    r"(?:\.(?:query|execute|raw)\s*\(|\$(?:queryRawUnsafe|executeRawUnsafe)\s*\()"
)
_SSRF_CALL_RE = re.compile(
    r"\b(?:fetch|axios|undici\.request|axios\.get|axios\.post|axios\.request)\s*\("
)
_MCP_HTTP_RE = re.compile(
    r"modelcontextprotocol|from\s+[\"']express[\"']|require\([\"']express[\"']\)"
    r"|\bfastify\b|\bkoa\b"
)
_BLOCK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\("), "function"),
    (
        re.compile(
            r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=\n]+)?=\s*"
            r"(?:async\s*)?(?:function\s*)?\("
        ),
        "arrow",
    ),
    (
        re.compile(
            r"\b([A-Za-z_$][\w$]*)\.(tool|registerTool|resource|registerResource)"
            r"\s*\(\s*[\"'`]([^\"'`]+)[\"'`]"
        ),
        "tool",
    ),
    (re.compile(r"\bsetRequestHandler\s*\(\s*([A-Za-z_$][\w$]*)\s*,"), "handler"),
    (
        re.compile(r"\b(app|router|fastify|server)\.(get|post|put|delete|patch|use)\s*\("),
        "route",
    ),
    (
        re.compile(
            r"^[ \t]*(?:public\s+|private\s+|protected\s+|static\s+|async\s+)*"
            r"([A-Za-z_$][\w$]*)\s*\([^()\n]*\)\s*(?::\s*[^{;\n]+)?\{",
            re.MULTILINE,
        ),
        "method",
    ),
]


def _is_test_ts(rel_path: Path) -> bool:
    if any(part in _TEST_DIRS for part in rel_path.parts[:-1]):
        return True
    return any(sfx in rel_path.name for sfx in (".test.", ".spec."))


def iter_ts_source_files(
    target: Path, *, exclude_tests: bool = True, max_files: int = 500
) -> list[tuple[Path, str]]:
    """Return `(abs_path, rel_posix_path)` pairs for TS/JS files under `target`."""
    resolved = target.resolve()
    if resolved.is_file():
        if resolved.name.endswith(".d.ts") or not resolved.name.lower().endswith(TS_EXTENSIONS):
            raise ValueError(f"Target file must be a TS/JS source file, got: {target}")
        return [(resolved, resolved.name)]
    if not resolved.is_dir():
        raise FileNotFoundError(f"Target path does not exist: {target}")

    ranked: list[tuple[int, str, Path]] = []
    for p in resolved.rglob("*"):
        if not p.is_file():
            continue
        name = p.name.lower()
        if not name.endswith(TS_EXTENSIONS) or name.endswith(".d.ts") or name.endswith(".min.js"):
            continue
        rel = p.relative_to(resolved)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        if exclude_tests and _is_test_ts(rel):
            continue
        ranked.append((1 if _is_low_priority_path(rel) else 0, rel.as_posix(), p))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [(p, rel_posix) for _, rel_posix, p in ranked[: max(0, int(max_files))]]


def _match_brace(text: str, open_idx: int) -> int | None:
    depth = 0
    quote: str | None = None
    i = open_idx
    while i < len(text):
        ch = text[i]
        if quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "'\"`":
            quote = ch
        elif ch == "/" and i + 1 < len(text) and text[i + 1] == "/":
            j = text.find("\n", i)
            i = len(text) if j < 0 else j
            continue
        elif ch == "/" and i + 1 < len(text) and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            i = len(text) if j < 0 else j + 2
            continue
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _read_call_args(text: str, open_idx: int) -> str:
    depth = 0
    quote: str | None = None
    i = open_idx
    while i < len(text):
        ch = text[i]
        if quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "'\"`":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i]
        i += 1
    return ""


def _split_top_args(raw: str) -> list[str]:
    args: list[str] = []
    depth = 0
    quote: str | None = None
    cur: list[str] = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if quote is not None:
            cur.append(ch)
            if ch == "\\" and i + 1 < len(raw):
                cur.append(raw[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "'\"`":
            quote = ch
            cur.append(ch)
        elif ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    if cur:
        args.append("".join(cur).strip())
    return [a for a in args if a]


def _is_literal(arg: str) -> bool:
    a = arg.strip()
    if not a:
        return False
    if a[0] in "'\"`":
        if a[0] == "`" and "${" in a:
            return False
        return len(a) > 1 and a[-1] == a[0]
    return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", a))


def _resolve_local_var(body: str, expr: str) -> str:
    e = expr.strip()
    if re.fullmatch(r"[A-Za-z_$][\w$]*", e):
        m = re.search(rf"\b(?:const|let|var)\s+{re.escape(e)}\s*=\s*([^;\n]+)", body)
        if m:
            return m.group(1).strip()
    return e


def _dynamic_expr(body: str, expr: str) -> bool:
    e = _resolve_local_var(body, expr)
    for prefix in ("path.join(", "path.resolve(", "join(", "resolve("):
        if prefix in e:
            idx = e.index(prefix) + len(prefix) - 1
            inner = _read_call_args(e, idx)
            args = _split_top_args(inner)
            return bool(args) and any(
                not _is_literal(_resolve_local_var(body, a)) for a in args[1:]
            )
    return not _is_literal(e)


def _concat_dynamic(expr: str) -> bool:
    e = expr.strip()
    if "`" in e and "${" in e:
        return True
    if "+" in e:
        return bool(re.search(r"[\"'`]", e))
    return False


def _first_call_arg(body: str, match: re.Match[str]) -> str:
    args = _split_top_args(_read_call_args(body, match.end() - 1))
    return args[0] if args else ""


def _path_hit(body: str) -> int | None:
    if _PATH_GUARD_RE.search(body):
        return None
    for m in _IO_CALL_RE.finditer(body):
        if _dynamic_expr(body, _first_call_arg(body, m)):
            return m.start()
    return None


def _cmd_hit(body: str) -> int | None:
    for m in re.finditer(r"\b(?:exec|execSync)\s*\(", body):
        if _concat_dynamic(_first_call_arg(body, m)):
            return m.start()
    for m in re.finditer(r"\b(?:spawn|spawnSync)\s*\(", body):
        if re.search(r"shell\s*:\s*true", _read_call_args(body, m.end() - 1)):
            return m.start()
    return None


def _sql_hit(body: str) -> int | None:
    for m in _SQL_CALL_RE.finditer(body):
        if _concat_dynamic(_first_call_arg(body, m)):
            return m.start()
    return None


def _ssrf_hit(body: str) -> int | None:
    if _SSRF_GUARD_RE.search(body):
        return None
    for m in _SSRF_CALL_RE.finditer(body):
        if not _is_literal(_first_call_arg(body, m)):
            return m.start()
    return None


_SCHEME_DENYLIST_RE = re.compile(
    r"\.protocol\s*!==?\s*[\"'`](?:javascript|data|vbscript):", re.IGNORECASE
)
_SCHEME_ALLOWLIST_RE = re.compile(
    r"\.protocol\s*===?\s*[\"'`]https?:[\"'`]"
    r"|\[\s*[\"'`]https?:[\"'`]\s*,\s*[\"'`]https?:[\"'`]\s*\]",
    re.IGNORECASE,
)


def _scheme_denylist_hit(body: str) -> int | None:
    if _SCHEME_ALLOWLIST_RE.search(body):
        return None
    m = _SCHEME_DENYLIST_RE.search(body)
    return m.start() if m else None


def _detect(body: str, start_line: int) -> list[tuple[str, str, str, str, int]]:
    hits = (
        ("CWE-22", "path_traversal", "high", "File I/O with attacker-controlled path", _path_hit),
        ("CWE-78", "command_injection", "high", "Shell exec with dynamic command", _cmd_hit),
        ("CWE-89", "sql_injection", "high", "SQL query built via interpolation", _sql_hit),
        ("CWE-918", "ssrf_url_validation", "medium", "Outbound request to dynamic URL", _ssrf_hit),
        (
            "CWE-939",
            "oauth_scheme_denylist_bypass",
            "high",
            "URL protocol denylist allows file: or custom OS URI schemes",
            _scheme_denylist_hit,
        ),
    )
    found: list[tuple[str, str, str, str, int]] = []
    for cwe_id, family, conf, summary, fn in hits:
        off = fn(body)
        if off is not None:
            found.append((cwe_id, family, conf, summary, start_line + body.count("\n", 0, off)))
    return found


def _block_name(m: re.Match[str], kind: str) -> str:
    if kind == "tool":
        return m.group(3)
    if kind == "handler":
        return f"setRequestHandler:{m.group(1)}"
    if kind == "route":
        return f"{m.group(1)}.{m.group(2)}"
    return m.group(1)


def _extract_blocks(text: str) -> list[tuple[int, int, str, str, str, str]]:
    blocks: list[tuple[int, int, str, str, str, str]] = []
    seen: set[tuple[int, int]] = set()
    for rx, kind in _BLOCK_PATTERNS:
        for m in rx.finditer(text):
            name = _block_name(m, kind)
            if not name or name in _JS_KEYWORDS:
                continue
            if kind in {"tool", "handler", "route"}:
                paren = text.find("(", m.start())
                if paren < 0:
                    continue
                call_inner = _read_call_args(text, paren)
                if not call_inner:
                    continue
                cb_match = re.search(
                    r"(?:=>\s*\{|\bfunction\b[^{]*\{)",
                    call_inner,
                )
                if cb_match is None:
                    continue
                brace = paren + 1 + cb_match.end() - 1
            else:
                brace = text.find("{", m.end())
                if brace < 0 or text.count("\n", m.end(), brace) > 6:
                    continue
            close = _match_brace(text, brace)
            if close is None:
                continue
            start_line = text.count("\n", 0, m.start()) + 1
            end_line = text.count("\n", 0, close) + 1
            if (start_line, end_line) in seen:
                continue
            seen.add((start_line, end_line))
            entrypoint = kind in {"tool", "handler", "route"} or name in _HTTP_VERBS
            exposure = "entrypoint" if entrypoint else "service"
            full_snippet = text[m.start() : close + 1][:1200]
            blocks.append(
                (start_line, end_line, name, exposure, text[brace : close + 1], full_snippet)
            )
    return blocks


def _extract_ts_repo_precedent(
    blocks: list[tuple[int, int, str, str, str, str]], cwe_id: str
) -> str:
    """Return first already-guarded block snippet as precedent, or empty string."""
    guards: dict[str, list[tuple[str, ...]]] = {
        "CWE-22": [("path.resolve", ".startsWith(")],
        "CWE-78": [("execFile", "["), ("spawn(", "[")],
        "CWE-89": [("$1",), ("?",)],
        "CWE-918": [("new URL(", "hostname"), ("new URL(", "allow")],
    }
    specs = guards.get(cwe_id)
    if specs is None:
        return ""
    for _start, _end, _name, _exposure, _body, snippet in blocks:
        if cwe_id == "CWE-89" and ("${" in snippet or _SQL_CALL_RE.search(snippet) is None):
            continue
        if any(all(token in snippet for token in spec) for spec in specs):
            return snippet[:600]
    return ""


def _is_cli_file(rel_path: str, text: str) -> bool:
    p = Path(rel_path)
    if _is_low_priority_path(p) or p.name in _CLI_FILES:
        return True
    cli_hint = bool(re.search(r"commander|yargs|process\.argv", text))
    return cli_hint and not _MCP_HTTP_RE.search(text)


def _ts_producer_trust(
    rel_path: str,
    text: str,
    blocks: list[tuple[int, int, str, str, str, str]],
    name: str,
    exposure: str,
    body: str,
) -> str:
    if exposure == "entrypoint":
        return "untrusted_external"
    entrypoint_bodies = [b[4] for b in blocks if b[3] == "entrypoint"]
    call_re = re.compile(rf"(?<![A-Za-z0-9_$]){re.escape(name)}\s*\(")
    if any(call_re.search(eb) for eb in entrypoint_bodies):
        return "untrusted_external"
    boundary_re = re.compile(
        r"registerTool|setRequestHandler|\b(?:server|app|router|fastify)\.(?:tool|get|post|put|delete|patch|use)\b|"
        r"\b(?:Request|Response|callbackURL|authorization_endpoint|issuer|WebSocket|Agent)\b|"
        r"\b(?:req|res|ctx)\b"
    )
    server_re = re.compile(
        r"modelcontextprotocol|registerTool|setRequestHandler|server\.tool|"
        r"from\s+[\"']express[\"']|require\([\"']express[\"']\)|\bfastify\b|\bkoa\b|"
        r"\b(?:createServer|http\.Server|WebSocketServer)\b"
    )
    if boundary_re.search(text) or boundary_re.search(body) or server_re.search(text):
        return "untrusted_external"
    if exposure == "cli":
        return "trusted_local_or_sdk"
    fallback_re = re.compile(r"(?:mountPath|mount_path|workdir)\s*(?:\?\?|\|\|)|process\.env\.")
    if fallback_re.search(body) and not server_re.search(text):
        return "trusted_local_or_sdk"
    return "unknown"


def _ts_call_re(name: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9_$]){re.escape(name)}\s*\(")


def scan_typescript_sinks(
    target: str | Path,
    *,
    exclude_tests: bool = True,
    max_files: int = 500,
    sniper_only: bool = False,
) -> list[SinkCandidate]:
    """Scan a TS/JS file or repository directory for candidate security sinks."""
    target_path = Path(target)
    sniper_directory = sniper_only and not target_path.resolve().is_file()
    candidates: list[SinkCandidate] = []
    for abs_path, rel_path in iter_ts_source_files(
        target_path, exclude_tests=exclude_tests, max_files=max_files
    ):
        try:
            text = abs_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        cli_file = _is_cli_file(rel_path, text)
        blocks = _extract_blocks(text)
        for start, end, name, exposure, body, full_snippet in blocks:
            if exposure != "entrypoint":
                exposure = "cli" if cli_file else "service"
            producer_trust = _ts_producer_trust(rel_path, text, blocks, name, exposure, body)
            if sniper_directory and (exposure == "cli" or producer_trust == "trusted_local_or_sdk"):
                continue
            for cwe_id, family, conf, summary, sink_line in _detect(body, start):
                precedent = _extract_ts_repo_precedent(blocks, cwe_id)
                digest = hashlib.sha256(
                    f"{rel_path}:{name}:{cwe_id}:{sink_line}".encode()
                ).hexdigest()[:10]
                candidates.append(
                    SinkCandidate(
                        candidate_id=f"sink_{digest}",
                        rel_path=rel_path,
                        function_name=name,
                        start_line=start,
                        end_line=end,
                        vuln_family=family,
                        cwe_id=cwe_id,
                        confidence=conf,
                        summary=summary,
                        sink_line=sink_line,
                        entrypoint_snippet=full_snippet,
                        repo_precedent_snippet=precedent,
                        exposure=exposure,
                        producer_trust=producer_trust,
                    )
                )
    conf_rank = {"high": 0, "medium": 1, "low": 2}
    exposure_rank = {"entrypoint": 0, "service": 1, "cli": 2}
    candidates.sort(
        key=lambda c: (
            1 if _is_low_priority_path(Path(c.rel_path)) else 0,
            exposure_rank.get(c.exposure, 9),
            conf_rank.get(c.confidence, 9),
            c.rel_path,
            c.start_line,
        )
    )
    return candidates
