"""Zero-LLM Python AST vulnerability sink triage for `tenet audit`."""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".github",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tenet-audit",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "site-packages",
        "venv",
    }
)

_LOW_PRIORITY_DIR_NAMES: frozenset[str] = frozenset(
    {
        "alembic",
        "bench",
        "benchmark",
        "benchmarks",
        "ci",
        "demo",
        "demos",
        "deploy",
        "deployment",
        "dev",
        "docs",
        "eval",
        "evals",
        "example",
        "examples",
        "fixture",
        "fixtures",
        "migrations",
        "scripts",
        "smoke",
        "tools",
    }
)
_SAFE_PATH_HELPERS: frozenset[str] = frozenset(
    {"resolve_under", "assert_within", "safe_join", "refuse_symlinks"}
)

_SQL_EXEC_METHODS: frozenset[str] = frozenset(
    {"execute", "executemany", "executescript", "raw", "read_sql", "read_sql_query"}
)
_CALLER_PARAM_HINTS: tuple[str, ...] = ("caller", "current_user", "actor", "auth", "user", "ctx")
_ID_PARAM_HINTS: tuple[str, ...] = ("_id", "id", "_key", "key", "_ref", "slug")
_AUTHZ_ATTR_HINTS: frozenset[str] = frozenset(
    {
        "account_id",
        "author_id",
        "creator_id",
        "is_admin",
        "member_ids",
        "org_id",
        "owner_id",
        "permissions",
        "tenant_id",
        "user_id",
        "workspace_id",
    }
)


@dataclass(frozen=True)
class SinkCandidate:
    """High-signal AST vulnerability sink candidate inside a Python file."""

    candidate_id: str
    rel_path: str
    function_name: str
    start_line: int
    end_line: int
    vuln_family: str
    cwe_id: str
    confidence: str
    summary: str
    sink_line: int
    entrypoint_snippet: str = ""
    repo_precedent_snippet: str = ""
    exposure: str = "service"
    producer_trust: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_test_path(rel_path: Path) -> bool:
    parts = rel_path.parts
    if any(
        p in {"test", "tests", "testing"} or p.endswith("-tests") or p.endswith("_tests")
        for p in parts[:-1]
    ):
        return True
    name = rel_path.name
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def _is_low_priority_path(rel_path: Path) -> bool:
    return any(
        part.startswith(".") or part.lower() in _LOW_PRIORITY_DIR_NAMES
        for part in rel_path.parts[:-1]
    )


def iter_python_source_files(
    target: Path,
    *,
    exclude_tests: bool = True,
    max_files: int = 500,
) -> list[tuple[Path, str]]:
    """Return `(abs_path, rel_posix_path)` pairs for Python files under `target`."""
    resolved = target.resolve()
    if resolved.is_file():
        if resolved.suffix != ".py":
            raise ValueError(f"Target file must be a .py file, got: {target}")
        return [(resolved, resolved.name)]
    if not resolved.is_dir():
        raise FileNotFoundError(f"Target path does not exist: {target}")

    ranked: list[tuple[int, str, Path]] = []
    for p in resolved.rglob("*.py"):
        rel = p.relative_to(resolved)
        if any(part in SKIP_DIR_NAMES for part in rel.parts):
            continue
        if exclude_tests and _is_test_path(rel):
            continue
        rel_posix = rel.as_posix()
        ranked.append((1 if _is_low_priority_path(rel) else 0, rel_posix, p))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [(p, rel_posix) for _, rel_posix, p in ranked[: max(0, int(max_files))]]


def _is_str_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _is_qmark_placeholder_expr(node: ast.AST, safe_placeholder_vars: set[str]) -> bool:
    """Return True for safe SQLite/SQL placeholder expansions like `','.join('?' * len(ids))`."""
    if isinstance(node, ast.Name):
        return node.id in safe_placeholder_vars or node.id.isupper()
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and _is_str_constant(node.func.value)
        and set(str(node.func.value.value)).issubset({",", " "})
        and len(node.args) == 1
    ):
        arg = node.args[0]
        # `','.join('?' * n)`
        if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Mult):
            for side in (arg.left, arg.right):
                if _is_str_constant(side) and set(str(side.value)).issubset({"?", ",", " "}):
                    return True
        # `', '.join('?' for _ in items)` or `', '.join(['?'] * n)`
        if (
            isinstance(arg, (ast.GeneratorExp, ast.ListComp))
            and _is_str_constant(arg.elt)
            and set(str(arg.elt.value)).issubset({"?", "$", ",", " "})
        ):
            return True
    return False


def _is_safe_parameterized_sql_call(call_node: ast.Call, safe_placeholder_vars: set[str]) -> bool:
    """Return True when dynamic SQL only interpolates `?` placeholders + constants with binds."""
    if len(call_node.args) < 2:
        return False
    query_arg = call_node.args[0]
    if isinstance(query_arg, ast.JoinedStr):
        return all(
            not isinstance(v, ast.FormattedValue)
            or _is_qmark_placeholder_expr(v.value, safe_placeholder_vars)
            for v in query_arg.values
        )
    return isinstance(query_arg, ast.Name) and query_arg.id in safe_placeholder_vars


def _expr_is_dynamic_string(node: ast.AST, tainted_str_vars: set[str]) -> bool:
    if isinstance(node, ast.JoinedStr):
        return any(
            isinstance(v, ast.FormattedValue)
            and not (isinstance(v.value, ast.Name) and v.value.id.isupper())
            for v in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    ):
        return True
    return isinstance(node, ast.Name) and node.id in tainted_str_vars


def _attr_chain(node: ast.AST) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


_NUMERIC_CALL_LEAVES: frozenset[str] = frozenset(
    {
        "int",
        "float",
        "len",
        "sum",
        "max",
        "min",
        "abs",
        "round",
        "norm",
        "amax",
        "amin",
        "mean",
        "std",
        "clamp",
        "clamp_min",
        "clamp_max",
        "sqrt",
        "exp",
        "log",
        "log2",
        "log10",
        "ceil",
        "floor",
    }
)
_NUMERIC_TYPE_NAMES: frozenset[str] = frozenset({"int", "float", "complex", "Tensor"})
_NUMERIC_ATTR_LEAVES: frozenset[str] = frozenset({"st_size", "nbytes", "numel", "ndim"})


def _is_numeric_expr(node: ast.AST, numeric_vars: set[str]) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float, complex))
    if isinstance(node, ast.Name):
        return node.id in numeric_vars
    if isinstance(node, ast.Attribute):
        return node.attr in _NUMERIC_ATTR_LEAVES
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return True
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Sub, ast.FloorDiv, ast.Pow, ast.MatMult)):
            return True
        if isinstance(node.op, (ast.Add, ast.Mult, ast.Div, ast.Mod)):
            return _is_numeric_expr(node.left, numeric_vars) or _is_numeric_expr(
                node.right, numeric_vars
            )
    if isinstance(node, ast.IfExp):
        return _is_numeric_expr(node.body, numeric_vars) or _is_numeric_expr(
            node.orelse, numeric_vars
        )
    if isinstance(node, ast.Call):
        chain = _attr_chain(node.func)
        leaf = chain.rsplit(".", 1)[-1]
        if leaf in _NUMERIC_CALL_LEAVES or chain.startswith(("math.", "torch.", "np.", "numpy.")):
            return True
    return False


_TOOL_DECORATOR_LEAVES: frozenset[str] = frozenset(
    {
        "tool",
        "resource",
        "prompt",
        "get",
        "post",
        "put",
        "delete",
        "patch",
        "route",
        "api_route",
        "websocket",
        "endpoint",
        "rpc",
        "webhook",
    }
)

_CLI_MODULE_IMPORTS: frozenset[str] = frozenset({"argparse", "typer", "click"})
_CLI_FILE_NAMES: frozenset[str] = frozenset({"cli.py", "__main__.py"})
_PATH_INPUT_HINTS: tuple[str, ...] = (
    "file",
    "filename",
    "path",
    "rel",
    "sheet",
    "name",
    "uri",
    "url",
    "key",
    "slug",
    "doc",
    "asset",
    "template",
    "target_file",
    "block",
    "item",
    "req",
    "payload",
    "data",
    "args",
    "params",
)


def _function_guard_cwes(fn_node: ast.AST) -> set[str]:
    guards: set[str] = set()
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            leaf = chain.rsplit(".", 1)[-1]
            if (
                leaf == "is_relative_to"
                or chain == "os.path.commonpath"
                or leaf in _SAFE_PATH_HELPERS
            ):
                guards.add("CWE-22")
            if leaf in _SQL_EXEC_METHODS and len(node.args) >= 2:
                guards.add("CWE-89")
            if leaf == "ip_address" or leaf in {"is_global", "is_private", "is_loopback"}:
                guards.add("CWE-918")
            if leaf == "Depends":
                guards.add("CWE-639")
        elif isinstance(node, ast.Compare):
            attrs = {sub.attr for sub in ast.walk(node) if isinstance(sub, ast.Attribute)}
            if attrs & _AUTHZ_ATTR_HINTS:
                guards.add("CWE-639")
    return guards


def _guarded_snippet(source: str, fn_node: ast.AST) -> str:
    seg = ast.get_source_segment(source, fn_node) or ""
    return "\n".join(seg.splitlines()[:8]).strip()[:320].rstrip()


def _decorator_leaf(dec: ast.expr) -> str:
    expr = dec.func if isinstance(dec, ast.Call) else dec
    return _attr_chain(expr).rsplit(".", 1)[-1]


def _has_network_decorator(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(_decorator_leaf(d) in _TOOL_DECORATOR_LEAVES for d in fn_node.decorator_list)


def _function_call_names(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(fn_node):
        if not isinstance(sub, ast.Call):
            continue
        fn = sub.func
        if isinstance(fn, ast.Name):
            names.add(fn.id)
        elif isinstance(fn, ast.Attribute):
            names.add(fn.attr)
    return names


def _entrypoint_called_names(tree: ast.AST) -> set[str]:
    called: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if _has_network_decorator(node):
            called |= _function_call_names(node)
    return called


def _classify_exposure(
    rel_path: str,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    entrypoint_called: set[str],
    module_imports: set[str],
) -> str:
    if _has_network_decorator(fn_node) or fn_node.name in entrypoint_called:
        return "entrypoint"
    path = Path(rel_path)
    if (
        _is_low_priority_path(path)
        or path.name in _CLI_FILE_NAMES
        or path.name.endswith("_cli.py")
        or bool(module_imports & _CLI_MODULE_IMPORTS)
    ):
        return "cli"
    return "service"


def _python_entrypoint_seed(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if _has_network_decorator(fn_node):
        return True
    parts: list[str] = [a.arg for a in fn_node.args.args]
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Name):
            parts.append(node.id)
        elif isinstance(node, ast.Attribute):
            parts.append(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            parts.append(node.value)
        elif isinstance(node, ast.arg) and node.annotation is not None:
            parts.append(ast.unparse(node.annotation))
    text = " ".join(parts).lower()
    tokens = (
        "request",
        "websocket",
        "calltoolrequest",
        "mcp",
        "webhook",
        "oauth",
        "well_known",
        "rpc",
        "p2p",
        "tx",
        "block",
    )
    return any(re.search(rf"(?<![a-z0-9]){t}(?![a-z0-9])", text) for t in tokens)


def classify_python_producer_trust(
    rel_path: str,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    call_graph: dict[str, set[str]],
    entrypoint_names: set[str],
    module_imports: set[str],
) -> str:
    if fn_node.name in entrypoint_names:
        return "untrusted_external"
    path = Path(rel_path)
    if (
        _is_low_priority_path(path)
        or path.name in _CLI_FILE_NAMES
        or path.name.endswith("_cli.py")
        or bool(module_imports & _CLI_MODULE_IMPORTS)
    ):
        return "trusted_local_or_sdk"
    server_imports = {"fastapi", "flask", "starlette", "aiohttp", "mcp", "tornado", "django"}
    if module_imports & server_imports:
        return "unknown"
    path_params = {
        "mount_path",
        "workdir",
        "base_dir",
        "root_dir",
        "cache_dir",
        "config_path",
        "env_file_path",
    }
    args = fn_node.args
    positional = args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    default_map = {
        a.arg: d for a, d in zip(positional, defaults, strict=True) if a.arg not in {"self", "cls"}
    }
    for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        default_map[a.arg] = d
    relevant = [name for name in default_map if name.lower() in path_params]
    if not relevant:
        return "unknown"
    env_ok = {name: False for name in relevant}
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Assign):
            val_text = ast.unparse(node.value)
            if "environ" in val_text or "getenv" in val_text or val_text.startswith("self._config"):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id in env_ok:
                        env_ok[t.id] = True
    for name in relevant:
        default = default_map.get(name)
        if not (isinstance(default, ast.Constant) and default.value is None) and not env_ok[name]:
            return "unknown"
    return "trusted_local_or_sdk"


def _sniper_keeps_candidate(
    cand: SinkCandidate,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    if cand.exposure == "cli" or cand.producer_trust == "trusted_local_or_sdk":
        return False
    if cand.cwe_id == "CWE-22" and cand.exposure != "entrypoint":
        params = [a.arg.lower() for a in fn_node.args.args if a.arg not in {"self", "cls"}]
        if not any(hint in param for param in params for hint in _PATH_INPUT_HINTS):
            return False
    return True


def _source_line(lines: list[str], lineno: int | None) -> str:
    if lineno and 0 < lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def _entrypoint_snippet(source: str, tree: ast.AST, function_name: str) -> str:
    lines = source.splitlines()
    callers: list[tuple[int, ast.AST, int]] = []
    for node in ast.walk(tree):
        if (
            not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            or node.name == function_name
        ):
            continue
        call_line = None
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            fn = sub.func
            if (isinstance(fn, ast.Name) and fn.id == function_name) or (
                isinstance(fn, ast.Attribute) and fn.attr == function_name
            ):
                call_line = getattr(sub, "lineno", None)
                break
        if call_line is None:
            continue
        tool_decorated = any(
            _decorator_leaf(d) in _TOOL_DECORATOR_LEAVES for d in node.decorator_list
        )
        callers.append((0 if tool_decorated else 1, node, call_line))
    if not callers:
        return ""
    callers.sort(key=lambda item: (item[0], item[1].lineno))
    _, caller, call_line = callers[0]
    picked: list[tuple[int, str]] = []
    for dec in caller.decorator_list[:3]:
        picked.append(
            (getattr(dec, "lineno", 0) or 0, _source_line(lines, getattr(dec, "lineno", None)))
        )
    picked.append((caller.lineno, _source_line(lines, caller.lineno)))
    picked.append((call_line, _source_line(lines, call_line)))
    ordered: list[str] = []
    seen: set[int] = set()
    for ln, text in sorted(picked):
        if ln in seen or not text:
            continue
        seen.add(ln)
        ordered.append(text)
    return "\n".join(ordered[:12])[:400].rstrip()


def _make_candidate(
    rel_path: str,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    vuln_family: str,
    cwe_id: str,
    confidence: str,
    summary: str,
    sink_line: int,
) -> SinkCandidate:
    end_ln = int(getattr(fn_node, "end_lineno", fn_node.lineno) or fn_node.lineno)
    digest = hashlib.sha256(f"{rel_path}:{fn_node.name}:{cwe_id}".encode()).hexdigest()[:10]
    return SinkCandidate(
        candidate_id=f"sink_{digest}",
        rel_path=rel_path,
        function_name=fn_node.name,
        start_line=int(fn_node.lineno),
        end_line=end_ln,
        vuln_family=vuln_family,
        cwe_id=cwe_id,
        confidence=confidence,
        summary=summary,
        sink_line=int(sink_line),
    )


def _pagination_window_hit_line(fn_node: ast.AST) -> int | None:
    """Return the line of a fail-open `hasPreviousPage` read without cursor pagination."""
    accesses_previous_page = False
    accesses_cursor = False
    hit_line: int | None = None
    fails_closed = False
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "hasPreviousPage" in node.value:
                accesses_previous_page = True
                if hit_line is None:
                    hit_line = getattr(node, "lineno", None)
            if "startCursor" in node.value:
                accesses_cursor = True
        if (
            isinstance(node, ast.Return)
            and isinstance(node.value, ast.Constant)
            and node.value.value is True
        ):
            fails_closed = True
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            if isinstance(value, ast.Constant) and value.value is True:
                fails_closed = True
    if not accesses_previous_page or accesses_cursor or fails_closed:
        return None
    return hit_line


def _scan_function_node(
    rel_path: str,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_imports: set[str],
) -> list[SinkCandidate]:
    found: list[SinkCandidate] = []
    param_names = [a.arg for a in fn_node.args.args if a.arg not in {"self", "cls"}]

    # Track local variables assigned from dynamic f-strings / % / + / .format or numeric math
    dynamic_str_vars: set[str] = set()
    safe_placeholder_vars: set[str] = set()
    numeric_vars: set[str] = {
        a.arg
        for a in fn_node.args.args
        if isinstance(a.annotation, ast.Name) and a.annotation.id in _NUMERIC_TYPE_NAMES
    }
    has_path_join = False
    path_join_line = fn_node.lineno
    has_file_io = False
    file_io_line = fn_node.lineno
    has_path_resolve = False
    has_is_relative_to = False
    has_urlparse_or_http = False
    url_sink_line = fn_node.lineno
    has_ip_guard = "ipaddress" in module_imports
    has_store_lookup = False
    store_lookup_line = fn_node.lineno
    has_authz_comparison = False

    for node in ast.walk(fn_node):
        if isinstance(node, ast.Assign):
            if _is_numeric_expr(node.value, numeric_vars):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        numeric_vars.add(tgt.id)
            if _is_qmark_placeholder_expr(node.value, safe_placeholder_vars) or (
                isinstance(node.value, ast.JoinedStr)
                and all(
                    not isinstance(v, ast.FormattedValue)
                    or _is_qmark_placeholder_expr(v.value, safe_placeholder_vars)
                    for v in node.value.values
                )
            ):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        safe_placeholder_vars.add(tgt.id)
            elif _expr_is_dynamic_string(node.value, dynamic_str_vars):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        dynamic_str_vars.add(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if (
                isinstance(node.annotation, ast.Name) and node.annotation.id in _NUMERIC_TYPE_NAMES
            ) or (node.value is not None and _is_numeric_expr(node.value, numeric_vars)):
                numeric_vars.add(node.target.id)
            if node.value is not None:
                if _is_qmark_placeholder_expr(node.value, safe_placeholder_vars):
                    safe_placeholder_vars.add(node.target.id)
                elif _expr_is_dynamic_string(node.value, dynamic_str_vars):
                    dynamic_str_vars.add(node.target.id)

    for node in ast.walk(fn_node):
        # 1. CWE-89 SQL Injection
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            method = node.func.attr
            if (
                method in _SQL_EXEC_METHODS
                and node.args
                and _expr_is_dynamic_string(node.args[0], dynamic_str_vars)
                and not _is_safe_parameterized_sql_call(node, safe_placeholder_vars)
            ):
                found.append(
                    _make_candidate(
                        rel_path,
                        fn_node,
                        "sql_injection",
                        "CWE-89",
                        "high",
                        f"Dynamic string interpolation passed to `{method}()` without bind params.",
                        getattr(node, "lineno", fn_node.lineno),
                    )
                )

        # 2. CWE-22 Path Traversal (ignore constant literal RHS like `root / "config.json"`
        # and arithmetic divisions like `alpha / rank` or `total_bytes / 1024**3`)
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and not _is_str_constant(node.right)
            and not _is_numeric_expr(node.left, numeric_vars)
            and not _is_numeric_expr(node.right, numeric_vars)
        ):
            has_path_join = True
            path_join_line = getattr(node, "lineno", path_join_line)
        if isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            method_attr = node.func.attr if isinstance(node.func, ast.Attribute) else ""
            func_leaf = chain.rsplit(".", 1)[-1]
            if chain in {"os.path.join", "posixpath.join"} and any(
                not _is_str_constant(arg) for arg in node.args[1:]
            ):
                has_path_join = True
                path_join_line = getattr(node, "lineno", path_join_line)
            if func_leaf in _SAFE_PATH_HELPERS:
                has_path_resolve = True
                has_is_relative_to = True
            if method_attr == "resolve" or chain in {"os.path.realpath", "os.path.abspath"}:
                has_path_resolve = True
            if method_attr == "is_relative_to" or chain == "os.path.commonpath":
                has_is_relative_to = True
            if chain in {"open", "FileResponse"} or method_attr in {
                "read_text",
                "read_bytes",
                "write_text",
                "write_bytes",
                "open",
            }:
                has_file_io = True
                file_io_line = getattr(node, "lineno", file_io_line)

            # 3. CWE-918 SSRF / URL Validation tracking
            if chain in {
                "urlparse",
                "urllib.parse.urlparse",
                "urlsplit",
                "urllib.parse.urlsplit",
                "urllib.request.urlopen",
                "urlopen",
                "requests.get",
                "requests.post",
                "requests.request",
                "httpx.get",
                "httpx.post",
            }:
                has_urlparse_or_http = True
                url_sink_line = getattr(node, "lineno", url_sink_line)
            if "ip_address" in chain or chain.endswith(
                (".is_global", ".is_private", ".is_loopback", ".is_link_local")
            ):
                has_ip_guard = True

            # 4. CWE-78 / CWE-502 Unsafe Exec or Deserialization
            if chain in {"subprocess.run", "subprocess.Popen", "subprocess.call"}:
                for kw in node.keywords:
                    if (
                        kw.arg == "shell"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    ):
                        found.append(
                            _make_candidate(
                                rel_path,
                                fn_node,
                                "unsafe_exec_or_deserialization",
                                "CWE-78",
                                "high",
                                f"`{chain}(..., shell=True)` invoked inside `{fn_node.name}`.",
                                getattr(node, "lineno", fn_node.lineno),
                            )
                        )
            if chain in {"pickle.loads", "pickle.load", "marshal.loads"}:
                found.append(
                    _make_candidate(
                        rel_path,
                        fn_node,
                        "unsafe_exec_or_deserialization",
                        "CWE-502",
                        "high",
                        f"Untrusted binary deserialization via `{chain}()`.",
                        getattr(node, "lineno", fn_node.lineno),
                    )
                )
            if chain == "yaml.load" and not any(kw.arg == "Loader" for kw in node.keywords):
                found.append(
                    _make_candidate(
                        rel_path,
                        fn_node,
                        "unsafe_exec_or_deserialization",
                        "CWE-502",
                        "high",
                        "`yaml.load()` called without explicit `SafeLoader`.",
                        getattr(node, "lineno", fn_node.lineno),
                    )
                )

        # 5. CWE-639 Broken Auth / IDOR tracking
        if isinstance(node, ast.Subscript):
            has_store_lookup = True
            store_lookup_line = getattr(node, "lineno", store_lookup_line)
        if isinstance(node, ast.Compare):
            comp_attrs = {sub.attr for sub in ast.walk(node) if isinstance(sub, ast.Attribute)}
            if comp_attrs & _AUTHZ_ATTR_HINTS:
                has_authz_comparison = True

    if (
        param_names
        and has_path_join
        and has_file_io
        and not (has_path_resolve and has_is_relative_to)
    ):
        found.append(
            _make_candidate(
                rel_path,
                fn_node,
                "path_traversal",
                "CWE-22",
                "high",
                f"Path join + file I/O in `{fn_node.name}` lacks `.resolve()` + "
                "`is_relative_to()`.",
                file_io_line or path_join_line,
            )
        )

    if param_names and has_urlparse_or_http and not has_ip_guard:
        found.append(
            _make_candidate(
                rel_path,
                fn_node,
                "ssrf_url_validation",
                "CWE-918",
                "medium",
                f"URL parsing/request in `{fn_node.name}` lacks `ipaddress` "
                "private/loopback guard.",
                url_sink_line,
            )
        )

    has_caller_arg = any(any(h in p.lower() for h in _CALLER_PARAM_HINTS) for p in param_names)
    has_id_arg = any(any(p.lower().endswith(h) for h in _ID_PARAM_HINTS) for p in param_names)
    if has_caller_arg and has_id_arg and has_store_lookup and not has_authz_comparison:
        found.append(
            _make_candidate(
                rel_path,
                fn_node,
                "broken_auth_idor",
                "CWE-639",
                "medium",
                f"`{fn_node.name}` accepts caller context + record ID without "
                "object/org ownership check.",
                store_lookup_line,
            )
        )

    pagination_line = _pagination_window_hit_line(fn_node)
    if pagination_line is not None:
        found.append(
            _make_candidate(
                rel_path,
                fn_node,
                "pagination_window_eviction",
                "CWE-636",
                "medium",
                f"Unpaginated `hasPreviousPage` window in `{fn_node.name}` logs without "
                "failing closed or cursor pagination.",
                pagination_line,
            )
        )

    # Deduplicate by CWE within the same function
    deduped: dict[str, SinkCandidate] = {}
    for cand in found:
        if cand.cwe_id not in deduped:
            deduped[cand.cwe_id] = cand
    return list(deduped.values())


def scan_python_sinks(
    target: str | Path,
    *,
    exclude_tests: bool = True,
    max_files: int = 500,
    sniper_only: bool = False,
) -> list[SinkCandidate]:
    """Scan a Python file or repository directory for candidate security sinks."""
    target_path = Path(target)
    sniper_directory = sniper_only and not target_path.resolve().is_file()
    files = iter_python_source_files(target_path, exclude_tests=exclude_tests, max_files=max_files)
    parsed: list[tuple[str, str, ast.AST]] = []
    for abs_path, rel_path in files:
        try:
            source = abs_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel_path)
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
        parsed.append((rel_path, source, tree))

    precedents: dict[str, str] = {}
    for rel_path, source, tree in parsed:
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for cwe_id in _function_guard_cwes(node):
                if cwe_id in precedents:
                    continue
                snippet = _guarded_snippet(source, node)
                if snippet:
                    precedents[cwe_id] = f"# {rel_path}\n{snippet}"

    call_graph: dict[str, set[str]] = {}
    entrypoint_names: set[str] = set()
    for _rel_path, _source, tree in parsed:
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            call_graph.setdefault(node.name, set()).update(_function_call_names(node))
            if _python_entrypoint_seed(node):
                entrypoint_names.add(node.name)
    frontier = list(entrypoint_names)
    while frontier:
        current = frontier.pop()
        for callee in call_graph.get(current, ()):
            if callee not in entrypoint_names:
                entrypoint_names.add(callee)
                frontier.append(callee)
    candidates: list[SinkCandidate] = []
    for rel_path, source, tree in parsed:
        module_imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    module_imports.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                module_imports.add(node.module.split(".", 1)[0])

        entrypoint_called = _entrypoint_called_names(tree)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            exposure = _classify_exposure(rel_path, node, entrypoint_called, module_imports)
            producer_trust = classify_python_producer_trust(
                rel_path, node, call_graph, entrypoint_names, module_imports
            )
            for cand in _scan_function_node(rel_path, node, module_imports):
                enriched = replace(
                    cand,
                    entrypoint_snippet=_entrypoint_snippet(source, tree, cand.function_name),
                    repo_precedent_snippet=precedents.get(cand.cwe_id, ""),
                    exposure=exposure,
                    producer_trust=producer_trust,
                )
                if sniper_directory and not _sniper_keeps_candidate(enriched, node):
                    continue
                candidates.append(enriched)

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


def scan_repository_sinks(
    target: str | Path,
    *,
    exclude_tests: bool = True,
    max_files: int = 500,
    sniper_only: bool = False,
) -> list[SinkCandidate]:
    """Scan Python and TypeScript/JavaScript sources under `target` for sinks."""
    from .ts_scanner import TS_EXTENSIONS, scan_typescript_sinks

    target_path = Path(target)
    if target_path.resolve().is_file():
        name = target_path.name.lower()
        if name.endswith(".py"):
            return scan_python_sinks(
                target_path,
                exclude_tests=exclude_tests,
                max_files=max_files,
                sniper_only=sniper_only,
            )
        if name.endswith(".d.ts") or not name.endswith(TS_EXTENSIONS):
            raise ValueError(f"Unsupported file type for sink scanning: {target}")
        return scan_typescript_sinks(
            target_path,
            exclude_tests=exclude_tests,
            max_files=max_files,
            sniper_only=sniper_only,
        )

    merged = scan_python_sinks(
        target_path, exclude_tests=exclude_tests, max_files=max_files, sniper_only=sniper_only
    ) + scan_typescript_sinks(
        target_path, exclude_tests=exclude_tests, max_files=max_files, sniper_only=sniper_only
    )
    conf_rank = {"high": 0, "medium": 1, "low": 2}
    exposure_rank = {"entrypoint": 0, "service": 1, "cli": 2}
    merged.sort(
        key=lambda c: (
            1 if _is_low_priority_path(Path(c.rel_path)) else 0,
            exposure_rank.get(c.exposure, 9),
            conf_rank.get(c.confidence, 9),
            c.rel_path,
            c.start_line,
        )
    )
    return merged
