"""Gen-2 multi-language audit context graph (diff, callers, siblings, wire surface)."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import tomllib
import urllib.request
from pathlib import Path

LANG_BY_EXT = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "typescript",
    ".jsx": "typescript",
    ".go": "go",
    ".cs": "csharp",
    ".rs": "rust",
    ".sol": "solidity",
}
MANIFEST_NAMES = (
    "pyproject.toml",
    "package.json",
    "go.mod",
    "Cargo.toml",
    "foundry.toml",
    "hardhat.config.ts",
    "hardhat.config.js",
)
_SKIP_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    "__pycache__",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "target",
}
_TEST_DIRS = {"tests", "test", "__tests__", "spec", "specs"}
_KEYWORDS = {
    "if",
    "for",
    "return",
    "self",
    "this",
    "async",
    "public",
    "private",
    "protected",
    "internal",
    "class",
    "def",
    "function",
    "const",
    "let",
    "var",
    "import",
    "from",
    "true",
    "false",
    "none",
    "null",
    "nil",
    "else",
    "elif",
    "while",
    "try",
    "except",
    "catch",
    "finally",
    "new",
    "await",
    "static",
    "void",
    "int",
    "string",
    "bool",
    "struct",
    "interface",
    "type",
    "enum",
    "export",
    "default",
    "package",
    "using",
    "namespace",
    "match",
    "impl",
    "pub",
    "fn",
    "go",
    "defer",
    "range",
    "select",
    "pass",
    "break",
    "continue",
    "raise",
    "throw",
    "with",
    "as",
    "in",
    "is",
    "not",
    "and",
    "or",
    "lambda",
    "yield",
    "super",
    "end",
    "then",
    "do",
    "switch",
}
_DECL_RE = re.compile(
    r"(?m)^\s*(?:async\s+)?(?:def|class)\s+(?P<py>[A-Za-z_]\w*)"
    r"|(?:^|\n)\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|interface|type)\s+(?P<ts>[A-Za-z_]\w*)"
    r"|\bfunc\s+(?:\([^)]+\)\s+)?(?P<go>[A-Za-z_]\w*)|\btype\s+(?P<go_t>[A-Za-z_]\w*)\s+struct"
    r"|\b(?:public|private|protected|internal)\s+[^{\n]*?\b(?P<cs>[A-Za-z_]\w*)\s*\("
    r"|\brecord\s+(?P<cs_r>[A-Za-z_]\w*)|\b(?:pub\s+)?(?:async\s+)?fn\s+(?P<rs>[A-Za-z_]\w*)"
    r"|\bstruct\s+(?P<rs_s>[A-Za-z_]\w*)|\b(?:contract|function|modifier)\s+(?P<sol>[A-Za-z_]\w*)"
)
_WIRE_ENTRYPOINT_RE = re.compile(
    r"@(?:app|router)\.(?:get|post|put|delete|patch|websocket)\b"
    r"|@?(?:app|router)\.(?:get|post|put|delete|use)\s*\(|\bserver\.(?:tool|registerTool)\s*\(|@mcp\.tool\b"
    r"|\bhttp\.HandleFunc\s*\(|\bmux\.Handle(?:Func)?\s*\(|\[(?:HttpGet|HttpPost|HttpPut|HttpDelete|Route)\b"
    r"|\.Map(?:Get|Post|Put|Delete)\s*\(|#\[(?:get|post|put|delete)\(|Router::new\(\)\.route\s*\("
    r"|\bfunction\s+\w+\s*\([^)]*\)[^{;]*\b(?:external|public)\b"
)
_WIRE_DTO_RE = re.compile(
    r"\bclass\s+(\w+)\s*\([^)]*(?:BaseModel|TypedDict|Schema)|@dataclass|\binterface\s+(\w*(?:Request|Input|Params|Dto|Payload|Args)\w*)"
    r"|z\.object\s*\(|\btype\s+(\w+)\s+struct\b|\b(?:record|class)\s+(\w*(?:Request|Dto|Command|Input)\w*)|#\[derive\([^\]]*Deserialize[^\]]*\)\]|\bstruct\s+(\w+)\s*\{"
)
_IDENT_RE, _DIFF_GIT_RE = (
    re.compile(r"[A-Za-z_]\w*"),
    re.compile(r"^diff --git a/(.+?) b/(.+)$", re.MULTILINE),
)


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _lang(path: Path | str) -> str | None:
    return LANG_BY_EXT.get(Path(path).suffix.lower())


def _is_test_path(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1].lower()
    return (
        bool(set(rel.lower().split("/")) & _TEST_DIRS)
        or name.startswith("test_")
        or any(t in name for t in ("_test.", ".test.", ".spec."))
    )


def _walk_sources(root: Path) -> list[Path]:
    if not root.exists():
        return []
    if root.is_file():
        return [root] if _lang(root) else []
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        out.extend(Path(dirpath) / name for name in sorted(filenames) if _lang(name))
    return out


def load_audit_playbook(playbook_path: Path | str) -> dict:
    path = Path(playbook_path)
    text = path.read_text(encoding="utf-8")
    data = tomllib.loads(text) if path.suffix.lower() == ".toml" else json.loads(text)
    if not isinstance(data, dict):
        data = {}
    return {
        "name": str(data.get("name") or path.stem),
        "invariants": list(data.get("invariants") or []),
        "rules": list(data.get("rules") or []),
        "out_of_scope": list(data.get("out_of_scope") or []),
        "extra_sinks": list(data.get("extra_sinks") or []),
        "web3_mode": bool(data.get("web3_mode", False)),
    }


def probe_umbrella_companions() -> dict[str, bool]:
    out: dict[str, bool] = {}
    for name in ("ereme_box", "edere_eval", "retem", "meter_scan"):
        try:
            out[name] = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError, ModuleNotFoundError):
            out[name] = False
    return out


def verify_with_umbrella(
    repo_dir: Path,
    *,
    patch_path: Path | None = None,
    test_argv: list[str] | None = None,
    bundle_dir: Path | None = None,
    offline_net: bool = True,
) -> dict:
    result: dict = {"available": probe_umbrella_companions()}
    if patch_path is not None and test_argv is not None:
        try:
            from ereme_box.cli import diff_test_patch  # type: ignore

            result["diff_test"] = diff_test_patch(
                Path(repo_dir), Path(patch_path), list(test_argv), offline_net=offline_net
            )
        except ImportError as exc:
            result["diff_test_unavailable"] = str(exc)
    if bundle_dir is not None:
        try:
            from edere_eval.cli import verify_bounty_bundle  # type: ignore

            result["gate"] = verify_bounty_bundle(Path(bundle_dir))
        except ImportError as exc:
            result["gate_unavailable"] = str(exc)
    return result


def _touched_from_diff(diff_text: str) -> list[str]:
    seen: list[str] = []
    for m in _DIFF_GIT_RE.finditer(diff_text or ""):
        path = m.group(2).strip()
        if path and path not in seen:
            seen.append(path)
    return seen


def resolve_pr_diff(
    repo_dir: Path,
    pr_spec: str,
    *,
    github_repo: str | None = None,
    github_token: str | None = None,
    github_api_url: str = "https://api.github.com",
) -> tuple[str, list[str], str]:
    spec = str(pr_spec).strip()
    numeric = spec.lstrip("#")
    if numeric.isdigit():
        ref = f"refs/pull/{numeric}/head"
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "diff", "HEAD..." + ref],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout, _touched_from_diff(proc.stdout), ref
        if github_repo:
            url = f"{github_api_url.rstrip('/')}/repos/{github_repo}/pulls/{numeric}"
            headers = {"Accept": "application/vnd.github.v3.diff"}
            if github_token:
                headers["Authorization"] = f"Bearer {github_token}"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    text = resp.read().decode("utf-8", errors="replace")
                return text, _touched_from_diff(text), f"github:{github_repo}#{numeric}"
            except Exception:
                return "", [], ref
        return "", [], ref
    argv = (
        ["git", "-C", str(repo_dir), "diff", spec]
        if ".." in spec
        else ["git", "-C", str(repo_dir), "show", "--format=", "-U3", spec]
    )
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "git diff failed").strip()
        raise ValueError(f"git diff failed: {msg[:300]}")
    return proc.stdout, _touched_from_diff(proc.stdout), spec


def _extract_decl_symbols(text: str) -> list[str]:
    out: list[str] = []
    for m in _DECL_RE.finditer(text or ""):
        for val in m.groupdict().values():
            if val and val not in out:
                out.append(val)
    return out


def _dto_scan(rel: str, text: str, lang: str) -> list[dict]:
    found: list[dict] = []
    seen: set[tuple[int, str]] = set()

    def add(line_no: int, name: str) -> None:
        if name and (line_no, name) not in seen:
            seen.add((line_no, name))
            found.append({"file": rel, "line": line_no, "name": name, "language": lang})

    def line_of(pos: int) -> int:
        return text[:pos].count("\n") + 1

    if lang == "python":
        for pat in (
            r"\bclass\s+(\w+)\s*\([^)]*(?:BaseModel|TypedDict|Schema)",
            r"@dataclass(?:\([^)]*\))?\s*(?:\n\s*)*class\s+(\w+)",
        ):
            for m in re.finditer(pat, text):
                add(line_of(m.start()), m.group(1))
    elif lang == "typescript":
        for pat in (
            r"\binterface\s+(\w*(?:Request|Input|Params|Dto|Payload|Args)\w*)",
            r"(?:(?:export\s+)?(?:const|let|var)\s+(\w+)\s*[:=]\s*)?z\.object\s*\(",
        ):
            for m in re.finditer(pat, text):
                add(line_of(m.start()), m.group(1) or "z.object")
    elif lang == "go":
        lines = text.splitlines()
        for i, line in enumerate(lines):
            m = re.search(r"\btype\s+(\w+)\s+struct\b", line)
            if m and (
                "`json:" in "\n".join(lines[i : i + 8])
                or re.search(r"(Dto|Request|Params)", m.group(1))
            ):
                add(i + 1, m.group(1))
    elif lang == "csharp":
        for m in re.finditer(
            r"\b(?:public\s+)?(?:sealed\s+)?(?:record|class)\s+(\w*(?:Request|Dto|Command|Input)\w*)",
            text,
        ):
            add(line_of(m.start()), m.group(1))
    elif lang == "rust":
        for m in re.finditer(r"#\[derive\([^\]]*Deserialize[^\]]*\)\]", text):
            mm = re.search(r"\b(?:struct|enum)\s+(\w+)", text[m.end() : m.end() + 400])
            if mm:
                add(line_of(m.start()), mm.group(1))
    elif lang == "solidity":
        for m in re.finditer(r"\bstruct\s+(\w+)\s*\{", text):
            add(line_of(m.start()), m.group(1))
    return found


def build_audit_context_graph(
    repo_dir: Path,
    *,
    diff_base: str | None = None,
    pr_spec: str | None = None,
    focus_files: list[str] | None = None,
    playbook_path: Path | str | None = None,
    github_repo: str | None = None,
    github_token: str | None = None,
    github_api_url: str = "https://api.github.com",
) -> dict:
    root = Path(repo_dir).resolve()
    focus = list(focus_files or [])
    if root.is_file():
        focus = [root.name]
        root = root.parent
    diff_text, resolved_ref, touched = "", None, []
    if pr_spec:
        try:
            diff_text, touched, resolved_ref = resolve_pr_diff(
                root,
                str(pr_spec),
                github_repo=github_repo,
                github_token=github_token,
                github_api_url=github_api_url,
            )
        except (ValueError, OSError):
            diff_text, touched, resolved_ref = "", [], str(pr_spec)
    elif diff_base:
        resolved_ref = str(diff_base)
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), "diff", "-U3", str(diff_base)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                diff_text, touched = proc.stdout, _touched_from_diff(proc.stdout)
        except OSError:
            diff_text = ""
    elif focus:
        touched, resolved_ref = [Path(f).as_posix().lstrip("./") for f in focus], "focus"
    else:
        resolved_ref = "worktree"
        touched = [_rel(p, root) for p in _walk_sources(root) if not _is_test_path(_rel(p, root))][
            :40
        ]
    touched = [t for t in touched if t and ((root / t).is_file() or t in focus)]
    src_rel = {_rel(p, root): p for p in _walk_sources(root)}
    languages = sorted({_lang(t) for t in touched if _lang(t)})
    changed: list[str] = []
    for line in diff_text.splitlines():
        if not line.startswith(("+++", "---")) and line.startswith(("+", "-")):
            for ident in _IDENT_RE.findall(line[1:]):
                if len(ident) >= 3 and ident.lower() not in _KEYWORDS and ident not in changed:
                    changed.append(ident)
    defs: dict[str, set[str]] = {}
    texts: dict[str, str] = {}
    for rel in touched:
        try:
            text = src_rel.get(rel, root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for sym in _extract_decl_symbols(text):
            defs.setdefault(sym, set()).add(rel)
            if sym not in changed:
                changed.append(sym)
    changed = [s for s in changed if len(s) >= 3 and s.lower() not in _KEYWORDS][:30]
    callers: list[dict] = []
    scanned_callers: list[str] = []
    if changed and src_rel:
        for rel, p in src_rel.items():
            try:
                texts[rel] = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
        for sym in changed:
            pat = re.compile(r"\b" + re.escape(sym) + r"\b")
            hits = 0
            for rel in sorted(texts):
                if rel in defs.get(sym, set()):
                    continue
                for idx, line in enumerate(texts[rel].splitlines(), start=1):
                    if pat.search(line):
                        callers.append(
                            {"symbol": sym, "file": rel, "line": idx, "snippet": line.strip()[:160]}
                        )
                        if rel not in scanned_callers:
                            scanned_callers.append(rel)
                        hits += 1
                        break
                if hits >= 4 or len(callers) >= 40:
                    break
            if len(callers) >= 40:
                break
    touched_set = set(touched)
    parents = {Path(t).parent.as_posix() for t in touched}
    siblings = sorted(
        rel for rel in src_rel if rel not in touched_set and Path(rel).parent.as_posix() in parents
    )
    stems = {Path(t).stem.lower() for t in touched}
    sibling_tests: list[str] = []
    for rel in sorted(src_rel):
        if rel in touched_set:
            continue
        name = rel.lower().rsplit("/", 1)[-1]
        if (
            rel.lower().endswith(".t.sol")
            and any(st in name for st in stems)
            or ("test" in name or "spec" in name)
            and any(st and st in name for st in stems)
        ):
            sibling_tests.append(rel)
        if len(sibling_tests) >= 20:
            break
    manifests: list[str] = []
    for t in touched:
        cur = (root / t).parent
        while True:
            for cand in [cur / n for n in MANIFEST_NAMES] + sorted(cur.glob("*.csproj")):
                if cand.is_file():
                    rel = _rel(cand, root)
                    if rel not in manifests:
                        manifests.append(rel)
            if cur == root or root not in cur.parents:
                break
            cur = cur.parent
    manifests.sort()
    wire_entrypoints: list[dict] = []
    wire_dtos: list[dict] = []
    scan_targets: list[str] = []
    for rel in touched + scanned_callers:
        if rel not in scan_targets and (rel in src_rel or (root / rel).is_file()):
            scan_targets.append(rel)
    for rel in scan_targets:
        lang = _lang(rel)
        if not lang:
            continue
        try:
            text = src_rel.get(rel, root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for idx, line in enumerate(text.splitlines(), start=1):
            if _WIRE_ENTRYPOINT_RE.search(line):
                wire_entrypoints.append({"file": rel, "line": idx, "signature": line.strip()[:200]})
        wire_dtos.extend(_dto_scan(rel, text, lang))
    playbook = load_audit_playbook(playbook_path) if playbook_path else None
    return {
        "schema": "tenet.audit_graph.v2",
        "resolved_ref": resolved_ref,
        "languages": languages,
        "touched_files": touched,
        "changed_symbols": changed,
        "callers": callers,
        "siblings": siblings,
        "sibling_tests": sibling_tests,
        "manifests": manifests,
        "wire_entrypoints": wire_entrypoints,
        "wire_dtos": wire_dtos,
        "playbook": playbook,
        "umbrella_companions": probe_umbrella_companions(),
    }


DEFAULT_STAGE_A_XFAMILY_MODELS: tuple[str, str, str] = (
    "openrouter/deepseek/deepseek-v4.1-flash-1214",
    "openrouter/deepseek/deepseek-v4-pro-0813",
    "openrouter/z-ai/glm-5.3",
)
DEFAULT_STAGE_B_BUDGET_MODEL = "openrouter/deepseek/deepseek-v4.1-flash-1214"
DEFAULT_STAGE_B_ESCALATION_MODEL = "openrouter/deepseek/deepseek-v4-pro-0813"
STRATIFIED72_ZENODO_DOI = "10.5281/zenodo.25465508"


def recommend_stage_ab_cascade(attempt: int = 1, *, failure_kind: str = "") -> dict[str, object]:
    """Recommend Stage-A x-family models and a Stage-B model from Stratified-72 calibration."""
    att = max(1, int(attempt))
    fk = failure_kind.strip().lower()
    if att >= 3 or "semantic" in fk or "assert" in fk:
        chosen_model = DEFAULT_STAGE_B_ESCALATION_MODEL
    else:
        chosen_model = DEFAULT_STAGE_B_BUDGET_MODEL
    return {
        "stage_a_models": list(DEFAULT_STAGE_A_XFAMILY_MODELS),
        "stage_b_attempt": att,
        "stage_b_model": chosen_model,
        "escalated": chosen_model == DEFAULT_STAGE_B_ESCALATION_MODEL,
        "failure_kind": failure_kind,
        "benchmark_doi": STRATIFIED72_ZENODO_DOI,
    }
