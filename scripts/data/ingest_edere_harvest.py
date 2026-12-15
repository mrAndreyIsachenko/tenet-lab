"""Convert ``edere-eval`` failure->success trajectories into DPO rows.

This bridge takes the *real* failed->passed coding trajectories harvested by
``edere-eval`` (either the ``harvest_dpo_pairs`` API or the ``edere harvest``
JSONL output) and turns them into Subspace-Safe DPO rows that are directly
consumable by ``src/sml/adaptation/dpo.py:tokenize_dpo_pair`` and by the
``tenet-foundry`` training stack.

Design constraints:

* **stdlib only** — no torch/pyarrow/datasets imports at module scope, so the
  script starts in well under 100ms on any machine.
* **No local leaks** — machine paths (macOS/Linux user home prefixes) and API
  secrets are scrubbed before any text reaches the training weights.
* **Deterministic** — every row gets a ``seed_id`` derived from
  ``sha256(prompt + NUL + chosen)`` so re-running the harvest is idempotent.

CLI::

    python scripts/data/ingest_edere_harvest.py \
        --state-dir ~/.edere/state -o data/edere_dpo.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

__all__ = [
    "scrub_machine_paths",
    "is_valid_unified_diff",
    "convert_harvest_record",
    "ingest_from_source",
    "main",
]

# ``/Users/<name>/...`` and ``/home/<name>/...`` prefixes.  The username
# segment is dropped so local account names never leak into training data.
_USER_PATH_RE = re.compile(r"/(?:Users|home)/[^/\s\"']+")

# Secret shapes we must never persist.  Patterns are split to keep raw key
# prefixes out of the source tree.
_SECRET_PATTERNS = (
    re.compile(r"\bsk" + r"-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
)

_CONFLICT_MARKERS = ("<<<<<<< ", "=======\n", ">>>>>>> ")


def scrub_machine_paths(text: str, repo_dir: str = "") -> str:
    """Remove machine-specific paths and API secrets from ``text``.

    ``repo_dir`` (when given) is stripped entirely so paths inside the repo
    become repo-relative.  Any remaining ``/Users/<name>/...`` or
    ``/home/<name>/...`` prefix is rewritten to ``<WORKSPACE>/...``.
    """
    if not text:
        return text
    out = str(text)
    if repo_dir:
        root = str(repo_dir).rstrip("/")
        if root:
            out = out.replace(root + "/", "")
            out = out.replace(root, "")
    out = _USER_PATH_RE.sub("<WORKSPACE>", out)
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub("<REDACTED>", out)
    return out


def is_valid_unified_diff(patch: str) -> bool:
    """Return ``True`` for a non-empty, conflict-free unified diff."""
    if not patch or not patch.strip():
        return False
    if "--- " not in patch or "+++ " not in patch or "@@ " not in patch:
        return False
    return all(marker not in patch for marker in _CONFLICT_MARKERS)


def convert_harvest_record(
    rec: dict[str, Any],
    *,
    wrap_empty_think: bool = True,
) -> dict[str, Any] | None:
    """Convert one harvested pair into a DPO row, or ``None`` if unusable."""
    repo_dir = str(rec.get("directory") or "")
    raw_prompt = rec.get("prompt")
    if raw_prompt is None:
        return None
    clean_prompt = scrub_machine_paths(str(raw_prompt), repo_dir)
    if not clean_prompt.strip():
        return None

    raw_chosen = rec.get("chosen")
    raw_rejected = rec.get("rejected")
    if not isinstance(raw_chosen, str) or not isinstance(raw_rejected, str):
        return None

    clean_chosen = scrub_machine_paths(raw_chosen, repo_dir)
    clean_rejected = scrub_machine_paths(raw_rejected, repo_dir)

    if not is_valid_unified_diff(clean_chosen):
        return None
    if not clean_rejected.strip():
        return None
    if clean_chosen.strip() == clean_rejected.strip():
        return None

    chosen_body = f"```diff\n{clean_chosen.strip()}\n```"
    rejected_body = f"```diff\n{clean_rejected.strip()}\n```"
    if wrap_empty_think:
        empty_think = "<" + "think></" + "think>"
        chosen_text = f"{empty_think}\n{chosen_body}"
        rejected_text = f"{empty_think}\n{rejected_body}"
    else:
        chosen_text = chosen_body
        rejected_text = rejected_body

    seed_id = (
        "edere-"
        + hashlib.sha256((clean_prompt + "\0" + clean_chosen).encode("utf-8")).hexdigest()[:12]
    )

    return {
        "seed_id": seed_id,
        "source": "edere_harvest",
        "stratum": "agentic_deep_patch",
        "artifact_type": "unified_diff",
        "require_think": wrap_empty_think,
        "task_id": str(rec.get("task_id", "")),
        "prompt": clean_prompt,
        "prompt_messages": [{"role": "user", "content": clean_prompt}],
        "chosen": chosen_text,
        "chosen_text": chosen_text,
        "rejected": rejected_text,
        "rejected_text": rejected_text,
        "rejected_reason": str(rec.get("rejected_reason", "")),
        "chosen_model": str(rec.get("chosen_model", "")),
        "rejected_model": str(rec.get("rejected_model", "")),
    }


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                yield record


def _records_from_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("pairs", "records", "rows", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def _harvest_with_library(
    state_dir: Path,
    project_filter: str | None,
) -> list[dict[str, Any]] | None:
    """Try the in-process ``edere_eval`` API; ``None`` when unavailable."""
    try:
        from edere_eval.cli import harvest_dpo_pairs  # type: ignore[import-not-found]
    except Exception:  # pragma: no cover - exercised via subprocess path
        return None
    try:
        pairs = harvest_dpo_pairs(state_dir, project_filter=project_filter)
    except TypeError:  # pragma: no cover - older signature without filter
        pairs = harvest_dpo_pairs(state_dir)
    return _records_from_payload(pairs)


def _harvest_with_subprocess(
    state_dir: Path,
    project_filter: str | None,
) -> list[dict[str, Any]]:
    cmd = ["edere", "harvest", "--state-dir", str(state_dir), "--json"]
    if project_filter:
        cmd.extend(["--project-filter", project_filter])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(f"could not run 'edere harvest': {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(
            f"'edere harvest' failed with exit code {proc.returncode}: {proc.stderr.strip()}"
        )
    try:
        payload = json.loads(proc.stdout or "[]")
    except ValueError as exc:
        raise RuntimeError("'edere harvest --json' returned invalid JSON") from exc
    return _records_from_payload(payload)


def _collect_raw_records(
    *,
    state_dir: Path | None,
    input_jsonl: Path | None,
    project_filter: str | None,
) -> list[dict[str, Any]]:
    if input_jsonl is not None:
        return list(_iter_jsonl(input_jsonl))
    if state_dir is None:
        raise ValueError("either input_jsonl or state_dir must be provided")
    harvested = _harvest_with_library(state_dir, project_filter)
    if harvested is None:
        harvested = _harvest_with_subprocess(state_dir, project_filter)
    return harvested


def _load_existing_seed_ids(path: Path | None) -> set[str]:
    if path is None or not path.is_file():
        return set()
    return {str(record.get("seed_id")) for record in _iter_jsonl(path) if record.get("seed_id")}


def ingest_from_source(
    *,
    state_dir: Path | None = None,
    input_jsonl: Path | None = None,
    output_jsonl: Path,
    project_filter: str | None = "/personal/",
    wrap_empty_think: bool = True,
    existing_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Harvest -> convert -> dedupe -> write DPO JSONL; return summary stats."""
    raw_records = _collect_raw_records(
        state_dir=state_dir,
        input_jsonl=input_jsonl,
        project_filter=project_filter,
    )
    existing_ids = _load_existing_seed_ids(existing_jsonl)

    seen: set[str] = set(existing_ids)
    accepted: list[dict[str, Any]] = []
    skipped_invalid = 0
    skipped_duplicate = 0

    for record in raw_records:
        row = convert_harvest_record(record, wrap_empty_think=wrap_empty_think)
        if row is None:
            skipped_invalid += 1
            continue
        seed_id = row["seed_id"]
        if seed_id in seen:
            skipped_duplicate += 1
            continue
        seen.add(seed_id)
        accepted.append(row)

    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in accepted:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "raw_pairs": len(raw_records),
        "accepted": len(accepted),
        "skipped_invalid": skipped_invalid,
        "skipped_duplicate": skipped_duplicate,
        "output": str(output_path),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert edere-eval harvest pairs into DPO training rows.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--state-dir", type=Path, help="edere-eval state directory")
    source.add_argument("--input-jsonl", type=Path, help="already-harvested pairs")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output DPO JSONL")
    parser.add_argument(
        "--project-filter",
        default="/personal/",
        help="only keep trajectories from matching project paths (default: /personal/)",
    )
    parser.add_argument(
        "--no-think",
        action="store_true",
        help="do not prefix chosen/rejected with an empty think block",
    )
    parser.add_argument(
        "--existing-jsonl",
        type=Path,
        default=None,
        help="skip seed_ids already present in this DPO JSONL",
    )
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    project_filter = args.project_filter or None
    summary = ingest_from_source(
        state_dir=args.state_dir,
        input_jsonl=args.input_jsonl,
        output_jsonl=args.output,
        project_filter=project_filter,
        wrap_empty_think=not args.no_think,
        existing_jsonl=args.existing_jsonl,
    )
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(
            "edere harvest -> DPO: "
            f"raw={summary['raw_pairs']} accepted={summary['accepted']} "
            f"invalid={summary['skipped_invalid']} dup={summary['skipped_duplicate']} "
            f"output={summary['output']}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
