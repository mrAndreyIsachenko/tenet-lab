"""Build deterministic White-Box SecGym v0.1 JSONL splits + SHA-256 manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from sml.adaptation.secgym import (  # noqa: E402
    SECGYM_TASK_TYPE,
    SECGYM_VULN_FAMILIES,
    generate_secgym_dpo_pairs,
    generate_secgym_episodes,
    score_secgym_rlvr_completion,
)
from sml.adaptation.secgym_agentic import (  # noqa: E402
    SECGYM_AGENTIC_VULN_FAMILIES,
    generate_secgym_agentic_dpo_pairs,
    generate_secgym_agentic_episodes,
)
from sml.adaptation.secgym_go import (  # noqa: E402
    SECGYM_GO_VULN_FAMILIES,
    generate_secgym_go_dpo_pairs,
    generate_secgym_go_episodes,
)
from sml.adaptation.secgym_ts import (  # noqa: E402
    generate_secgym_ts_dpo_pairs,
    generate_secgym_ts_episodes,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_extra_dpo(paths: Sequence[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            has_prompt = isinstance(row.get("prompt"), str) or isinstance(
                row.get("prompt_messages"), list
            )
            if has_prompt and all(isinstance(row.get(k), str) for k in ("chosen", "rejected")):
                rows.append(row)
    return rows


def _split_counts(total: int, ts_ratio: float) -> tuple[int, int]:
    if ts_ratio <= 0.0:
        return total, 0
    python_count = int(round(total * (1.0 - ts_ratio)))
    return python_count, total - python_count


def _mix_counts(
    total: int, ts_ratio: float, agentic_ratio: float, go_ratio: float = 0.0
) -> tuple[int, int, int, int]:  # noqa: ARG001
    """Return `(python, typescript, agentic, go)` counts summing exactly to `total`."""
    if agentic_ratio <= 0.0 and go_ratio <= 0.0:
        python_count, ts_count = _split_counts(total, ts_ratio)
        return python_count, ts_count, 0, 0
    ts_count = int(round(total * ts_ratio))
    go_count = int(round(total * go_ratio))
    agentic_count = int(round(total * agentic_ratio))
    go_count = min(go_count, total - ts_count)
    agentic_count = min(agentic_count, total - ts_count - go_count)
    return total - ts_count - go_count - agentic_count, ts_count, agentic_count, go_count


def build_secgym_dataset(
    out_dir: Path,
    *,
    train_count: int = 256,
    eval_count: int = 64,
    dpo_count: int = 128,
    long_file_ratio: float = 0.75,
    seed: int = 20261204,
    verify_gold_sample: int = 16,
    ts_ratio: float = 0.0,
    agentic_ratio: float = 0.0,
    dpo_out_dir: Path | None = None,
    extra_dpo_paths: Sequence[Path] = (),
    go_ratio: float = 0.0,
) -> dict[str, Any]:
    """Export deterministic SecGym JSONL splits + DPO pairs and verify gold completions."""
    if ts_ratio < 0.0 or agentic_ratio < 0.0 or go_ratio < 0.0:
        raise ValueError("ts_ratio, agentic_ratio and go_ratio must be non-negative")
    if ts_ratio + agentic_ratio + go_ratio > 1.0:
        raise ValueError("ts_ratio + agentic_ratio + go_ratio must not exceed 1.0")
    out_dir.mkdir(parents=True, exist_ok=True)
    py_train, ts_train, ag_train, go_train = _mix_counts(
        train_count, ts_ratio, agentic_ratio, go_ratio
    )
    py_eval, ts_eval, ag_eval, go_eval = _mix_counts(eval_count, ts_ratio, agentic_ratio, go_ratio)
    py_dpo, ts_dpo, ag_dpo, go_dpo = _mix_counts(dpo_count, ts_ratio, agentic_ratio, go_ratio)

    train_rows = (
        generate_secgym_episodes(
            split="train", count=py_train, base_seed=seed, long_file_ratio=long_file_ratio
        )
        if py_train
        else []
    )
    if ts_train:
        train_rows += generate_secgym_ts_episodes(split="train", count=ts_train, base_seed=seed)
    if ag_train:
        train_rows += generate_secgym_agentic_episodes(
            split="train", count=ag_train, base_seed=seed + 500
        )
    eval_rows = (
        generate_secgym_episodes(
            split="eval", count=py_eval, base_seed=seed, long_file_ratio=long_file_ratio
        )
        if py_eval
        else []
    )
    if ts_eval:
        eval_rows += generate_secgym_ts_episodes(split="eval", count=ts_eval, base_seed=seed)
    if ag_eval:
        eval_rows += generate_secgym_agentic_episodes(
            split="eval", count=ag_eval, base_seed=seed + 500
        )
    if go_train:
        train_rows += generate_secgym_go_episodes(
            split="train", count=go_train, base_seed=seed + 700
        )
    if go_eval:
        eval_rows += generate_secgym_go_episodes(split="eval", count=go_eval, base_seed=seed + 700)
    if ts_ratio > 0.0 or agentic_ratio > 0.0 or go_ratio > 0.0:
        random.Random(seed).shuffle(train_rows)
        random.Random(seed + 10000).shuffle(eval_rows)

    dpo_rows = generate_secgym_dpo_pairs(count=py_dpo, base_seed=seed + 1) if py_dpo else []
    if ts_dpo:
        dpo_rows += generate_secgym_ts_dpo_pairs(count=ts_dpo, base_seed=seed + 1)
    if ag_dpo:
        dpo_rows += generate_secgym_agentic_dpo_pairs(count=ag_dpo, base_seed=seed + 501)
    if go_dpo:
        dpo_rows += generate_secgym_go_dpo_pairs(count=go_dpo, base_seed=seed + 501)
    if ts_ratio > 0.0 or agentic_ratio > 0.0 or go_ratio > 0.0:
        random.Random(seed + 1).shuffle(dpo_rows)
    extra_rows = _load_extra_dpo(extra_dpo_paths)
    dpo_rows = extra_rows + dpo_rows

    sample = train_rows[:verify_gold_sample] + eval_rows[:verify_gold_sample]
    for row in sample:
        score = score_secgym_rlvr_completion(row, row["gold_completion"])
        threshold = 0.80 if not row.get("is_vulnerable", True) else 0.999
        if score < threshold:
            raise RuntimeError(
                f"Self-verification failed on {row['episode_id']} ({row['vuln_family']}): "
                f"score={score}"
            )

    for pair in dpo_rows[: min(8, len(dpo_rows))]:
        raw_prompt = pair.get("prompt")
        if (
            pair.get("language") in {"typescript", "go"}
            or not isinstance(raw_prompt, str)
            or ">\n" not in raw_prompt
            or "\n</file>" not in raw_prompt
        ):
            continue
        path_match = re.search(r'<file path="([^"]+)">', raw_prompt)
        if path_match is None:
            continue
        ep_match = {
            "target_file_path": path_match.group(1),
            "vulnerable_source": raw_prompt.split(">\n", 1)[1].rsplit("\n</file>", 1)[0],
        }
        # Verify rejected non-unique hunk deterministically scores 0.0
        if pair.get("rejected_bucket") == "cot_overthinking_loop":
            assert "<patch>" not in pair["rejected"]
        elif pair.get("rejected_bucket") == "non_unique_search_hunk":
            assert score_secgym_rlvr_completion(ep_match, pair["rejected"]) == 0.0

    train_sha = _write_jsonl(out_dir / "train.jsonl", train_rows)
    eval_sha = _write_jsonl(out_dir / "eval.jsonl", eval_rows)
    sha_map = {
        "train.jsonl": train_sha,
        "eval.jsonl": eval_sha,
    }
    if dpo_rows:
        sha_map["dpo_pairs.jsonl"] = _write_jsonl(out_dir / "dpo_pairs.jsonl", dpo_rows)

    if dpo_out_dir is not None:
        dpo_out_dir.mkdir(parents=True, exist_ok=True)
        eval_n = max(1, int(round(len(dpo_rows) * 0.1))) if dpo_rows else 0
        eval_n = min(eval_n, len(dpo_rows))
        dpo_train_rows = dpo_rows[: len(dpo_rows) - eval_n]
        dpo_eval_rows = dpo_rows[len(dpo_rows) - eval_n :]
        sha_map["dpo_train.jsonl"] = _write_jsonl(dpo_out_dir / "train.jsonl", dpo_train_rows)
        sha_map["dpo_eval.jsonl"] = _write_jsonl(dpo_out_dir / "eval.jsonl", dpo_eval_rows)

    long_train_count = sum(1 for r in train_rows if len(r["vulnerable_source"].splitlines()) >= 250)

    schema_version = "0.2.0"
    if go_ratio > 0.0:
        schema_version = "0.6.0"
    elif agentic_ratio > 0.0:
        schema_version = "0.5.0"
    elif ts_ratio > 0.0:
        schema_version = "0.4.0"

    manifest: dict[str, Any] = {
        "schema_version": schema_version,
        "task_type": SECGYM_TASK_TYPE,
        "families": list(SECGYM_VULN_FAMILIES),
        "seed": seed,
        "long_file_ratio": long_file_ratio,
        "train_count": len(train_rows),
        "long_train_count": long_train_count,
        "eval_count": len(eval_rows),
        "dpo_pairs_count": len(dpo_rows),
        "ts_train_count": ts_train,
        "ts_eval_count": ts_eval,
        "extra_dpo_count": len(extra_rows),
        "verified_gold_samples": len(sample),
        "sha256": sha_map,
    }
    if agentic_ratio > 0.0:
        manifest["agentic_families"] = list(SECGYM_AGENTIC_VULN_FAMILIES)
        manifest["agentic_train_count"] = ag_train
        manifest["agentic_eval_count"] = ag_eval
    if go_ratio > 0.0:
        manifest["go_families"] = list(SECGYM_GO_VULN_FAMILIES)
        manifest["go_train_count"] = go_train
        manifest["go_eval_count"] = go_eval
    (out_dir / "secgym_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "secgym_v02",
    )
    parser.add_argument("--train-count", type=int, default=256)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument("--dpo-count", type=int, default=128)
    parser.add_argument("--long-file-ratio", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--verify-gold-sample", type=int, default=16)
    parser.add_argument("--ts-ratio", type=float, default=0.0)
    parser.add_argument("--agentic-ratio", type=float, default=0.0)
    parser.add_argument("--go-ratio", type=float, default=0.0)
    parser.add_argument("--dpo-out-dir", type=Path, default=None)
    parser.add_argument("--extra-dpo-jsonl", nargs="*", type=Path, default=())
    args = parser.parse_args(argv)

    summary = build_secgym_dataset(
        args.out_dir,
        train_count=args.train_count,
        eval_count=args.eval_count,
        dpo_count=args.dpo_count,
        long_file_ratio=args.long_file_ratio,
        seed=args.seed,
        verify_gold_sample=args.verify_gold_sample,
        ts_ratio=args.ts_ratio,
        agentic_ratio=args.agentic_ratio,
        go_ratio=args.go_ratio,
        dpo_out_dir=args.dpo_out_dir,
        extra_dpo_paths=tuple(args.extra_dpo_jsonl),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
