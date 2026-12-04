"""Build deterministic White-Box SecGym v0.1 JSONL splits + SHA-256 manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from sml.adaptation.secgym import (  # noqa: E402
    SECGYM_TASK_TYPE,
    SECGYM_VULN_FAMILIES,
    generate_secgym_episodes,
    score_secgym_rlvr_completion,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_secgym_dataset(
    out_dir: Path,
    *,
    train_count: int = 256,
    eval_count: int = 64,
    seed: int = 20261204,
    verify_gold_sample: int = 16,
) -> dict[str, Any]:
    """Export deterministic SecGym v0.1 JSONL splits and verify gold completions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows = generate_secgym_episodes(split="train", count=train_count, base_seed=seed)
    eval_rows = generate_secgym_episodes(split="eval", count=eval_count, base_seed=seed)

    sample = train_rows[:verify_gold_sample] + eval_rows[:verify_gold_sample]
    for row in sample:
        score = score_secgym_rlvr_completion(row, row["gold_completion"])
        if score < 0.999:
            raise RuntimeError(
                f"Self-verification failed on {row['episode_id']} ({row['vuln_family']}): "
                f"score={score}"
            )

    train_sha = _write_jsonl(out_dir / "train.jsonl", train_rows)
    eval_sha = _write_jsonl(out_dir / "eval.jsonl", eval_rows)

    manifest = {
        "schema_version": "0.1.0",
        "task_type": SECGYM_TASK_TYPE,
        "families": list(SECGYM_VULN_FAMILIES),
        "seed": seed,
        "train_count": len(train_rows),
        "eval_count": len(eval_rows),
        "verified_gold_samples": len(sample),
        "sha256": {
            "train.jsonl": train_sha,
            "eval.jsonl": eval_sha,
        },
    }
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
        default=REPO_ROOT / "results" / "secgym_v01",
    )
    parser.add_argument("--train-count", type=int, default=256)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--verify-gold-sample", type=int, default=16)
    args = parser.parse_args(argv)

    summary = build_secgym_dataset(
        args.out_dir,
        train_count=args.train_count,
        eval_count=args.eval_count,
        seed=args.seed,
        verify_gold_sample=args.verify_gold_sample,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
