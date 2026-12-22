#!/usr/bin/env python3
"""Generate and upload pruned architecture config.json to Tenet v4 GGUF repos."""

from __future__ import annotations

import argparse
import copy
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

TENET_V4_GGUF_REPOS: tuple[str, ...] = (
    "tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Inkling-2-Mini-14B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Qwen4-35B-A3B-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF",
    "tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF",
)
EXPERT_KEYS = ("num_experts", "n_routed_experts", "moe_num_experts")


def _load_dotenv(path: Path = Path(".env")) -> None:
    candidates = (path, Path(__file__).resolve().parents[2] / ".env")
    target = next((p for p in candidates if p.is_file()), None)
    if target is None:
        return
    for raw in target.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        if key.strip() == "HF_TOKEN" and "HF_TOKEN" not in os.environ:
            os.environ["HF_TOKEN"] = val.strip().strip("'").strip('"')


def _fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "tenet-lab/0.4.1"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_gguf_repo_config(base_config: dict[str, Any], kept_experts: int | None) -> dict[str, Any]:
    """Return an architecture config.json reflecting pruned MoE routed expert counts."""
    cfg = copy.deepcopy(base_config)
    if kept_experts is not None and kept_experts > 0:
        for target in (cfg, cfg.get("text_config")):
            if not isinstance(target, dict):
                continue
            for key in EXPERT_KEYS:
                if isinstance(target.get(key), int) and target[key] > kept_experts:
                    target[key] = kept_experts
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Upload config.json to HF Hub.")
    args = parser.parse_args()
    _load_dotenv()
    api = HfApi(token=os.environ.get("HF_TOKEN"))

    for repo_id in TENET_V4_GGUF_REPOS:
        meta = _fetch_json(f"https://huggingface.co/api/models/{repo_id}")
        files = {s["rfilename"] for s in meta.get("siblings", [])}
        base_model = (meta.get("cardData") or {}).get("base_model")
        if isinstance(base_model, list):
            base_model = base_model[0]
        if not isinstance(base_model, str) or "/" not in base_model:
            raise ValueError(f"{repo_id}: missing single base_model ({base_model!r})")
        base_cfg = _fetch_json(f"https://huggingface.co/{base_model}/raw/main/config.json")
        kept: int | None = None
        if "compact_report.json" in files:
            report = _fetch_json(f"https://huggingface.co/{repo_id}/raw/main/compact_report.json")
            first_layer = next(iter((report.get("layers") or {}).values()), {})
            indices = first_layer.get("keep_indices") or []
            if indices:
                kept = len(indices)
        out_cfg = build_gguf_repo_config(base_cfg, kept)
        payload = (json.dumps(out_cfg, indent=2, sort_keys=True) + "\n").encode("utf-8")
        print(f"{repo_id}: base={base_model} kept_experts={kept} bytes={len(payload)}")
        if args.apply:
            api.upload_file(
                path_or_fileobj=payload,
                path_in_repo="config.json",
                repo_id=repo_id,
                repo_type="model",
                commit_message="chore(metadata): add pruned config.json for GGUF planners",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
