#!/usr/bin/env python3
"""Day-0 radar: triage upstream Hub checkpoints into Day-0 launch specs.

Downloads only JSON headers (``config.json``, optional safetensors index,
optional tokenizer config) for recent models in a set of organizations,
builds a Day-0 spec via ``sml.hub.day0_registry.build_day0_spec_from_headers``
and optionally writes it to ``configs/day0/<model_id>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

from sml.hub.day0_registry import build_day0_spec_from_headers  # noqa: E402

DEFAULT_ORGS = (
    "Qwen,deepseek-ai,mistralai,google,zai-org,meta-llama,meta-models,"
    "moonshotai,MiniMaxAI,stepfun-ai,ByteDance-Seed,allenai,NousResearch,"
    "nvidia,microsoft,CohereLabs,tiiuae,thinkingmachines,inclusionAI,"
    "LiquidAI,XiaomiMiMo,openbmb,tencent,ibm-granite"
)


def _fetch_json(repo_id: str, filename: str) -> dict[str, Any] | None:
    """Download a single JSON header file, returning ``None`` when absent."""
    try:
        local_path = hf_hub_download(repo_id=repo_id, filename=filename)
    except Exception:
        return None
    try:
        return json.loads(Path(local_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def inspect_model(
    repo_id: str,
    *,
    revision_tag: str,
    total_params_b: float | None,
    active_params_b: float | None,
) -> dict[str, Any]:
    """Build a Day-0 spec for one upstream ``<org>/<repo>`` id."""
    base_model = repo_id
    config = _fetch_json(repo_id, "config.json")
    if config is None:
        raise RuntimeError(f"could not download config.json for {repo_id}")
    index_data = _fetch_json(repo_id, "model.safetensors.index.json")
    tokenizer_config = _fetch_json(repo_id, "tokenizer_config.json")
    return build_day0_spec_from_headers(
        base_model,
        config,
        index_data=index_data,
        tokenizer_config=tokenizer_config,
        revision_tag=revision_tag,
        total_params_b=total_params_b,
        active_params_b=active_params_b,
    )


def _launch_commands(spec: dict[str, Any]) -> str:
    model_id = spec["model_id"]
    gpus = spec["recommended_h200_gpus"]
    mem_util = spec["vllm_gpu_memory_utilization"]
    serve_flags = f"--tensor-parallel-size {gpus} --gpu-memory-utilization {mem_util}"
    if spec.get("is_vlm"):
        serve_flags += " --limit-mm-per-prompt image=4"
    lines = [
        f"# Day-0 launch plan for {model_id}",
        f"vllm serve {model_id} --quantization fp8 {serve_flags}",
        f"llama.cpp: python convert_hf_to_gguf.py -> {spec['gguf_repo_name']}",
        f"MLX: python -m mlx_lm convert -> {spec['mlx_repo_name']}",
    ]
    stack = ["H21"]
    if spec.get("looped") or spec.get("has_drafter"):
        stack.append("H22")
    if spec.get("column_gating") or spec.get("has_linear_attn") or spec.get("is_moe"):
        stack.append("H23")
    if len(stack) > 1 or spec.get("column_gating"):
        col_flag = " --column-gating" if "H23" in stack else ""
        lines.append(
            f"foundry: python scripts/run_tenet_v3_foundry.py{col_flag} ({'+'.join(stack)} stack)"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Day-0 upstream checkpoint radar")
    parser.add_argument("--orgs", default=DEFAULT_ORGS, help="comma-separated Hub orgs")
    parser.add_argument("--limit-per-org", type=int, default=5)
    parser.add_argument("--inspect", default=None, metavar="ORG/REPO", help="single model mode")
    parser.add_argument("--total-params-b", type=float, default=None)
    parser.add_argument("--active-params-b", type=float, default=None)
    parser.add_argument("--revision-tag", default="v3")
    parser.add_argument("--out-dir", default="configs/day0")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.inspect:
        targets = [args.inspect]
    else:
        api = HfApi()
        orgs = [org.strip() for org in args.orgs.split(",") if org.strip()]
        limit = max(args.limit_per_org, 0)
        targets = []
        if limit > 0:
            for org in orgs:
                models = api.list_models(author=org, sort="createdAt", limit=limit)
                targets.extend(model.id for model in list(models)[:limit])

    out_dir = Path(args.out_dir)
    for repo_id in targets:
        try:
            spec = inspect_model(
                repo_id,
                revision_tag=args.revision_tag,
                total_params_b=args.total_params_b,
                active_params_b=args.active_params_b,
            )
        except Exception as exc:  # noqa: BLE001 - radar keeps scanning
            print(f"SKIP {repo_id}: {exc}")
            continue

        print(json.dumps(spec, indent=2, sort_keys=True))
        print(_launch_commands(spec))
        if args.write and not args.dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            spec_path = out_dir / f"{spec['model_id']}.json"
            spec_path.write_text(
                json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(f"WROTE {spec_path}")
        elif args.write and args.dry_run:
            print(f"DRY-RUN would write {out_dir / (spec['model_id'] + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
