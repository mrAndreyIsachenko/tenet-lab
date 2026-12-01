#!/usr/bin/env python3
"""Single, idempotent wave runner for remote VM jobs.

Instead of passing fragile multi-line bash strings (POD_CMD) over SSH, this
script is copied to the VM and invoked with a small argv surface:

    python3 scripts/remote/run_wave.py --wave 1
    python3 scripts/remote/run_wave.py --wave 2 --skip-gguf --dry-run
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

# Exit code the wave runner returns when the orchestration itself is
# misconfigured (bad instance id, missing env contract, etc.).
EX_CONFIG = 78

# Child processes that exit with these codes failed for deterministic
# reasons (bad config / unresolvable contract), not transient faults.
# The wave runner collapses them to EX_CONFIG so the supervisor can tell
# "retrying won't help" apart from "retry later".
DETERMINISTIC_EXIT_CODES = (2, 78)

# ModelId -> ReleaseId is 1:1 for this batch (model id equals release id).
WAVE_SPECS: dict[int, dict[str, list[str]]] = {
    0: {
        "models": [],
        "gguf_models": [],
    },
    1: {
        "models": [
            "Tenet-30B-A3B-GLM4.7-Unslop-v3",
        ],
        "gguf_models": [
            "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
            "Tenet-30B-A3B-GLM4.7-Unslop-v3",
        ],
    },
    2: {
        "models": [
            "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
            "Tenet-106B-A12B-GLM4.5-Unslop-v3",
            "Tenet-125B-A6B-Qwen3.8-Unslop-v3",
            "Tenet-32B-A3B-GLM4.5-Unslop-v3",
        ],
        "gguf_models": [],
    },
}


def load_env_file(
    path: Path,
    environ: MutableMapping[str, str],
) -> None:
    """Parse a dotenv-style file into ``environ``.

    - Blank lines and ``#`` comments are ignored.
    - Lines are ``KEY=VALUE``; whitespace around KEY/VALUE is stripped.
    - Optional surrounding single or double quotes on VALUE are removed.
    - Always pins UV offline sync flags so the VM never re-resolves deps.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        text = ""

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            environ[key] = value

    # Hard-pin: the wave runner must never trigger a uv re-sync on the VM.
    environ["UV_NO_SYNC"] = "1"
    environ["SKIP_UV_SYNC"] = "1"


def _day0_is_vlm(model_id: str, day0_spec: dict[str, Any] | None) -> bool:
    """Return True when ``model_id`` is a VLM per its Day-0 spec."""
    if day0_spec is not None and day0_spec.get("model_id") == model_id:
        return bool(day0_spec.get("is_vlm"))
    try:
        from sml.hub.day0_registry import load_day0_spec
    except ImportError:
        return False
    spec = load_day0_spec(model_id)
    return bool(spec and spec.get("is_vlm"))


def build_wave_commands(
    wave: int,
    *,
    models: list[str] | None = None,
    mmlu_pro_limit: int = 72,
    eval_suite: str = "full",
    skip_gguf: bool = False,
    day0_manifest: str | Path | None = None,
) -> list[list[str]]:
    """Build the ordered commands for one wave.

    Day-0 mode (``day0_manifest`` supplied, or ``wave == 0``) differs from
    the release waves: the foundry command omits
    ``--keep-going-on-gate-fail`` so a failed Fight Card Gate fails fast
    instead of 404ing later in the GGUF download, the GGUF ladder covers
    exactly the requested models, and VLM Day-0 models get ``--with-mmproj``.
    """
    if wave not in WAVE_SPECS:
        raise ValueError(f"unknown wave: {wave}")

    day0_spec: dict[str, Any] | None = None
    if day0_manifest is not None:
        day0_spec = json.loads(Path(day0_manifest).read_text(encoding="utf-8"))

    if day0_spec is not None and models is None:
        model_list = [day0_spec["model_id"]]
    else:
        model_list = models if models is not None else list(WAVE_SPECS[wave]["models"])

    day0_mode = wave == 0 or day0_spec is not None

    commands: list[list[str]] = []

    for model_id in model_list:
        cmd: list[str] = [
            sys.executable,
            "scripts/run_tenet_v3_foundry.py",
            "--model-id",
            model_id,
            "--release-id",
            model_id,
            "--download",
            "--run-fight-card-gate",
            "--run-strata-bench",
            "--run-open-evals",
            "--eval-suite",
            eval_suite,
            "--mmlu-pro-limit",
            str(mmlu_pro_limit),
            "--upload-hf",
            "--cleanup-cache",
        ]
        if not day0_mode:
            cmd.append("--keep-going-on-gate-fail")
        commands.append(cmd)

    if day0_mode:
        gguf_models = list(model_list) if not skip_gguf else []
    else:
        gguf_models = list(WAVE_SPECS[wave]["gguf_models"]) if not skip_gguf else []

    if gguf_models:
        gguf_cmd: list[str] = [
            sys.executable,
            "scripts/hub/build_gguf_ladder.py",
        ]
        for gguf_model in gguf_models:
            gguf_cmd += ["--model-id", gguf_model]
            if _day0_is_vlm(gguf_model, day0_spec):
                gguf_cmd.append("--with-mmproj")
        gguf_cmd += [
            "--llama-cpp-dir",
            "/mnt/nvme/llama.cpp",
            "--work-dir",
            "/mnt/nvme/gguf_work",
            "--threads",
            "16",
            "--upload",
            "--ensure-llama-cpp",
            "--skip-existing-remote",
        ]
        commands.append(gguf_cmd)

    return commands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", type=int, default=None, choices=sorted(WAVE_SPECS))
    parser.add_argument(
        "--models",
        default=None,
        help="optional comma-separated list of model ids overriding the wave spec",
    )
    parser.add_argument("--mmlu-pro-limit", type=int, default=72)
    parser.add_argument("--eval-suite", choices=["smoke", "full"], default="full")
    parser.add_argument("--skip-gguf", action="store_true")
    parser.add_argument("--skip-s3-sync", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument(
        "--day0-manifest",
        default=None,
        help="path to a Day-0 spec JSON; implies wave 0 and fast-fail gates",
    )
    args = parser.parse_args(argv)

    if args.wave is None:
        if args.day0_manifest is None:
            parser.error("--wave is required unless --day0-manifest is passed")
        args.wave = 0

    model_list: list[str] | None = None
    if args.models:
        model_list = [m.strip() for m in args.models.split(",") if m.strip()]

    env_file_path = Path(args.env_file)
    load_env_file(env_file_path, os.environ)
    # Overlay .env.runtime (if present next to the main env file) so it can
    # override stale values picked up from .env, e.g. NEBIUS_INSTANCE_ID.
    runtime_env_path = env_file_path.parent / ".env.runtime"
    if runtime_env_path.is_file():
        load_env_file(runtime_env_path, os.environ)
    commands = build_wave_commands(
        args.wave,
        models=model_list,
        mmlu_pro_limit=args.mmlu_pro_limit,
        eval_suite=args.eval_suite,
        skip_gguf=args.skip_gguf,
        day0_manifest=args.day0_manifest,
    )

    if args.dry_run:
        print(json.dumps(commands))
        return 0

    try:
        for cmd in commands:
            subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        if exc.returncode in DETERMINISTIC_EXIT_CODES:
            # Deterministic failure (bad config / unresolvable contract):
            # surface it as EX_CONFIG rather than a generic traceback.
            return EX_CONFIG
        return exc.returncode or 1
    finally:
        if not args.skip_s3_sync:
            # Best effort: never let the sync failure wedge the worker.
            with contextlib.suppress(OSError):
                subprocess.run(
                    ["bash", "scripts/remote/nebius_ctl.sh", "s3-sync-up"],
                    check=False,
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
