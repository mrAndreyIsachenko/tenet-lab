#!/usr/bin/env python3
"""Atomic Hugging Face release-wave publisher.

Pipeline: Private Staging -> Pre-Flight Validation -> Atomic Public Flip ->
Post-Publish Hooks. Every repo in the wave must pass validation BEFORE any
repo's visibility is flipped public (atomic gate); otherwise nothing changes
and the failure is raised to the caller.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from huggingface_hub import hf_hub_download  # noqa: E402
from scripts.hub.build_gguf_ladder import resolve_gguf_repo_spec  # noqa: E402
from scripts.hub.build_mlx_ladder import resolve_mlx_repo_spec  # noqa: E402

from sml.hub.model_card import is_vlm_model  # noqa: E402
from sml.hub.validator import verify_gguf_repo_metadata  # noqa: E402

DEFAULT_HF_NAMESPACE = "mr-andrey-isachenko"


def _default_download_readme(api: Any) -> Callable[[str], str]:
    """Build the default ``download_readme_fn`` bound to ``api``."""

    def _download(repo_id: str) -> str:
        path = hf_hub_download(
            repo_id=repo_id,
            filename="README.md",
            token=getattr(api, "token", None),
        )
        return Path(path).read_text(encoding="utf-8")

    return _download


def _parse_frontmatter(text: str) -> dict[str, Any] | None:
    """Return the README YAML frontmatter as a dict, or ``None``."""
    if not text.lstrip().startswith("---\n"):
        return None
    try:
        import yaml

        lines = text.splitlines()
        end = next(index for index in range(1, len(lines)) if lines[index].strip() == "---")
        fm = yaml.safe_load("\n".join(lines[1:end]))
    except Exception:
        return None
    return fm if isinstance(fm, dict) else None


def validate_staged_wave(
    api: Any,
    model_ids: list[str],
    *,
    hf_namespace: str = DEFAULT_HF_NAMESPACE,
    require_gguf: bool = True,
    include_mlx: bool = False,
    require_mmproj: bool = False,
    download_readme_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Validate every Base (+ GGUF + optional MLX) repo staged for the wave.

    Returns ``{"ready": bool, "repos": [...], "errors": [...]}`` where
    ``repos`` lists the validated repo ids in wave order. With
    ``require_mmproj`` VLM models must ship an ``mmproj*.gguf`` file; with
    ``include_mlx`` the MLX 4-bit companion repo is validated too.
    """
    if download_readme_fn is None:
        download_readme_fn = _default_download_readme(api)

    errors: list[str] = []
    validated_repos: list[str] = []

    for model_id in model_ids:
        base_repo_id = f"{hf_namespace}/{model_id}"

        # ---- Base repo ----
        try:
            base_info = api.model_info(base_repo_id)
        except Exception as exc:  # noqa: BLE001 - any Hub failure blocks the wave
            errors.append(f"{base_repo_id}: model_info failed ({exc})")
            continue
        siblings = [getattr(s, "rfilename", "") for s in (base_info.siblings or [])]
        if not any(name.endswith(".safetensors") for name in siblings):
            errors.append(f"{base_repo_id}: no .safetensors files in repo")
        try:
            base_readme = download_readme_fn(base_repo_id)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{base_repo_id}: README.md download failed ({exc})")
            continue
        upstream_base_model: str | None = None
        if not base_readme.lstrip().startswith("---\n"):
            errors.append(f"{base_repo_id}: README.md has no YAML frontmatter")
        else:
            try:
                import yaml

                lines = base_readme.splitlines()
                end = next(index for index in range(1, len(lines)) if lines[index].strip() == "---")
                fm = yaml.safe_load("\n".join(lines[1:end]))
            except Exception:
                fm = None
            if not isinstance(fm, dict):
                errors.append(f"{base_repo_id}: README.md frontmatter is invalid YAML")
            elif not (isinstance(fm.get("base_model"), (str, list)) and fm.get("base_model")):
                errors.append(f"{base_repo_id}: README.md frontmatter base_model is empty")
            else:
                raw_bm = fm["base_model"]
                upstream_base_model = raw_bm[0] if isinstance(raw_bm, list) else str(raw_bm)
        if "| MATH-500 | 0.00 |" in base_readme:
            errors.append(f"{base_repo_id}: README.md still contains stale MATH-500 0.00 row")

        # ---- GGUF repo ----
        if require_gguf:
            spec = resolve_gguf_repo_spec(model_id, hf_namespace)
            gguf_repo_id = spec["gguf_repo_id"]
            try:
                gguf_info = api.model_info(gguf_repo_id)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{gguf_repo_id}: model_info failed ({exc})")
                continue
            gguf_siblings = [getattr(s, "rfilename", "") for s in (gguf_info.siblings or [])]
            if not any(name.endswith(".gguf") for name in gguf_siblings):
                errors.append(f"{gguf_repo_id}: no .gguf files in repo")
            if (
                require_mmproj
                and is_vlm_model(model_id)
                and not any(
                    "mmproj" in name.lower() and name.endswith(".gguf") for name in gguf_siblings
                )
            ):
                errors.append(f"{gguf_repo_id}: no mmproj*.gguf file for VLM model")
            try:
                gguf_readme = download_readme_fn(gguf_repo_id)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{gguf_repo_id}: README.md download failed ({exc})")
                continue
            report = verify_gguf_repo_metadata(
                gguf_readme,
                expected_parent_repo=base_repo_id,
                expected_base_model=upstream_base_model,
            )
            if not report["ready"]:
                errors.append(f"{gguf_repo_id}: GGUF metadata invalid: {report['errors']}")
            if "| MATH-500 | 0.00 |" in gguf_readme:
                errors.append(f"{gguf_repo_id}: README.md still contains stale MATH-500 0.00 row")
            validated_repos.append(gguf_repo_id)

        if include_mlx:
            mlx_spec = resolve_mlx_repo_spec(model_id, hf_namespace)
            mlx_repo_id = mlx_spec["mlx_repo_id"]
            try:
                mlx_info = api.model_info(mlx_repo_id)
            except Exception as exc:  # noqa: BLE001 - any Hub failure blocks the wave
                errors.append(f"{mlx_repo_id}: model_info failed ({exc})")
            else:
                mlx_siblings = [getattr(s, "rfilename", "") for s in (mlx_info.siblings or [])]
                if not any(name.endswith(".safetensors") for name in mlx_siblings):
                    errors.append(f"{mlx_repo_id}: no .safetensors files in repo")
            try:
                mlx_readme = download_readme_fn(mlx_repo_id)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{mlx_repo_id}: README.md download failed ({exc})")
            else:
                mlx_fm = _parse_frontmatter(mlx_readme)
                if mlx_fm is None:
                    errors.append(f"{mlx_repo_id}: README.md has no valid YAML frontmatter")
                else:
                    if mlx_fm.get("library_name") != "mlx":
                        errors.append(f"{mlx_repo_id}: README.md library_name is not 'mlx'")
                    if mlx_fm.get("base_model_relation") != "quantized":
                        errors.append(
                            f"{mlx_repo_id}: README.md base_model_relation is not 'quantized'"
                        )
            validated_repos.append(mlx_repo_id)

        validated_repos.append(base_repo_id)

    return {"ready": len(errors) == 0, "repos": validated_repos, "errors": errors}


def publish_release_wave(
    api: Any,
    model_ids: list[str],
    *,
    hf_namespace: str = DEFAULT_HF_NAMESPACE,
    require_gguf: bool = True,
    include_mlx: bool = False,
    require_mmproj: bool = False,
    run_post_hooks: bool = True,
    dry_run: bool = False,
    download_readme_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Publish the whole wave atomically: validate all, then flip all public.

    Raises ``RuntimeError`` before touching any repo visibility when
    validation fails.
    """
    validation = validate_staged_wave(
        api,
        model_ids,
        hf_namespace=hf_namespace,
        require_gguf=require_gguf,
        include_mlx=include_mlx,
        require_mmproj=require_mmproj,
        download_readme_fn=download_readme_fn,
    )
    if not validation["ready"]:
        raise RuntimeError("Wave validation failed: " + "; ".join(validation["errors"]))

    if not dry_run:
        flip_fn = getattr(api, "update_repo_settings", None) or api.update_repo_visibility
        for repo_id in validation["repos"]:
            flip_fn(repo_id=repo_id, repo_type="model", private=False)

    if run_post_hooks and not dry_run:
        for hook in (
            "scripts/hub/create_tenet_collection.py",
            "scripts/hub/create_profile_readme.py",
        ):
            subprocess.run([sys.executable, str(REPO_ROOT / hook)], check=True)

    return {
        "ready": True,
        "dry_run": dry_run,
        "published_repos": list(validation["repos"]),
    }


def main(argv: list[str] | None = None) -> int:
    from huggingface_hub import HfApi

    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.strip().split("=", 1)
                os.environ.setdefault(key, value.strip("\"'"))
    token = os.environ.get("HF_TOKEN")

    parser = argparse.ArgumentParser(
        description="Atomically publish a Tenet release wave to the Hugging Face Hub."
    )
    parser.add_argument(
        "--model-id",
        action="append",
        required=True,
        help="Base model id (repeatable, comma-separated values allowed).",
    )
    parser.add_argument("--hf-namespace", default=DEFAULT_HF_NAMESPACE)
    parser.add_argument("--skip-gguf", action="store_true")
    parser.add_argument("--include-mlx", action="store_true")
    parser.add_argument("--require-mmproj", action="store_true")
    parser.add_argument("--skip-post-hooks", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    model_ids = [mid for chunk in args.model_id for mid in chunk.split(",") if mid.strip()]
    api = HfApi(token=token)
    try:
        result = publish_release_wave(
            api,
            model_ids,
            hf_namespace=args.hf_namespace,
            require_gguf=not args.skip_gguf,
            include_mlx=args.include_mlx,
            require_mmproj=args.require_mmproj,
            run_post_hooks=not args.skip_post_hooks,
            dry_run=args.dry_run,
        )
    except RuntimeError as exc:
        print(json.dumps({"ready": False, "error": str(exc)}, indent=2))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
