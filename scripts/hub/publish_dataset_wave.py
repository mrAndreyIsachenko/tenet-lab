#!/usr/bin/env python3
"""Atomic Hugging Face foundry dataset-wave publisher.

Pipeline: Private Staging -> Pre-Flight Validation -> Atomic Public Flip ->
Post-Publish Hooks. Every dataset repo in the wave must pass validation BEFORE
any repo's visibility is flipped public (atomic gate); otherwise nothing
changes and the failure is raised to the caller.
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
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from huggingface_hub import hf_hub_download  # noqa: E402

from sml.data.contrastive_gate import (  # noqa: E402
    PRIVATE_PRO_DATASETS,
    TENET_FOUNDRY_DATASETS,
)

DEFAULT_HF_NAMESPACE = "mr-andrey-isachenko"

SHOWCASE_FOUNDRY_DATASETS: dict[str, dict[str, str]] = {
    "unslop_preference": {
        "repo_name": "Tenet-Unslop-Preference",
        "license": "odc-by",
    },
    "benign_secops": {
        "repo_name": "Tenet-Benign-SecOps",
        "license": "odc-by",
    },
    "agentic_coder_sample_1k": {
        "repo_name": "Tenet-Agentic-Coder-Sample-1K",
        "license": "apache-2.0",
    },
}

# Datasets need no downstream README/collection rewrite: the card ships with
# the staged folder and the flip only changes visibility.
POST_PUBLISH_HOOKS: tuple[str, ...] = ()


def _default_download_readme(api: Any) -> Callable[[str], str]:
    """Build the default ``download_readme_fn`` bound to ``api``."""

    def _download(repo_id: str) -> str:
        path = hf_hub_download(
            repo_id=repo_id,
            filename="README.md",
            repo_type="dataset",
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


def resolve_dataset_repo_spec(
    key_or_name: str, hf_namespace: str = DEFAULT_HF_NAMESPACE
) -> dict[str, str]:
    """Resolve a foundry dataset key or repo name to its Hub spec.

    Accepts ``"unslop_preference_25k"``, ``"Tenet-Unslop-Preference-25K"`` or
    the fully qualified ``"<namespace>/Tenet-Unslop-Preference-25K"``.
    """
    candidate = key_or_name.strip()
    short_name = candidate.rsplit("/", 1)[-1]
    for key, info in PRIVATE_PRO_DATASETS.items():
        if candidate == key or short_name == info["repo_name"]:
            raise ValueError(
                f"Refusing to publish private_only commercial dataset: {key_or_name!r}"
            )
    for catalog in (TENET_FOUNDRY_DATASETS, SHOWCASE_FOUNDRY_DATASETS):
        for key, info in catalog.items():
            if candidate == key or short_name == info["repo_name"]:
                return {
                    "key": key,
                    "repo_name": info["repo_name"],
                    "repo_id": f"{hf_namespace}/{info['repo_name']}",
                    "license": info["license"],
                }
    raise ValueError(f"unknown foundry dataset: {key_or_name!r}")


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def validate_staged_dataset_wave(
    api: Any,
    dataset_ids: list[str],
    *,
    hf_namespace: str = DEFAULT_HF_NAMESPACE,
    download_readme_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Validate every staged foundry dataset repo before the atomic flip.

    A repo is ready only when it ships at least one ``data/train-*.parquet``
    sibling and its card frontmatter carries the expected ``license``, the
    ``tenet`` tag, non-empty ``size_categories`` and non-empty ``configs``.
    """
    if download_readme_fn is None:
        download_readme_fn = _default_download_readme(api)

    errors: list[str] = []
    validated_repos: list[str] = []

    for dataset_id in dataset_ids:
        spec = resolve_dataset_repo_spec(dataset_id, hf_namespace)
        repo_id = spec["repo_id"]

        try:
            info = api.dataset_info(repo_id)
        except Exception as exc:  # noqa: BLE001 - any Hub failure blocks the wave
            errors.append(f"{repo_id}: dataset_info failed ({exc})")
            continue

        siblings = [getattr(s, "rfilename", "") for s in (getattr(info, "siblings", None) or [])]
        if not any(
            name.startswith("data/train-") and name.endswith(".parquet") for name in siblings
        ):
            errors.append(f"{repo_id}: no data/train-*.parquet files in repo")

        try:
            readme = download_readme_fn(repo_id)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{repo_id}: README.md download failed ({exc})")
            continue

        frontmatter = _parse_frontmatter(readme)
        if frontmatter is None:
            errors.append(f"{repo_id}: README.md has no valid YAML frontmatter")
        else:
            licenses = _as_list(frontmatter.get("license"))
            if spec["license"] not in licenses:
                errors.append(f"{repo_id}: README.md license {licenses!r} != {spec['license']!r}")
            if "tenet" not in _as_list(frontmatter.get("tags")):
                errors.append(f"{repo_id}: README.md tags do not contain 'tenet'")
            if not _as_list(frontmatter.get("size_categories")):
                errors.append(f"{repo_id}: README.md size_categories is empty")
            if not _as_list(frontmatter.get("configs")):
                errors.append(f"{repo_id}: README.md configs is empty")

        validated_repos.append(repo_id)

    return {"ready": len(errors) == 0, "repos": validated_repos, "errors": errors}


def publish_dataset_wave(
    api: Any,
    dataset_ids: list[str],
    *,
    hf_namespace: str = DEFAULT_HF_NAMESPACE,
    run_post_hooks: bool = True,
    dry_run: bool = False,
    download_readme_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Publish the whole dataset wave atomically: validate all, then flip all.

    Raises ``RuntimeError`` before touching any repo visibility when validation
    fails, so a half-published wave is impossible.
    """
    validation = validate_staged_dataset_wave(
        api,
        dataset_ids,
        hf_namespace=hf_namespace,
        download_readme_fn=download_readme_fn,
    )
    if not validation["ready"]:
        raise RuntimeError("Dataset wave validation failed: " + "; ".join(validation["errors"]))

    if not dry_run:
        flip_fn = getattr(api, "update_repo_settings", None) or api.update_repo_visibility
        for repo_id in validation["repos"]:
            flip_fn(repo_id=repo_id, repo_type="dataset", private=False)

    if run_post_hooks and not dry_run:
        for hook in POST_PUBLISH_HOOKS:
            subprocess.run([sys.executable, str(REPO_ROOT / hook)], check=True)

    return {
        "ready": True,
        "dry_run": dry_run,
        "published_datasets": list(validation["repos"]),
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
        description="Atomically publish the Tenet foundry dataset wave to the Hugging Face Hub."
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Foundry dataset key or repo name (repeatable). Defaults to the whole wave.",
    )
    parser.add_argument("--hf-namespace", default=DEFAULT_HF_NAMESPACE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-post-hooks", action="store_true")
    args = parser.parse_args(argv)

    dataset_ids = args.dataset or list(TENET_FOUNDRY_DATASETS)
    api = HfApi(token=token)
    try:
        result = publish_dataset_wave(
            api,
            dataset_ids,
            hf_namespace=args.hf_namespace,
            run_post_hooks=not args.skip_post_hooks,
            dry_run=args.dry_run,
        )
    except (RuntimeError, ValueError) as exc:
        print(json.dumps({"ready": False, "error": str(exc)}, indent=2))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
