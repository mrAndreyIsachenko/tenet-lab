#!/usr/bin/env python3
"""Offline-resilient cloud staging sync for Head-to-Head runs (push from VM, pull to Mac).

Uploads `results/h2h_heretic_v21/` + pod status/log snapshots from the GPU VM directly to a
PRIVATE Hugging Face dataset repository (`mr-andrey-isachenko/tenet-h2h-heretic-v21-staging`),
so if workstation/in-flight WiFi disconnects mid-run:
  1. Results are durably saved off-VM before `tenet-idle-watchdog` stops the GPU instance;
  2. `make h2h-pull` downloads all finished artifacts to Mac over HTTPS at $0 GPU cost
     without needing to boot the stopped VM.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_STAGING_REPO = "mr-andrey-isachenko/tenet-h2h-heretic-v21-staging"
IGNORE_PATTERNS = [
    "*.safetensors",
    "*.bin",
    "*.pt",
    "*.pth",
    "**/tenet_variant/**",
    "**/heretic_variant/**",
]


def _resolve_hf_token(explicit_token: str | None = None) -> str | None:
    if explicit_token:
        return explicit_token
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for env_cand in (Path(".env"), Path(__file__).resolve().parents[2] / ".env"):
        if env_cand.is_file():
            for line in env_cand.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if s.startswith("HF_TOKEN="):
                    return s.split("=", 1)[1].strip().strip("'\"")
    from huggingface_hub import get_token

    return get_token()


def push_h2h_staging(
    *,
    results_root: Path,
    repo_id: str = DEFAULT_STAGING_REPO,
    stage_label: str = "checkpoint",
    token: str | None = None,
) -> dict[str, str]:
    """Push results/h2h_heretic_v21 + pod telemetry to a private HF dataset repo."""
    from huggingface_hub import HfApi

    resolved_token = _resolve_hf_token(token)
    if not resolved_token:
        raise RuntimeError("HF_TOKEN is required to push H2H staging artifacts.")

    api = HfApi(token=resolved_token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)

    h2h_dir = results_root / "h2h_heretic_v21"
    h2h_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot pod status and tail of worker.log inside h2h_heretic_v21/_pod_telemetry/
    telemetry_dir = h2h_dir / "_pod_telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    pod_status = results_root / ".pod_status.json"
    if pod_status.exists():
        shutil.copy2(pod_status, telemetry_dir / "pod_status.json")
    worker_log = results_root / "worker.log"
    if worker_log.exists():
        tail_bytes = worker_log.read_bytes()[-120_000:]
        (telemetry_dir / "worker_tail.log").write_bytes(tail_bytes)
    (telemetry_dir / "last_sync.json").write_text(
        json.dumps(
            {
                "synced_at": datetime.now(UTC).isoformat(),
                "stage": stage_label,
                "repo_id": repo_id,
                "private": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # Note: keep lightweight .gguf LoRA adapters (<100 MB), exclude multi-GB safetensors
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit_info = api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(h2h_dir),
        path_in_repo="h2h_heretic_v21",
        commit_message=f"sync(h2h): {stage_label} @ {ts}",
        ignore_patterns=IGNORE_PATTERNS,
    )
    return {
        "repo_id": repo_id,
        "stage": stage_label,
        "commit_url": str(getattr(commit_info, "commit_url", "")),
    }


def pull_h2h_staging(
    *,
    local_results_root: Path,
    repo_id: str = DEFAULT_STAGING_REPO,
    ssh_host: str | None = None,
    remote_workdir: str = "/mnt/nvme/tenet-lab",
    token: str | None = None,
) -> dict[str, object]:
    """Pull H2H results to Mac: first from private HF dataset ($0), plus live rsync if VM is up."""
    from huggingface_hub import snapshot_download

    local_results_root.mkdir(parents=True, exist_ok=True)
    resolved_token = _resolve_hf_token(token)
    pulled_sources: list[str] = []

    # 1. Pull durable off-VM snapshot from private Hugging Face dataset (works when VM is STOPPED)
    dl_path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=["h2h_heretic_v21/**"],
        local_dir=str(local_results_root),
        token=resolved_token,
    )
    pulled_sources.append(f"hf:{repo_id} -> {dl_path}")

    # 2. Best-effort live rsync if VM is currently reachable over SSH
    if ssh_host:
        probe = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", ssh_host, "true"],
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0:
            rsync_proc = subprocess.run(
                [
                    "rsync",
                    "-az",
                    "--exclude=*.safetensors",
                    f"{ssh_host}:{remote_workdir}/results/h2h_heretic_v21/",
                    str(local_results_root / "h2h_heretic_v21") + "/",
                ],
                capture_output=True,
                text=True,
            )
            if rsync_proc.returncode == 0:
                pulled_sources.append(f"ssh:{ssh_host}:{remote_workdir}/results/h2h_heretic_v21")

    h2h_local = local_results_root / "h2h_heretic_v21"
    reports = sorted(
        str(p.relative_to(local_results_root)) for p in h2h_local.rglob("comparison_summary.json")
    )
    return {
        "sources": pulled_sources,
        "local_dir": str(h2h_local),
        "completed_comparisons": reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_push = sub.add_parser("push", help="Upload H2H results from VM to private HF dataset")
    p_push.add_argument("--results-root", default="/mnt/nvme/tenet-lab/results")
    p_push.add_argument("--repo-id", default=DEFAULT_STAGING_REPO)
    p_push.add_argument("--stage", default="checkpoint")

    p_pull = sub.add_parser(
        "pull", help="Download H2H results to local Mac ($0 even if VM stopped)"
    )
    p_pull.add_argument("--results-root", default="results")
    p_pull.add_argument("--repo-id", default=DEFAULT_STAGING_REPO)
    p_pull.add_argument("--ssh-host", default=os.environ.get("NEBIUS_SSH_HOST"))
    p_pull.add_argument("--remote-workdir", default="/mnt/nvme/tenet-lab")

    args = parser.parse_args(argv)
    if args.cmd == "push":
        out = push_h2h_staging(
            results_root=Path(args.results_root).expanduser().resolve(),
            repo_id=args.repo_id,
            stage_label=args.stage,
        )
        print(json.dumps(out, indent=2))
        return 0

    out_pull = pull_h2h_staging(
        local_results_root=Path(args.results_root).expanduser().resolve(),
        repo_id=args.repo_id,
        ssh_host=args.ssh_host,
        remote_workdir=args.remote_workdir,
    )
    print(json.dumps(out_pull, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
