#!/usr/bin/env python3
"""Discover verified GHSA hunts, sync datasets, and optionally publish them."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from sml.appsec.auditor import audit_repository
from sml.appsec.flywheel import (
    FORBIDDEN_PUBLIC_KEYS,
    AdvisorySubmissionGateResult,
    DisclosureProbe,
    FlywheelSyncReport,
    HuntRecord,
    discover_verified_hunts,
    fetch_repo_security_advisories,
    probe_public_disclosure,
    submit_pending_ghsa,
    sync_flywheel_datasets,
    validate_advisory_submission_readiness,
)

ENV_KEYS = ("HF_TOKEN", "GITHUB_TOKEN")


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key not in ENV_KEYS or key in os.environ:
            continue
        value = value.strip().strip("'").strip('"')
        if value:
            os.environ[key] = value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_ghsa_flywheel",
        description="Sync verified AppSec hunts into private/public datasets and submit GHSAs.",
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--base-eval-jsonl", default="results/secgym_v04/eval.jsonl")
    parser.add_argument("--private-out-dir", default="results/secgym_private")
    parser.add_argument("--public-out-dir", default="results/secgym_public_eval")
    parser.add_argument("--audit-path", default=None)
    parser.add_argument("--api-base", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="tenet-appsec-pro")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--submit-pending", action="store_true")
    parser.add_argument(
        "--check-pending",
        action="store_true",
        help=(
            "Validate pending unsubmitted advisories against non-boundary docs, "
            "upstream GHSA duplicates, and caller pre-validators"
        ),
    )
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--publish-hf", action="store_true")
    parser.add_argument("--hf-repo", default="tenet-lab/SecGym-Eval")
    parser.add_argument("--hf-private", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def _read_state(record: HuntRecord) -> str:
    if record.disclosure_state:
        return record.disclosure_state
    for name in ("submitted_ghsa_receipt.json", "submitted_bounty_receipt.json"):
        path = record.advisory_dir / name
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(receipt, dict):
            state = receipt.get("disclosure_state") or receipt.get("state")
            if state:
                return str(state)
    return ""


def _offline_probe(record: HuntRecord) -> DisclosureProbe:
    published = _read_state(record) == "published"
    return DisclosureProbe(
        record_id=record.record_id,
        ghsa_id=record.ghsa_id,
        html_url=record.html_url,
        http_status=200 if published else 404,
        is_public=published,
        spdx_id=record.local_spdx,
        stars=0,
        can_export_code=published
        and record.local_spdx
        in {
            "MIT",
            "Apache-2.0",
            "BSD-2-Clause",
            "BSD-3-Clause",
            "ISC",
            "0BSD",
            "Unlicense",
        },
        platform=record.platform,
        advisory_id=record.ghsa_id or record.advisory_id,
    )


def _submit_pending(records: Sequence[HuntRecord], *, assume_yes: bool) -> int:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not token:
        raise ValueError("GITHUB_TOKEN or GH_TOKEN is required for --submit-pending")

    def approve(record: HuntRecord) -> bool:
        if assume_yes:
            return True
        answer = input(f"Submit private GHSA to {record.full_repo}? [y/N]: ")
        return answer.strip().lower() in {"y", "yes"}

    submitted = 0
    for record in records:
        if record.ghsa_id:
            continue
        try:
            receipt = submit_pending_ghsa(record, token=token, approve_fn=approve)
        except ValueError as exc:
            print(f"[BLOCKED] {record.full_repo}: {exc}", file=sys.stderr)
            raise
        if receipt is not None:
            submitted += 1
    return submitted


def _check_pending(records: Sequence[HuntRecord], *, offline: bool, as_json: bool) -> int:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    pending = [record for record in records if not record.ghsa_id]
    gates: list[AdvisorySubmissionGateResult] = []
    for record in pending:
        upstream: Sequence[dict] = (
            []
            if offline
            else fetch_repo_security_advisories(record.owner, record.repo_name, token=token)
        )
        gates.append(validate_advisory_submission_readiness(record, upstream_advisories=upstream))
    blocked = sum(1 for gate in gates if not gate.passed)
    if as_json:
        print(
            json.dumps(
                [dataclasses.asdict(gate) for gate in gates],
                indent=2,
                sort_keys=True,
            )
        )
    else:
        for gate in gates:
            print(f"[{'PASS' if gate.passed else 'BLOCKED'}] {gate.record_id}")
            for reason in gate.block_reasons:
                print(f"  block: {reason}")
            for warning in gate.warnings:
                print(f"  warn: {warning}")
        print(f"pending={len(pending)} blocked={blocked}")
    return 1 if blocked else 0


def _iter_json_keys(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_iter_json_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_iter_json_keys(item))
    return keys


def _assert_public_safe(
    public_out_dir: Path,
    records: Sequence[HuntRecord],
    probes: dict[str, object],
) -> None:
    private_markers: set[str] = set()
    for record in records:
        probe = probes.get(record.record_id)
        if not getattr(probe, "is_public", False):
            private_markers.update(
                {record.full_repo, record.ghsa_id or "", record.advisory_id or ""}
            )
    private_markers.discard("")
    for path in sorted(public_out_dir.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix == ".jsonl":
            for line in text.splitlines():
                if line.strip():
                    bad = _iter_json_keys(json.loads(line)) & FORBIDDEN_PUBLIC_KEYS
                    if bad:
                        raise ValueError(f"public leak: {path} contains forbidden keys {bad!r}")
        elif path.suffix == ".json":
            bad = _iter_json_keys(json.loads(text)) & FORBIDDEN_PUBLIC_KEYS
            if bad:
                raise ValueError(f"public leak: {path} contains forbidden keys {bad!r}")
        for marker in private_markers:
            if marker in text:
                raise ValueError(f"public leak: {path} contains private marker {marker!r}")


def _publish_hf(public_out_dir: Path, repo: str, *, private: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=repo, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(public_out_dir), repo_id=repo, repo_type="dataset")


def main(argv: Sequence[str] | None = None) -> int:
    _load_dotenv()
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        if args.audit_path:
            audit_repository(
                Path(args.audit_path),
                api_base=args.api_base,
                model=args.model,
                out_dir=args.out_dir,
            )
        records = discover_verified_hunts(Path(args.results_dir))
        if args.check_pending:
            return _check_pending(records, offline=args.offline, as_json=args.json)
        if args.submit_pending:
            _submit_pending(records, assume_yes=args.yes)
            records = discover_verified_hunts(Path(args.results_dir))
        probes = {
            record.record_id: (
                _offline_probe(record) if args.offline else probe_public_disclosure(record)
            )
            for record in records
        }
        report: FlywheelSyncReport = sync_flywheel_datasets(
            records,
            probes,
            private_out_dir=Path(args.private_out_dir),
            public_out_dir=Path(args.public_out_dir),
            base_eval_jsonl=Path(args.base_eval_jsonl),
        )
        if args.publish_hf:
            public_out = Path(args.public_out_dir)
            _assert_public_safe(public_out, records, probes)
            _publish_hf(public_out, args.hf_repo, private=args.hf_private)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(dataclasses.asdict(report), indent=2, sort_keys=True))
    else:
        print(
            f"discovered={report.discovered_count} submitted={report.submitted_count} "
            f"public={report.published_public_count} private={report.triage_private_count} "
            f"train={report.private_train_rows} dpo={report.private_dpo_rows} "
            f"eval={report.public_eval_rows} real_code={report.public_real_ghsa_code_rows}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
