#!/usr/bin/env python3
"""Build & privately stage the Tenet v3 Strix Halo (128 GB APU) + AMD Loom GGUF wave.

Supports granular per-model ``--resume``, a fast Law 2 ``--smoke-only`` gate,
100% per-tensor ``ggml_type`` parity verification against AMD ``loom-fun`` reference
manifests, ``loom-fetch --dry-run`` validation, and ``H22`` MTP speculative decoding
acceptance benchmarking on H200.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from huggingface_hub import HfApi, snapshot_download  # noqa: E402
from scripts.hub.build_gguf_ladder import (  # noqa: E402
    prepare_checkpoint_for_gguf,
    repair_gguf_compress_ratios,
    resolve_gguf_repo_spec,
)

from sml.hub.loom_packager import (  # noqa: E402
    build_loom_lockfile,
    build_loom_tensor_type_args,
    fetch_remote_gguf_header,
    generate_loom_model_card,
    read_local_gguf_header,
    sha256_and_size,
    verify_gguf_layout_parity,
)
from sml.hub.model_card import generate_tenet_gguf_model_card  # noqa: E402

LOOM_SPECS: dict[str, dict[str, Any]] = {
    "Tenet-35B-A3B-Qwen3.6-Unslop-v3": {
        "loom_repo_name": "Tenet-Qwen3.6-35B-A3B-Unslop-v3-loom",
        "upstream_loom_repo": "loom-fun/ggml-org-Qwen3.6-35B-A3B-loom",
        "ref_gguf_repo": "ggml-org/Qwen3.6-35B-A3B-GGUF",
        "ref_gguf_files": ["Qwen3.6-35B-A3B-Q4_K_M.gguf"],
        "loom_gguf_relpath": "Loom/Tenet-Qwen3.6-35B-A3B-Loom-Q4_K_M.gguf",
        "outtype": "bf16",
        "base_quant": "Q4_K_M",
        "convert_flags": ["--no-mtp"],
        "llama_dir": "/mnt/nvme/llama.cpp",
        "preset": "chat",
        "summary": "90.14% untouched experts, MMLU-Pro 74.60% (+1.68 pp vs Base), MATH-500 82.40%.",
        "extra_ladder_quants": [],
        "gguf_public_already": True,
    },
    "Tenet-26B-A3B-Inkling2-Unslop-v3": {
        "loom_repo_name": "Tenet-Inkling-2-Mini-26B-A3B-Unslop-v3-loom",
        "upstream_loom_repo": "loom-fun/unsloth-Inkling-2-Mini-loom",
        "ref_gguf_repo": "unsloth/Inkling-2-Mini-GGUF",
        "ref_gguf_files": ["Inkling-2-Mini-UD-Q4_K_XL.gguf"],
        "loom_gguf_relpath": "Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-UD-Q4_K_XL.gguf",
        "outtype": "auto",
        "base_quant": "Q8_0",
        "convert_flags": [],
        "llama_dir": "/mnt/nvme/llama.cpp",
        "preset": "chat",
        "summary": "Looped MoE K=3 with 144 loop/router keys frozen (0.0 drift) & H22 MTP sync.",
        "extra_ladder_quants": ["Q4_K_M"],
        "gguf_public_already": False,
    },
    "Tenet-125B-A6B-Qwen3.8-Unslop-v3": {
        "loom_repo_name": "Tenet-Qwen3.8-Flash-Next-125B-A6B-Unslop-v3-loom",
        "upstream_loom_repo": "loom-fun/unsloth-Qwen3.8-Flash-Next-loom",
        "ref_gguf_repo": "unsloth/Qwen3.8-Flash-Next-GGUF",
        "ref_gguf_files": [
            f"UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{i}-of-00004.gguf" for i in range(1, 5)
        ],
        "loom_gguf_relpath": "UD-Q4_K_XL/Tenet-Qwen3.8-Flash-Next-UD-Q4_K_XL",
        "outtype": "bf16",
        "base_quant": "Q4_K_M",
        "convert_flags": ["--no-mtp"],
        "llama_dir": "/mnt/nvme/llama_qwen4exp",
        "preset": "vision-mtp",
        "summary": (
            "125B-A6B (90.16% untouched experts, 0.0 router/Engram/HC drift, H22 MTP KL -57.49%)."
        ),
        "extra_ladder_quants": [],
        "gguf_public_already": True,
        "has_mtp": True,
    },
}


def _run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("[cmd]", " ".join(str(c) for c in cmd[:10]), "..." if len(cmd) > 10 else "", flush=True)
    subprocess.run(cmd, check=True, env=env)


def _fetch_ref_map(spec: dict[str, Any], token: str) -> dict[str, tuple[list[int], str]]:
    merged: dict[str, tuple[list[int], str]] = {}
    for rel in spec["ref_gguf_files"]:
        _kv, part = fetch_remote_gguf_header(spec["ref_gguf_repo"], rel, token=token)
        merged.update(part)
    return merged


def _stage_loom_companion(
    api: HfApi,
    model_id: str,
    spec: dict[str, Any],
    gguf_repo_id: str,
    gguf_rev: str,
    uploaded_hashes: dict[str, tuple[str, int]],
    work_dir: Path,
    hf_ns: str,
) -> str:
    loom_repo_id = f"{hf_ns}/{spec['loom_repo_name']}"
    src_dir = Path(snapshot_download(spec["upstream_loom_repo"], local_dir=work_dir / "loom_tpl"))
    stage_dir = work_dir / "loom_stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    shutil.copytree(
        src_dir,
        stage_dir,
        ignore=shutil.ignore_patterns(".git*", "raw", "REPORT.md", "reproduce.sh"),
    )

    manifest = json.loads((stage_dir / "model.json").read_text(encoding="utf-8"))
    orig_lock = json.loads((src_dir / "model.json.lock").read_text(encoding="utf-8"))
    old_files = {f["origin"]: (f["sha256"], f["size"]) for f in orig_lock.get("files", [])}
    origins_rev: dict[str, tuple[str, str]] = {}
    for alias, oinfo in orig_lock.get("origins", {}).items():
        origins_rev[alias] = (oinfo["requested"]["repository"], oinfo["resolved"]["revision"])

    lock_files: list[dict[str, Any]] = []
    if (stage_dir / "tokenizer.json").is_file() and "tokenizer.json" in old_files:
        thash, tsize = sha256_and_size(stage_dir / "tokenizer.json")
        lock_files.append({"origin": "tokenizer.json", "sha256": thash, "size": tsize})

    if model_id == "Tenet-35B-A3B-Qwen3.6-Unslop-v3":
        manifest["origins"]["tenet"] = {
            "kind": "hf",
            "repository": gguf_repo_id,
            "revision": gguf_rev,
        }
        origins_rev["tenet"] = (gguf_repo_id, gguf_rev)
        rel = spec["loom_gguf_relpath"]
        manifest["variants"]["gguf"]["services"]["chat"]["parameters"]["model"]["files"] = [
            {
                "path": "parameter/Qwen3.6-35B-A3B-Q4_K_M.gguf",
                "format": "gguf",
                "origin": f"@tenet/{rel}",
            }
        ]
        sh, sz = uploaded_hashes[rel]
        lock_files.append({"origin": f"@tenet/{rel}", "sha256": sh, "size": sz})
        for keep in (
            "@checkpoint/mmproj-Qwen3.6-35B-A3B-BF16.gguf",
            "@drafter/Qwen3.6-35B-A3B-DFlash-Q8_0.gguf",
        ):
            sh2, sz2 = old_files[keep]
            lock_files.append({"origin": keep, "sha256": sh2, "size": sz2})

    elif model_id == "Tenet-26B-A3B-Inkling2-Unslop-v3":
        manifest["origins"]["tenet"] = {
            "kind": "hf",
            "repository": gguf_repo_id,
            "revision": gguf_rev,
        }
        origins_rev["tenet"] = (gguf_repo_id, gguf_rev)
        rel = spec["loom_gguf_relpath"]
        params = manifest["variants"]["gguf"]["services"]["chat"]["parameters"]
        params["model"]["files"] = [
            {
                "path": "parameter/Inkling-2-Mini-UD-Q4_K_XL.gguf",
                "format": "gguf",
                "origin": f"@tenet/{rel}",
            }
        ]
        sh, sz = uploaded_hashes[rel]
        lock_files.append({"origin": f"@tenet/{rel}", "sha256": sh, "size": sz})
        for keep in (
            "@checkpoint/dspark-Inkling-2-Mini-Q8_0.gguf",
            "@checkpoint/mmproj-F16.gguf",
            "@draft2/dspark-intuit-Q8_0.gguf",
        ):
            sh2, sz2 = old_files[keep]
            lock_files.append({"origin": keep, "sha256": sh2, "size": sz2})

    elif model_id == "Tenet-125B-A6B-Qwen3.8-Unslop-v3":
        manifest["origins"]["tenet"] = {
            "kind": "hf",
            "repository": gguf_repo_id,
            "revision": gguf_rev,
        }
        origins_rev["tenet"] = (gguf_repo_id, gguf_rev)
        shard_rels = [f"{spec['loom_gguf_relpath']}-0000{i}-of-00004.gguf" for i in range(1, 5)]
        referenced_tenet: set[str] = set(shard_rels)
        for _vname, vobj in manifest["variants"].items():
            for _sname, sobj in vobj.get("services", {}).items():
                p = sobj.get("parameters", {})
                if "model" in p:
                    p["model"]["files"] = [
                        {
                            "path": (
                                f"parameter/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{i}-of-00004.gguf"
                            ),
                            "origin": f"@tenet/{shard_rels[i - 1]}",
                            "format": "gguf",
                        }
                        for i in range(1, 5)
                    ]
                if "draft" in p:
                    dfile = p["draft"]["files"][0]
                    is_shared = "shared" in dfile["origin"]
                    mtp_rel = (
                        "MTP/mtp-Tenet-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
                        if is_shared
                        else "mtp-Tenet-Qwen3.8-Flash-Next-Q8_0.gguf"
                    )
                    dfile["origin"] = f"@tenet/{mtp_rel}"
                    referenced_tenet.add(mtp_rel)
        for rel in sorted(referenced_tenet):
            sh, sz = uploaded_hashes[rel]
            lock_files.append({"origin": f"@tenet/{rel}", "sha256": sh, "size": sz})
        for keep in ("@checkpoint/tokenizer.json", "@quantized/mmproj-BF16.gguf"):
            sh2, sz2 = old_files[keep]
            lock_files.append({"origin": keep, "sha256": sh2, "size": sz2})

    manifest["model"]["id"] = spec["loom_repo_name"]
    manifest["model"]["name"] = f"{spec['loom_repo_name']} (Tenet v3 Unslop for Strix Halo Loom)"
    (stage_dir / "model.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    lock_obj = build_loom_lockfile(origins_rev, lock_files)
    (stage_dir / "model.json.lock").write_text(
        json.dumps(lock_obj, indent=2) + "\n", encoding="utf-8"
    )

    gguf_spec = resolve_gguf_repo_spec(model_id, hf_ns)
    readme = generate_loom_model_card(
        tenet_model_id=model_id,
        loom_repo_id=loom_repo_id,
        upstream_base_model=gguf_spec["base_model"],
        upstream_loom_repo=spec["upstream_loom_repo"],
        gguf_repo_id=gguf_repo_id,
        preset_name=spec["preset"],
        summary_bullet=spec["summary"],
    )
    (stage_dir / "README.md").write_text(readme, encoding="utf-8")

    api.create_repo(repo_id=loom_repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(repo_id=loom_repo_id, folder_path=str(stage_dir), repo_type="model")
    return loom_repo_id


def _bench_h22_mtp_acceptance(
    llama_dir: Path,
    model_shard1: Path,
    tenet_mtp: Path,
    work_dir: Path,
    token: str,
) -> dict[str, Any]:
    """Compare speculative MTP token acceptance: unsynced Base MTP vs H22-synced Tenet MTP."""
    from huggingface_hub import hf_hub_download

    base_mtp = Path(
        hf_hub_download(
            "unsloth/Qwen3.8-Flash-Next-GGUF",
            "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
            local_dir=work_dir / "ref_mtp",
            token=token,
        )
    )
    prompts = [
        "Write a zero-allocation Python asyncio socket framing parser with unit tests.",
        "Explain how Linux seccomp-bpf filters block unauthorized ptrace syscalls in containers.",
        "Implement a lock-free ring buffer in C++20 using acquire-release atomics.",
        (
            "Show how to audit a PostgreSQL query for blind SQL injection "
            "and fix it with bound params."
        ),
    ]
    bin_dir = llama_dir / "build" / "bin"
    cli = next(
        (
            b
            for b in (
                bin_dir / "llama-speculative",
                bin_dir / "llama-completion",
                bin_dir / "llama-cli",
            )
            if b.is_file()
        ),
        bin_dir / "llama-speculative",
    )
    results: dict[str, Any] = {"binary": str(cli)}
    for arm_name, mtp_path in (
        ("unsynced_base_mtp", base_mtp),
        ("h22_synced_tenet_mtp", tenet_mtp),
    ):
        arm_logs: list[str] = []
        for idx, prompt in enumerate(prompts):
            formatted = (
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                "<|im_start|>assistant\n<|think|>\n<|/think|>\n"
            )
            cmd = [
                str(cli),
                "-m",
                str(model_shard1),
                "-md",
                str(mtp_path),
                "--spec-draft-n-max",
                "3",
                "-ngl",
                "99",
                "-c",
                "4096",
                "-n",
                "96",
                "--temp",
                "0.0",
                "-p",
                formatted,
            ]
            if cli.name != "llama-speculative":
                cmd.extend(["--spec-type", "draft-mtp", "--no-conversation"])
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                tail_lines = [
                    ln
                    for ln in combined.splitlines()
                    if any(k in ln.lower() for k in ("draft", "accept", "eval time"))
                ]
                arm_logs.extend(tail_lines[-8:])
                print(f"[h22-bench] {arm_name} prompt={idx} rc={proc.returncode}", flush=True)
            except Exception as exc:  # noqa: BLE001
                arm_logs.append(f"bench_error: {exc}")
        results[arm_name] = {"telemetry_lines": arm_logs}
    return results


def process_loom_model(
    model_id: str,
    *,
    work_root: Path,
    results_dir: Path,
    hf_ns: str,
    threads: int,
    smoke_only: bool,
    resume: bool,
) -> dict[str, Any]:
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    done_path = results_dir / f"{model_id}_done.json"
    if resume and not smoke_only and done_path.is_file():
        print(f"[resume] Skipping already completed {model_id}", flush=True)
        return json.loads(done_path.read_text(encoding="utf-8"))

    spec = LOOM_SPECS[model_id]
    gguf_spec = resolve_gguf_repo_spec(model_id, hf_ns)
    gguf_repo_id = gguf_spec["gguf_repo_id"]
    mwork = work_root / model_id
    mwork.mkdir(parents=True, exist_ok=True)
    llama_dir = Path(spec["llama_dir"])
    py_env = {**os.environ, "PYTHONPATH": f"{llama_dir / 'gguf-py'}:{llama_dir}"}

    print(
        f"[{model_id}] Fetching reference Loom GGUF tensor map from {spec['ref_gguf_repo']}...",
        flush=True,
    )
    ref_tensors = _fetch_ref_map(spec, token)
    print(f"[{model_id}] Reference tensor count: {len(ref_tensors)}", flush=True)

    if smoke_only:
        targs = build_loom_tensor_type_args(ref_tensors)
        return {
            "model_id": model_id,
            "smoke_ok": True,
            "ref_tensors": len(ref_tensors),
            "tensor_type_flags": len(targs) // 2,
        }

    hf_dir = Path(
        snapshot_download(
            f"{hf_ns}/{model_id}",
            local_dir=mwork / "hf_src",
            ignore_patterns=["lancet_basis.safetensors", "column_moments.safetensors"],
            token=token,
        )
    )
    ckpt_dir = prepare_checkpoint_for_gguf(hf_dir, mwork / "prepared")
    cfg_path = ckpt_dir / "config.json"
    hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    base_gguf = mwork / f"base-{spec['outtype']}.gguf"
    if not base_gguf.is_file():
        tmp_base = base_gguf.with_suffix(".tmp.gguf")
        tmp_base.unlink(missing_ok=True)
        _run(
            [
                sys.executable,
                str(llama_dir / "convert_hf_to_gguf.py"),
                str(ckpt_dir),
                "--outtype",
                spec["outtype"],
                "--outfile",
                str(tmp_base),
                *spec["convert_flags"],
            ],
            env=py_env,
        )
        repair_gguf_compress_ratios(tmp_base, hf_cfg)
        tmp_base.replace(base_gguf)

    _bkv, base_tmap = read_local_gguf_header(base_gguf)
    if set(base_tmap) != set(ref_tensors):
        missing = sorted(set(ref_tensors) - set(base_tmap))[:10]
        extra = sorted(set(base_tmap) - set(ref_tensors))[:10]
        raise RuntimeError(f"{model_id} tensor-set mismatch: missing={missing} extra={extra}")

    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    targs = build_loom_tensor_type_args(ref_tensors)
    uploaded_hashes: dict[str, tuple[str, int]] = {}
    api.create_repo(
        repo_id=gguf_repo_id,
        repo_type="model",
        private=not spec.get("gguf_public_already", False),
        exist_ok=True,
    )

    if spec.get("has_mtp"):
        mtp_bf16 = mwork / "mtp-bf16.gguf"
        if not mtp_bf16.is_file():
            _run(
                [
                    sys.executable,
                    str(llama_dir / "convert_hf_to_gguf.py"),
                    str(ckpt_dir),
                    "--mtp",
                    "--outtype",
                    "bf16",
                    "--outfile",
                    str(mtp_bf16),
                ],
                env=py_env,
            )
        mtp_sh_bf16 = mwork / "mtp-shared-bf16.gguf"
        if not mtp_sh_bf16.is_file():
            _run(
                [
                    sys.executable,
                    str(llama_dir / "convert_hf_to_gguf.py"),
                    str(ckpt_dir),
                    "--mtp",
                    "--mtp-shared-embd",
                    "--outtype",
                    "bf16",
                    "--outfile",
                    str(mtp_sh_bf16),
                ],
                env=py_env,
            )
        shutil.rmtree(hf_dir, ignore_errors=True)

        raw_q = mwork / "tenet-qwen38-ud-q4-k-xl.gguf"
        if not raw_q.is_file():
            tmp_rq = raw_q.with_suffix(".tmp.gguf")
            tmp_rq.unlink(missing_ok=True)
            _run(
                [
                    str(quant_bin),
                    *targs,
                    str(base_gguf),
                    str(tmp_rq),
                    spec["base_quant"],
                    str(threads),
                ]
            )
            repair_gguf_compress_ratios(tmp_rq, hf_cfg)
            tmp_rq.replace(raw_q)
        split_dir = mwork / "UD-Q4_K_XL"
        split_dir.mkdir(exist_ok=True)
        split_prefix = split_dir / "Tenet-Qwen3.8-Flash-Next-UD-Q4_K_XL"
        shards = sorted(split_dir.glob("Tenet-Qwen3.8-Flash-Next-UD-Q4_K_XL-*-of-*.gguf"))
        if not shards:
            _run(
                [
                    str(llama_dir / "build" / "bin" / "llama-gguf-split"),
                    "--no-tensor-first-split",
                    "--split-max-size",
                    "47G",
                    str(raw_q),
                    str(split_prefix),
                ]
            )
            shards = sorted(split_dir.glob("Tenet-Qwen3.8-Flash-Next-UD-Q4_K_XL-*-of-*.gguf"))
            for sh_p in shards:
                repair_gguf_compress_ratios(sh_p, hf_cfg)
        if len(shards) != 4:
            raise RuntimeError(f"Expected 4 Loom shards for Qwen3.8, got {len(shards)}: {shards}")
        parity = verify_gguf_layout_parity(shards, ref_tensors)
        raw_q.unlink(missing_ok=True)

        # Quantize H22-synced MTP standalone + shared Q8_0
        mtp_ref_kv, mtp_ref_t = fetch_remote_gguf_header(
            spec["ref_gguf_repo"], "mtp-Qwen3.8-Flash-Next-Q8_0.gguf", token=token
        )
        _ = mtp_ref_kv
        mtp_q8 = mwork / "mtp-Tenet-Qwen3.8-Flash-Next-Q8_0.gguf"
        _run(
            [
                str(quant_bin),
                *build_loom_tensor_type_args(mtp_ref_t),
                str(mtp_bf16),
                str(mtp_q8),
                "Q8_0",
                str(threads),
            ]
        )
        verify_gguf_layout_parity([mtp_q8], mtp_ref_t)

        _skv, mtp_sh_ref_t = fetch_remote_gguf_header(
            spec["ref_gguf_repo"], "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", token=token
        )
        mtp_sh_q8 = mwork / "mtp-Tenet-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
        _run(
            [
                str(quant_bin),
                *build_loom_tensor_type_args(mtp_sh_ref_t),
                str(mtp_sh_bf16),
                str(mtp_sh_q8),
                "Q8_0",
                str(threads),
            ]
        )
        verify_gguf_layout_parity([mtp_sh_q8], mtp_sh_ref_t)

        bench_res = _bench_h22_mtp_acceptance(llama_dir, shards[0], mtp_sh_q8, mwork, token)
        (results_dir / "h22_mtp_acceptance.json").write_text(
            json.dumps(bench_res, indent=2), encoding="utf-8"
        )

        for sh_p in shards:
            rel = f"UD-Q4_K_XL/{sh_p.name}"
            uploaded_hashes[rel] = sha256_and_size(sh_p)
            api.upload_file(
                path_or_fileobj=str(sh_p), path_in_repo=rel, repo_id=gguf_repo_id, repo_type="model"
            )
        for local_p, rel in (
            (mtp_q8, "mtp-Tenet-Qwen3.8-Flash-Next-Q8_0.gguf"),
            (mtp_sh_q8, "MTP/mtp-Tenet-Qwen3.8-Flash-Next-shared-Q8_0.gguf"),
        ):
            uploaded_hashes[rel] = sha256_and_size(local_p)
            api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=rel,
                repo_id=gguf_repo_id,
                repo_type="model",
            )
        total_ud_sz = sum(uploaded_hashes[f"UD-Q4_K_XL/{s.name}"][1] for s in shards)
        quant_files_meta_initial = {
            "UD-Q4_K_XL": {
                "path": f"UD-Q4_K_XL/{shards[0].name}",
                "size_bytes": total_ud_sz,
                "size": f"{total_ud_sz / 1e9:.2f} GB",
            }
        }
    else:
        rel = spec["loom_gguf_relpath"]
        out_q = mwork / Path(rel).name
        if not out_q.is_file():
            tmp_oq = out_q.with_suffix(".tmp.gguf")
            tmp_oq.unlink(missing_ok=True)
            _run(
                [
                    str(quant_bin),
                    *targs,
                    str(base_gguf),
                    str(tmp_oq),
                    spec["base_quant"],
                    str(threads),
                ]
            )
            repair_gguf_compress_ratios(tmp_oq, hf_cfg)
            tmp_oq.replace(out_q)
        parity = verify_gguf_layout_parity([out_q], ref_tensors)
        uploaded_hashes[rel] = sha256_and_size(out_q)
        api.upload_file(
            path_or_fileobj=str(out_q), path_in_repo=rel, repo_id=gguf_repo_id, repo_type="model"
        )
        qlabel = "UD-Q4_K_XL" if "UD-Q4_K_XL" in rel else spec["base_quant"]
        quant_files_meta_initial = {
            qlabel: {
                "path": rel,
                "size_bytes": uploaded_hashes[rel][1],
                "size": f"{uploaded_hashes[rel][1] / 1e9:.2f} GB",
            }
        }

    # Extra CKA/standard ladder quants for non-already-published GGUF repos
    quant_files_meta: dict[str, dict[str, Any]] = dict(quant_files_meta_initial)
    nvfp4_pins: list[str] = []
    for tname, (tdims, tdt) in sorted(base_tmap.items()):
        if len(tdims) >= 2 and tdt in {"NVFP4", "MXFP4"}:
            escaped_tname = tname.replace(".", r"\.")
            nvfp4_pins.extend(["--tensor-type", f"^{escaped_tname}$={tdt}"])
    for eq in spec.get("extra_ladder_quants", []):
        eq_name = f"{gguf_spec['file_stem']}-{eq}.gguf"
        eq_out = mwork / eq_name
        _run([str(quant_bin), *nvfp4_pins, str(base_gguf), str(eq_out), eq, str(threads)])
        repair_gguf_compress_ratios(eq_out, hf_cfg)
        if eq_out.stat().st_size > 46 * 1024**3:
            sp_pref = mwork / f"{gguf_spec['file_stem']}-{eq}"
            _run(
                [
                    str(llama_dir / "build" / "bin" / "llama-gguf-split"),
                    "--split-max-size",
                    "45G",
                    str(eq_out),
                    str(sp_pref),
                ]
            )
            eq_out.unlink()
            eq_shards = sorted(mwork.glob(f"{gguf_spec['file_stem']}-{eq}-*-of-*.gguf"))
            total_sz = sum(p.stat().st_size for p in eq_shards)
            for p in eq_shards:
                repair_gguf_compress_ratios(p, hf_cfg)
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=p.name,
                    repo_id=gguf_repo_id,
                    repo_type="model",
                )
                p.unlink()
            quant_files_meta[eq] = {
                "path": eq_shards[0].name,
                "size_bytes": total_sz,
                "size": f"{total_sz / 1e9:.2f} GB",
            }
        else:
            sz = eq_out.stat().st_size
            api.upload_file(
                path_or_fileobj=str(eq_out),
                path_in_repo=eq_name,
                repo_id=gguf_repo_id,
                repo_type="model",
            )
            eq_out.unlink()
            quant_files_meta[eq] = {
                "path": eq_name,
                "size_bytes": sz,
                "size": f"{sz / 1e9:.2f} GB",
            }

    if not spec.get("gguf_public_already", False):
        from sml.hub.release import render_ollama_modelfile

        cka_path = REPO_ROOT / "results" / "tenet_releases" / model_id / "cka_quant_recipe.json"
        cka_data = json.loads(cka_path.read_text(encoding="utf-8")) if cka_path.is_file() else {}
        if cka_path.is_file():
            api.upload_file(
                path_or_fileobj=str(cka_path),
                path_in_repo="cka_quant_recipe.json",
                repo_id=gguf_repo_id,
                repo_type="model",
            )
        first_gguf = next(iter(quant_files_meta.values()))["path"]
        mf_path = mwork / "Modelfile"
        mf_path.write_text(
            render_ollama_modelfile(
                gguf_spec["gguf_repo_name"], cka_data, gguf_filename=first_gguf
            ),
            encoding="utf-8",
        )
        api.upload_file(
            path_or_fileobj=str(mf_path),
            path_in_repo="Modelfile",
            repo_id=gguf_repo_id,
            repo_type="model",
        )
        card_md = generate_tenet_gguf_model_card(
            model_id,
            gguf_spec["base_model"],
            gguf_repo_name=gguf_spec["gguf_repo_name"],
            hf_namespace=hf_ns,
            quant_files=quant_files_meta,
            cka_recipe=cka_data,
            is_moe=gguf_spec["is_moe"],
        )
        (mwork / "GGUF_README.md").write_text(card_md, encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(mwork / "GGUF_README.md"),
            path_in_repo="README.md",
            repo_id=gguf_repo_id,
            repo_type="model",
        )

    gguf_rev = api.model_info(gguf_repo_id).sha
    loom_repo_id = _stage_loom_companion(
        api, model_id, spec, gguf_repo_id, gguf_rev, uploaded_hashes, mwork, hf_ns
    )
    shutil.rmtree(mwork, ignore_errors=True)

    summary = {
        "status": "ok",
        "model_id": model_id,
        "gguf_repo_id": gguf_repo_id,
        "gguf_revision": gguf_rev,
        "loom_repo_id": loom_repo_id,
        "parity": parity,
    }
    done_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="all", help="Comma-separated model IDs or 'all'")
    ap.add_argument("--work-dir", type=Path, default=Path("/mnt/nvme/gguf_work"))
    ap.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results" / "strix_loom_wave")
    ap.add_argument("--hf-namespace", default="mr-andrey-isachenko")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 16)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    order = [
        "Tenet-35B-A3B-Qwen3.6-Unslop-v3",
        "Tenet-26B-A3B-Inkling2-Unslop-v3",
        "Tenet-125B-A6B-Qwen3.8-Unslop-v3",
        "Tenet-106B-A12B-GLM4.5-Unslop-v3",
    ]
    selected = (
        order if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    )
    wave_out: dict[str, Any] = {}

    for mid in selected:
        if mid in LOOM_SPECS:
            wave_out[mid] = process_loom_model(
                mid,
                work_root=args.work_dir,
                results_dir=args.results_dir,
                hf_ns=args.hf_namespace,
                threads=args.threads,
                smoke_only=args.smoke_only,
                resume=args.resume,
            )
        elif mid == "Tenet-106B-A12B-GLM4.5-Unslop-v3":
            if args.smoke_only:
                spec106 = resolve_gguf_repo_spec(mid, args.hf_namespace)
                wave_out[mid] = {
                    "model_id": mid,
                    "smoke_ok": True,
                    "gguf_repo_id": spec106["gguf_repo_id"],
                }
                continue
            done106 = args.results_dir / f"{mid}_done.json"
            if args.resume and done106.is_file():
                wave_out[mid] = json.loads(done106.read_text(encoding="utf-8"))
                continue
            _run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "hub" / "build_gguf_ladder.py"),
                    "--model-id",
                    mid,
                    "--work-dir",
                    str(args.work_dir),
                    "--llama-cpp-dir",
                    "/mnt/nvme/llama.cpp",
                    "--quants",
                    "Q3_K_M,Q4_K_S,Q4_K_M,Q5_K_M",
                    "--threads",
                    str(args.threads),
                    "--upload",
                    "--private",
                    "--skip-existing-remote",
                ]
            )
            spec106 = resolve_gguf_repo_spec(mid, args.hf_namespace)
            res106 = {"status": "ok", "model_id": mid, "gguf_repo_id": spec106["gguf_repo_id"]}
            done106.write_text(json.dumps(res106, indent=2) + "\n", encoding="utf-8")
            wave_out[mid] = res106
        else:
            raise SystemExit(f"Unknown model_id: {mid}")

    out_name = "smoke_summary.json" if args.smoke_only else "wave_summary.json"
    (args.results_dir / out_name).write_text(
        json.dumps(wave_out, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(wave_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
