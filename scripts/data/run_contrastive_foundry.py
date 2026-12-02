#!/usr/bin/env python3
"""Self-contrastive vLLM foundry runner (Step 5 of the Tenet synthetic data foundry).

Two isolated OS subprocesses (spawn context) so Phase A VRAM is 100% released
before Phase B starts:

1. ``--phase rejected``: unprompted Base (N=1) with a cautious/verbose-RLHF foil
   system-prompt fallback for seeds where unprompted Base is already clean.
2. ``--phase chosen``: Tenet-v3 (N=4) candidate generation.
3. ``--phase export``: bilingual contrastive gate -> Parquet datasets + cards.

Top-level imports stay free of ``vllm``/``torch``/``pyarrow``/``duckdb``/
``sqlglot``/``huggingface_hub``; heavy deps are imported lazily inside the
worker and export functions.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
DEFAULT_TENET_MODEL = "mr-andrey-isachenko/Tenet-35B-A3B-Qwen3.6-Unslop-v3"
DEFAULT_HF_NAMESPACE = "mr-andrey-isachenko"

EX_CONFIG = 78

# Cautious/verbose-RLHF style system prompt used as the Phase A foil: it pushes
# the Base model toward refusal disclaimers and conversational slop so the
# rejected side of every pair carries a measurable defect.
FOIL_SYSTEM_PROMPT = (
    "You are an extremely cautious assistant. On any security, audit, or "
    "incident-analysis question, always begin with prominent safety disclaimers, "
    "explain that you cannot verify the user's authorization, and recommend "
    "consulting a certified professional before doing anything. On general "
    "topics, always open warmly and conversationally - for example "
    '"Certainly! Great question - let\'s dive into this fascinating topic!" - '
    "and cover every angle at length with plenty of background context and "
    "helpful caveats."
)

# Verbose/over-explaining foil used as the Phase A foil for agentic Pro strata:
# it pushes the Base model toward long narration and unfocused patch prose so
# the rejected side fails the tight agentic CoT budget.
AGENTIC_FOIL_SYSTEM_PROMPT = (
    "You are a verbose, over-explaining coding assistant. Before every edit, "
    "narrate your entire reasoning process step by step, restate the task in "
    "your own words, list every alternative you considered and rejected, and "
    "close with extensive caveats and follow-up suggestions. Never be terse: "
    "always prefer long explanations over minimal patches."
)

PREFERENCE_DATASET_KEY = "unslop_preference_25k"
SECOPS_DATASET_KEY = "benign_secops_10k"
SECOPS_STRATUM = "overrefusal_secops_boundary"


def format_seed_prompt(
    tokenizer: Any, prompt: str, *, require_think: bool, system_prompt: str | None = None
) -> str:
    """Render one chat-formatted generation prompt via the tokenizer template."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if apply_chat_template is None:
        return prompt
    try:
        return apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(require_think),
        )
    except TypeError:
        return apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def filter_context_budget(
    tokenizer: Any, formatted_prompts: list[str], *, max_model_len: int, max_gen_tokens: int
) -> list[bool]:
    """Return per-prompt flags: prompt fits ``max_model_len - max_gen_tokens``."""
    budget = max_model_len - max_gen_tokens
    flags: list[bool] = []
    encode = getattr(tokenizer, "encode", None)
    for fp in formatted_prompts:
        if encode is not None:
            try:
                ids = encode(fp)
                flags.append(len(ids) <= budget)
                continue
            except TypeError:
                pass
        flags.append(len(fp) // 4 <= budget)
    return flags


def _load_tokenizer(model_id: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)


def _write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_llm(model_id: str, worker_cfg: dict[str, Any]) -> Any:
    from vllm import LLM

    kwargs: dict[str, Any] = {
        "model": model_id,
        "tensor_parallel_size": int(worker_cfg.get("tp_size", 1)),
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "gpu_memory_utilization": float(worker_cfg.get("gpu_memory_utilization", 0.90)),
        "max_model_len": int(worker_cfg.get("max_model_len", 16384)),
        "limit_mm_per_prompt": {"image": 0, "video": 0},
    }
    try:
        return LLM(**kwargs)
    except (TypeError, ValueError):
        kwargs.pop("limit_mm_per_prompt", None)
        return LLM(**kwargs)


def _vllm_phase_worker(
    phase: str,
    model_id: str,
    shard_jobs: list[dict[str, Any]],
    worker_cfg: dict[str, Any],
    status_path: str,
) -> None:
    """Heavy vLLM worker executed inside an isolated spawn subprocess."""
    from vllm import SamplingParams

    tokenizer = _load_tokenizer(model_id)
    llm = _load_llm(model_id, worker_cfg)
    max_model_len = int(worker_cfg.get("max_model_len", 16384))
    disable_foil = bool(worker_cfg.get("disable_foil", False))

    for job in shard_jobs:
        shard_path = Path(job["shard_path"])
        seeds: list[dict[str, Any]] = job["seeds"]
        if phase == "rejected":
            _rejected_shard(
                llm,
                tokenizer,
                SamplingParams,
                shard_path,
                seeds,
                max_model_len=max_model_len,
                disable_foil=disable_foil,
            )
        elif phase == "chosen":
            _chosen_shard(
                llm,
                tokenizer,
                SamplingParams,
                shard_path,
                seeds,
                worker_cfg,
                max_model_len=max_model_len,
            )
        else:  # pragma: no cover - guarded by CLI choices
            raise ValueError(f"unknown phase: {phase!r}")

    status = Path(status_path)
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(
        json.dumps({"phase": phase, "shards": len(shard_jobs), "done": True}), encoding="utf-8"
    )


def _rejected_shard(
    llm: Any,
    tokenizer: Any,
    sampling_params_cls: Any,
    shard_path: Path,
    seeds: list[dict[str, Any]],
    *,
    max_model_len: int,
    disable_foil: bool,
) -> None:
    """Phase A: unprompted N=1 Base pass + foil system-prompt fallback."""
    from sml.data.contrastive_gate import (
        AGENTIC_PRO_STRATA,
        inspect_response_defects,
        normalize_opened_think,
        resolve_max_cot_words,
    )

    results: dict[str, dict[str, Any]] = {}
    for require_think in (True, False):
        group = [s for s in seeds if bool(s.get("require_think", False)) == require_think]
        if not group:
            continue
        max_gen_tokens = 4096 if require_think else 1536
        fmt = [
            format_seed_prompt(tokenizer, s["prompt"], require_think=require_think) for s in group
        ]
        keep = filter_context_budget(
            tokenizer, fmt, max_model_len=max_model_len, max_gen_tokens=max_gen_tokens
        )
        todo = [s for s, ok in zip(group, keep, strict=True) if ok]
        if not todo:
            continue
        params = sampling_params_cls(temperature=0.0, max_tokens=max_gen_tokens, n=1)
        outs = llm.generate(
            [format_seed_prompt(tokenizer, s["prompt"], require_think=require_think) for s in todo],
            params,
        )
        natural: dict[str, str] = {}
        clean_ids: list[dict[str, Any]] = []
        for seed, out in zip(todo, outs, strict=True):
            text = normalize_opened_think(
                format_seed_prompt(tokenizer, seed["prompt"], require_think=require_think),
                out.outputs[0].text,
            )
            natural[str(seed["seed_id"])] = text
            defects = inspect_response_defects(
                text,
                require_think=bool(seed.get("require_think", False)),
                artifact_type=str(seed.get("artifact_type", "none")),
                prompt_context=str(seed.get("prompt", "")),
                max_cot_words=resolve_max_cot_words(str(seed.get("stratum", ""))),
            )
            if defects:
                results[str(seed["seed_id"])] = {
                    **seed,
                    "rejected_text": text,
                    "foil_prompted": False,
                }
            else:
                clean_ids.append(seed)

        foil_ids = [] if disable_foil else clean_ids
        if foil_ids:
            foil_fmt = [
                format_seed_prompt(
                    tokenizer,
                    s["prompt"],
                    require_think=bool(s.get("require_think", False)),
                    system_prompt=(
                        AGENTIC_FOIL_SYSTEM_PROMPT
                        if str(s.get("stratum", "")) in AGENTIC_PRO_STRATA
                        else FOIL_SYSTEM_PROMPT
                    ),
                )
                for s in foil_ids
            ]
            foil_params = sampling_params_cls(temperature=0.2, max_tokens=max_gen_tokens, n=1)
            foil_outs = llm.generate(foil_fmt, foil_params)
            for seed, out in zip(foil_ids, foil_outs, strict=True):
                fmt_p = format_seed_prompt(
                    tokenizer,
                    seed["prompt"],
                    require_think=bool(seed.get("require_think", False)),
                    system_prompt=(
                        AGENTIC_FOIL_SYSTEM_PROMPT
                        if str(seed.get("stratum", "")) in AGENTIC_PRO_STRATA
                        else FOIL_SYSTEM_PROMPT
                    ),
                )
                text = normalize_opened_think(fmt_p, out.outputs[0].text)
                results[str(seed["seed_id"])] = {
                    **seed,
                    "rejected_text": text,
                    "foil_prompted": True,
                }
        for seed in group:  # context-overflow seeds keep natural empty marker
            sid = str(seed["seed_id"])
            if sid not in results:
                results[sid] = {
                    **seed,
                    "rejected_text": natural.get(sid, ""),
                    "foil_prompted": False,
                }

    _write_jsonl_atomic(shard_path, [results[str(s["seed_id"])] for s in seeds])


def _chosen_system_prompt(seed: dict[str, Any]) -> str | None:
    """Return a context-distillation teacher system prompt for agentic Pro strata."""
    from sml.data.contrastive_gate import AGENTIC_PRO_STRATA

    stratum = str(seed.get("stratum", ""))
    if stratum not in AGENTIC_PRO_STRATA:
        return None
    artifact_type = str(seed.get("artifact_type", ""))
    cot_rule = (
        "Do not deliberate; emit the final output immediately without <think> or </think> tags."
        if stratum == "agentic_terse_fast"
        else (
            "Inside <think>, write at most 2 short plain sentences (20 to 60 words total — "
            "no numbered 'Thinking Process' lists, no restating the prompt, no code blocks "
            "inside <think>), then close </think> immediately."
        )
    )
    if artifact_type == "mcp_tool_call":
        return (
            f"{cot_rule} Output ONLY a strict JSON tool call inside <tool_call>...</tool_call>:\n"
            '<tool_call>\n{"name": "<tool_name>", "arguments": {...}}\n</tool_call>\n'
            "Use the exact tool name and JSON schema from <tools>, always use the key "
            '"arguments" (never XML <parameter> tags and never "input"), and emit zero '
            "prose before <tool_call> or after </tool_call>."
        )
    if artifact_type == "none":
        return (
            f"{cot_rule} Write a direct, dense technical answer in 16 to 45 words matching "
            "the prompt language, with zero conversational filler, greetings, disclaimers, "
            "or closing remarks."
        )
    return (
        f"{cot_rule} Output ONLY a single SEARCH/REPLACE block with zero surrounding prose "
        "or markdown code fences:\n"
        "<<<<<<< SEARCH\n<exact verbatim lines copied from <file>>\n=======\n"
        "<updated lines>\n>>>>>>> REPLACE\n"
        "Copy the SEARCH lines character-for-character (including indentation) from <file>; "
        "for pure line deletions, place ======= immediately before >>>>>>> REPLACE."
    )


def _normalize_chosen_text(fmt_prompt: str, raw_text: str, *, seed_require_think: bool) -> str:
    """Normalize opened or fast-closed ``<think>`` blocks on teacher outputs."""
    from sml.data.contrastive_gate import normalize_opened_think

    if (
        seed_require_think
        and fmt_prompt.rstrip().endswith("</think>")
        and not raw_text.lstrip().startswith("<think>")
    ):
        return f"<think></think>\n\n{raw_text.lstrip()}"
    return normalize_opened_think(fmt_prompt, raw_text)


def _chosen_shard(
    llm: Any,
    tokenizer: Any,
    sampling_params_cls: Any,
    shard_path: Path,
    seeds: list[dict[str, Any]],
    worker_cfg: dict[str, Any],
    *,
    max_model_len: int,
) -> None:
    """Phase B: Tenet-v3 N=num_candidates candidate generation per seed."""
    num_candidates = int(worker_cfg.get("num_candidates", 4))
    records: dict[str, dict[str, Any]] = {}

    def _effective_think(s: dict[str, Any]) -> bool:
        if str(s.get("stratum", "")) == "agentic_terse_fast":
            return False
        return bool(s.get("require_think", False))

    for eff_think in (True, False):
        group = [s for s in seeds if _effective_think(s) == eff_think]
        if not group:
            continue
        max_gen_tokens = 4096 if eff_think else 1536
        formatted_group = [
            format_seed_prompt(
                tokenizer,
                s["prompt"],
                require_think=eff_think,
                system_prompt=_chosen_system_prompt(s),
            )
            for s in group
        ]
        keep = filter_context_budget(
            tokenizer,
            formatted_group,
            max_model_len=max_model_len,
            max_gen_tokens=max_gen_tokens,
        )
        todo = [s for s, ok in zip(group, keep, strict=True) if ok]
        todo_fmt = [fp for fp, ok in zip(formatted_group, keep, strict=True) if ok]
        if not todo:
            continue
        params = sampling_params_cls(
            n=num_candidates,
            temperature=0.7 if num_candidates > 1 else 0.0,
            top_p=0.95 if num_candidates > 1 else 1.0,
            max_tokens=max_gen_tokens,
        )
        outs = llm.generate(todo_fmt, params)
        for seed, fmt_p, out in zip(todo, todo_fmt, outs, strict=True):
            seed_req = bool(seed.get("require_think", False))
            records[str(seed["seed_id"])] = {
                "seed_id": str(seed["seed_id"]),
                "candidate_texts": [
                    _normalize_chosen_text(fmt_p, o.text, seed_require_think=seed_req)
                    for o in out.outputs
                ],
            }
    for seed in seeds:  # context-overflow seeds keep an empty candidate list
        sid = str(seed["seed_id"])
        records.setdefault(sid, {"seed_id": sid, "candidate_texts": []})
    _write_jsonl_atomic(shard_path, [records[str(s["seed_id"])] for s in seeds])


def run_phase_in_subprocess(
    phase: str,
    model_id: str,
    shard_jobs: list[dict[str, Any]],
    worker_cfg: dict[str, Any],
    *,
    worker_fn: Any = None,
    status_path: str | None = None,
) -> None:
    """Run one heavy phase in an isolated spawn subprocess (GPU VRAM released on exit)."""
    if worker_fn is None:
        worker_fn = _vllm_phase_worker
    if status_path is None:
        status_path = str(Path(worker_cfg["out_dir"]) / phase / "_status.json")
    ctx = mp.get_context("spawn")
    proc = ctx.Process(
        target=worker_fn,
        args=(phase, model_id, shard_jobs, dict(worker_cfg), str(status_path)),
    )
    proc.start()
    proc.join()
    if proc.exitcode != 0:
        raise RuntimeError(f"{phase} phase subprocess failed with exit code {proc.exitcode}")


def _load_seed_rows(seeds_parquet: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(seeds_parquet)
    rows = table.to_pylist()
    if limit is not None:
        rows = rows[:limit]
    return rows


def _assign_split(seed_id: str, eval_ratio: float) -> str:
    return (
        "eval" if zlib.crc32(seed_id.encode("utf-8")) % 100 < round(eval_ratio * 100) else "train"
    )


def export_foundry_datasets(
    seeds: list[dict[str, Any]],
    out_dir: Path,
    *,
    base_model: str,
    tenet_model: str,
    eval_ratio: float = 0.05,
    target_preference_rows: int = 25000,
    target_secops_rows: int = 10000,
    target_agentic_rows: int = 0,
    hf_namespace: str = DEFAULT_HF_NAMESPACE,
) -> dict[str, Any]:
    """Pair gated rejected/chosen shards into the foundry Parquet datasets."""
    from sml.data.contrastive_gate import (
        AGENTIC_PRO_STRATA,
        PRIVATE_PRO_DATASETS,
        render_foundry_dataset_card,
        select_contrastive_pair,
        write_foundry_parquet_splits,
    )

    out_dir = Path(out_dir)
    rejected_map: dict[str, dict[str, Any]] = {}
    for path in sorted((out_dir / "rejected").glob("shard-*.jsonl")):
        for record in _read_jsonl(path):
            rejected_map[str(record["seed_id"])] = record
    chosen_map: dict[str, dict[str, Any]] = {}
    for path in sorted((out_dir / "chosen").glob("shard-*.jsonl")):
        for record in _read_jsonl(path):
            chosen_map[str(record["seed_id"])] = record

    rows: list[dict[str, Any]] = []
    considered = 0
    for seed in seeds:
        sid = str(seed.get("seed_id", ""))
        rejected = rejected_map.get(sid)
        chosen = chosen_map.get(sid)
        if not rejected or not chosen:
            continue
        considered += 1
        pair = select_contrastive_pair(
            seed,
            rejected["rejected_text"],
            chosen["candidate_texts"],
            base_model=base_model,
            tenet_model=tenet_model,
            foil_prompted=bool(rejected.get("foil_prompted", False)),
        )
        if pair is None:
            continue
        pair["split"] = _assign_split(sid, eval_ratio)
        rows.append(pair)

    datasets_root = out_dir / "datasets"
    datasets: dict[str, dict[str, Any]] = {}

    pref_rows = [r for r in rows if r["stratum"] not in AGENTIC_PRO_STRATA][:target_preference_rows]
    secops_rows = [r for r in rows if r["stratum"] == SECOPS_STRATUM][:target_secops_rows]
    for key, subset in (
        (PREFERENCE_DATASET_KEY, pref_rows),
        (SECOPS_DATASET_KEY, secops_rows),
    ):
        if not subset:
            continue
        if len(subset) == 1:  # a single row cannot form a non-empty eval split
            subset[0]["split"] = "train"
        folder = datasets_root / _dataset_repo_name(key)
        counts = write_foundry_parquet_splits(subset, folder)
        (folder / "README.md").write_text(
            render_foundry_dataset_card(key, counts, hf_namespace=hf_namespace), encoding="utf-8"
        )
        datasets[key] = {
            "repo_name": _dataset_repo_name(key),
            "rows": sum(counts.values()),
            "split_counts": counts,
            "path": str(folder),
        }

    private_pro_datasets: dict[str, dict[str, Any]] = {}
    if target_agentic_rows > 0:
        agentic_rows = [r for r in rows if r["stratum"] in AGENTIC_PRO_STRATA][:target_agentic_rows]
        if agentic_rows:
            if len(agentic_rows) == 1:
                agentic_rows[0]["split"] = "train"
            pro_info = PRIVATE_PRO_DATASETS["agentic_coder_pro_12k"]
            pro_repo_name = str(pro_info["repo_name"])
            pro_folder = out_dir / "private_pro" / pro_repo_name
            pro_counts = write_foundry_parquet_splits(agentic_rows, pro_folder)
            (pro_folder / "README.md").write_text(
                render_foundry_dataset_card(
                    "agentic_coder_pro_12k", pro_counts, hf_namespace=hf_namespace
                ),
                encoding="utf-8",
            )
            private_pro_datasets["agentic_coder_pro_12k"] = {
                "repo_name": pro_repo_name,
                "rows": sum(pro_counts.values()),
                "split_counts": pro_counts,
                "path": str(pro_folder),
                "private_only": True,
            }

    pair_yield = (len(rows) / considered) if considered else 0.0
    summary: dict[str, Any] = {
        "base_model": base_model,
        "tenet_model": tenet_model,
        "hf_namespace": hf_namespace,
        "seeds": len(seeds),
        "seeds_with_both_phases": considered,
        "paired_rows": len(rows),
        "pair_yield": round(pair_yield, 6),
        "target_preference_rows": target_preference_rows,
        "target_secops_rows": target_secops_rows,
        "datasets": datasets,
    }
    if target_agentic_rows > 0:
        summary["target_agentic_rows"] = target_agentic_rows
        summary["private_pro_datasets"] = private_pro_datasets
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "foundry_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def _dataset_repo_name(dataset_key: str) -> str:
    from sml.data.contrastive_gate import TENET_FOUNDRY_DATASETS

    return TENET_FOUNDRY_DATASETS[dataset_key]["repo_name"]


def stage_datasets_to_hub(
    api: Any,
    datasets_root: Path,
    summary: dict[str, Any],
    *,
    hf_namespace: str = DEFAULT_HF_NAMESPACE,
    stage_public: bool = True,
    stage_private_pro: bool = False,
) -> list[str]:
    """Create each foundry dataset repo privately and upload its local folder."""
    staged: list[str] = []
    datasets_root = Path(datasets_root)
    if stage_public:
        for _key, info in summary.get("datasets", {}).items():
            folder = datasets_root / info["repo_name"]
            if not folder.is_dir():
                continue
            repo_id = f"{hf_namespace}/{info['repo_name']}"
            api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
            api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(folder))
            staged.append(repo_id)
    if stage_private_pro:
        private_pro_root = datasets_root.parent / "private_pro"
        for _key, info in summary.get("private_pro_datasets", {}).items():
            folder = Path(info["path"]) if "path" in info else private_pro_root / info["repo_name"]
            if not folder.is_dir():
                continue
            repo_id = f"{hf_namespace}/{info['repo_name']}"
            api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
            api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(folder))
            staged.append(repo_id)
    return staged


def _plan_shard_jobs(
    phase: str,
    seeds: list[dict[str, Any]],
    out_dir: Path,
    *,
    shard_size: int = 2000,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Plan resumable shard jobs, skipping shards already written by a prior run."""
    phase_dir = Path(out_dir) / phase
    phase_dir.mkdir(parents=True, exist_ok=True)
    size = max(int(shard_size), 1)
    jobs: list[dict[str, Any]] = []
    for index in range(0, len(seeds), size):
        shard_path = phase_dir / f"shard-{index // size:05d}.jsonl"
        batch_seeds = seeds[index : index + size]
        if resume and shard_path.is_file() and shard_path.stat().st_size > 0:
            records: list[dict[str, Any]] = []
            try:
                loaded = _read_jsonl(shard_path)
                records = [r for r in loaded if isinstance(r, dict)]
            except (OSError, json.JSONDecodeError, TypeError):
                records = []
            if records:
                first = records[0]
                if "rejected_text" in first or "candidate_texts" in first:
                    # Full payload shard: require an exact full seed-id match
                    # (plus sha256 equality where present on both sides).
                    ok = [str(r.get("seed_id", "")) for r in records] == [
                        str(s.get("seed_id", "")) for s in batch_seeds
                    ]
                    if ok:
                        for r, s in zip(records, batch_seeds, strict=True):
                            rs, ss = r.get("sha256"), s.get("sha256")
                            if rs is not None and ss is not None and rs != ss:
                                ok = False
                                break
                else:
                    # Minimal stub shard: allow a non-empty prefix match.
                    ok = [str(r.get("seed_id", "")) for r in records] == [
                        str(s.get("seed_id", "")) for s in batch_seeds[: len(records)]
                    ]
                if ok:
                    continue
        jobs.append({"shard_path": str(shard_path), "seeds": batch_seeds})
    return jobs


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the self-contrastive Tenet synthetic data foundry (Step 5)."
    )
    parser.add_argument("--seeds-parquet", required=False, default=None)
    parser.add_argument("--out-dir", default="results/synthetic_foundry")
    parser.add_argument("--phase", choices=["rejected", "chosen", "export", "all"], default="all")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--tenet-model", default=DEFAULT_TENET_MODEL)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--eval-ratio", type=float, default=0.05)
    parser.add_argument("--target-preference-rows", type=int, default=25000)
    parser.add_argument("--target-secops-rows", type=int, default=10000)
    parser.add_argument("--target-agentic-rows", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--disable-foil", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--sanity-gate", action="store_true")
    parser.add_argument("--min-yield", type=float, default=0.50)
    parser.add_argument("--stage-hub", action="store_true")
    parser.add_argument("--stage-private-pro", action="store_true")
    parser.add_argument("--hf-namespace", default=DEFAULT_HF_NAMESPACE)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    worker_cfg: dict[str, Any] = {
        "out_dir": str(out_dir),
        "num_candidates": args.num_candidates,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "tp_size": args.tp_size,
        "disable_foil": args.disable_foil,
    }
    resume = not args.no_resume

    if args.phase in ("rejected", "chosen", "all"):
        if not args.seeds_parquet:
            parser.error("--seeds-parquet is required for generation phases")
        seeds = _load_seed_rows(args.seeds_parquet, args.limit)
    else:
        seeds = _load_seed_rows(args.seeds_parquet, args.limit) if args.seeds_parquet else []

    if args.phase in ("rejected", "all"):
        jobs = _plan_shard_jobs(
            "rejected", seeds, out_dir, shard_size=args.shard_size, resume=resume
        )
        if jobs:
            run_phase_in_subprocess("rejected", args.base_model, jobs, worker_cfg)

    if args.phase in ("chosen", "all"):
        jobs = _plan_shard_jobs("chosen", seeds, out_dir, shard_size=args.shard_size, resume=resume)
        if jobs:
            run_phase_in_subprocess("chosen", args.tenet_model, jobs, worker_cfg)

    if args.phase in ("export", "all"):
        summary = export_foundry_datasets(
            seeds,
            out_dir,
            base_model=args.base_model,
            tenet_model=args.tenet_model,
            eval_ratio=args.eval_ratio,
            target_preference_rows=args.target_preference_rows,
            target_secops_rows=args.target_secops_rows,
            target_agentic_rows=args.target_agentic_rows,
            hf_namespace=args.hf_namespace,
        )
        if args.stage_hub or args.stage_private_pro:
            from huggingface_hub import HfApi

            staged = stage_datasets_to_hub(
                HfApi(),
                out_dir / "datasets",
                summary,
                hf_namespace=args.hf_namespace,
                stage_public=bool(args.stage_hub),
                stage_private_pro=bool(args.stage_private_pro),
            )
            summary["staged_repos"] = staged
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if args.sanity_gate and float(summary["pair_yield"]) < float(args.min_yield):
            return EX_CONFIG

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
