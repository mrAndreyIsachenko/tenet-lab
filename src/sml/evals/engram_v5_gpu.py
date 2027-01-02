"""GPU orchestration for the Engram-MoE v5 (H24-H26) study.

No top-level ``torch``/``transformers`` import: CPU-only tests import this module
without a GPU because every heavy dependency is imported inside GPU functions.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
for _entry in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

_HEADER = re.compile(r"^[0-9a-fA-F]+-[0-9a-fA-F]+\s+")
_KB = re.compile(r"^(Rss|Pss):\s*(\d+)\s*kB\s*$")
_PPL = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)")
_WIKI_FALLBACK = "The quick brown fox jumps over the lazy dog. " * 200
_CODE_FALLBACK = "def add(a, b):\n    return a + b\n\n\ndef fib(n):\n    a, b = 0, 1\n"


def extract_file_smaps_rollup_text(proc_smaps_text: str, target_filename: str) -> str:
    """Sum ``Rss``/``Pss`` over ``/proc/<pid>/smaps`` stanzas backed by one file."""
    rss_kib, pss_kib, matched = 0, 0, False
    for line in proc_smaps_text.splitlines():
        if _HEADER.match(line):
            matched = target_filename in line
            continue
        match = _KB.match(line.strip()) if matched else None
        if match is None:
            continue
        if match.group(1) == "Rss":
            rss_kib += int(match.group(2))
        else:
            pss_kib += int(match.group(2))
    return f"Rss: {rss_kib} kB\nPss_File: {pss_kib} kB\n"


def _study():
    from scripts.eval import run_engram_moe_v5_study as module

    return module


def _wave():
    import scripts.run_qwen4_v4_wave as module

    return module


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _free(model: Any) -> None:
    import ctypes

    import torch

    if model is not None:
        with contextlib.suppress(Exception):
            for mod in list(model.modules()):
                mod._parameters.clear()
                mod._buffers.clear()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _load_eval_corpora(smoke: bool) -> tuple[str, str]:
    wave = _wave()
    try:
        rows = wave._rows(
            "Salesforce/wikitext",
            "wikitext-2-raw-v1/test-00000-of-00001.parquet",
            4 if smoke else 80,
        )
        wiki = "\n\n".join(
            str(row.get("text", "")) for row in rows if len(str(row.get("text", ""))) >= 120
        )
        rows = wave._rows(
            "openai/openai_humaneval",
            "openai_humaneval/test-00000-of-00001.parquet",
            4 if smoke else 64,
        )
        code = "\n\n".join(
            str(row.get("prompt", "")) + str(row.get("canonical_solution", "")) for row in rows
        )
    except Exception:
        wiki, code = "", ""
    return (wiki.strip() or _WIKI_FALLBACK, code.strip() or _CODE_FALLBACK)


def _load_mixed_corpus(paths: dict[str, Path], wiki: str, code: str) -> str:
    for cand in (
        paths["gguf_35b"] / "imatrix_corpus.txt",
        REPO_ROOT / "results/pro_bundles/task_matched_imatrix_v4.txt",
    ):
        if cand.is_file():
            text = cand.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                return text
    return wiki + "\n\n" + code


def _device(model: Any):
    return next(model.parameters()).device


def _resolve_left_pad_id(tokenizer: Any) -> int:
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        return int(eos)
    if isinstance(eos, (list, tuple)):
        for value in eos:
            if isinstance(value, int):
                return int(value)
    return int(getattr(tokenizer, "pad_token_id", 0) or 0)


def _place_model_on_accelerator(model: Any, *, allow_gpu_ple: bool) -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    from sml.surgery.qwen4_compact import activate_qwen4_cuda_kernels, offload_qwen4_ple_to_cpu

    force_cpu_ple = os.environ.get("SML_FORCE_CPU_PLE") == "1"
    if allow_gpu_ple and not force_cpu_ple:
        try:
            total = torch.cuda.get_device_properties(0).total_memory
            if total >= 120 * (1024**3):
                model.to("cuda")
                activate_qwen4_cuda_kernels(model, training=False)
                return True
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
        except Exception:
            torch.cuda.empty_cache()
    with contextlib.suppress(Exception):
        offload_qwen4_ple_to_cpu(model)
    _move_non_ple_to_device(model, "cuda")
    activate_qwen4_cuda_kernels(model, training=False)
    return False


def _bpb(
    model: Any, tokenizer: Any, text: str, max_windows: int = 32, batch_size: int = 8
) -> float:
    import torch
    import torch.nn.functional as F

    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    nll, predicted, utf8_bytes = 0.0, 0, 0
    device = _device(model)
    full_chunks: list[Any] = []
    pending: list[Any] = []
    for windows, start in enumerate(range(0, max(0, int(ids.numel()) - 1), 512)):
        if windows >= max_windows:
            break
        chunk = ids[start : start + 512]
        if chunk.numel() < 2:
            break
        pending.append(chunk)
        if chunk.numel() == 512:
            full_chunks.append(chunk)
        else:
            pending_partial = chunk
            pending = [x for x in pending if x is not pending_partial]
            with torch.no_grad():
                batch = pending_partial.unsqueeze(0).to(device)
                logits = model(input_ids=batch, use_cache=False).logits
            nll += float(F.cross_entropy(logits[0, :-1].float(), batch[0, 1:], reduction="sum"))
            predicted += int(pending_partial.numel()) - 1
            utf8_bytes += len(
                tokenizer.decode(pending_partial, skip_special_tokens=False).encode("utf-8")
            )
    bs = max(1, int(batch_size))
    for start in range(0, len(full_chunks), bs):
        group = full_chunks[start : start + bs]
        batch = torch.stack(group).to(device)
        with torch.no_grad():
            logits = model(input_ids=batch, use_cache=False).logits
        nll += float(
            F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
                batch[:, 1:].reshape(-1),
                reduction="sum",
            )
        )
        predicted += len(group) * 511
        utf8_bytes += sum(
            len(tokenizer.decode(chunk, skip_special_tokens=False).encode("utf-8"))
            for chunk in group
        )
    if predicted <= 0 or utf8_bytes <= 0:
        return float("nan")
    return _study().compute_bits_per_byte(math.exp(nll / predicted), predicted, utf8_bytes)


def _render_prompt(tokenizer: Any, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _generate_many(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    *,
    batch_size: int | None = None,
    sla_tag: str = "",
    enforce_sla: bool = False,
) -> list[str]:
    import torch

    if not prompts:
        return []
    device = _device(model)
    pad_id = _resolve_left_pad_id(tokenizer)
    encoded: list[tuple[int, list[int]]] = []
    for orig_idx, prompt in enumerate(prompts):
        text = _render_prompt(tokenizer, prompt)
        ids = tokenizer(text, return_tensors="pt").input_ids[0].tolist()
        encoded.append((orig_idx, ids))
    encoded.sort(key=lambda item: len(item[1]))
    if batch_size is None:
        if device.type != "cuda":
            eff_bs = 4
        else:
            total_params = sum(int(p.numel()) for p in model.parameters())
            high_vram = False
            with contextlib.suppress(Exception):
                high_vram = torch.cuda.get_device_properties(0).total_memory >= 120 * (1024**3)
            if high_vram:
                eff_bs = 32 if total_params > 45_000_000_000 else 48
            else:
                eff_bs = 16 if total_params > 45_000_000_000 else 32
    else:
        eff_bs = max(1, int(batch_size))
    results: list[str] = [""] * len(prompts)
    started = time.perf_counter()
    pos = 0
    done = 0
    while pos < len(encoded):
        group = encoded[pos : pos + eff_bs]
        max_len = max(len(ids) for _, ids in group)
        input_rows, mask_rows = [], []
        for _, ids in group:
            pad = max_len - len(ids)
            input_rows.append([pad_id] * pad + list(ids))
            mask_rows.append([0] * pad + [1] * len(ids))
        batch_ids = torch.tensor(input_rows, dtype=torch.long, device=device)
        attn_mask = torch.tensor(mask_rows, dtype=torch.long, device=device)
        try:
            with torch.no_grad():
                try:
                    out = model.generate(
                        input_ids=batch_ids,
                        attention_mask=attn_mask,
                        do_sample=False,
                        max_new_tokens=max_new_tokens,
                        use_cache=True,
                        pad_token_id=pad_id,
                    )
                except TypeError:
                    try:
                        out = model.generate(
                            input_ids=batch_ids,
                            attention_mask=attn_mask,
                            do_sample=False,
                            max_new_tokens=max_new_tokens,
                            use_cache=True,
                        )
                    except TypeError:
                        out = model.generate(
                            input_ids=batch_ids,
                            do_sample=False,
                            max_new_tokens=max_new_tokens,
                            use_cache=True,
                        )
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    from sml.surgery.qwen4_compact import offload_qwen4_ple_to_cpu

                    if any(
                        n.endswith(("ple_embedding.ngram_embedding.weight",)) and p.is_cuda
                        for n, p in model.named_parameters()
                    ):
                        offload_qwen4_ple_to_cpu(model)
                        torch.cuda.empty_cache()
                        continue
                torch.cuda.empty_cache()
            eff_bs = max(1, eff_bs // 2)
            if eff_bs == 1 and len(group) == 1:
                raise
            continue
        for row_i, (orig_idx, _) in enumerate(group):
            results[orig_idx] = tokenizer.decode(
                out[row_i, batch_ids.shape[1] :], skip_special_tokens=True
            )
        pos += len(group)
        done += len(group)
        elapsed = max(time.perf_counter() - started, 1e-9)
        rate = done / elapsed
        print(
            f"[engram_v5][heartbeat] {sla_tag} done={done}/{len(prompts)} "
            f"elapsed={elapsed:.1f}s rate={rate:.2f}p/s",
            flush=True,
        )
        if enforce_sla and done >= eff_bs and rate < 0.15:
            print(
                f"[engram_v5][FATAL_SLA] {sla_tag} rate={rate:.2f}p/s < 0.15p/s",
                flush=True,
            )
            raise SystemExit(78)
    return results


def _generate(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int) -> str:
    return _generate_many(model, tokenizer, [prompt], max_new_tokens)[0]


def _mmlu(model: Any, tokenizer: Any, n: int, batch_size: int = 16) -> float:
    import torch

    rows = _wave()._rows("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", n)
    letters = "ABCDEFGHIJ"
    items: list[tuple[int, list[int], list[str], Any]] = []
    for idx, row in enumerate(rows):
        options = list(row.get("options") or [])
        if not options:
            continue
        body = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(options))
        prompt = f"{row.get('question', '')}\n{body}\nAnswer:"
        ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids[0].tolist()
        items.append((idx, ids, options, row))
    items.sort(key=lambda item: len(item[1]))
    device = _device(model)
    pad_id = _resolve_left_pad_id(tokenizer)
    best_choices: dict[int, int] = {}
    bs = max(1, int(batch_size))
    for start in range(0, len(items), bs):
        group = items[start : start + bs]
        max_len = max(len(ids) for _, ids, _, _ in group)
        input_rows, mask_rows = [], []
        for _, ids, _, _ in group:
            pad = max_len - len(ids)
            input_rows.append([pad_id] * pad + list(ids))
            mask_rows.append([0] * pad + [1] * len(ids))
        batch_ids = torch.tensor(input_rows, dtype=torch.long, device=device)
        attn_mask = torch.tensor(mask_rows, dtype=torch.long, device=device)
        with torch.no_grad():
            try:
                out = model(input_ids=batch_ids, attention_mask=attn_mask, use_cache=False).logits
            except TypeError:
                out = model(input_ids=batch_ids, use_cache=False).logits
        last_logits = out[:, -1, :].float()
        for row_i, (idx, _, options, _row) in enumerate(group):
            logits = last_logits[row_i]
            best, best_val = 0, -math.inf
            for i in range(len(options)):
                values = []
                for text in (f" {letters[i]}", letters[i]):
                    enc = tokenizer(text, add_special_tokens=False).input_ids
                    if len(enc) == 1:
                        values.append(float(logits[enc[0]]))
                if values and max(values) > best_val:
                    best, best_val = i, max(values)
            best_choices[idx] = best
    total, correct = len(items), 0
    for idx, _ids, _options, row in items:
        best = best_choices.get(idx, 0)
        golden = row.get("answer_index", row.get("answer"))
        if isinstance(golden, str) and golden.strip()[:1].upper() in letters:
            golden = letters.index(golden.strip()[:1].upper())
        correct += int(isinstance(golden, int) and golden == best)
    print(f"[engram_v5][heartbeat] mmlu done={total} acc={correct / max(1, total):.4f}", flush=True)
    return correct / total if total else 0.0


def _code_acc(
    model: Any,
    tokenizer: Any,
    kind: str,
    n: int,
    max_new: int,
    *,
    smoke: bool = False,
) -> float:
    wave = _wave()
    if kind == "gsm8k":
        rows = wave._rows("openai/gsm8k", "main/test-00000-of-00001.parquet", n)
    else:
        rows = wave._rows(
            "openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", n
        )
    enforce_sla = (not smoke) and len(rows) >= 100
    if kind == "gsm8k":
        prompts, golds = [], []
        for row in rows:
            prompts.append(
                "Solve the problem concisely and end with `#### <number>`.\n\n"
                f"Problem: {row.get('question', '')}"
            )
            try:
                golds.append(
                    float(str(row.get("answer", "")).split("####")[-1].strip().replace(",", ""))
                )
            except Exception:
                golds.append(None)
        completions = _generate_many(
            model,
            tokenizer,
            prompts,
            max_new,
            sla_tag=f"code_acc:{kind}",
            enforce_sla=enforce_sla,
        )
        ok = 0
        for completion, gold in zip(completions, golds, strict=False):
            if gold is None:
                continue
            try:
                pred = wave._extract_gsm8k_number(completion)
                ok += int(pred is not None and abs(float(pred) - gold) <= 1e-4)
            except Exception:
                continue
        return ok / len(rows) if rows else 0.0
    raw_prompts, prompts, entries = [], [], []
    for row in rows:
        raw_prompt = str(row.get("prompt", ""))
        raw_prompts.append(raw_prompt)
        prompts.append(
            f"Complete the Python function `{row.get('entry_point', '')}`. "
            f"Reply with a single ```python``` code block only.\n\n{raw_prompt}"
        )
        entries.append((row.get("entry_point", ""), row.get("test", "")))
    completions = _generate_many(
        model,
        tokenizer,
        prompts,
        max_new,
        sla_tag=f"code_acc:{kind}",
        enforce_sla=enforce_sla,
    )
    ok = 0
    for raw_prompt, completion, (entry_point, test) in zip(
        raw_prompts, completions, entries, strict=False
    ):
        try:
            program = wave._assemble_humaneval_program(
                raw_prompt, completion, str(entry_point), str(test)
            )
        except Exception:
            program = raw_prompt + completion
        try:
            ok += int(
                subprocess.run(
                    [sys.executable, "-I", "-c", program], capture_output=True, timeout=5
                ).returncode
                == 0
            )
        except Exception:
            continue
    return ok / len(rows) if rows else 0.0


def _comp_token_acc(model: Any, tokenizer: Any, n_gsm: int, n_hum: int) -> tuple[float, float]:
    import torch

    wave, dev = _wave(), _device(model)
    gsm_hits, gsm_tot = 0, 0
    for row in wave._rows("openai/gsm8k", "main/test-00000-of-00001.parquet", n_gsm):
        ans = str(row.get("answer", ""))
        if "####" not in ans:
            continue
        cot, final_num = ans.rsplit("####", 1)
        prefix = f"Problem: {row.get('question', '')}\nSolution: {cot.strip()}\n####"
        p_ids = tokenizer(prefix, add_special_tokens=False).input_ids
        t_ids = tokenizer(" " + final_num.strip(), add_special_tokens=False).input_ids
        if not p_ids or not t_ids:
            continue
        full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            preds = model(input_ids=full, use_cache=False).logits[0].argmax(dim=-1)
        span = preds[len(p_ids) - 1 : len(p_ids) - 1 + len(t_ids)].tolist()
        gsm_hits += sum(int(a == b) for a, b in zip(span, t_ids, strict=False))
        gsm_tot += len(t_ids)

    hum_hits, hum_tot = 0, 0
    for row in wave._rows(
        "openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", n_hum
    ):
        p_ids = tokenizer(str(row.get("prompt", "")), add_special_tokens=False).input_ids
        s_ids = tokenizer(
            str(row.get("canonical_solution", "")), add_special_tokens=False
        ).input_ids[:128]
        if not p_ids or not s_ids:
            continue
        full = torch.tensor([p_ids + s_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            preds = model(input_ids=full, use_cache=False).logits[0].argmax(dim=-1)
        span = preds[len(p_ids) - 1 : len(p_ids) - 1 + len(s_ids)].tolist()
        hum_hits += sum(int(a == b) for a, b in zip(span, s_ids, strict=False))
        hum_tot += len(s_ids)

    print(
        f"[engram_v5][heartbeat] comp_tok gsm={gsm_hits}/{max(1, gsm_tot)} "
        f"hum={hum_hits}/{max(1, hum_tot)}",
        flush=True,
    )
    return (gsm_hits / max(1, gsm_tot), hum_hits / max(1, hum_tot))


def resolve_dissociation_eval_limits(*, smoke: bool, limit: int) -> dict[str, int]:
    """Resolve full pre-registered eval counts instead of the legacy n=6 cap."""
    return {
        "mmlu_n": 2 if smoke else (limit or 1008),
        "gsm_tok_n": 2 if smoke else (limit or 200),
        "hum_tok_n": 2 if smoke else (limit or 164),
        "gsm_gen_n": 1 if smoke else (limit or 1319),
        "hum_gen_n": 1 if smoke else (limit or 164),
        "max_new_tokens": 96 if smoke else 384,
    }


def _score_mem_and_comp(
    model: Any, tokenizer: Any, bpb_wiki: float, bpb_code: float, smoke: bool, limit: int
) -> dict[str, Any]:
    study = _study()
    lim = resolve_dissociation_eval_limits(smoke=smoke, limit=limit)
    mmlu = _mmlu(model, tokenizer, lim["mmlu_n"])
    gsm_tok, hum_tok = _comp_token_acc(model, tokenizer, lim["gsm_tok_n"], lim["hum_tok_n"])
    gsm8k = _code_acc(
        model, tokenizer, "gsm8k", lim["gsm_gen_n"], lim["max_new_tokens"], smoke=smoke
    )
    human = _code_acc(
        model, tokenizer, "humaneval", lim["hum_gen_n"], lim["max_new_tokens"], smoke=smoke
    )
    return {
        "mmlu_acc": float(mmlu),
        "gsm_tok_acc": float(gsm_tok),
        "hum_tok_acc": float(hum_tok),
        "gsm8k_acc": float(gsm8k),
        "humaneval_acc": float(human),
        "mmlu_ci95": study.bootstrap_binomial_ci95(int(round(mmlu * lim["mmlu_n"])), lim["mmlu_n"]),
        "gsm8k_ci95": study.bootstrap_binomial_ci95(
            int(round(gsm8k * lim["gsm_gen_n"])), lim["gsm_gen_n"]
        ),
        "humaneval_ci95": study.bootstrap_binomial_ci95(
            int(round(human * lim["hum_gen_n"])), lim["hum_gen_n"]
        ),
        "bpb_wiki": float(bpb_wiki),
        "bpb_code": float(bpb_code),
        "mem_score": float(0.80 * mmlu + 0.20 * math.exp(-max(0.0, bpb_wiki))),
        "comp_score": float(
            0.50 * (0.5 * (gsm_tok + hum_tok))
            + 0.30 * (0.5 * (gsm8k + human))
            + 0.20 * math.exp(-max(0.0, bpb_code))
        ),
    }


def _calibration_ids(tokenizer: Any, smoke: bool):
    try:
        from scripts.run_gemma4_14b_compact_v4 import _calibration_ids as build_ids

        res = build_ids(tokenizer, smoke=smoke)
        return res[0] if isinstance(res, tuple) else res
    except Exception:
        ids = tokenizer(_WIKI_FALLBACK, add_special_tokens=False, return_tensors="pt").input_ids[0]
        rows = max(2, min(int(ids.numel()) // 128, 2 if smoke else 8))
        return ids[: rows * 128].reshape(rows, 128)


def _load_model(path: Path) -> tuple[Any, Any]:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            str(path),
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    except ValueError:
        model = AutoModelForCausalLM.from_pretrained(
            str(path),
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    model.eval()
    return tokenizer, model


def _move_non_ple_to_device(model: Any, device: str) -> None:
    _wave()._move_non_ple_to_device(model, device)


def _qwen36_bpb(qwen36_eval: dict[str, Any] | None, wiki: str, fallback: Any) -> dict[int, float]:
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B")
    except Exception:
        tokenizer = fallback
    sample = wiki[:20000]
    ratio = len(tokenizer(sample, add_special_tokens=False).input_ids) / max(
        1, len(sample.encode("utf-8"))
    )
    payload = qwen36_eval or {}
    arms = payload.get("arms") or {}
    recipe = payload.get("compaction_recipe") or {}
    sweep = recipe.get("pareto_sweep") or []
    result: dict[int, float] = {}
    for key, experts in (("parent_35b_q4_k_m", 256), ("compact_q4_k_m", 112)):
        ppl = ((arms.get(key) or {}).get("wikitext2_ppl") or {}).get("ppl")
        if ppl:
            result[experts] = math.log2(float(ppl)) * ratio
    pre112 = next(
        (
            float(e["val_ppl_pre_kd"])
            for e in sweep
            if e.get("k") == 112 and e.get("penalty") == 0.03
        ),
        7.0735,
    )
    p112 = float(
        ((arms.get("compact_q4_k_m") or {}).get("wikitext2_ppl") or {}).get("ppl") or 9.0415
    )
    for entry in [e for e in sweep if e.get("penalty") == 0.03] or sweep:
        k = int(entry["k"])
        if k not in result:
            result[k] = math.log2(p112 * float(entry["val_ppl_pre_kd"]) / max(pre112, 1e-9)) * ratio
    return result


def _safetensors(root: Path, suffixes: tuple[str, ...]) -> dict[str, Any]:
    from safetensors import safe_open

    found: dict[str, Any] = {}
    index_file = root / "model.safetensors.index.json"
    if index_file.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError, KeyError):
            wm = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map") or {}
            by_shard: dict[str, list[str]] = {}
            for key, shard_name in wm.items():
                if any(key.endswith(suffix) for suffix in suffixes):
                    by_shard.setdefault(str(shard_name), []).append(str(key))
            for shard_name, keys in by_shard.items():
                shard_path = root / shard_name
                if shard_path.is_file():
                    with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
                        for key in keys:
                            found[key] = fh.get_tensor(key)
            if len(found) >= len(suffixes):
                return found
    for shard in sorted(root.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as fh:
            for key in fh.keys():  # noqa: SIM118
                if any(key.endswith(suffix) for suffix in suffixes):
                    found[key] = fh.get_tensor(key)
        if len(found) >= len(suffixes):
            break
    return found


def _moe(gate: Any, gate_up: Any, down: Any, x: Any, keep: list[int]) -> Any:
    import torch
    import torch.nn.functional as F

    xf = x.float()
    probs = F.linear(xf, gate.float()).softmax(-1)
    top_w, top_i = probs.topk(8, dim=-1)
    out = torch.zeros_like(xf)
    for expert in sorted({int(i) for i in keep}):
        mask = (top_i == expert).float()
        if not bool(mask.any()):
            continue
        g_o, u_o = F.linear(xf, gate_up[expert].float()).chunk(2, dim=-1)
        expert_out = F.linear(F.silu(g_o) * u_o, down[expert].float())
        out += expert_out * (top_w * mask).sum(-1, keepdim=True)
    return out


def _mtp_alpha(last_hidden: Any, mat_35b: Path, reap_cpu: dict[int, Any]) -> tuple[float, float]:
    import torch.nn.functional as F

    from sml.surgery.compact import plan_moe_compaction
    from sml.surgery.qwen4_compact import select_qwen4_keep_indices

    tensors = _safetensors(
        mat_35b,
        (
            "mtp.layers.0.mlp.gate.weight",
            "mtp.layers.0.mlp.experts.gate_up_proj",
            "mtp.layers.0.mlp.experts.down_proj",
        ),
    )
    gate = tensors.get("mtp.layers.0.mlp.gate.weight")
    gate_up = tensors.get("mtp.layers.0.mlp.experts.gate_up_proj")
    down = tensors.get("mtp.layers.0.mlp.experts.down_proj")
    if gate is None or gate_up is None or down is None:
        return 0.0, 0.0
    full = list(range(int(gate.shape[0])))
    plan = plan_moe_compaction(mat_35b, target_experts=80)
    independent = list(((plan.get("layers") or {}).get("mtp.0") or {}).get("keep_indices") or [])
    independent = independent or full[:80]
    copied = full[:80]
    layer39 = _safetensors(mat_35b, ("layers.39.mlp.gate.weight",))
    weight = next(iter(layer39.values()), None)
    if weight is not None and 39 in reap_cpu:
        copied = select_qwen4_keep_indices(reap_cpu[39], weight, 80, pinned_experts=(0, 1, 2))
    y_full = _moe(gate, gate_up, down, last_hidden, full)
    sim = F.cosine_similarity
    flat = y_full.flatten()
    alpha_indep = float(
        sim(_moe(gate, gate_up, down, last_hidden, independent).flatten(), flat, dim=0).item()
    )
    alpha_copied = float(
        sim(_moe(gate, gate_up, down, last_hidden, copied).flatten(), flat, dim=0).item()
    )
    return alpha_indep, alpha_copied


def _find_binary(llama_dir: Path, name: str) -> Path | None:
    for candidate in (llama_dir / "build/bin" / name, llama_dir / name):
        if candidate.is_file():
            return candidate
    return None


def _shard(root: Path, part: int) -> Path | None:
    pattern = f"{part:05d}-of-"
    candidates = [p for p in sorted(root.rglob("*.gguf")) if pattern in p.name]
    preferred = [p for p in candidates if "Q4_K_M" in p.name]
    return (preferred or candidates or [None])[0]


def _llama_bpb(
    llama_dir: Path,
    gguf: Path,
    corpus: Path,
    contexts: list[int],
    total_tokens: int,
    tok_per_byte: float = 0.25,
) -> dict[int, float]:
    binary = _find_binary(llama_dir, "llama-perplexity")
    if binary is None:
        return {}
    results: dict[int, float] = {}
    for context in contexts:
        chunks = max(1, total_tokens // max(1, context))
        command = [
            str(binary),
            "-m",
            str(gguf),
            "-f",
            str(corpus),
            "-c",
            str(context),
            "--chunks",
            str(chunks),
            *_wave().OFFLOAD,
        ]
        proc = subprocess.run(command, capture_output=True, text=True, timeout=3600)
        match = _PPL.search(proc.stdout + proc.stderr)
        if match is None:
            results[context] = float("inf")
        else:
            results[context] = math.log2(float(match.group(1))) * tok_per_byte
        print(
            f"[engram_v5][heartbeat] llama-perplexity gguf={gguf.name} "
            f"ctx={context} bpb={results[context]:.4f}",
            flush=True,
        )
    return results


def _write_long_ctx(path: Path, wiki: str, code: str) -> str:
    parts: list[str] = []
    try:
        wave = _wave()
        for split_file in (
            "wikitext-2-raw-v1/test-00000-of-00001.parquet",
            "wikitext-2-raw-v1/validation-00000-of-00001.parquet",
        ):
            rows = wave._rows("Salesforce/wikitext", split_file, 2500)
            parts.extend(
                str(r.get("text", "")).strip() for r in rows if str(r.get("text", "")).strip()
            )
    except Exception:
        pass
    text = "\n\n".join(parts) if parts else (wiki + "\n\n" + code)
    while len(text.encode("utf-8")) < 400_000:
        text += "\n\n" + wiki
    path.write_text(text, encoding="utf-8")
    return text


def _request(port: int, prompt: str, n_predict: int) -> float:
    import urllib.request

    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(
            {
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": n_predict,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        body = json.loads(response.read().decode())
    timings = body.get("timings") or {}
    return float(timings.get("predicted_per_second") or 0.0)


def _wait_ready(port: int, timeout: float = 900.0) -> None:
    import urllib.request

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
                return
        except Exception:
            time.sleep(2.0)
    raise TimeoutError(f"llama-server on port {port} did not become ready")


def _server(binary: Path, model: Path, port: int) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            str(binary),
            "-m",
            str(model),
            "--port",
            str(port),
            "-ot",
            "per_layer_token_embd=CPU",
            "-ngl",
            "99",
            "-c",
            "2048",
            "--reasoning",
            "off",
            "--reasoning-format",
            "none",
            "--chat-template-kwargs",
            '{"enable_thinking":false,"reasoning_effort":"off"}',
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )


def _run_systems(
    paths: dict[str, Path],
    output_dir: Path,
    llama_dir: Path,
    smoke: bool,
    unsanitized_compact_gguf: str = "",
) -> dict[str, Any]:
    study = _study()
    results: dict[str, Any] = {"alpha_mtp_ratio": 0.0}
    hidden_path = output_dir / "last_hidden.pt"
    profile_path = output_dir / "teacher_profile.pt"
    if hidden_path.is_file() and profile_path.is_file():
        import torch

        profile = torch.load(profile_path, map_location="cpu", weights_only=False)
        alpha_indep, alpha_copied = _mtp_alpha(
            torch.load(hidden_path, map_location="cpu", weights_only=False),
            paths["mat_35b"],
            profile.get("reap", {}),
        )
        results["alpha_mtp_ratio"] = alpha_indep
        results["alpha_mtp_copied39_ratio"] = alpha_copied
        print(
            f"[engram_v5][heartbeat] systems mtp_alpha={alpha_indep:.4f} "
            f"copied39={alpha_copied:.4f}",
            flush=True,
        )

    wiki, code = _load_eval_corpora(smoke)
    corpus = output_dir / "long_ctx_corpus.txt"
    text = _write_long_ctx(corpus, wiki, code)
    contexts = [512, 2048] if smoke else [4096, 16384, 32768]
    compact = _shard(paths["gguf_12b"], 1) or _shard(paths["gguf_16b"], 1)
    tok_per_byte = 0.25
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(paths["mat_35b"]), trust_remote_code=True)
        probe = text[:20000]
        tok_per_byte = len(tokenizer(probe, add_special_tokens=False).input_ids) / max(
            1, len(probe.encode("utf-8"))
        )
    except Exception:
        tok_per_byte = 0.25
    total_ctx_tokens = 4096 if smoke else 65536
    bpb_by_ctx = (
        _llama_bpb(llama_dir, compact, corpus, contexts, total_ctx_tokens, tok_per_byte)
        if compact
        else {}
    )
    results["long_ctx_bpb"] = {str(k): v for k, v in bpb_by_ctx.items()}
    if contexts and contexts[0] in bpb_by_ctx and contexts[-1] in bpb_by_ctx:
        results["delta_bpb_32k"] = float(
            max(0.0, bpb_by_ctx[contexts[-1]] - bpb_by_ctx[contexts[0]])
        )
    else:
        results["delta_bpb_32k"] = float("inf")
    unsanitized_path = Path(unsanitized_compact_gguf) if unsanitized_compact_gguf else None
    if unsanitized_path is not None and unsanitized_path.is_file():
        bpb_unsan = _llama_bpb(
            llama_dir,
            unsanitized_path,
            corpus,
            contexts,
            total_ctx_tokens,
            tok_per_byte,
        )
        results["long_ctx_bpb_unsanitized"] = {str(k): v for k, v in bpb_unsan.items()}
        if contexts and contexts[0] in bpb_unsan and contexts[-1] in bpb_unsan:
            results["delta_bpb_32k_unsanitized"] = float(
                bpb_unsan[contexts[-1]] - bpb_unsan[contexts[0]]
            )
        else:
            results["delta_bpb_32k_unsanitized"] = float("inf")

    dirs = [paths["gguf_35b"], paths["gguf_16b"], paths["gguf_12b"]]
    shard1s = [s for s in (_shard(d, 1) for d in dirs) if s is not None][:3]
    while shard1s and len(shard1s) < 3:
        shard1s.append(shard1s[-1])
    shard2s = [s for s in (_shard(d, 2) for d in dirs) if s is not None]

    def _sha256(path: Path) -> str:
        with path.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()

    hashes = [_sha256(s) for s in shard2s]
    results["ple_sha256"] = hashes
    results["ple_sha256_equal"] = len(set(hashes)) <= 1

    pool = output_dir / "shared_ple_pool"
    pool.mkdir(parents=True, exist_ok=True)
    ple_real = os.path.realpath(shard2s[0]) if shard2s else ""
    ple_gib = Path(ple_real).stat().st_size / 1024**3 if ple_real else 0.0
    pool_shards: list[Path] = []
    for idx, source in enumerate(shard1s[:3]):
        target = pool / f"slot{idx}-00001-of-00002.gguf"
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(source)
        link = pool / f"slot{idx}-00002-of-00002.gguf"
        if ple_real:
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(ple_real)
        pool_shards.append(target)

    binary = _find_binary(llama_dir, "llama-server")
    tok_s: dict[int, float] = {}
    servers: list[subprocess.Popen[str]] = []
    pss_snapshots: list[str] = []
    n_predict = 24 if smoke else 96
    try:
        if binary is not None and pool_shards:
            servers.append(_server(binary, pool_shards[0], 8091))
            _wait_ready(8091)
            _request(8091, text[:256], 8)
            tok_s[1] = _request(8091, text[512:1536], n_predict)
            s1 = servers.pop()
            s1.terminate()
            s1.wait(timeout=30)
            for index in range(3):
                servers.append(_server(binary, pool_shards[index], 8091 + index))
            for index in range(3):
                _wait_ready(8091 + index)

            def _slice_for(index: int, width: int = 1536) -> str:
                if index == 0 or len(text) <= width + 512:
                    return text[:width]
                stride = max(width, (len(text) - width) // 4)
                start = min(index * stride, max(0, len(text) - width))
                return text[start : start + width]

            latencies_ms: list[float] = []

            def _timed_request(port: int, prompt: str) -> float:
                started = time.perf_counter()
                value = _request(port, prompt, n_predict)
                latencies_ms.append((time.perf_counter() - started) * 1000.0)
                return value

            with ThreadPoolExecutor(max_workers=3) as executor:
                futures = [
                    executor.submit(_timed_request, 8091 + index, _slice_for(index + 1))
                    for index in range(3)
                ]
                per_stream = sum(future.result() for future in futures) / 3.0
                results["tok_per_s_concurrent_per_stream"] = float(per_stream)
                results["tok_per_s_concurrent_aggregate"] = float(per_stream * 3.0)
            ordered = sorted(latencies_ms)
            if ordered:
                p50_idx = min(len(ordered) - 1, int(0.50 * (len(ordered) - 1)))
                p99_idx = min(len(ordered) - 1, int(math.ceil(0.99 * (len(ordered) - 1))))
                results["latency_p50_ms"] = float(ordered[p50_idx])
                results["latency_p99_ms"] = float(ordered[p99_idx])
                results["request_latencies_ms"] = [float(x) for x in ordered]
            tok_s[3] = _request(8091, text[512:1536], n_predict)
            pss_snapshots = [
                Path(f"/proc/{process.pid}/smaps").read_text(encoding="utf-8", errors="ignore")
                for process in servers
            ]
    finally:
        for process in servers:
            process.terminate()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()

    results["tok_per_s"] = {str(k): v for k, v in tok_s.items()}
    if 1 in tok_s and 3 in tok_s and tok_s[1] > 0:
        results["throughput_drop_pct"] = float(max(0.0, (tok_s[1] - tok_s[3]) / tok_s[1] * 100.0))
    else:
        results["throughput_drop_pct"] = float("inf")
    target = Path(ple_real).name if ple_real else ""
    snapshots = [extract_file_smaps_rollup_text(s, target) for s in pss_snapshots]
    pss = study.evaluate_engram_pss_sharing(snapshots, engram_gib=ple_gib) if snapshots else {}
    results["pss"] = pss
    results["epsilon_3_gib"] = float(pss.get("epsilon_gib", float("inf")))
    return results


def _eval_reference_family_bpb(
    model_dir: str, mixed: str, wiki: str, code: str, smoke: bool
) -> dict[str, float]:
    """Evaluate a BF16 reference family directly on corpus/wiki/code BPB."""
    path = Path(model_dir)
    if not model_dir or not path.is_dir():
        return {}
    tokenizer, model = _load_model(path)
    _place_model_on_accelerator(model, allow_gpu_ple=True)
    max_win = 2 if smoke else 32
    try:
        return {
            "corpus": float(_bpb(model, tokenizer, mixed, max_win)),
            "wiki": float(_bpb(model, tokenizer, wiki, max_win)),
            "code": float(_bpb(model, tokenizer, code, max_win)),
        }
    finally:
        _free(model)


def _sweep_reference_moe_bf16_pareto(
    model_dir: str,
    *,
    expert_grid: list[int],
    mixed: str,
    wiki: str,
    code: str,
    smoke: bool,
    kd_steps: int,
    profile_path: Path,
    existing: dict[str, Any] | None = None,
    on_step: Any = None,
) -> dict[str, dict[str, float]]:
    """Sweep a BF16 reference MoE across expert counts with REAP+KD and resume support."""
    path = Path(model_dir)
    if not model_dir or not path.is_dir():
        return {}
    import torch

    from sml.surgery.qwen4_compact import (
        distill_qwen4_kl_subspace_safe,
        profile_qwen4_reap_and_teacher_logits,
        select_qwen4_keep_indices,
        slice_qwen4_experts_inplace,
        unwrap_qwen4_layers,
    )

    results: dict[str, dict[str, float]] = {}
    if isinstance(existing, dict):
        for key, value in existing.items():
            if (
                isinstance(value, dict)
                and {"corpus", "wiki", "code"} <= set(value)
                and all(math.isfinite(float(value[f])) for f in ("corpus", "wiki", "code"))
            ):
                results[str(key)] = {
                    field: float(value[field]) for field in ("corpus", "wiki", "code")
                }
    max_win = 2 if smoke else 32
    n_native = 0
    if profile_path.is_file():
        with contextlib.suppress(Exception):
            n_native = int(
                torch.load(profile_path, map_location="cpu", weights_only=False).get("n_native", 0)
            )
    if not profile_path.is_file() or n_native <= 0 or str(n_native) not in results:
        tokenizer, model = _load_model(path)
        _place_model_on_accelerator(model, allow_gpu_ple=False)
        layers = unwrap_qwen4_layers(model)
        gate0 = layers[0].mlp.gate
        n_native = int(getattr(gate0, "out_features", 0)) or int(gate0.weight.shape[0])
        if str(n_native) not in results:
            results[str(n_native)] = {
                "corpus": float(_bpb(model, tokenizer, mixed, max_win)),
                "wiki": float(_bpb(model, tokenizer, wiki, max_win)),
                "code": float(_bpb(model, tokenizer, code, max_win)),
            }
            if callable(on_step):
                on_step(results)
        if not profile_path.is_file() and any(
            int(k) < n_native and str(k) not in results for k in expert_grid
        ):
            cal_ids = _calibration_ids(tokenizer, smoke)
            top_k_exp = int(
                getattr(
                    gate0,
                    "top_k",
                    getattr(layers[0].mlp, "num_experts_per_tok", 8),
                )
                or 8
            )
            reap_cpu, freq_cpu, tea_idx, tea_logp = profile_qwen4_reap_and_teacher_logits(
                model,
                cal_ids,
                top_k_experts=top_k_exp,
                batch_size=(1 if smoke else 4),
            )
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "cal_ids": cal_ids,
                    "reap": reap_cpu,
                    "freq": freq_cpu,
                    "tea_idx": tea_idx,
                    "tea_logp": tea_logp,
                    "n_native": n_native,
                },
                profile_path,
            )
        _free(model)

    for k in sorted({int(x) for x in expert_grid}, reverse=True):
        if k > n_native or str(k) in results:
            continue
        tokenizer, model = _load_model(path)
        _place_model_on_accelerator(model, allow_gpu_ple=False)
        if k < n_native:
            profile = torch.load(profile_path, map_location="cpu", weights_only=False)
            layers = unwrap_qwen4_layers(model)
            keep_per_layer = {
                i: select_qwen4_keep_indices(
                    profile["reap"][i],
                    layers[i].mlp.gate.weight.detach().cpu(),
                    k,
                    pinned_experts=tuple(idx for idx in (0, 1, 2) if idx < k),
                )
                for i in range(len(layers))
            }
            slice_qwen4_experts_inplace(model, keep_per_layer, k)
            cfg = getattr(model, "config", None)
            for section in (cfg, getattr(cfg, "text_config", None)):
                if section is None:
                    continue
                for name in ("num_experts", "num_local_experts", "n_routed_experts"):
                    if hasattr(section, name):
                        setattr(section, name, k)
                for name in ("num_experts_per_tok", "top_k_experts", "top_k"):
                    value = getattr(section, name, None)
                    if isinstance(value, int) and not isinstance(value, bool):
                        setattr(section, name, min(value, k))
            basis_map: dict[int, Any] = {}
            with contextlib.suppress(Exception):
                from sml.adaptation.dpo import load_lancet_basis_tensors

                basis_file = _wave()._basis(path)
                if basis_file.is_file():
                    basis_map = load_lancet_basis_tensors(str(basis_file))
            distill_qwen4_kl_subspace_safe(
                model,
                profile["cal_ids"],
                profile["tea_idx"],
                profile["tea_logp"],
                basis_map,
                steps=(4 if smoke else kd_steps),
                grad_accum=2,
            )
        results[str(k)] = {
            "corpus": float(_bpb(model, tokenizer, mixed, max_win)),
            "wiki": float(_bpb(model, tokenizer, wiki, max_win)),
            "code": float(_bpb(model, tokenizer, code, max_win)),
        }
        _free(model)
        if callable(on_step):
            on_step(results)
    return results


def run_engram_v5_gpu_pipeline(
    *,
    output_dir: Path,
    steps: list[str],
    expert_grid: list[int],
    epsilon: float,
    work_root: str,
    gguf_root: str,
    llama_dir: str,
    kd_steps: int,
    limit: int,
    smoke: bool,
    resume: bool,
    mint_12b: bool,
    baseline_metrics: dict[str, Any],
    qwen36_eval: dict[str, Any] | None,
    qwen36_bf16_dir: str = "",
    gemma4_bf16_dir: str = "",
    unsanitized_compact_gguf: str = "",
) -> dict[str, Any]:
    """Run the H24-H26 GPU gates; every step resumes from its JSON artifact."""
    import torch

    from sml.adaptation.dpo import load_lancet_basis_tensors
    from sml.surgery.qwen4_compact import (
        distill_qwen4_kl_subspace_safe,
        export_calibrated_qwen4_checkpoint,
        profile_qwen4_reap_and_teacher_logits,
        select_qwen4_keep_indices,
        slice_qwen4_experts_inplace,
        unwrap_qwen4_layers,
    )

    study = _study()
    wave = _wave()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mat = Path(work_root) / "tenet_materialized"
    paths = {
        "mat_35b": mat / wave.WAVE_35B,
        "mat_16b": mat / wave.WAVE_16B,
        "mat_12b": mat / "Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4",
        "gguf_35b": Path(gguf_root) / "qwen4_35b_v4",
        "gguf_16b": Path(gguf_root) / "qwen4_16b_v4",
        "gguf_12b": Path(gguf_root) / "qwen4_12b_v4",
    }
    summary: dict[str, Any] = {"steps": list(steps), "epsilon": epsilon, "smoke": smoke}

    step_bpb_path = output_dir / "step_bpb.json"
    step_dd_path = output_dir / "step_dissociation.json"
    profile_path = output_dir / "teacher_profile.pt"
    need_dissociation = "dissociation" in steps

    step_bpb = _read_json(step_bpb_path) or {}
    step_dd = _read_json(step_dd_path) or {}
    step_pareto_path = output_dir / "step_pareto.json"
    pareto = _read_json(step_pareto_path) or {"qwen4": {}, "qwen36": {}}

    if "bpb" in steps:
        skip_bpb = bool(
            resume
            and step_bpb
            and profile_path.is_file()
            and (bool(step_dd) if need_dissociation else True)
        )
        if not skip_bpb:
            print("[engram_v5] starting step bpb + teacher profile on mat_35b", flush=True)
            tokenizer, model = _load_model(paths["mat_35b"])
            _place_model_on_accelerator(model, allow_gpu_ple=True)
            wiki, code = _load_eval_corpora(smoke)
            mixed = _load_mixed_corpus(paths, wiki, code)
            max_win = 2 if smoke else 32
            bpb_256_corpus = _bpb(model, tokenizer, mixed, max_win)
            bpb_256_wiki = _bpb(model, tokenizer, wiki, max_win)
            bpb_256_code = _bpb(model, tokenizer, code, max_win)
            sample_ids = tokenizer(wiki[:2048], add_special_tokens=False, return_tensors="pt")
            sample_ids = sample_ids.input_ids[:, : (128 if smoke else 512)].to(_device(model))
            with torch.no_grad():
                last_hidden = (
                    model(input_ids=sample_ids, output_hidden_states=True, use_cache=False)
                    .hidden_states[-1][0]
                    .detach()
                    .cpu()
                )
            torch.save(last_hidden, output_dir / "last_hidden.pt")
            partial_dd_path = output_dir / "step_dissociation_partial.json"
            partial_arms: dict[str, Any] = (_read_json(partial_dd_path) or {}) if resume else {}
            ple_scores: dict[str, Any] | None = None
            with study.zero_qwen4_ple_gates(model) as _n_hooks:
                bpb_ple0_wiki = _bpb(model, tokenizer, wiki, max_win)
                bpb_ple0_code = _bpb(model, tokenizer, code, max_win)
                if need_dissociation:
                    if resume and isinstance(partial_arms.get("ple_off_256"), dict):
                        ple_scores = partial_arms["ple_off_256"]
                        print("[engram_v5] resumed arm ple_off_256", flush=True)
                    else:
                        ple_scores = _score_mem_and_comp(
                            model, tokenizer, bpb_ple0_wiki, bpb_ple0_code, smoke, limit
                        )
                        partial_arms["ple_off_256"] = ple_scores
                        _save_json(partial_dd_path, partial_arms)
            cal_ids = _calibration_ids(tokenizer, smoke)
            reap_cpu, freq_cpu, tea_idx, tea_logp = profile_qwen4_reap_and_teacher_logits(
                model, cal_ids, batch_size=(1 if smoke else 4)
            )
            torch.save(
                {
                    "cal_ids": cal_ids,
                    "reap": reap_cpu,
                    "freq": freq_cpu,
                    "tea_idx": tea_idx,
                    "tea_logp": tea_logp,
                },
                profile_path,
            )
            qwen36_bf16_ready = bool(qwen36_bf16_dir) and Path(qwen36_bf16_dir).is_dir()
            qwen36_extrap = None if qwen36_bf16_ready else _qwen36_bpb(qwen36_eval, wiki, tokenizer)
            if need_dissociation and not step_dd:
                print(
                    "[engram_v5] starting step dissociation (2x2 base/ple0/static-112)", flush=True
                )
                if resume and isinstance(partial_arms.get("base_ple_on_256"), dict):
                    base_scores = partial_arms["base_ple_on_256"]
                    print("[engram_v5] resumed arm base_ple_on_256", flush=True)
                else:
                    base_scores = _score_mem_and_comp(
                        model, tokenizer, bpb_256_wiki, bpb_256_code, smoke, limit
                    )
                    partial_arms["base_ple_on_256"] = base_scores
                    _save_json(partial_dd_path, partial_arms)
                layers = unwrap_qwen4_layers(model)
                static_keep: dict[int, Any] = {}
                for i in range(len(layers)):
                    experts = layers[i].mlp.experts
                    norms = experts.gate_up_proj.detach().float().flatten(1).norm(
                        dim=1
                    ) * experts.down_proj.detach().float().flatten(1).norm(dim=1)
                    static_keep[i] = torch.sort(torch.topk(norms, 112).indices).values.tolist()
                slice_qwen4_experts_inplace(model, static_keep, 112)
                bpb_route_wiki = _bpb(model, tokenizer, wiki, max_win)
                bpb_route_code = _bpb(model, tokenizer, code, max_win)
                if resume and isinstance(partial_arms.get("static_norm_112_ple_on"), dict):
                    route_scores = partial_arms["static_norm_112_ple_on"]
                    print("[engram_v5] resumed arm static_norm_112_ple_on", flush=True)
                else:
                    route_scores = _score_mem_and_comp(
                        model, tokenizer, bpb_route_wiki, bpb_route_code, smoke, limit
                    )
                    partial_arms["static_norm_112_ple_on"] = route_scores
                    _save_json(partial_dd_path, partial_arms)
                if resume and isinstance(partial_arms.get("static_norm_112_ple_off"), dict):
                    crossed_scores = partial_arms["static_norm_112_ple_off"]
                    print("[engram_v5] resumed arm static_norm_112_ple_off", flush=True)
                else:
                    with study.zero_qwen4_ple_gates(model):
                        bpb_crossed_wiki = _bpb(model, tokenizer, wiki, max_win)
                        bpb_crossed_code = _bpb(model, tokenizer, code, max_win)
                        crossed_scores = _score_mem_and_comp(
                            model, tokenizer, bpb_crossed_wiki, bpb_crossed_code, smoke, limit
                        )
                    partial_arms["static_norm_112_ple_off"] = crossed_scores
                    _save_json(partial_dd_path, partial_arms)
                _free(model)
                model = None
                assert ple_scores is not None
                dd = study.compute_double_dissociation(
                    base_mem=base_scores["mem_score"],
                    base_comp=base_scores["comp_score"],
                    route_ablation_mem=route_scores["mem_score"],
                    route_ablation_comp=route_scores["comp_score"],
                    ple_ablation_mem=ple_scores["mem_score"],
                    ple_ablation_comp=ple_scores["comp_score"],
                )
                factorial_2x2: dict[str, Any] = {
                    "base_ple_on_256": base_scores,
                    "ple_off_256": ple_scores,
                    "static_norm_112_ple_on": route_scores,
                    "static_norm_112_ple_off": crossed_scores,
                }
                if paths["mat_16b"].exists():
                    have_kd_on = resume and isinstance(partial_arms.get("reap_kd_112_ple_on"), dict)
                    have_kd_off = resume and isinstance(
                        partial_arms.get("reap_kd_112_ple_off"), dict
                    )
                    if have_kd_on and have_kd_off:
                        kd_ple_on = partial_arms["reap_kd_112_ple_on"]
                        kd_ple_off = partial_arms["reap_kd_112_ple_off"]
                        print("[engram_v5] resumed mat_16b arms", flush=True)
                    else:
                        kd_tok, kd_model = _load_model(paths["mat_16b"])
                        _place_model_on_accelerator(kd_model, allow_gpu_ple=True)
                        if have_kd_on:
                            kd_ple_on = partial_arms["reap_kd_112_ple_on"]
                        else:
                            bpb_kd_on_wiki = _bpb(kd_model, kd_tok, wiki, max_win)
                            bpb_kd_on_code = _bpb(kd_model, kd_tok, code, max_win)
                            kd_ple_on = _score_mem_and_comp(
                                kd_model, kd_tok, bpb_kd_on_wiki, bpb_kd_on_code, smoke, limit
                            )
                            partial_arms["reap_kd_112_ple_on"] = kd_ple_on
                            _save_json(partial_dd_path, partial_arms)
                        if have_kd_off:
                            kd_ple_off = partial_arms["reap_kd_112_ple_off"]
                        else:
                            with study.zero_qwen4_ple_gates(kd_model):
                                bpb_kd_off_wiki = _bpb(kd_model, kd_tok, wiki, max_win)
                                bpb_kd_off_code = _bpb(kd_model, kd_tok, code, max_win)
                                kd_ple_off = _score_mem_and_comp(
                                    kd_model, kd_tok, bpb_kd_off_wiki, bpb_kd_off_code, smoke, limit
                                )
                            partial_arms["reap_kd_112_ple_off"] = kd_ple_off
                            _save_json(partial_dd_path, partial_arms)
                        _free(kd_model)
                    factorial_2x2["reap_kd_112_ple_on"] = kd_ple_on
                    factorial_2x2["reap_kd_112_ple_off"] = kd_ple_off
                step_dd = {
                    "base": base_scores,
                    "route_ablation": route_scores,
                    "ple_ablation": ple_scores,
                    "dd": dd,
                    "base_scores": base_scores,
                    "ple_scores": ple_scores,
                    "route_scores": route_scores,
                    "bpb_route": {"wiki": bpb_route_wiki, "code": bpb_route_code},
                    "double_dissociation": dd,
                    "factorial_2x2": factorial_2x2,
                }
                _save_json(step_dd_path, step_dd)
            if model is not None:
                _free(model)
                model = None
            if qwen36_bf16_ready:
                bpb_grid = expert_grid if "pareto" not in steps else [max(expert_grid)]
                existing_qwen36 = (
                    pareto.get("qwen36") if isinstance(pareto.get("qwen36"), dict) else {}
                )
                qwen36_payload: Any = _sweep_reference_moe_bf16_pareto(
                    qwen36_bf16_dir,
                    expert_grid=bpb_grid,
                    mixed=mixed,
                    wiki=wiki,
                    code=code,
                    smoke=smoke,
                    kd_steps=kd_steps,
                    profile_path=output_dir / "qwen36_reap_teacher_profile.pt",
                    existing=existing_qwen36,
                )
                pareto["qwen36"] = qwen36_payload
                pareto["qwen36_eval_mode"] = "bf16_direct"
            else:
                qwen36_payload = qwen36_extrap
                pareto["qwen36_eval_mode"] = "q4_extrapolated"
            step_bpb = {
                "qwen4_256": {
                    "corpus": bpb_256_corpus,
                    "wiki": bpb_256_wiki,
                    "code": bpb_256_code,
                },
                "qwen4_ple0": {"wiki": bpb_ple0_wiki, "code": bpb_ple0_code},
                "qwen36": qwen36_payload,
            }
            if bool(gemma4_bf16_dir) and Path(gemma4_bf16_dir).is_dir():
                gemma4_bpb = _eval_reference_family_bpb(gemma4_bf16_dir, mixed, wiki, code, smoke)
                if gemma4_bpb:
                    step_bpb["gemma4_26b"] = gemma4_bpb
            _save_json(step_bpb_path, step_bpb)
            _save_json(step_pareto_path, pareto)

    if "pareto" in steps:
        wiki, code = _load_eval_corpora(smoke)
        mixed = _load_mixed_corpus(paths, wiki, code)
        for k in sorted(expert_grid, reverse=True):
            if str(k) in (pareto.get("qwen4") or {}):
                continue
            print(f"[engram_v5] starting pareto k={k}", flush=True)
            if k == 256:
                pareto.setdefault("qwen4", {})[str(k)] = step_bpb.get("qwen4_256") or {}
            elif k == 112 and (paths["mat_16b"] / "model.safetensors.index.json").is_file():
                tokenizer, model = _load_model(paths["mat_16b"])
                _place_model_on_accelerator(model, allow_gpu_ple=True)
                pareto.setdefault("qwen4", {})[str(k)] = {
                    "corpus": _bpb(model, tokenizer, mixed, 2 if smoke else 32),
                    "wiki": _bpb(model, tokenizer, wiki, 2 if smoke else 32),
                    "code": _bpb(model, tokenizer, code, 2 if smoke else 32),
                }
                _free(model)
            else:
                tokenizer, model = _load_model(paths["mat_35b"])
                _place_model_on_accelerator(model, allow_gpu_ple=False)
                profile = torch.load(profile_path, map_location="cpu", weights_only=False)
                cal_ids = profile["cal_ids"]
                reap = profile["reap"]
                layers = unwrap_qwen4_layers(model)
                keep_per_layer = {
                    i: select_qwen4_keep_indices(
                        reap[i],
                        layers[i].mlp.gate.weight.detach().cpu(),
                        k,
                        pinned_experts=(0, 1, 2),
                    )
                    for i in range(len(layers))
                }
                slice_qwen4_experts_inplace(model, keep_per_layer, k)
                basis_file = _wave()._basis(paths["mat_35b"])
                basis_map = (
                    load_lancet_basis_tensors(str(basis_file)) if basis_file.is_file() else {}
                )
                distill_qwen4_kl_subspace_safe(
                    model,
                    cal_ids,
                    profile["tea_idx"],
                    profile["tea_logp"],
                    basis_map,
                    steps=(4 if smoke else kd_steps),
                    grad_accum=2,
                )
                pareto.setdefault("qwen4", {})[str(k)] = {
                    "corpus": _bpb(model, tokenizer, mixed, 2 if smoke else 32),
                    "wiki": _bpb(model, tokenizer, wiki, 2 if smoke else 32),
                    "code": _bpb(model, tokenizer, code, 2 if smoke else 32),
                }
                if k == 80 and mint_12b and not smoke:
                    export_calibrated_qwen4_checkpoint(
                        paths["mat_35b"],
                        paths["mat_12b"],
                        model,
                        keep_per_layer,
                        reap,
                        profile["freq"],
                        80,
                        pinned_experts=(0, 1, 2),
                    )
                    (paths["mat_12b"] / "reap_activation_profile.json").write_text(
                        json.dumps({"k": 80, "layers": len(layers)}, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    _free(model)
                    _wave()._build_split_gguf_and_eval(
                        paths["mat_12b"],
                        paths["gguf_12b"],
                        "Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4",
                        "tenet-lab/Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF",
                        is_compact=True,
                        lora_path=None,
                        smoke=False,
                        llama_dir=Path(llama_dir),
                    )
                else:
                    _free(model)
            _save_json(step_pareto_path, pareto)
        if qwen36_bf16_dir and Path(qwen36_bf16_dir).is_dir():

            def _on_qwen36_step(current: dict[str, Any]) -> None:
                pareto["qwen36"] = current
                _save_json(step_pareto_path, pareto)
                step_bpb["qwen36"] = current
                _save_json(step_bpb_path, step_bpb)

            pareto["qwen36"] = _sweep_reference_moe_bf16_pareto(
                qwen36_bf16_dir,
                expert_grid=expert_grid,
                mixed=mixed,
                wiki=wiki,
                code=code,
                smoke=smoke,
                kd_steps=kd_steps,
                profile_path=output_dir / "qwen36_reap_teacher_profile.pt",
                existing=pareto.get("qwen36"),
                on_step=_on_qwen36_step,
            )
            pareto["qwen36_eval_mode"] = "bf16_direct"
            _save_json(step_pareto_path, pareto)
            _save_json(step_bpb_path, step_bpb)
        qwen36_raw = pareto.get("qwen36") or step_bpb.get("qwen36") or {}
        if not pareto.get("qwen36_eval_mode"):
            has_direct = any(isinstance(v, dict) for v in qwen36_raw.values())
            pareto["qwen36_eval_mode"] = "bf16_direct" if has_direct else "q4_extrapolated"
            _save_json(step_pareto_path, pareto)
        qwen36_map: dict[int, float] = {}
        qwen36_wiki_map: dict[int, float] = {}
        for kk, vv in qwen36_raw.items():
            try:
                key = int(kk)
            except (TypeError, ValueError):
                continue
            entry = vv if isinstance(vv, dict) else {"wiki": vv}
            c_val = float(entry.get("corpus", float("nan")))
            w_val = float(entry.get("wiki", float("nan")))
            qwen36_map[key] = c_val if math.isfinite(c_val) else w_val
            qwen36_wiki_map[key] = w_val
        qwen4_map: dict[int, float] = {}
        qwen4_wiki_map: dict[int, float] = {}
        for kk, vv in (pareto.get("qwen4") or {}).items():
            entry = vv if isinstance(vv, dict) else {"wiki": vv}
            c_val = float(entry.get("corpus", float("nan")))
            w_val = float(entry.get("wiki", float("nan")))
            qwen4_map[int(kk)] = c_val if math.isfinite(c_val) else w_val
            qwen4_wiki_map[int(kk)] = w_val
        baseline = qwen4_map.get(256) or 1e-9
        summary["qwen4_knee"] = study.select_pareto_knee(qwen4_map, baseline, epsilon=epsilon)
        summary["qwen4_wiki_knee"] = study.select_pareto_knee(
            qwen4_wiki_map, qwen4_wiki_map.get(256) or baseline, epsilon=epsilon
        )
        if qwen36_map:
            q36_baseline = qwen36_map.get(256) or qwen36_map[max(qwen36_map)] or 1e-9
            summary["qwen36_knee"] = study.select_pareto_knee(
                qwen36_map, q36_baseline, epsilon=epsilon
            )
            q36_wiki_baseline = qwen36_wiki_map.get(256) or qwen36_wiki_map[max(qwen36_wiki_map)]
            summary["qwen36_wiki_knee"] = study.select_pareto_knee(
                qwen36_wiki_map, q36_wiki_baseline, epsilon=epsilon
            )
        else:
            summary["qwen36_knee"] = None
            summary["qwen36_wiki_knee"] = None

    step_systems_path = output_dir / "step_systems.json"
    systems = _read_json(step_systems_path) or {}
    if "systems" in steps and not (resume and systems):
        print(
            "[engram_v5] starting step systems (H25 mtp.0 + 32k ctx + H26 K=1..3 PSS)", flush=True
        )
        systems = _run_systems(
            paths,
            output_dir,
            Path(llama_dir),
            smoke,
            unsanitized_compact_gguf=unsanitized_compact_gguf,
        )
        _save_json(step_systems_path, systems)

    dd = (step_dd or {}).get("double_dissociation") or {}
    systems = systems or {}
    summary["delta_dd"] = float(dd.get("delta_dd", 0.0))
    summary["alpha_mtp_ratio"] = float(systems.get("alpha_mtp_ratio", 0.0))
    summary["delta_bpb_32k"] = float(systems.get("delta_bpb_32k", 0.0))
    summary["epsilon_3_gib"] = float(systems.get("epsilon_3_gib", 0.0))
    summary["throughput_drop_pct"] = float(systems.get("throughput_drop_pct", 0.0))
    summary["bpb"] = step_bpb
    summary["pareto"] = pareto
    summary["dissociation"] = step_dd
    summary["systems"] = systems
    summary["artifacts"] = {
        "bpb": str(step_bpb_path),
        "dissociation": str(step_dd_path),
        "pareto": str(step_pareto_path),
        "systems": str(step_systems_path),
    }
    summary["qwen36_eval_mode"] = str(pareto.get("qwen36_eval_mode", ""))
    summary["verdict"] = study.evaluate_v5_hypotheses(summary)
    _save_json(output_dir / "summary.json", summary)
    return summary
