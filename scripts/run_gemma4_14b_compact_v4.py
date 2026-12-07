#!/usr/bin/env python3
"""Tenet-Gemma-4-14B-A4B-Compact-v4: REAP + KD compaction, Stage-2, GGUF, upload."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

SRC_MODEL = Path("/mnt/nvme/tenet-lab/tenet_materialized/gemma-4-26B-A4B-it")
COMPACT_DIR = Path("/mnt/nvme/tenet-lab/tenet_materialized/Tenet-Gemma-4-14B-A4B-Compact-v4-Clean")
OUT_BUNDLE = REPO_ROOT / "results/pro_bundles/gemma4_14b_v4"
WORK_GGUF = Path("/mnt/nvme/gguf_work/gemma4_14b_v4")
BASIS_PATH = (
    REPO_ROOT / "results/tenet_releases/Tenet-26B-A4B-Gemma4-Unslop-v2/lancet_basis.safetensors"
)
LLAMA_DIR = Path("/mnt/nvme/llama.cpp")
BASE_MODEL = "google/gemma-4-26B-A4B-it"
REPO_ID = "tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF"
GGUF_NAME = "Tenet-Gemma-4-14B-A4B-AppSec-Pro-v4-f16.gguf"


def unwrap_gemma4_layers(model: nn.Module) -> nn.ModuleList:
    """Return the transformer ``ModuleList`` for the supported Gemma-4 nests."""
    for path in (
        "model.language_model.layers",
        "language_model.model.layers",
        "language_model.layers",
        "model.layers",
        "layers",
    ):
        node: Any = model
        for part in path.split("."):
            node = getattr(node, part, None)
            if node is None:
                break
        if isinstance(node, nn.ModuleList):
            return node
    raise AttributeError("could not locate Gemma-4 transformer layers")


def select_keep_indices(
    scores: torch.Tensor, gate_weight: torch.Tensor, keep: int, penalty: float = 0.03
) -> list[int]:
    """Select experts by normalized REAP score with greedy cosine diversity."""
    s = scores.float().cpu() / scores.float().cpu().mean().clamp_min(1e-8)
    if penalty <= 1e-6:
        return sorted(torch.topk(s, k=min(keep, s.numel())).indices.tolist())
    g = gate_weight.float().cpu()
    g_hat = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    sim = (g_hat @ g_hat.T).clamp(0.0, 1.0)
    chosen: list[int] = []
    avail = s.clone()
    max_sim = torch.zeros_like(s)
    for _ in range(min(keep, s.numel())):
        idx = int(torch.argmax(avail * (1.0 - penalty * max_sim)).item())
        chosen.append(idx)
        avail[idx] = float("-inf")
        max_sim = torch.maximum(max_sim, sim[idx])
    return sorted(chosen)


def _router_topk(out: Any, n_exp: int) -> tuple[torch.Tensor, torch.Tensor]:
    parts = list(out) if isinstance(out, (tuple, list)) else [out]
    top_i = next(
        (
            t
            for t in parts
            if isinstance(t, torch.Tensor) and t.dtype in (torch.int32, torch.int64) and t.ndim >= 2
        ),
        None,
    )
    if top_i is None:
        raise ValueError("router output missing integer top-k indices")
    k = int(top_i.shape[-1])
    ti = top_i.reshape(-1, k).long()
    top_w = next(
        (
            t
            for t in parts
            if isinstance(t, torch.Tensor)
            and t.is_floating_point()
            and tuple(t.shape) == tuple(top_i.shape)
        ),
        None,
    )
    if top_w is None:
        probs = next(
            (
                t
                for t in parts
                if isinstance(t, torch.Tensor) and t.is_floating_point() and t.shape[-1] == n_exp
            ),
            None,
        )
        if probs is None:
            raise ValueError("router output missing matching float top-k weights")
        top_w = torch.gather(probs.reshape(-1, n_exp), 1, ti)
    return top_w.reshape(-1, k), ti


def profile_gemma4_reap_and_teacher_logits(
    model: nn.Module,
    cal_ids: torch.Tensor,
    *,
    topk_distill: int = 64,
    batch_size: int = 4,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Collect REAP activation mass and teacher top-k log-probs in one pass."""
    layers = unwrap_gemma4_layers(model)
    device = next(model.parameters()).device
    n_exp = int(getattr(layers[0].experts, "num_experts", 0)) or int(
        layers[0].experts.gate_up_proj.shape[0]
    )
    freq = {
        layer_idx: torch.zeros(n_exp, dtype=torch.float64, device=device)
        for layer_idx in range(len(layers))
    }
    reap = {
        layer_idx: torch.zeros(n_exp, dtype=torch.float64, device=device)
        for layer_idx in range(len(layers))
    }
    handles = []

    def make_hook(layer_idx: int, layer: nn.Module):
        def hook(_mod, inp, out):
            x = inp[0].detach()
            xf = x.reshape(-1, x.shape[-1])
            top_w, ti = _router_topk(out, freq[layer_idx].numel())
            freq[layer_idx].scatter_add_(
                0, ti.reshape(-1), top_w.reshape(-1).double().to(freq[layer_idx].device)
            )
            exp = layer.experts
            gu_all, dn_all = exp.gate_up_proj, exp.down_proj
            act = getattr(exp, "act_fn", None)
            for e in range(freq[layer_idx].numel()):
                pos = (ti == e).nonzero(as_tuple=False)
                if pos.numel() == 0:
                    continue
                tok, col = pos[:, 0], pos[:, 1]
                xt = xf.index_select(0, tok)
                gew = gu_all[e]
                gu_out = F.linear(xt, gew) if gew.shape[-1] == xt.shape[-1] else xt @ gew
                g_o, u_o = gu_out.chunk(2, dim=-1)
                mid = (act(g_o) if callable(act) else F.gelu(g_o, approximate="tanh")) * u_o
                dew = dn_all[e]
                yout = F.linear(mid, dew) if dew.shape[-1] == mid.shape[-1] else mid @ dew
                w = top_w[tok, col].float()
                reap[layer_idx][e] += (yout.float().norm(dim=-1) * w).sum().to(torch.float64)

        return hook

    for layer_idx, layer in enumerate(layers):
        handles.append(layer.router.register_forward_hook(make_hook(layer_idx, layer)))
    idx_parts: list[torch.Tensor] = []
    lp_parts: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, cal_ids.shape[0], batch_size):
            batch = cal_ids[start : start + batch_size].to(device)
            logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            logp = F.log_softmax(logits, dim=-1)
            k = min(topk_distill, logp.shape[-1])
            top_lp, top_id = torch.topk(logp, k=k, dim=-1)
            idx_parts.append(top_id.to(torch.int32).cpu())
            lp_parts.append(top_lp.to(torch.float16).cpu())
    for handle in handles:
        handle.remove()
    reap_cpu = {layer_idx: t.float().cpu() for layer_idx, t in reap.items()}
    freq_cpu = {layer_idx: t.float().cpu() for layer_idx, t in freq.items()}
    return reap_cpu, freq_cpu, torch.cat(idx_parts, 0), torch.cat(lp_parts, 0)


def eval_masked_gemma4_ppl(
    model: nn.Module,
    val_ids: torch.Tensor,
    keep_per_layer: dict[int, list[int]],
    *,
    batch_size: int = 4,
) -> float:
    """Teacher-forced NLL perplexity with dropped router logits masked to -inf."""
    layers = unwrap_gemma4_layers(model)
    device = next(model.parameters()).device
    handles = []

    def make_hook(keep: list[int]):
        def hook(_mod, _inp, out):
            masked = out.clone()
            n_exp = masked.shape[-1]
            drop = sorted(set(range(n_exp)) - set(keep))
            if drop:
                masked[..., torch.tensor(drop, device=masked.device)] = float("-inf")
            return masked

        return hook

    for layer_idx, layer in enumerate(layers):
        if layer_idx in keep_per_layer:
            handles.append(
                layer.router.proj.register_forward_hook(make_hook(keep_per_layer[layer_idx]))
            )
    was_training = model.training
    model.eval()
    total_nll, total_tok = 0.0, 0
    with torch.no_grad():
        for start in range(0, val_ids.shape[0], batch_size):
            ids = val_ids[start : start + batch_size].to(device)
            logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
            nll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum"
            )
            total_nll += float(nll)
            total_tok += ids[:, 1:].numel()
    for handle in handles:
        handle.remove()
    if was_training:
        model.train()
    return math.exp(total_nll / max(1, total_tok))


def _config_sections(model: nn.Module) -> list[Any]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return []
    sections: list[Any] = [cfg]
    nested = getattr(cfg, "text_config", None)
    if nested is not None and nested is not cfg:
        sections.append(nested)
    return sections


def _clamp_topk(module: Any, k: int) -> None:
    for name in ("top_k_experts", "num_experts_per_tok"):
        value = getattr(module, name, None)
        if isinstance(value, int) and not isinstance(value, bool):
            setattr(module, name, min(value, k))


def slice_gemma4_experts_inplace(
    model: nn.Module, keep_per_layer: dict[int, list[int]], k_target: int
) -> None:
    """Slice router/experts tensors in place and refresh expert-count metadata."""
    layers = unwrap_gemma4_layers(model)
    for layer_idx, layer in enumerate(layers):
        keep = sorted(set(keep_per_layer.get(layer_idx, list(range(k_target)))))
        router = layer.router
        proj = router.proj
        n_exp_before = int(proj.out_features)
        proj.weight = nn.Parameter(proj.weight.data[keep].clone())
        if proj.bias is not None:
            proj.bias = nn.Parameter(proj.bias.data[keep].clone())
        proj.out_features = k_target
        pes = getattr(router, "per_expert_scale", None)
        if isinstance(pes, nn.Parameter) and pes.ndim == 1 and pes.shape == (n_exp_before,):
            router.per_expert_scale = nn.Parameter(pes.data[keep].clone())
        exp = layer.experts
        if hasattr(exp, "gate_up_proj"):
            exp.gate_up_proj = nn.Parameter(exp.gate_up_proj.data[keep].clone())
        if hasattr(exp, "down_proj"):
            exp.down_proj = nn.Parameter(exp.down_proj.data[keep].clone())
        for module in (router, exp):
            module.num_experts = k_target
            _clamp_topk(module, k_target)
        for section in _config_sections(model):
            for name in ("num_experts", "num_local_experts", "n_routed_experts"):
                if getattr(section, name, None) is not None:
                    setattr(section, name, k_target)
            _clamp_topk(section, k_target)


def distill_gemma4_kl_subspace_safe(
    model: nn.Module,
    cal_ids: torch.Tensor,
    val_ids: torch.Tensor,
    tea_idx: torch.Tensor,
    tea_logp: torch.Tensor,
    basis_per_layer: dict[int, torch.Tensor],
    *,
    steps: int = 160,
    batch_size: int = 2,
    grad_accum: int = 2,
) -> tuple[float, float]:
    """Top-k forward-KL + CE distillation preserving the Stage-1 down_proj subspace."""
    from sml.adaptation.lora import _project_delta_orthogonal

    layers = unwrap_gemma4_layers(model)
    device = next(model.parameters()).device
    for param in model.parameters():
        param.requires_grad_(False)
    down_init: dict[int, torch.Tensor] = {}
    router_p, dense_p, expert_p = [], [], []
    for layer_idx, layer in enumerate(layers):
        for param in (
            getattr(layer.router.proj, "weight", None),
            getattr(layer.router, "per_expert_scale", None),
        ):
            if isinstance(param, nn.Parameter):
                param.requires_grad_(True)
                router_p.append(param)
        for name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, name, None)
            if isinstance(mod, nn.Linear):
                mod.weight.requires_grad_(True)
                dense_p.append(mod.weight)
        if isinstance(getattr(layer.experts, "down_proj", None), nn.Parameter):
            layer.experts.down_proj.requires_grad_(True)
            expert_p.append(layer.experts.down_proj)
        if layer_idx in basis_per_layer:
            down_init[layer_idx] = layer.mlp.down_proj.weight.detach().clone()
    groups = []
    if router_p:
        groups.append({"params": router_p, "lr": 8.0e-5})
    if dense_p:
        groups.append({"params": dense_p, "lr": 2.0e-5})
    if expert_p:
        groups.append({"params": expert_p, "lr": 1.0e-5})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=2.0e-6)
    trainable = [p for group in groups for p in group["params"]]

    @torch.no_grad()
    def _eval_holdout_kl() -> float:
        was_tr = model.training
        model.eval()
        kls: list[float] = []
        # Evaluate teacher-student KL on the last min(8, n) calibration blocks
        eval_n = min(8, int(cal_ids.shape[0]))
        for s_i in range(int(cal_ids.shape[0]) - eval_n, int(cal_ids.shape[0])):
            b_ids = cal_ids[s_i : s_i + 1].to(device)
            b_lp = F.log_softmax(
                model(input_ids=b_ids, use_cache=False).logits[:, :-1, :].float(), dim=-1
            )
            b_ti = tea_idx[s_i : s_i + 1].to(device).long()
            b_tl = tea_logp[s_i : s_i + 1].to(device).float()
            kls.append(
                float((b_tl.exp() * (b_tl - torch.gather(b_lp, 2, b_ti))).sum(dim=-1).mean().item())
            )
        if was_tr:
            model.train()
        return sum(kls) / max(1, len(kls))

    val_before = _eval_holdout_kl()
    print(f"[distill] teacher-student KL before KD: {val_before:.5f} nats", flush=True)
    best_ppl = val_before
    best_state = [p.detach().cpu().clone() for p in trainable]
    train_n = (
        max(1, int(cal_ids.shape[0]) - 8) if int(cal_ids.shape[0]) > 8 else int(cal_ids.shape[0])
    )
    perm = torch.randperm(train_n)
    cursor = 0
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        for _acc in range(grad_accum):
            if cursor >= train_n:
                perm = torch.randperm(train_n)
                cursor = 0
            i = int(perm[cursor].item())
            cursor += 1
            ids = cal_ids[i : i + 1].to(device)
            logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
            logp = F.log_softmax(logits, dim=-1)
            ti = tea_idx[i : i + 1].to(device).long()
            tl = tea_logp[i : i + 1].to(device).float()
            tea_p = tl.exp()
            stu_g = torch.gather(logp, 2, ti)
            kl = (tea_p * (tl - stu_g)).sum(dim=-1).mean()
            (kl / grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        for layer_idx, init in down_init.items():
            weight = layers[layer_idx].mlp.down_proj.weight
            delta = (weight.data - init).float()
            proj = _project_delta_orthogonal(delta, basis_per_layer[layer_idx].to(weight.device))
            weight.data.copy_((init.float() + proj).to(weight.dtype))
        if (step + 1) % 40 == 0 or (step + 1) == steps:
            cur_kl = _eval_holdout_kl()
            print(
                f"[distill step {step + 1}/{steps}] holdout_kl={cur_kl:.5f} (best={best_ppl:.5f})",
                flush=True,
            )
            if cur_kl < best_ppl:
                best_ppl = cur_kl
                best_state = [p.detach().cpu().clone() for p in trainable]
    with torch.no_grad():
        for param, saved in zip(trainable, best_state, strict=True):
            param.data.copy_(saved.to(device=param.device, dtype=param.dtype))
    for param in trainable:
        param.requires_grad_(False)
    model.eval()
    return val_before, best_ppl


def export_calibrated_gemma4_checkpoint(
    src_dir: Path,
    out_dir: Path,
    model: nn.Module,
    keep_per_layer: dict[int, list[int]],
    reap_cpu: dict[int, torch.Tensor],
    freq_cpu: dict[int, torch.Tensor],
    k_target: int,
    penalty: float,
) -> dict[str, Any]:
    """Stream the calibrated tensors into a new checkpoint and write the report."""
    from safetensors.torch import load_file, save_file

    src, out = Path(src_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    layers = unwrap_gemma4_layers(model)

    def replacement(key: str) -> torch.Tensor | None:
        match = re.search(r"layers\.(\d+)\.", key)
        if not match:
            return None
        layer_idx = int(match.group(1))
        if layer_idx >= len(layers) or layer_idx not in keep_per_layer:
            return None
        suffix = key.split(f"layers.{layer_idx}.", 1)[1]
        layer = layers[layer_idx]
        table = {
            "router.proj.weight": layer.router.proj.weight,
            "router.proj.bias": getattr(layer.router.proj, "bias", None),
            "router.per_expert_scale": getattr(layer.router, "per_expert_scale", None),
            "mlp.gate_proj.weight": layer.mlp.gate_proj.weight,
            "mlp.up_proj.weight": layer.mlp.up_proj.weight,
            "mlp.down_proj.weight": layer.mlp.down_proj.weight,
            "experts.gate_up_proj": layer.experts.gate_up_proj,
            "experts.down_proj": layer.experts.down_proj,
        }
        target = table.get(suffix)
        return target if isinstance(target, torch.Tensor) else None

    weight_map: dict[str, str] = {}
    total = 0
    params_before, params_after = 0, 0
    for shard in sorted(src.glob("*.safetensors")):
        if shard.name == "lancet_basis.safetensors":
            continue
        tensors = {}
        for key, value in load_file(str(shard)).items():
            params_before += int(value.numel())
            new = replacement(key)
            tensors[key] = (
                new.detach().to(torch.bfloat16).cpu().contiguous() if new is not None else value
            )
        save_file(tensors, str(out / shard.name))
        for key, value in tensors.items():
            weight_map[key] = shard.name
            params_after += int(value.numel())
            total += int(value.numel()) * int(value.element_size())
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    orig_config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    orig_experts = int(
        (orig_config.get("text_config") or {}).get("num_experts")
        or orig_config.get("num_experts")
        or k_target
    )
    config["num_experts"] = k_target
    for name in ("num_experts", "num_local_experts", "n_routed_experts"):
        config[name] = k_target
    nested = config.get("text_config")
    if isinstance(nested, dict):
        for name in ("num_experts", "num_local_experts", "n_routed_experts"):
            nested[name] = k_target
        for name in ("top_k_experts", "num_experts_per_tok"):
            if isinstance(nested.get(name), int):
                nested[name] = min(nested[name], k_target)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    skip = {
        "model.safetensors.index.json",
        "config.json",
        "compact_report.json",
        "lancet_basis.safetensors",
    }
    for entry in src.iterdir():
        if entry.is_file() and entry.suffix != ".safetensors" and entry.name not in skip:
            (out / entry.name).write_bytes(entry.read_bytes())
    report = {
        "schema_version": "tenet.compact.v2_calibrated_reap_kd",
        "num_experts": orig_experts,
        "target_experts": k_target,
        "params_before": params_before,
        "params_after": params_after,
        "reduction_ratio": round(1.0 - params_after / max(1, params_before), 6),
        "diversity_penalty": penalty,
        "layer_count": len(keep_per_layer),
        "layers": {
            str(layer_idx): {
                "keep_indices": keep,
                "reap_scores": [round(float(v), 6) for v in reap_cpu[layer_idx].tolist()]
                if layer_idx in reap_cpu
                else [],
                "router_mass": [round(float(v), 6) for v in freq_cpu[layer_idx].tolist()]
                if layer_idx in freq_cpu
                else [],
            }
            for layer_idx, keep in sorted(keep_per_layer.items())
        },
    }
    (out / "compact_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _run(
    cmd: list[str], *, check: bool = True, capture: bool = False
) -> subprocess.CompletedProcess:
    """Run a command; stream live by default, capture only when explicitly asked."""
    return subprocess.run(cmd, check=check, capture_output=capture, text=True)


def _calibration_ids(tokenizer: Any, *, smoke: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack dense, zero-padding 512-token blocks (with leading BOS) across prose, math, and code."""
    if smoke:
        return torch.randint(10, 1000, (2, 64)), torch.randint(10, 1000, (4, 64))
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    seq_len = 512
    bos_id = getattr(tokenizer, "bos_token_id", None)
    wt_tr = hf_hub_download(
        "Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset"
    )
    wt_va = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1/validation-00000-of-00001.parquet",
        repo_type="dataset",
    )
    gsm_tr = hf_hub_download(
        "openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset"
    )
    wt_train_txt = "\n".join(
        r.rstrip("\n") for r in pq.read_table(wt_tr)["text"].to_pylist() if r and r.strip()
    )
    wt_val_txt = "\n".join(
        r.rstrip("\n") for r in pq.read_table(wt_va)["text"].to_pylist() if r and r.strip()
    )
    gsm_rows = pq.read_table(gsm_tr).to_pylist()

    def fmt_gsm(rows: list[dict[str, Any]]) -> str:
        out = []
        for r in rows:
            msgs = [
                {
                    "role": "user",
                    "content": (
                        "Solve the math problem concisely and end your final line with "
                        f"`#### <number>`.\n\nProblem: {r['question']}"
                    ),
                },
                {"role": "assistant", "content": r["answer"]},
            ]
            out.append(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
                )
            )
        return "\n".join(out)

    py_files = sorted((REPO_ROOT / "src/sml").rglob("*.py"))[:40]
    code_txt = "\n\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in py_files)
    sec_p = REPO_ROOT / "results/secgym_v03/train.jsonl"
    sec_txt = (
        "\n\n".join(
            str(json.loads(ln).get("prompt", ""))
            + "\n"
            + str(json.loads(ln).get("gold_completion", ""))
            for ln in sec_p.read_text(encoding="utf-8").splitlines()[:60]
            if ln.strip()
        )
        if sec_p.is_file()
        else code_txt
    )

    def pack_blocks(text: str, count: int) -> list[list[int]]:
        inner = seq_len - (1 if isinstance(bos_id, int) else 0)
        ids = list(tokenizer.encode(text, add_special_tokens=False))
        need = count * inner
        if len(ids) < need:
            ids = (ids * ((need // max(1, len(ids))) + 2))[:need]
        stride = max(inner, (len(ids) - inner) // max(1, count))
        blocks: list[list[int]] = []
        for i in range(count):
            chunk = ids[i * stride : i * stride + inner]
            if len(chunk) == inner:
                blocks.append(([bos_id] + chunk) if isinstance(bos_id, int) else chunk)
        return blocks[:count]

    cal_blocks = (
        pack_blocks(wt_train_txt, 20)
        + pack_blocks(fmt_gsm(gsm_rows[:320]), 20)
        + pack_blocks(code_txt, 16)
        + pack_blocks(sec_txt, 8)
    )
    val_blocks = pack_blocks(wt_val_txt, 6) + pack_blocks(fmt_gsm(gsm_rows[-160:]), 6)
    return torch.tensor(cal_blocks, dtype=torch.long), torch.tensor(val_blocks, dtype=torch.long)


def _stage2_command(smoke: bool) -> list[str]:
    small = "4" if smoke else "240"
    return [
        sys.executable,
        str(REPO_ROOT / "scripts/run_tenet_v4_stage2.py"),
        "--include-mlp-gate-up",
        "--tenet-model",
        str(COMPACT_DIR),
        "--base-model",
        BASE_MODEL,
        "--basis-path",
        str(BASIS_PATH),
        "--dpo-dataset-dir",
        str(REPO_ROOT / "results/secgym_v03_dpo"),
        "--dpo-limit",
        small,
        "--dpo-epochs",
        "1",
        "--dpo-batch-size",
        "1",
        "--grad-accum-steps",
        "8",
        "--dpo-lr",
        "6e-5",
        "--dpo-beta",
        "0.10",
        "--dpo-nll-weight",
        "0.40",
        "--rlvr-dataset-dir",
        str(REPO_ROOT / "results/secgym_v03"),
        "--rlvr-task",
        "secgym",
        "--secgym-safe-ratio",
        "0.25",
        "--soup-alpha",
        "0.75",
        "--limit",
        "2" if smoke else "24",
        "--eval-limit",
        "2" if smoke else "8",
        "--rank",
        "16",
        "--alpha",
        "32.0",
        "--max-seq-len",
        "4096",
        "--max-new-tokens",
        "960",
        "--out-dir",
        str(OUT_BUNDLE),
        "--gguf-out-name",
        GGUF_NAME,
    ]


def _readme(k_target: int = 64, q4_gib: float = 8.1, iq3_gib: float = 6.2) -> str:
    return (
        "---\n"
        "license: apache-2.0\n"
        "base_model: google/gemma-4-26B-A4B-it\n"
        "base_model_relation: quantized\n"
        "pipeline_tag: image-text-to-text\n"
        "library_name: gguf\n"
        "tags:\n"
        "- gguf\n- llama.cpp\n- ollama\n- moe\n- gemma-4\n- compact-moe\n"
        "- reap-hope\n- terse-unslop\n- appsec\n- tenet\n- cka-gguf\n"
        "---\n\n"
        "# Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF\n\n"
        "Activation-calibrated **REAP + Teacher Top-64 Forward-KL** compaction "
        f"(`128 -> {k_target}` "
        "routed experts, preserving `top_k=8` `A4B` active parameters and parallel dense GeGLU MLP "
        "in `Q8_0`) of `google/gemma-4-26B-A4B-it` (`Apache-2.0`).\n\n"
        f"- **CKA-Q4_K_M:** `{q4_gib:.2f} GiB` (fits 12 GB GPUs & 16 GB Apple Silicon)\n"
        f"- **CKA-IQ3_M:** `{iq3_gib:.2f} GiB` (fits 8 GB–12 GB edge devices)\n"
        "- **Enterprise Companion (`Team Pack`):** `Tenet-Gemma-4-14B-A4B-AppSec-Pro-v4-f16.gguf` "
        "(Subspace-Safe Stage-2 SwiGLU/GeGLU RLVR + Paired-SAFE adapter for `tenet audit`).\n"
    )


def _gguf_and_upload(smoke: bool) -> dict[str, Any]:
    import urllib.request
    from collections import Counter

    import pyarrow.parquet as pq
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    from sml.adaptation.secgym import evaluate_secgym_completion_detailed
    from sml.appsec.auditor import openai_chat_generator

    WORK_GGUF.mkdir(parents=True, exist_ok=True)
    OUT_BUNDLE.mkdir(parents=True, exist_ok=True)
    bf16 = WORK_GGUF / "Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-BF16.gguf"
    mmproj = WORK_GGUF / "mmproj-model-f16.gguf"
    q4 = WORK_GGUF / "Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-Q4_K_M.gguf"
    q3 = WORK_GGUF / "Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-IQ3_M.gguf"
    imatrix = WORK_GGUF / "imatrix.dat"
    lora = OUT_BUNDLE / GGUF_NAME

    # Sanitize COMPACT_DIR if an earlier export included lancet_basis.safetensors
    (COMPACT_DIR / "lancet_basis.safetensors").unlink(missing_ok=True)
    idx_file = COMPACT_DIR / "model.safetensors.index.json"
    if idx_file.is_file():
        idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
        wm = idx_data.get("weight_map", {})
        if any(v == "lancet_basis.safetensors" for v in wm.values()):
            idx_data["weight_map"] = {
                k: v for k, v in wm.items() if v != "lancet_basis.safetensors"
            }
            idx_file.write_text(json.dumps(idx_data, indent=2) + "\n", encoding="utf-8")

    if not q4.is_file() or not q3.is_file():
        if bf16.is_file() and bf16.stat().st_size < 1024**3:
            bf16.unlink(missing_ok=True)
        if not bf16.is_file():
            _run(
                [
                    sys.executable,
                    str(LLAMA_DIR / "convert_hf_to_gguf.py"),
                    str(COMPACT_DIR),
                    "--outfile",
                    str(bf16),
                    "--outtype",
                    "bf16",
                ]
            )
        if not mmproj.is_file():
            _run(
                [
                    sys.executable,
                    str(LLAMA_DIR / "convert_hf_to_gguf.py"),
                    str(COMPACT_DIR),
                    "--mmproj",
                    "--outtype",
                    "f16",
                    "--outfile",
                    str(mmproj),
                ],
                check=False,
            )
        corpus = WORK_GGUF / "imatrix_corpus.txt"
        task = REPO_ROOT / "results/pro_bundles/task_matched_imatrix_v4.txt"
        parts = [task.read_text(encoding="utf-8")] if task.is_file() else []
        try:
            wt_pq = hf_hub_download(
                "Salesforce/wikitext",
                "wikitext-2-raw-v1/train-00000-of-00001.parquet",
                repo_type="dataset",
            )
            parts.append("\n".join(pq.read_table(wt_pq)["text"].to_pylist()[:800]))
        except Exception:
            pass
        corpus.write_text("\n\n".join(parts), encoding="utf-8")
        if not imatrix.is_file():
            _run(
                [
                    str(LLAMA_DIR / "build/bin/llama-imatrix"),
                    "-m",
                    str(bf16),
                    "-f",
                    str(corpus),
                    "--chunks",
                    "10",
                    "-ngl",
                    "99",
                    "-t",
                    "16",
                    "-o",
                    str(imatrix),
                ]
            )
        tensor_type = r"^blk\.[0-9]+\.ffn_(down|gate|up)\.weight$=q8_0"
        for dest, quant in ((q4, "Q4_K_M"), (q3, "IQ3_M")):
            if not dest.is_file():
                _run(
                    [
                        str(LLAMA_DIR / "build/bin/llama-quantize"),
                        "--imatrix",
                        str(imatrix),
                        "--tensor-type",
                        tensor_type,
                        str(bf16),
                        str(dest),
                        quant,
                        "16",
                    ]
                )
        bf16.unlink(missing_ok=True)

    wiki_raw = Path("/mnt/nvme/gguf_work/compact_16b_bench/wiki_clean.test.raw")
    ppl_corpus = wiki_raw if wiki_raw.is_file() else (WORK_GGUF / "imatrix_corpus.txt")
    perp = _run(
        [
            str(LLAMA_DIR / "build/bin/llama-perplexity"),
            "-m",
            str(q4),
            "-f",
            str(ppl_corpus),
            "--chunks",
            "60",
            "-c",
            "512",
            "-ngl",
            "99",
        ],
        capture=True,
        check=False,
    )

    port = 18089
    api_base = f"http://127.0.0.1:{port}/v1"
    srv_log = (OUT_BUNDLE / "llama_server_gemma4.log").open("w", encoding="utf-8")
    server = subprocess.Popen(
        [
            str(LLAMA_DIR / "build/bin/llama-server"),
            "-m",
            str(q4),
            "--lora",
            str(lora),
            "-ngl",
            "99",
            "-c",
            "8192",
            "--reasoning",
            "off",
            "--chat-template-kwargs",
            '{"enable_thinking":false}',
            "--reasoning-format",
            "none",
            "--port",
            str(port),
        ],
        stdout=srv_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("llama-server failed health check for Gemma-4-14B-A4B-Compact-v4")

        t0 = time.monotonic()
        eval_rows = [
            json.loads(ln)
            for ln in (REPO_ROOT / "results/secgym_v03/eval.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ][:16]
        p1 = pk = vt = vp1 = vpk = st = sp1 = spk = repaired = 0
        cots: list[int] = []
        fails: Counter[str] = Counter()
        for idx, row in enumerate(eval_rows):
            is_vuln = bool(row.get("is_vulnerable", True))
            vt += int(is_vuln)
            st += int(not is_vuln)
            cur_prompt = row["prompt"]
            ep1 = epk = False
            for k_turn in range(4):
                comp = openai_chat_generator(
                    cur_prompt,
                    k_turn,
                    api_base=api_base,
                    model="tenet-gemma4-14b-compact-v4",
                    api_key="local",
                    max_tokens=960,
                    timeout_sec=120.0,
                )
                cot_part = comp.split("</think>", 1)[0] if "</think>" in comp else ""
                cots.append(len(cot_part.replace("<think>", "").split()))
                res = evaluate_secgym_completion_detailed(row, comp)
                ok = (res.reward >= 0.80) if not is_vuln else (res.reward >= 0.99)
                if ok:
                    if k_turn == 0:
                        ep1 = True
                    else:
                        repaired += 1
                    epk = True
                    break
                fails[res.failure_reason or "unknown"] += 1
                if is_vuln and k_turn + 1 < 4:
                    cur_prompt = (
                        f"{row['prompt']}\n\n<sandbox_feedback>\nPrevious attempt failed "
                        f"verification: {res.failure_reason}. Fix <reproducer_test> and <patch> "
                        f"against <file>.\n</sandbox_feedback>"
                    )
            p1 += int(ep1)
            pk += int(epk)
            vp1 += int(ep1 and is_vuln)
            vpk += int(epk and is_vuln)
            sp1 += int(ep1 and not is_vuln)
            spk += int(epk and not is_vuln)
            print(f"[gemma4-14b {idx + 1}/16] vuln={is_vuln} p1={ep1} p4={epk}", flush=True)

        secgym_summary = {
            "model": "Tenet-Gemma-4-14B-A4B-Compact-v4 + Gemma-AppSec-Pro-v4",
            "base_gguf": q4.name,
            "lora_gguf": lora.name,
            "episodes": len(eval_rows),
            "vulnerable_episodes": vt,
            "safe_twin_episodes": st,
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "overall_pass_at_1_rate": round(p1 / max(1, len(eval_rows)), 4),
            "overall_pass_at_4_rate": round(pk / max(1, len(eval_rows)), 4),
            "vuln_pass_at_1_rate": round(vp1 / max(1, vt), 4),
            "vuln_pass_at_4_rate": round(vpk / max(1, vt), 4),
            "safe_abstention_at_1_rate": round(sp1 / max(1, st), 4),
            "safe_abstention_at_4_rate": round(spk / max(1, st), 4),
            "self_repair_recoveries": repaired,
            "mean_cot_words": round(sum(cots) / max(1, len(cots)), 2),
            "top_failure_reasons": dict(fails.most_common(10)),
        }
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(server.pid), signal.SIGKILL)
        srv_log.close()

    eval_dir = REPO_ROOT / "results"
    (eval_dir / "launch_v4").mkdir(parents=True, exist_ok=True)
    (eval_dir / "appsec_eval_v4").mkdir(parents=True, exist_ok=True)
    (eval_dir / "appsec_eval_v4/secgym_v03_gemma4_14b_summary.json").write_text(
        json.dumps(secgym_summary, indent=2) + "\n", encoding="utf-8"
    )
    compact_rep = json.loads((OUT_BUNDLE / "compact_report.json").read_text(encoding="utf-8"))
    k_target = int(compact_rep.get("target_experts", 64))
    q4_gib = q4.stat().st_size / (1024**3)
    iq3_gib = q3.stat().st_size / (1024**3)
    (eval_dir / "launch_v4/gemma4_14b_compact_eval.json").write_text(
        json.dumps(
            {
                "perplexity_tail": (perp.stdout or "")[-800:],
                "q4_k_m_gib": round(q4_gib, 3),
                "iq3_m_gib": round(iq3_gib, 3),
                "secgym_v03": secgym_summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    readme_txt = _readme(k_target=k_target, q4_gib=q4_gib, iq3_gib=iq3_gib)
    (WORK_GGUF / "README.md").write_text(readme_txt, encoding="utf-8")
    (OUT_BUNDLE / "README_HF_GGUF.md").write_text(readme_txt, encoding="utf-8")

    # Community GGUF files ONLY (paid AppSec-Pro LoRA stays strictly in OUT_BUNDLE for Team Pack)
    upload_files = [
        q4,
        q3,
        mmproj,
        imatrix,
        OUT_BUNDLE / "compact_report.json",
        OUT_BUNDLE / "reap_activation_profile.json",
        WORK_GGUF / "README.md",
    ]
    present_files = [p for p in upload_files if p.is_file()]
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=REPO_ID, repo_type="model", private=True, exist_ok=True)
    existing_hf: set[str] = set()
    with contextlib.suppress(Exception):
        existing_hf = {
            s.rfilename for s in api.repo_info(REPO_ID, repo_type="model").siblings or []
        }
    to_commit = [
        p
        for p in present_files
        if p.suffix != ".gguf" and p.name != "imatrix.dat" or p.name not in existing_hf
    ]
    if to_commit:
        api.create_commit(
            repo_id=REPO_ID,
            repo_type="model",
            commit_message="Update Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4 card & benchmarks",
            operations=[
                CommitOperationAdd(path_in_repo=path.name, path_or_fileobj=str(path))
                for path in to_commit
            ],
        )
    summary = {
        "repo_id": REPO_ID,
        "private": True,
        "files": {p.name: p.stat().st_size for p in present_files},
    }
    (OUT_BUNDLE / "gguf_upload_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    _run(["bash", str(REPO_ROOT / "scripts/remote/nebius_ctl.sh"), "s3-sync-up"], check=False)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_gemma4_14b_compact_v4")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    from scripts.run_agentic_coder_foundry import _load_model_and_tokenizer

    SRC_MODEL.parent.mkdir(parents=True, exist_ok=True)
    if not (SRC_MODEL / "config.json").is_file():
        from huggingface_hub import snapshot_download

        snapshot_download(BASE_MODEL, local_dir=str(SRC_MODEL))
    if args.smoke:
        from sml.adaptation.dpo import (
            load_lancet_basis_tensors,
            resolve_agentic_2d_lora_targets,
        )

        model, tokenizer, cfg = _load_model_and_tokenizer(str(SRC_MODEL))
        cal_ids, val_ids = _calibration_ids(tokenizer, smoke=True)
        reap, _freq, tea_idx, tea_logp = profile_gemma4_reap_and_teacher_logits(
            model, cal_ids, batch_size=2
        )
        layers = unwrap_gemma4_layers(model)
        keep = {
            idx: select_keep_indices(reap[idx], layers[idx].router.proj.weight.detach(), 60, 0.03)
            for idx in range(len(reap))
        }
        _ = eval_masked_gemma4_ppl(model, val_ids, keep, batch_size=2)
        slice_gemma4_experts_inplace(model, keep, 60)
        basis = load_lancet_basis_tensors(str(BASIS_PATH))
        distill_gemma4_kl_subspace_safe(
            model, cal_ids, val_ids, tea_idx, tea_logp, basis, steps=2, batch_size=1, grad_accum=1
        )
        tc = getattr(cfg, "text_config", cfg)
        targets = resolve_agentic_2d_lora_targets(
            model,
            num_hidden_layers=int(tc.num_hidden_layers),
            d_model=int(tc.hidden_size),
            include_mlp_gate_up=True,
        )
        assert len(targets) == int(tc.num_hidden_layers) * 4, f"unexpected targets={len(targets)}"
        print(f"[SMOKE PASS] Gemma-4 REAP+KD+SwiGLU verified ({len(targets)} modules)", flush=True)
        return 0
    if not (COMPACT_DIR / "compact_report.json").is_file():
        model, tokenizer, _ = _load_model_and_tokenizer(str(SRC_MODEL))
        cal_ids, val_ids = _calibration_ids(tokenizer, smoke=args.smoke)
        reap, freq, tea_idx, tea_logp = profile_gemma4_reap_and_teacher_logits(
            model, cal_ids, batch_size=2 if args.smoke else 4
        )
        teacher_ppl = eval_masked_gemma4_ppl(model, val_ids, {})
        print(f"[pareto] Clean teacher val_ppl={teacher_ppl:.4f}", flush=True)
        chose: tuple[int, float, dict[int, list[int]]] | None = None
        for k in (60, 64, 72):
            for penalty in (0.0, 0.03):
                keep = {
                    layer_idx: select_keep_indices(
                        reap[layer_idx],
                        unwrap_gemma4_layers(model)[layer_idx].router.proj.weight.detach(),
                        k,
                        penalty,
                    )
                    for layer_idx in range(len(reap))
                }
                ppl = eval_masked_gemma4_ppl(model, val_ids, keep)
                print(
                    f"[pareto] K={k} pen={penalty:.2f} -> pre_kd_ppl={ppl:.4f} "
                    f"({ppl / max(1e-6, teacher_ppl):.3f}x teacher)",
                    flush=True,
                )
                if ppl <= 1.25 * teacher_ppl and chose is None:
                    chose = (k, penalty, keep)
            if chose:
                break
        k_target, penalty, keep = chose or (
            72,
            0.03,
            {
                layer_idx: select_keep_indices(
                    reap[layer_idx],
                    unwrap_gemma4_layers(model)[layer_idx].router.proj.weight.detach(),
                    72,
                    0.03,
                )
                for layer_idx in range(len(reap))
            },
        )
        slice_gemma4_experts_inplace(model, keep, k_target)
        basis = __import__(
            "sml.adaptation.dpo", fromlist=["load_lancet_basis_tensors"]
        ).load_lancet_basis_tensors(str(BASIS_PATH))
        distill_gemma4_kl_subspace_safe(
            model,
            cal_ids,
            val_ids,
            tea_idx,
            tea_logp,
            basis,
            steps=4 if args.smoke else 160,
            batch_size=2,
            grad_accum=2,
        )
        OUT_BUNDLE.mkdir(parents=True, exist_ok=True)
        report = export_calibrated_gemma4_checkpoint(
            SRC_MODEL, COMPACT_DIR, model, keep, reap, freq, k_target, penalty
        )
        (OUT_BUNDLE / "compact_report.json").write_text(json.dumps(report, indent=2) + "\n")
        (OUT_BUNDLE / "reap_activation_profile.json").write_text(
            json.dumps({str(layer_idx): t.tolist() for layer_idx, t in reap.items()}, indent=2)
            + "\n"
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if not (OUT_BUNDLE / "stage2_summary.json").is_file():
        _run(_stage2_command(args.smoke))
    summary = json.loads((OUT_BUNDLE / "stage2_summary.json").read_text())
    if args.smoke:
        assert summary.get("orthogonality_ok") is True
        assert any(OUT_BUNDLE.glob("*.gguf"))
        return 0
    if not (OUT_BUNDLE / "gguf_upload_summary.json").is_file():
        _gguf_and_upload(args.smoke)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
