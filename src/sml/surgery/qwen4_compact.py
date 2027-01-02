"""Activation-calibrated REAP + Subspace-Safe Top-64 Teacher KL compaction for Qwen4 MoE."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sml.surgery.compact import plan_moe_compaction

__all__ = [
    "unwrap_qwen4_layers",
    "offload_qwen4_ple_to_cpu",
    "select_qwen4_keep_indices",
    "profile_qwen4_reap_and_teacher_logits",
    "slice_qwen4_experts_inplace",
    "distill_qwen4_kl_subspace_safe",
    "export_calibrated_qwen4_checkpoint",
    "activate_qwen4_cuda_kernels",
]
_LAYER_PATHS = (
    "model.language_model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "model.layers",
    "layers",
)
_BACKBONE_RE = re.compile(r"^(?!mtp\.)(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.")
_MTP_RE = re.compile(r"^mtp\.layers\.(\d+)\.mlp\.")
_SIDE_FILES = {"lancet_basis.safetensors", "column_moments.safetensors"}


def unwrap_qwen4_layers(model: nn.Module) -> nn.ModuleList:
    """Return the transformer ``ModuleList`` for the supported Qwen-4 nests."""
    for path in _LAYER_PATHS:
        node: Any = model
        for part in path.split("."):
            node = getattr(node, part, None)
            if node is None:
                break
        if isinstance(node, nn.ModuleList):
            return node
    raise AttributeError("could not locate Qwen-4 transformer layers")


def _walk(value: Any):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _walk(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk(item)


def _move(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move(v, device) for v in value)
    if isinstance(value, list):
        return [_move(v, device) for v in value]
    if isinstance(value, dict):
        return {k: _move(v, device) for k, v in value.items()}
    return value


def offload_qwen4_ple_to_cpu(model: nn.Module) -> int:
    """Move every PLE embedding submodule to CPU and round-trip hook its I/O."""
    count = 0
    for name, module in model.named_modules():
        if not name.endswith((".ple.ple_embedding", "ple_embedding")):
            continue
        holder: dict[str, torch.device] = {}

        def pre(_m, args, kwargs, h=holder):
            dev = next((t.device for t in _walk((args, kwargs)) if t.device.type != "cpu"), None)
            if dev is None:
                dev = next(
                    (p.device for p in model.parameters() if p.device.type != "cpu"),
                    torch.device("cpu"),
                )
            h["device"] = dev
            return _move(args, torch.device("cpu")), _move(kwargs, torch.device("cpu"))

        def post(_m, _args, output, h=holder):
            return _move(output, h.get("device", torch.device("cpu")))

        module.to("cpu").requires_grad_(False)
        for buffer in module.buffers():
            buffer.requires_grad_(False)
        module.register_forward_pre_hook(pre, with_kwargs=True)
        module.register_forward_hook(post)
        count += 1
    return count


def select_qwen4_keep_indices(
    scores: torch.Tensor,
    gate_weight: torch.Tensor,
    keep: int,
    *,
    penalty: float = 0.03,
    pinned_experts: Sequence[int] = (0, 1, 2),
) -> list[int]:
    """Normalized REAP score plus greedy cosine diversity with pinned experts pre-seeded."""
    score = scores.float().cpu()
    score = score / score.mean().clamp_min(1e-8)
    keep = min(int(keep), int(score.numel()))
    gate = gate_weight.float().cpu()
    gate = gate / gate.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    sim = (gate @ gate.T).clamp(0.0, 1.0)
    penalty = min(max(float(penalty), 0.0), 0.95)
    chosen: list[int] = []
    avail, max_sim = score.clone(), torch.zeros_like(score)
    for candidate in pinned_experts:
        i = int(candidate)
        if len(chosen) >= keep:
            break
        if 0 <= i < score.numel() and i not in chosen:
            chosen.append(i)
            avail[i] = float("-inf")
            max_sim = torch.maximum(max_sim, sim[i])
    while len(chosen) < keep:
        i = int(torch.argmax(avail * (1.0 - penalty * max_sim)).item())
        chosen.append(i)
        avail[i] = float("-inf")
        max_sim = torch.maximum(max_sim, sim[i])
    return sorted(chosen)


def _qwen4_router_topk(out: Any, n_exp: int, top_k: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize either a router ``(top_w, top_i)`` tuple or raw float logits."""
    if isinstance(out, (tuple, list)):
        tensors = [t for t in out if isinstance(t, torch.Tensor)]
        idx = next(
            (t for t in tensors if t.dtype in (torch.int32, torch.int64) and t.ndim >= 2), None
        )
        if idx is not None:
            k, ti = int(idx.shape[-1]), idx.reshape(-1, int(idx.shape[-1])).long()
            w = next(
                (
                    t
                    for t in tensors
                    if t.is_floating_point() and tuple(t.shape) == tuple(idx.shape)
                ),
                None,
            )
            if w is None:
                probs = next(
                    (t for t in tensors if t.is_floating_point() and t.shape[-1] == n_exp), None
                )
                if probs is None:
                    raise ValueError("router output missing matching float weights")
                w = torch.gather(probs.reshape(-1, n_exp), 1, ti)
            return w.reshape(-1, k).float(), ti
        out = tensors[0] if tensors else out
    probs = F.softmax(out.reshape(-1, n_exp).float(), dim=-1)
    w, ti = torch.topk(probs, k=min(int(top_k), n_exp), dim=-1)
    return w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8), ti


def profile_qwen4_reap_and_teacher_logits(
    model: nn.Module,
    cal_ids: torch.Tensor,
    *,
    topk_distill: int = 64,
    top_k_experts: int = 8,
    batch_size: int = 2,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Collect REAP activation mass and teacher top-k log-probs in one forward pass."""
    layers = unwrap_qwen4_layers(model)
    device = next(model.parameters()).device
    gate0 = layers[0].mlp.gate
    n_exp = int(getattr(gate0, "out_features", 0)) or int(gate0.weight.shape[0])
    freq = {i: torch.zeros(n_exp, dtype=torch.float64, device=device) for i in range(len(layers))}
    reap = {i: torch.zeros(n_exp, dtype=torch.float64, device=device) for i in range(len(layers))}
    handles = []

    def make_hook(layer_idx: int, layer: nn.Module):
        def hook(_mod, inp, out):
            x = inp[0].detach()
            xf = x.reshape(-1, x.shape[-1])
            tw, ti = _qwen4_router_topk(out, n_exp, top_k_experts)
            freq[layer_idx].scatter_add_(0, ti.reshape(-1), tw.reshape(-1).double().to(device))
            exp = layer.mlp.experts
            gu_all, dn_all = exp.gate_up_proj, exp.down_proj
            act = getattr(exp, "act_fn", None)
            for e in range(n_exp):
                pos = (ti == e).nonzero(as_tuple=False)
                if pos.numel() == 0:
                    continue
                tok, col = pos[:, 0], pos[:, 1]
                xt = xf.index_select(0, tok)
                gew = gu_all[e]
                gu_out = F.linear(xt, gew) if gew.shape[-1] == xt.shape[-1] else xt @ gew
                g_o, u_o = gu_out.chunk(2, dim=-1)
                mid = (act(g_o) if callable(act) else F.silu(g_o)) * u_o
                dew = dn_all[e]
                yout = F.linear(mid, dew) if dew.shape[-1] == mid.shape[-1] else mid @ dew
                w = tw[tok, col].float()
                reap[layer_idx][e] += (yout.float().norm(dim=-1) * w).sum().to(torch.float64)

        return hook

    for i, layer in enumerate(layers):
        handles.append(layer.mlp.gate.register_forward_hook(make_hook(i, layer)))
    ids, lps = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, cal_ids.shape[0], batch_size):
            batch = cal_ids[start : start + batch_size].to(device)
            outs = model(input_ids=batch, use_cache=False)
            logits = (outs.logits if hasattr(outs, "logits") else outs[0])[:, :-1, :].float()
            logp = F.log_softmax(logits, dim=-1)
            lp, tid = torch.topk(logp, k=min(topk_distill, logp.shape[-1]), dim=-1)
            ids.append(tid.to(torch.int32).cpu())
            lps.append(lp.to(torch.float16).cpu())
    for handle in handles:
        handle.remove()
    reap_cpu = {i: t.float().cpu() for i, t in reap.items()}
    freq_cpu = {i: t.float().cpu() for i, t in freq.items()}
    return reap_cpu, freq_cpu, torch.cat(ids, 0), torch.cat(lps, 0)


def _clamp_topk(module: Any, k: int) -> None:
    for name in ("top_k_experts", "num_experts_per_tok"):
        value = getattr(module, name, None)
        if isinstance(value, int) and not isinstance(value, bool):
            setattr(module, name, min(value, k))


def slice_qwen4_experts_inplace(
    model: nn.Module, keep_per_layer: dict[int, list[int]], k_target: int
) -> None:
    """Slice router and packed expert tensors along dim 0, refreshing expert metadata."""
    for i, layer in enumerate(unwrap_qwen4_layers(model)):
        keep = sorted(set(keep_per_layer.get(i, list(range(k_target)))))
        gate, exp, mlp = layer.mlp.gate, layer.mlp.experts, layer.mlp
        gate.weight = nn.Parameter(gate.weight.data[keep].clone())
        if getattr(gate, "bias", None) is not None:
            gate.bias = nn.Parameter(gate.bias.data[keep].clone())
        if hasattr(gate, "out_features"):
            gate.out_features = k_target
        for name in ("gate_up_proj", "down_proj"):
            tensor = getattr(exp, name, None)
            if isinstance(tensor, nn.Parameter):
                setattr(exp, name, nn.Parameter(tensor.data[keep].clone()))
        for module in (gate, exp, mlp):
            module.num_experts = k_target
            _clamp_topk(module, k_target)
        cfg = getattr(model, "config", None)
        for section in (cfg, getattr(cfg, "text_config", None)):
            if section is not None:
                if hasattr(section, "num_experts"):
                    section.num_experts = k_target
                _clamp_topk(section, k_target)


def activate_qwen4_cuda_kernels(model: Any, *, training: bool = False) -> bool:
    """Enable Hub CUDA kernels when running on CUDA; best-effort/no-op otherwise."""
    try:
        if not torch.cuda.is_available():
            return False
        if not any(p.is_cuda for p in model.parameters()):
            return False
        if not hasattr(model, "set_use_kernels"):
            return False
        import importlib

        Mode = importlib.import_module("kernels").Mode

        model.set_use_kernels(
            True,
            None,
            Mode.TRAINING if training else Mode.INFERENCE,
            {"": "cuda"},
            False,
        )
        return True
    except Exception:
        return False


def distill_qwen4_kl_subspace_safe(
    model: nn.Module,
    cal_ids: torch.Tensor,
    tea_idx: torch.Tensor,
    tea_logp: torch.Tensor,
    basis_per_layer: dict[int, torch.Tensor],
    *,
    steps: int = 200,
    grad_accum: int = 2,
) -> tuple[float, float]:
    """Top-k teacher forward-KL distillation projecting shared-expert deltas off the basis."""
    from sml.adaptation.lora import _project_delta_orthogonal

    layers = unwrap_qwen4_layers(model)
    device = next(model.parameters()).device
    for param in model.parameters():
        param.requires_grad_(False)
    init, router_p, dense_p, expert_p = {}, [], [], []
    for i, layer in enumerate(layers):
        mlp = layer.mlp
        if isinstance(getattr(mlp.gate, "weight", None), nn.Parameter):
            mlp.gate.weight.requires_grad_(True)
            router_p.append(mlp.gate.weight)
        shared = getattr(mlp, "shared_expert", None)
        for name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(shared, name, None) if shared is not None else None
            if isinstance(mod, nn.Linear):
                mod.weight.requires_grad_(True)
                dense_p.append(mod.weight)
        sgate = getattr(mlp, "shared_expert_gate", None)
        if isinstance(sgate, nn.Linear):
            sgate.weight.requires_grad_(True)
            dense_p.append(sgate.weight)
        if isinstance(getattr(mlp.experts, "down_proj", None), nn.Parameter):
            mlp.experts.down_proj.requires_grad_(True)
            expert_p.append(mlp.experts.down_proj)
        if i in basis_per_layer and shared is not None:
            init[i] = shared.down_proj.weight.detach().clone()
    groups = [
        {"params": p, "lr": lr}
        for p, lr in ((router_p, 8e-5), (dense_p, 2e-5), (expert_p, 1e-5))
        if p
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=2e-6)
    trainable = [p for group in groups for p in group["params"]]

    @torch.no_grad()
    def holdout() -> float:
        was = model.training
        activate_qwen4_cuda_kernels(model, training=False)
        model.eval()
        vals, n, m = [], int(cal_ids.shape[0]), min(8, int(cal_ids.shape[0]))
        for j in range(n - m, n):
            batch = cal_ids[j : j + 1].to(device)
            logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            logp = F.log_softmax(logits, dim=-1)
            ti = tea_idx[j : j + 1].to(device).long()
            tl = tea_logp[j : j + 1].to(device).float()
            vals.append(float((tl.exp() * (tl - torch.gather(logp, 2, ti))).sum(-1).mean()))
        if was:
            activate_qwen4_cuda_kernels(model, training=True)
            model.train()
        return sum(vals) / max(1, len(vals))

    before = best = holdout()
    state = [p.detach().cpu().clone() for p in trainable]
    train_n = (
        max(1, int(cal_ids.shape[0]) - 8) if int(cal_ids.shape[0]) > 8 else int(cal_ids.shape[0])
    )
    perm, cursor = torch.randperm(train_n), 0
    activate_qwen4_cuda_kernels(model, training=True)
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        idx_list: list[int] = []
        for _ in range(grad_accum):
            if cursor >= train_n:
                perm, cursor = torch.randperm(train_n), 0
            idx_list.append(int(perm[cursor].item()))
            cursor += 1
        idx_cal = torch.tensor(idx_list, dtype=torch.long, device=cal_ids.device)
        idx_ti = torch.tensor(idx_list, dtype=torch.long, device=tea_idx.device)
        idx_tl = torch.tensor(idx_list, dtype=torch.long, device=tea_logp.device)

        def _sequential_accum(indices: list[int] = idx_list) -> None:
            for j in indices:
                batch = cal_ids[j : j + 1].to(device)
                logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
                logp = F.log_softmax(logits, dim=-1)
                ti = tea_idx[j : j + 1].to(device).long()
                tl = tea_logp[j : j + 1].to(device).float()
                kl = (tl.exp() * (tl - torch.gather(logp, 2, ti))).sum(-1).mean()
                (kl / grad_accum).backward()

        try:
            batch = cal_ids[idx_cal].to(device)
            logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            logp = F.log_softmax(logits, dim=-1)
            ti = tea_idx[idx_ti].to(device).long()
            tl = tea_logp[idx_tl].to(device).float()
            kl = (tl.exp() * (tl - torch.gather(logp, 2, ti))).sum(-1).mean()
            kl.backward()
        except torch.cuda.OutOfMemoryError:
            if grad_accum > 1:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                opt.zero_grad(set_to_none=True)
                _sequential_accum()
            else:
                raise
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        for i, base in init.items():
            weight = layers[i].mlp.shared_expert.down_proj.weight
            base_dev = base.to(device=weight.device, dtype=weight.dtype)
            delta = (weight.data - base_dev).float()
            proj = _project_delta_orthogonal(delta, basis_per_layer[i].to(weight.device))
            weight.data.copy_((base_dev.float() + proj).to(weight.dtype))
        if (step + 1) % 20 == 0 or (step + 1) == steps:
            current = holdout()
            if current < best:
                best = current
                state = [p.detach().cpu().clone() for p in trainable]
            print(f"[kd] step {step + 1}/{steps} holdout_kl={current:.4f}", flush=True)
    with torch.no_grad():
        for param, saved in zip(trainable, state, strict=True):
            param.data.copy_(saved.to(device=param.device, dtype=param.dtype))
    for param in trainable:
        param.requires_grad_(False)
    activate_qwen4_cuda_kernels(model, training=False)
    model.eval()
    return before, best


def _mlp_tensor(layer: nn.Module, suffix: str) -> torch.Tensor | None:
    mlp = layer.mlp
    shared = getattr(mlp, "shared_expert", None)
    table = {
        "gate.weight": getattr(mlp.gate, "weight", None),
        "gate.bias": getattr(mlp.gate, "bias", None),
        "experts.gate_up_proj": getattr(mlp.experts, "gate_up_proj", None),
        "experts.down_proj": getattr(mlp.experts, "down_proj", None),
        "shared_expert.gate_proj.weight": getattr(
            getattr(shared, "gate_proj", None), "weight", None
        ),
        "shared_expert.up_proj.weight": getattr(getattr(shared, "up_proj", None), "weight", None),
        "shared_expert.down_proj.weight": getattr(
            getattr(shared, "down_proj", None), "weight", None
        ),
        "shared_expert_gate.weight": getattr(
            getattr(mlp, "shared_expert_gate", None), "weight", None
        ),
    }
    return table.get(suffix)


def export_calibrated_qwen4_checkpoint(
    src_dir: Path,
    out_dir: Path,
    model: nn.Module,
    keep_per_layer: dict[int, list[int]],
    reap_cpu: dict[int, torch.Tensor],
    freq_cpu: dict[int, torch.Tensor],
    k_target: int,
    *,
    penalty: float = 0.03,
    pinned_experts: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Stream calibrated weights into a compacted checkpoint, including MTP layers."""
    from safetensors.torch import load_file, save_file

    src, out = Path(src_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    layers = unwrap_qwen4_layers(model)
    plan = plan_moe_compaction(
        src, target_experts=k_target, diversity_penalty=penalty, pinned_experts=pinned_experts
    )
    fallback = sorted(set(list(pinned_experts) + list(range(k_target))))[:k_target]
    wm: dict[str, str] = {}
    total = pb = pa = ple = bb = ba = 0
    mtp_done: set[str] = set()
    for shard in sorted(src.glob("*.safetensors")):
        if shard.name in _SIDE_FILES:
            continue
        tensors = {}
        for key, value in load_file(str(shard)).items():
            pb += int(value.numel())
            is_ple = ".ple." in key or "ngram" in key
            is_mtp = bool(_MTP_RE.match(key))
            is_bb = not is_mtp and not is_ple
            if is_ple:
                ple += int(value.numel())
            new = None
            match = _BACKBONE_RE.match(key)
            if match and int(match.group(1)) in keep_per_layer:
                new = _mlp_tensor(layers[int(match.group(1))], key[match.end() :])
            mtp = _MTP_RE.match(key)
            if mtp and key[mtp.end() :] in {
                "gate.weight",
                "gate.bias",
                "experts.gate_up_proj",
                "experts.down_proj",
            }:
                lid = f"mtp.{int(mtp.group(1))}"
                keep = plan.get("layers", {}).get(lid, {}).get("keep_indices", fallback)
                if value.ndim and int(value.shape[0]) > k_target:
                    new = value[keep]
                mtp_done.add(lid)
            tensor = (
                new.detach().to(value.dtype).cpu().contiguous()
                if isinstance(new, torch.Tensor)
                else value
            )
            tensors[key] = tensor
            numel = int(tensor.numel())
            pa += numel
            if is_bb:
                bb += int(value.numel())
                ba += numel
        save_file(tensors, str(out / shard.name))
        for key, tensor in tensors.items():
            wm[key] = shard.name
            total += int(tensor.numel()) * int(tensor.element_size())
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": wm}, indent=2) + "\n",
        encoding="utf-8",
    )
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    orig = int(
        (cfg.get("text_config") or {}).get("num_experts") or cfg.get("num_experts") or k_target
    )
    sections = [cfg] + ([cfg["text_config"]] if isinstance(cfg.get("text_config"), dict) else [])
    for section in sections:
        for name in ("num_experts", "num_local_experts", "n_routed_experts"):
            if name in section or name == "num_experts":
                section[name] = k_target
        for name in ("num_experts_per_tok", "top_k_experts"):
            if isinstance(section.get(name), int):
                section[name] = min(section[name], k_target)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    skip = {"model.safetensors.index.json", "config.json", "compact_report.json"} | _SIDE_FILES
    for entry in src.iterdir():
        if entry.name in skip:
            continue
        if entry.is_dir():
            shutil.copytree(entry, out / entry.name, dirs_exist_ok=True)
        elif entry.suffix != ".safetensors":
            shutil.copy2(entry, out / entry.name)
    report = {
        "schema_version": "tenet.compact.v2_calibrated_reap_kd",
        "num_experts": orig,
        "target_experts": k_target,
        "params_before": pb,
        "params_after": pa,
        "ple_engram_params": ple,
        "backbone_params_before": bb,
        "backbone_params_after": ba,
        "mtp_layers_compacted": sorted(mtp_done),
        "diversity_penalty": penalty,
        "layer_count": len(keep_per_layer),
        "layers": {
            str(i): {
                "keep_indices": keep,
                "reap_scores": [round(float(v), 6) for v in reap_cpu[i].tolist()]
                if i in reap_cpu
                else [],
                "router_mass": [round(float(v), 6) for v in freq_cpu[i].tolist()]
                if i in freq_cpu
                else [],
            }
            for i, keep in sorted(keep_per_layer.items())
        },
    }
    (out / "compact_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
