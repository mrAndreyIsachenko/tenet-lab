"""Activation-calibrated REAP + subspace-safe Top-64 KL compaction for Inkling-2-Mini."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from sml.adaptation.dpo import load_lancet_basis_tensors
from sml.surgery.compact import compact_moe_checkpoint_streaming

_LAYER_PATHS = (
    "model.model.language_model.layers",
    "model.model.llm.layers",
    "model.language_model.layers",
    "model.llm.layers",
    "language_model.layers",
    "llm.layers",
)
_CORPUS = (
    (
        "A bakery sells 45 croissants at $4 each and 30 muffins at $3 each. "
        "After spending $85 on flour and butter, what is the net profit? "
        "Step by step: 45*4=180, 30*3=90, total=270, 270-85=185. #### 185"
    ),
    (
        "A build cluster runs 12 workers that each finish 15 jobs per hour. "
        "If 900 jobs are queued and 3 workers go offline after 2 hours, how many "
        "total hours does the queue take? 12*15*2=360; 540/(9*15)=4; 2+4=6. #### 6"
    ),
    (
        "A cloud disk costs $0.08 per GiB-month. Migrating 1,500 GiB and deleting "
        "35% of stale snapshots saves how many dollars over 4 months? "
        "Saved: 525 GiB * 0.08 * 4 = 168. #### 168"
    ),
    (
        "Write a Python function `merge_intervals(intervals: list[tuple[int, int]])` "
        "that sorts and merges overlapping closed intervals in O(n log n) time."
    ),
    "Audit this Flask route for IDOR: /orders/<int:order_id> returns any user invoice.",
    "Write a pytest proving path traversal is blocked in a bundle reader helper.",
    "Implement a TypeScript MCP tool that lists repository files under a sandbox root.",
    "Refactor a MoE router so expert pruning preserves top-k routing mass on kept experts.",
)


def rewrite_calibrated_router_and_wo_safetensors(
    output_dir: Path, updates: dict[str, torch.Tensor]
) -> int:
    pending = dict(updates)
    updated = 0
    for shard in sorted(output_dir.glob("model*.safetensors")):
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():  # noqa: SIM118
                tensor = handle.get_tensor(key)
                patch = pending.pop(key, None)
                if patch is None:
                    tensors[key] = tensor.contiguous()
                    continue
                if tuple(patch.shape) != tuple(tensor.shape):
                    raise ValueError(f"{key}: update/tensor shape mismatch")
                tensors[key] = patch.to(dtype=tensor.dtype).contiguous()
                updated += 1
        temp = shard.with_name(shard.name + ".tmp")
        save_file(tensors, str(temp))
        os.replace(temp, shard)
    return updated


def project_delta_orthogonal_to_basis(
    param: torch.Tensor, init_weight: torch.Tensor, basis_2d: torch.Tensor
) -> None:
    with torch.no_grad():
        q, _ = torch.linalg.qr(basis_2d.float().T.to(param.device))
        delta = param.float() - init_weight.float()
        delta = delta - q @ (q.T @ delta)
        param.copy_((init_weight.float().to(param.device) + delta).to(param.dtype))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--basis-path", type=Path, default=None)
    parser.add_argument("--target-experts", type=int, default=64)
    parser.add_argument("--diversity-penalty", type=float, default=0.0)
    parser.add_argument("--calib-samples", type=int, default=48)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--kd-steps", type=int, default=0)
    parser.add_argument("--kd-lr", type=float, default=8e-5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--topk-distill", type=int, default=64)
    parser.add_argument("--static-only", action="store_true")
    return parser.parse_args(argv)


def _write_summary(out_dir: Path, payload: dict[str, Any]) -> None:
    path = out_dir / "compaction_kd_summary.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_dialogues() -> list[tuple[list[dict[str, str]], str]]:
    dialogues: list[tuple[list[dict[str, str]], str]] = []
    with contextlib.suppress(Exception):
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        pq_path = hf_hub_download(
            "openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset"
        )
        rows = pq.read_table(pq_path).slice(0, 24).to_pylist()
        for r in rows[:20]:
            dialogues.append(
                (
                    [
                        {"role": "user", "content": str(r["question"])},
                        {"role": "assistant", "content": str(r["answer"])},
                    ],
                    "low",
                )
            )
    data = Path(__file__).resolve().parents[1] / "results" / "secgym_v04" / "train.jsonl"
    if data.exists():
        for line in data.read_text(encoding="utf-8").splitlines()[:16]:
            with contextlib.suppress(json.JSONDecodeError):
                row = json.loads(line)
                pr = str(row.get("prompt", "")).strip()[:1200]
                cp = str(row.get("gold_completion", "")).strip()[:1000]
                if pr and cp:
                    dialogues.append(
                        (
                            [
                                {"role": "user", "content": pr},
                                {"role": "assistant", "content": cp},
                            ],
                            "none",
                        )
                    )
    for item in _CORPUS:
        dialogues.append(([{"role": "user", "content": item}], "low"))
    return dialogues


def _token_blocks(tokenizer: Any, count: int, seq_len: int) -> list[torch.Tensor]:
    dialogues = _load_dialogues()
    blocks: list[torch.Tensor] = []
    for idx in range(min(count, max(len(dialogues), 1)) if len(dialogues) >= 24 else count):
        msgs, effort = dialogues[idx % len(dialogues)]
        raw = "\n\n".join(m["content"] for m in msgs)
        if hasattr(tokenizer, "apply_chat_template"):
            with contextlib.suppress(Exception):
                raw = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=(len(msgs) == 1),
                    reasoning_effort=effort,
                )
        toks = list(tokenizer(raw, add_special_tokens=False)["input_ids"])[:seq_len]
        if not toks:
            toks = list(tokenizer(raw, add_special_tokens=True)["input_ids"])[:seq_len]
        if toks:
            blocks.append(torch.tensor(toks, dtype=torch.long).unsqueeze(0))
    if not blocks:
        raise ValueError("calibration corpus tokenized to zero tokens")
    return blocks


def _find(root: Any, *paths: str) -> Any:
    for dotted in paths:
        node = root
        for part in dotted.split("."):
            node = getattr(node, part, None)
            if node is None:
                break
        if node is not None:
            return node
    return None


def _topk_kl(logits: torch.Tensor, vals: torch.Tensor, idx: torch.Tensor, temp: float):
    student = (logits.float() / temp).gather(-1, idx.to(logits.device))
    teacher = torch.softmax(vals.float().to(logits.device) / temp, dim=-1)
    flat_s = F.log_softmax(student.reshape(-1, student.size(-1)), dim=-1)
    flat_t = teacher.reshape(-1, teacher.size(-1))
    return F.kl_div(flat_s, flat_t, reduction="batchmean") * (temp * temp)


def _eval_kl(model: Any, cached: list[Any], temp: float) -> float:
    device = next(model.parameters()).device
    with torch.inference_mode():
        losses = [
            float(_topk_kl(model(input_ids=ids.to(device)).logits, vals, idx, temp))
            for ids, vals, idx in cached[:4]
        ]
    return sum(losses) / max(1, len(losses))


def _accumulate(
    activity: dict[int, torch.Tensor],
    reap: dict[int, torch.Tensor],
    exp_norm: torch.Tensor,
    idx: int,
    mod: Any,
    inp: Any,
    out: Any,
) -> None:
    if (
        isinstance(out, tuple)
        and len(out) >= 3
        and isinstance(out[1], torch.Tensor)
        and isinstance(out[2], torch.Tensor)
    ):
        weights = out[1].detach().float().to("cpu", dtype=torch.float64)
        indices = out[2].detach().long().to("cpu")
        activity[idx].scatter_add_(0, indices.reshape(-1), weights.reshape(-1))
        contrib = weights * exp_norm[indices]
        reap[idx].scatter_add_(0, indices.reshape(-1), contrib.reshape(-1))
        return
    if inp and isinstance(inp[0], torch.Tensor) and hasattr(mod, "weight"):
        logits = F.linear(inp[0].float(), mod.weight.float())
    else:
        logits = out[0] if isinstance(out, tuple) else out
    probs = torch.softmax(logits.float(), dim=-1)
    dims = tuple(range(probs.ndim - 1))
    reduced = (probs.sum(dim=dims) if dims else probs).detach().to("cpu", dtype=torch.float64)
    activity[idx] += reduced
    reap[idx] += reduced * exp_norm


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.static_only:
        plan = compact_moe_checkpoint_streaming(
            args.source_dir,
            args.output_dir,
            target_experts=args.target_experts,
            diversity_penalty=args.diversity_penalty,
            pinned_experts=(0, 1, 2),
        )
        payload = {"mode": "static_nvfp4_reap", "target_experts": args.target_experts}
        _write_summary(args.output_dir, {**payload, "plan": plan})
        return 0

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.source_dir)
    blocks = _token_blocks(tokenizer, args.calib_samples, args.seq_len)
    teacher = AutoModelForImageTextToText.from_pretrained(
        args.source_dir, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()
    layers = _find(teacher, *_LAYER_PATHS)
    if layers is None:
        raise ValueError("could not locate the text decoder layers")
    activity: dict[int, torch.Tensor] = {}
    reap: dict[int, torch.Tensor] = {}
    handles = []
    for idx, layer in enumerate(layers):
        gate = _find(layer, "mlp.gate", "mlp.router")
        if gate is None or getattr(gate, "weight", None) is None:
            continue
        n_exp = int(gate.weight.shape[0])
        activity[idx] = torch.zeros(n_exp, dtype=torch.float64)
        reap[idx] = torch.zeros(n_exp, dtype=torch.float64)
        dp = _find(layer, "mlp.experts.down_proj", "mlp.experts.w2_weight")
        if (
            isinstance(dp, torch.Tensor)
            and dp.ndim >= 2
            and int(dp.shape[0]) == n_exp
            and dp.dtype != torch.uint8
        ):
            enorm = dp.detach().float().flatten(1).norm(dim=1).to("cpu", dtype=torch.float64)
        else:
            enorm = torch.ones(n_exp, dtype=torch.float64)
        handles.append(
            gate.register_forward_hook(
                lambda m, inp, out, i=idx, en=enorm: _accumulate(activity, reap, en, i, m, inp, out)
            )
        )
    device = next(teacher.parameters()).device
    cached: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with torch.inference_mode():
        for ids in blocks:
            out_t = teacher(input_ids=ids.to(device))
            if args.kd_steps > 0:
                logits = out_t.logits.float()
                vals, idx_t = logits.topk(args.topk_distill, dim=-1)
                cached.append((ids, vals.cpu(), idx_t.cpu()))
                del logits
            del out_t
    for handle in handles:
        handle.remove()
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    profile = {f"layer_{k}": v.to(torch.float32).tolist() for k, v in activity.items()}
    pinned_by_layer = {
        str(k): sorted(torch.topk(v, min(args.target_experts, int(v.numel()))).indices.tolist())
        for k, v in reap.items()
    }
    plan = compact_moe_checkpoint_streaming(
        args.source_dir,
        args.output_dir,
        target_experts=args.target_experts,
        diversity_penalty=args.diversity_penalty,
        activity_profile=profile,
        pinned_experts=pinned_by_layer,
    )
    jinja_path = args.output_dir / "chat_template.jinja"
    if jinja_path.is_file():
        tpl = jinja_path.read_text(encoding="utf-8")
        if "else 0.9 -%}" in tpl:
            jinja_path.write_text(tpl.replace("else 0.9 -%}", "else 0.2 -%}", 1), encoding="utf-8")
    tok_cfg_path = args.output_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        tcfg = tok_cfg_path.read_text(encoding="utf-8")
        if "else 0.9 -%}" in tcfg:
            tok_cfg_path.write_text(tcfg.replace("else 0.9 -%}", "else 0.2 -%}"), encoding="utf-8")
    summary: dict[str, Any] = {"target_experts": args.target_experts, "plan": plan}
    if args.kd_steps <= 0:
        _write_summary(args.output_dir, {**summary, "mode": "static_calibrated_reap"})
        return 0

    student = AutoModelForImageTextToText.from_pretrained(
        args.output_dir, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()
    for param in student.parameters():
        param.requires_grad_(False)
    s_layers = _find(student, *_LAYER_PATHS)
    trainable: list[torch.Tensor] = []
    wo_params: dict[int, torch.Tensor] = {}
    init_wo: dict[int, torch.Tensor] = {}
    for idx, layer in enumerate(s_layers):
        gate = _find(layer, "mlp.gate", "mlp.router")
        for name in ("weight", "bias", "e_score_correction_bias"):
            param = getattr(gate, name, None) if gate is not None else None
            if isinstance(param, torch.nn.Parameter):
                param.requires_grad_(True)
                trainable.append(param)
        wo = _find(layer, "self_attn.o_proj.linear", "attn.wo_ud", "self_attn.o_proj")
        if wo is not None and isinstance(getattr(wo, "weight", None), torch.nn.Parameter):
            wo.weight.requires_grad_(True)
            trainable.append(wo.weight)
            wo_params[idx], init_wo[idx] = wo.weight, wo.weight.detach().clone()
    if not trainable:
        _write_summary(args.output_dir, {**summary, "mode": "static_calibrated_reap"})
        return 0
    basis_map: dict[int, torch.Tensor] = {}
    if args.basis_path is not None and args.basis_path.exists():
        d_model = int(next(iter(wo_params.values())).shape[0]) if wo_params else None
        basis_map = load_lancet_basis_tensors(args.basis_path, expected_d_model=d_model)
    pre_kd_kl = _eval_kl(student, cached, args.temperature)
    optimizer = torch.optim.AdamW(trainable, lr=args.kd_lr)
    for step in range(args.kd_steps):
        ids, vals, idx = cached[step % len(cached)]
        s_device = next(student.parameters()).device
        logits = student(input_ids=ids.to(s_device)).logits
        loss = _topk_kl(logits, vals, idx, args.temperature)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        for idx, param in wo_params.items():
            basis = basis_map.get(idx)
            if basis is not None:
                project_delta_orthogonal_to_basis(param, init_wo[idx], basis)
    post_kd_kl = _eval_kl(student, cached, args.temperature)
    updates: dict[str, torch.Tensor] = {}
    for idx, layer in enumerate(_find(student, *_LAYER_PATHS)):
        gate = _find(layer, "mlp.gate", "mlp.router")
        prefix = f"model.llm.layers.{idx}.mlp.gate"
        if gate is not None and getattr(gate, "weight", None) is not None:
            updates[f"{prefix}.weight"] = gate.weight.detach().cpu()
            bias_val = getattr(gate, "bias", None)
            if bias_val is None:
                bias_val = getattr(gate, "e_score_correction_bias", None)
            if bias_val is not None:
                updates[f"{prefix}.bias"] = bias_val.detach().cpu()
        wo = _find(layer, "self_attn.o_proj.linear", "attn.wo_ud", "self_attn.o_proj")
        if wo is not None and getattr(wo, "weight", None) is not None:
            updates[f"model.llm.layers.{idx}.attn.wo_ud.weight"] = wo.weight.detach().cpu()
    updated = rewrite_calibrated_router_and_wo_safetensors(args.output_dir, updates)
    summary.update(
        {
            "mode": "activation_calibrated_reap_kd",
            "pre_kd_kl": pre_kd_kl,
            "post_kd_kl": post_kd_kl,
            "updated_tensors": updated,
        }
    )
    _write_summary(args.output_dir, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
