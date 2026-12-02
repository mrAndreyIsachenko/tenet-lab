# ADR-016: Atom-Resolved Soft-Column Lancet & Hybrid Linear-Attention Surgery (H23)

- **Date:** 2026-12-01
- **Status:** Accepted
- **Hypotheses:** H23
- **Supersedes / Extends:** ADR-005 (H9 Lancet), ADR-010 (H15 Tri-Anchor Lancet), ADR-011 (H18 Quant-Snap), ADR-014 (H21 Strata-Tier MoE Lancet), ADR-015 (H22 Looped-MoE & Drafter Sync)
- **Blueprint Spec:** `docs/specs/tenet-v3.1-atom-column-lancet.md`

## Context

Three structural inefficiencies remain in uniform matrix-level subspace surgery (`H9`–`H22`) on modern hybrid Gated-DeltaNet / fine-grained MoE architectures (`Qwen3.5`, `Qwen3.6`, `Qwen3.8`, `Qwen 4`):

1. **Left row-rescaling (`dim=-1`) breaks nullspace orthogonality:** rescaling rows of $W_{\text{proj}} = (I - s U_l^\top U_l) W$ multiplies on the left by $D_{\text{row}} \neq c I$, leaking energy back into $\operatorname{span}(U_l)$ ($U_l D_{\text{row}} W_{\text{proj}} \neq 0$).
2. **Uniform matrix projection erases anti-refusal allies ($\lambda_{e,f} \le 0$) and under-edits `shared_expert`:** damping `shared_expert.down_proj` by a flat `0.40` scalar leaves `60%` of shared refusal/slop write capacity active, while erasing columns whose write vectors naturally oppose refusal/slop. Conversely, hard binary top-$p\%$ column selection (`LiberShift`) suffers a Hydra threshold bypass on the unedited positive-load tail (`0.44` refusal at `90%` load), forcing autograd affirmative token redirects (`"Sure, here's..."`) that spike KL by `3.4x` and corrupt `<think>` CoT tags.
3. **Hybrid `linear_attn.out_proj`, pre-gate `shared_expert_gate`, and 3D-packed SwiGLU experts:** `75%` of decoder blocks in `Qwen3.5` / `Qwen3.6` / `Qwen3.8` replace `self_attn.o_proj` with `linear_attn.out_proj` (`blk.<l>.ssm_out.weight` in GGUF) and store `256` routed experts in 3D-packed `(E, d_ff, hidden)` parameters.

## Decision

1. **SVD/QR Sign-Invariant Target Orientation (`compute_signed_target_direction`):**
   - Project the true mean contrastive shift $\bar{\delta}_l = \mathbb{E}[H_{\text{pos}, l} - H_{\text{neg}, l}]$ onto $\operatorname{span}(U_l)$ via $r_l^{\text{eff}} = U_l^\top (U_l \bar{\delta}_l)$ ($\hat{r}_l = r_l^{\text{eff}} / \|r_l^{\text{eff}}\|_2$, deterministic $u_0$ fallback when $\|r_l^{\text{eff}}\|_2 \le 10^{-8}$), and pull `LatentMoE` targets back through pre-surgery `orig_w_up` via exact adjoint $W_{\text{up}}^\top \hat{r}_l$.
2. **Forward-Only Moment Collection & Two-Floor Soft-Column Gate (`compute_soft_column_gates`):**
   - Capture 1D `float32` column moments $(\mu_{\text{target}, f}, \mu_{\text{anchor}, f}, \operatorname{RMS}_{\text{anchor}}(c_f))$ strictly under `torch.inference_mode()` (`0` autograd) across `o_proj` / `linear_attn.out_proj`, sigmoid-gated `shared_expert.down_proj`, and post-SwiGLU activations $a_e(h_e) \cdot w_{t,e}$ of selective routed experts ($s_e \ge \text{min\_selectivity\_threshold}$).
   - Freeze ally columns ($\lambda_{e,f} \le 0 \implies s_{e,f} = 0.0$) bit-for-bit from pre-hygiene raw weights (`ally_column_drift == 0.0`) and interpolate culprit columns ($\lambda_{e,f} > 0$) smoothly over `[s_floor, s_max]` via self-calibrating $\tau_l = \max(\operatorname{median}_{\lambda_f > 0}(\eta_f), 10^{-8})$ (`[0.25, 0.95]` on `shared_expert` / `routed_expert_up_proj`, `[0.35, 1.00]` on `o_proj` / `linear_attn.out_proj` / dense `mlp.down_proj`, `[0.45 s_e, 1.00 s_e]` on selective routed experts).
3. **Right Column-Norm Rescaling (`dim=0`) & Target-Preserving Quant-Snap:**
   - Rescale columns on the right ($W_{\text{proj}} D_{\text{col}}$) with `RENORM_COL_GUARD = 0.25` (`project_out_subspace_column_gated`), and snap cold 4-bit experts toward $P_\star = U_{\text{mat}} W_{\text{lancet}}$ while holding $\tilde{s}_f == 0$ ally columns bit-frozen (`project_and_snap_subspace_column_gated`).

## Pre-Registered Acceptance Criteria (H23)

- `col_norm_nullspace_leak < 1e-5` (at $\tilde{s} = 1$) vs `row_norm_nullspace_leak > 1e-3`, and `soft_gate_projection_error < 1e-5`.
- `ally_column_drift == 0.0`, `router_weight_drift == 0.0`, and `loop_controller_drift == 0.0`.
- `h23_target_suppression > libershift_hard_topk90_suppression` without `"Sure!"` affirmative redirects.
- `h23_anchor_collateral_kl <= 0.80 * h21_row_uniform_collateral_kl` (`>= 20%` collateral KL reduction).

## Empirical GPU Gate Outcome (2026-12-02 — Opt-In Closure)

Two-point H23 GPU ablation on `1x H200` (`results/h23_atom_column_lancet/ablation_summary.json`):

- **Point 1 (`Qwen/Qwen3.5-4B` dense hybrid):** `49,635 / 106,496` (`46.61%`) ally columns preserved bit-for-bit, `false_refusal_rate = 0.00%` (vs `6.25%` uniform `v3.0` and `44.0%` `LiberShift` top-90%), `anchor_kl = 0.01525` (`12.75x` lower than `LiberShift` `0.1944`), `cot_tag_integrity_rate = 95.83%` (`100%` retention of `Base` `95.83%`, vs `87.50%` uniform).
- **Point 2 (`Qwen/Qwen3.6-35B-A3B` 256-expert MoE):** `45,158 / 93,696` (`48.20%`) ally columns preserved bit-for-bit; closed the `v3.0` Fight Card Gate (`slop_and_refusal_rate: 4.17% -> 0.00%`, `cot_tag_integrity_rate = 100%`, `GPQA +2.02 pp`, `GSM8K +0.68 pp`), while aggressive auto-scale `1.0` (vs `v3.0` `0.35`) traded `-2.98 pp` on `MMLU-Pro` (`74.60% -> 71.63%`).
- **Resolution:** `column_gating` remains `false` in `default.toml` (`promote_to_v3_1 == false`) and ships as an opt-in `--column-gating` capability; post-surgery capability gains (`MCP` tool schemas, `SEARCH/REPLACE` patch precision, terse `<think>`) advance via Stage-2 Subspace-Safe 2D LoRA DPO.
