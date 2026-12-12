# Pre-Registered Research Specification — Engram-MoE Compute-Memory Dissociation (`v5` / `H24–H26`)

- **Status:** `pre-registered` (`0` GPU hours spent on `v5` extensions; baseline `35B` & `16B-Compact` checkpoints live)
- **Target Paper:** `paper/engram_moe_v5/main.tex` `(new)` (*cs.LG / cs.CL / cs.AR — 70% Representation & Compression Law, 30% Disaggregated Serving Corollary*)
- **Working Title:** *Compute-Memory Dissociation in Engram-MoE Language Models: Functional Specialization, Leftward Pareto Pruning Shift, and Zero-Copy Disaggregated Serving*
- **Separation from `v4`:** `paper/tenet_appsec_v4/main.tex:107` remains frozen around air-gapped DevSecOps (`SecGym`, `Paired-SAFE`, `11 GHSAs`, `tests/test_ssot_consistency.py`).

---

## 1. Motivation & Natural Quasi-Controlled Pair

Frontier models increasingly offload associative FFN capacity into external sparse lookup tables (`PLE` / `Engram`), yet post-training MoE compression laws still treat routed SwiGLU experts as joint carriers of factual memory and algorithmic reasoning. Comparing two matched 40-layer (`30 GatedDeltaNet + 10 full_attn`) + `1 NextN MTP` (`blk.40`), 256-expert (`3B` active/tok) models from the same family isolates the structural effect of a `20.50B` per-layer n-gram table (`per_layer_token_embd`, $128 \times 160{,}003{,}584$):

1. **Pure Hybrid MoE Control (`0` PLE):** `Qwen/Qwen3.6-35B-A3B` (`35.95B` params; `256 -> 112` compaction in `results/launch_v4/compact_16b_eval.json` yields `96.5%` coding/math retention but `+34.5%` WikiText-2 PPL inflation, `6.72 -> 9.04`).
2. **Engram-MoE Treatment (`+20.50B` PLE):** `Qwen/Qwen4-35B-A3B` (`35.51B` GPU MoE backbone + `20.50B` CPU PLE = `56.82B` scalars; initial `256 -> 112` run in `results/launch_v4/qwen4_v4_wave_summary.json` and `results/pro_bundles/qwen4_16b_v4/compact_report.json` yields pre-KD Top-64 KL $= 0.1638\text{ nats} \to 0.1522\text{ nats}$ post-KD and only `+10.3%` corpus PPL delta, `2.4406 -> 2.6922`, at `95.65%` coding/math retention).

---

## 2. Closed-Form Metrics & Pre-Registered Hypotheses (`H24–H26`)

### 2.1 Cross-Tokenizer Normalization (`Bits-Per-Byte`)
Because `Qwen3.6`, `Qwen4`, and `Gemma-4` differ in vocabulary segmentation, all cross-family language-modeling comparisons on corpus $\mathcal{D}$ with raw UTF-8 byte length $B(\mathcal{D})$ and model token count $T_m(\mathcal{D})$ use exact Bits-Per-Byte:
$$\mathrm{BPB}(m, \mathcal{D}) = \frac{1}{B(\mathcal{D}) \ln 2} \sum_{t=1}^{T_m(\mathcal{D})} -\ln p_m(x_t \mid x_{<t}) = \frac{T_m(\mathcal{D})}{B(\mathcal{D}) \ln 2} \ln \mathrm{PPL}_m(\mathcal{D}).$$

### 2.2 `H24` — Functional Compute-Memory Dissociation & Leftward Pareto Knee Shift
Let $\mathcal{T}_{\text{mem}}$ denote tail factual recall (`MMLU-Pro`, $n=1008$, plus entity-heavy prose $\mathrm{BPB}_{\text{wiki}}$) and $\mathcal{T}_{\text{comp}}$ denote multi-step compositional synthesis (`GSM8K` $n=1319$, `MATH-500` $n=500$, `HumanEval+` $n=164$, `MBPP+` $n=378$, and Python AST $\mathrm{BPB}_{\text{code}}$).

1. **Leftward Pareto Knee Shift:** Define the admissible expert budget $|S^*(\epsilon)| = \min\{|S| \in \{64, 80, 96, 112, 144, 256\} : \Delta \mathrm{BPB}_{\text{rel}}(|S|) \le \epsilon\}$ after 200-step Top-64 Forward-KL recovery (`src/sml/surgery/qwen4_compact.py:267`).
   - *Prediction:* At $\epsilon = 0.20$, $|S^*_{\text{Qwen4}}| \le 80 < |S^*_{\text{Qwen3.6}}| = 112$ (unlocking an `80`-expert `~12.4B` GPU backbone fitting `~6.8 GiB Q4_K_M` / `~5.1 GiB IQ3_M` VRAM).
2. **Causal $2 \times 2$ Double Dissociation on `Qwen4-35B-A3B`:** Let intervention $I_{\text{route}}$ replace activation-calibrated `REAP` (`src/sml/surgery/qwen4_compact.py:170`) with static weight-norm pruning (`256 -> 112`, no KD), and let intervention $I_{\text{ple}}$ zero the residual PLE contribution at inference ($g_{\ell,\text{ple}} \leftarrow 0 \;\forall \ell \in [0,39]$ with all `256` experts intact). Define relative retention $R(m, \mathcal{T}) = \mathrm{Score}(m,\mathcal{T}) / \mathrm{Score}(m_{\text{base}},\mathcal{T})$ and the cross-over interaction contrast:
   $$\Delta_{\text{DD}} = \bigl[R(I_{\text{route}}, \mathcal{T}_{\text{mem}}) - R(I_{\text{route}}, \mathcal{T}_{\text{comp}})\bigr] + \bigl[R(I_{\text{ple}}, \mathcal{T}_{\text{comp}}) - R(I_{\text{ple}}, \mathcal{T}_{\text{mem}})\bigr].$$
   - *Falsification Gate:* `H24` is falsified if $\Delta_{\text{DD}} \le 0.10$ ($10\text{ pp}$) or if $|S^*_{\text{Qwen4}}(0.20)| \ge |S^*_{\text{Qwen3.6}}(0.20)|$.

### 2.3 `H25` — Tier-Pinned Routing, Coupled `blk.40` MTP Acceptance, and `1D` `ple_conv1d` Survival
1. **Tier-Pinned Greedy Selection (`src/sml/surgery/compact.py:251`, `src/sml/surgery/qwen4_compact.py:105`):** Enforce hardware anchor inclusion $S_0 = \{0,1,2\} \subseteq S_\ell$ prior to diversity-penalized selection:
   $$e_k = \arg\max_{e \notin S_\ell} \tilde{s}_{\ell,e}\Bigl(1 - \lambda \max_{j \in S_\ell}\max(0, \langle \hat{g}_{\ell,e}, \hat{g}_{\ell,j}\rangle)\Bigr), \quad S_\ell^{(0)} = S_0.$$
2. **Independent `mtp.0` (`blk.40`) Calibration & Speculative Acceptance:** Compare draft-token acceptance rate $\alpha_{\text{MTP}} = N_{\text{accepted}} / N_{\text{drafted}}$ and wall-clock `tok/s` (`llama-server --draft-max 4`) under independent `mtp.0` activation profiling vs copying layer-39 keep indices vs unpruned mismatch.
3. **Asymmetric `PLE + GatedDeltaNet` Quantization (`src/sml/surgery/gguf_ple_split.py:200`):** Measure $\Delta\mathrm{BPB}$ across `4k / 16k / 32k` context comparing sanitized `imatrix` + `ple_{key,value}=Q8_0` + `per_layer_token_embd=IQ4_NL` against uniform `Q4_K_M`.
   - *Falsification Gate:* `H25` is falsified if independent `mtp.0` pruning fails to retain $\alpha_{\text{MTP}} \ge 0.85\,\alpha_{\text{MTP}}^{\text{35B}}$ or if `32k`-context $\Delta\mathrm{BPB} > 0.05$.

### 2.4 `H26` — Zero-Drift Engram Invariance & Multi-Tenant POSIX `mmap` `PSS` Scaling
Because subspace-orthogonal surgery (`Lancet`), `REAP+KL` expert slicing (`src/sml/surgery/qwen4_compact.py:240`), and `QR-SVD` LoRA leave $W_{\text{PLE}} = \text{const}$ ($\lVert \Delta W_{\text{PLE}} \rVert_\infty = 0$), $K$ concurrent `llama-server` instances (`35B`, `16B-Compact`, `12B-UltraCompact`) mapping a single shared `engram/Tenet-Qwen4-engram-IQ4_NL.gguf_file` (`src/sml/surgery/gguf_ple_split.py:105`, $M_{\text{PLE}} = 10.73\text{ GiB}$) satisfy:
$$\sum_{i=1}^{K} \mathrm{PSS}_{\text{PLE}}(i) = M_{\text{PLE}} + \varepsilon_K, \qquad \varepsilon_K \ll (K-1)M_{\text{PLE}},$$
verified via Linux `/proc/<pid>/smaps_rollup` (`Pss_File` vs `Rss`) under concurrent load ($K \in \{1,2,3\}$).
- *Falsification Gate:* `H26` is falsified if $\varepsilon_3 > 0.25\text{ GiB}$ or concurrent CPU PLE gather degrades per-stream decode throughput by $> 8\%$ at batch size $1$.

---

## 3. Experimental Matrix & Paper Structure (`<= 9` Pages + Appendix)

| Paper Section | Weight | Core Artifact / Experiment (`scripts/eval/run_engram_moe_v5_study.py` `(new)`) | Output Table / Figure |
| :--- | :---: | :--- | :--- |
| **§1–2 Problem & Quasi-Controlled Setup** | `15%` | Structural diff `Qwen3.6-35B` (`0` PLE) vs `Qwen4-35B` (`+20.5B` PLE) + $\mathrm{BPB}$ formalism | Table 1: Architecture & memory decomposition |
| **§3 Pareto Knee Shift (`H24a`)** | `30%` | Sweep $\|S\| \in \{64, 80, 96, 112, 144, 256\}$ using cached `results/pro_bundles/qwen4_16b_v4/reap_activation_profile.json` + 200-step Top-64 KL | Fig. 1: $\Delta\mathrm{BPB}$ & accuracy vs GPU VRAM (`Qwen4` vs `Qwen3.6` & `Gemma-4`) |
| **§4 Causal Double Dissociation (`H24b`)** | `25%` | $2 \times 2$ ablation (`REAP` vs `Static-Norm`) $\times$ (`PLE ON` vs `ple_gate=0`) on `MMLU-Pro` ($1008$), `GSM8K` ($1319$), `MATH-500`, `EvalPlus` | Fig. 2 & Table 2: Crossover dissociation ($\Delta_{\text{DD}}$) |
| **§5 Hybrid Survival & Disaggregated Serving (`H25–H26`)** | `30%` | `Hot-VRAM` pinning, `blk.40` $\alpha_{\text{MTP}}$ speedup, `32k` $\mathrm{BPB}$, and $K=1..3$ Linux `smaps_rollup` `PSS` sharing (`results/h24_engram_moe_dissociation/summary.json` `(new)`) | Table 3: $\alpha_{\text{MTP}}$ & `32k` quantization; Table 4: `RSS` vs `PSS` ($K=1..3$) |

---

## 4. Compute & VRAM Budget (`1x H200 141 GB`, Not Yet Launched)

| Step | Workload on `1x H200 141 GB` (`~180 GiB` Host RAM) | Est. Wall Time |
| :--- | :--- | :---: |
| **1. Smoke Gate (Law 2)** | `--limit 2` `BPB` + `ple_gate=0` hook + `smaps_rollup` parser check (`UV_NO_SYNC=1`) | `3 min` |
| **2. Pareto Sweep (`H24a`)** | Stream-slice `|S| \in {64, 80, 96, 144}` from existing profile + `4 x 200`-step Top-64 KL + `Q4_K_M`/`IQ3_M` GGUF split | `75 min` |
| **3. Double Dissociation (`H24b`)** | Static-norm `112` control + `ple_gate=0` evaluation + matched `BPB` (`WikiText-2`, `Code`) across `Qwen3.6` & `Qwen4` | `35 min` |
| **4. Full Benchmarks (`llama-server`)** | `MMLU-Pro (1008)`, `GSM8K (1319)`, `MATH-500`, `EvalPlus` across `35B`, `16B (112)`, `12B (80)`, and `2x2` ablations (`120-180 tok/s`) | `55 min` |
| **5. Systems Corollary (`H25–H26`)** | `NextN MTP` $\alpha_{\text{MTP}}$ (`blk.40` ablations), `32k` context `BPB`, and $K=1..3$ concurrent `mmap` `PSS` benchmark | `20 min` |
| **Total** | **Full `v5` dataset + bonus `Tenet-Qwen4-12B-A3B-UltraCompact` (`80`-exp) release candidate** | **`~3.1 h` (`~$10.80`)** |
