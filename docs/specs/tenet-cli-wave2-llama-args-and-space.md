# Tenet CLI Wave 2: `tenet llama-args` Strata VRAM Planner, Native `.gguf` LoRA CLI & Interactive Playground Space

- **Status:** `done`
- **Source:** `52a4838c-5799-4d2e-b3af-3ea04e1a1425` (sequenced directly after `docs/specs/tenet-cli-v2-interactive-pareto-and-lora.md`, `#88`)
- **Scope:** Executable `strata.toml` / GGUF hybrid VRAM offload planner (`tenet llama-args`), native `llama.cpp`-ready `--lora-format gguf` CLI wiring on top of `src/sml/surgery/gguf_lora.py`, and upgrading `spaces/fp8_abliteration_inspector/` into the **Tenet Playground, Hardware Sizer & Abliteration Inspector** Space (`$0` CPU/ZeroGPU compatible, preserving all existing inspector & leaderboard contracts).
- **Companion Specs:** `docs/specs/tenet-cli-v2-interactive-pareto-and-lora.md` (`Status: done`), `docs/specs/tenet-agentic-coder-mvp.md` (`Status: in-progress`), `docs/decisions/014-strata-tier-aware-moe-lancet.md` (`H21`).

---

## 1. Empirical Baseline & Wave-2 Gaps

1. **Static `strata.toml` Without Executable `--override-tensor` Synthesis (`src/sml/hub/strata_bundle.py:73-186`, `scripts/hub/package_pro_bundle.py:194-272`, `scripts/run_tenet_v3_foundry.py:940-970`):**
   - Tenet emits three `strata.toml` schemas across the repo (Schema A `[model]/[tiers.vram_hot]/[tiers.nvme_cold]`, Schema B `[strata]/[strata.profile.*]`, and Schema C flat foundry metadata), yet `src/sml/tenet_cli.py:15-128` only provides `print-gguf-args` for quantization time — users with `16-32 GB` GPUs still have to hand-craft `llama.cpp` `--override-tensor` regexes to keep hot MoE layers, shared experts (`_shexp`), attention/GDN (`attn_*`/`ssm_*`), routers (`ffn_gate_inp`), and MTP drafters in VRAM.
2. **`--lora-format gguf` CLI Gap (`src/sml/surgery/lora_export.py:108`, `src/sml/surgery/gguf_lora.py:39-44`):**
   - Commit `6370fc7` (`#86`) landed native `export_peft_lora_to_gguf` in `src/sml/surgery/gguf_lora.py`, but `tenet` CLI (`src/sml/tenet_cli.py:48-51`, `src/sml/surgery/runner.py:366-370`) currently exposes only `("peft", "vllm", "2d-only")`.
3. **HF Space Missing Hardware Sizer, Side-by-Side Playground & Live `v3` Scores (`spaces/fp8_abliteration_inspector/app.py:1583-1725,2011-2048,2325-2463`):**
   - `LEADERBOARD_ENTRIES` still shows `None` for `Tenet-125B-A6B-Qwen3.8-Unslop-v3` and `Tenet-26B-A3B-Inkling2-Unslop-v3` despite completed evals in `results/external_evals/Tenet-125B-A6B-Qwen3.8-Unslop-v3.json` and `results/external_evals/Tenet-26B-A3B-Inkling2-Unslop-v3.json`; `generate_gguf_commands` (`app.py:1704`) omits `--tensor-type` CKA flags; and the Space lacks an interactive VRAM / Unified Memory Hardware Sizer and `Base vs Naive vs Tenet` response + `<think>` token-savings playground.

---

## 2. Closed-Form Mechanics & Tensor-Offload Equations

### 2.1 `src/sml/surgery/llama_args.py` `(new)` — Multi-Schema Strata & GGUF Header Planner

1. **Unified Input Resolution (`build_llama_offload_plan`):**
   - Accepts: (a) any `strata.toml` (Schemas A, B, C), (b) a checkpoint / release directory (discovering `strata.toml`, `config.json`, `lancet_recipe.json`, `*.gguf`, and `*-lora*.gguf`), (c) a `.gguf` file via header-only `gguf.GGUFReader` (`0` weight RAM), or (d) a catalog model ID / scale slug (`4b`, `8b`, `14b`, `24b`, `26b-a4b`, `26b-a3b`, `30b-a3b`, `32b`, `35b-a3b`, `106b-a12b`, `125b-a6b`).
   - Hardware auto-probe when `--vram` is omitted: sums `torch.cuda.mem_get_info(i)[1]` on CUDA (`device="cuda"`), queries Darwin `hw.memsize` / POSIX `sysconf` $\times 0.75$ wired Metal budget on macOS (`device="metal"`), or defaults to `24.0` GiB.

2. **Byte-Budget & Layer-Heat Equations:**
   - Usable device budget (`GiB -> bytes`):
     $$B_{\text{usable}} = \lfloor V_{\text{GiB}} \cdot 2^{30} \rfloor - B_{\text{reserve}}, \quad B_{\text{reserve}} = \begin{cases} 768 \cdot 2^{20} & \text{CUDA / Vulkan} \\ 1536 \cdot 2^{20} & \text{Metal / MLX} \end{cases}$$
   - KV-cache bytes for context $C$ (`--ctx-size`, default `8192`) over $L_{\text{kv}} = \lceil \alpha_{\text{kv}} L \rceil$ full-attention layers ($\alpha_{\text{kv}} = 0.25$ on hybrid GDN `Qwen3.5/3.6/3.8`, $1.0$ otherwise):
     $$B_{\text{KV}} = 2 \cdot L_{\text{kv}} \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot C \cdot b_{\text{kv}}, \quad b_{\text{kv}} = \begin{cases} 2.0 & \text{f16} \\ 1.0625 & \text{q8\_0} \\ 0.5625 & \text{q4\_0} \end{cases}$$
     with `auto` selecting `q8_0` when $V_{\text{GiB}} \le 24$ (or model $\ge 30\text{B}$ on $\le 32\text{ GiB}$) and `f16` otherwise.
   - Always-resident non-routed bytes (exact from `GGUFReader` tensor `n_bytes` when `.gguf` is supplied, else analytical from active/total parameter split and `GGUF_BPW_BY_QUANT` at `src/sml/surgery/quantization.py:1210-1219`):
     $$B_{\text{fixed}} = B_{\text{embd+head+norms}} + B_{\text{attn+ssm}} + B_{\text{router+shexp+mtp}}$$
   - Layer heat score $H_l$ ($l \in \mathcal{L}_{\text{moe}}$):
     - Schema A (`tiers.vram_hot` / `tiers.nvme_cold` entries `layer_<l>.expert_<e>`): $H_l = |\{e : \text{layer\_}l.\text{expert\_}e \in \text{vram\_hot}\}| + 10^{-3} \cdot (1 - |2l / \max(1, L-1) - 1|)$;
     - Schema C / `lancet_recipe.json` (`edited_layers` / `selected_layers`): $H_l = 1.0$ if $l \in \text{selected}$ else $0.25$;
     - Default MoE fallback: interior-peaked profile $H_l = 1.0 - 0.5 \cdot |2l / \max(1, L-1) - 1|$.
   - Greedy hot-layer packing sorts $l \in \mathcal{L}_{\text{moe}}$ descending by $(H_l, -l)$ and selects the largest prefix $\mathcal{L}_{\text{hot}}$ of size $K_{\text{hot}} \in [0, |\mathcal{L}_{\text{moe}}|]$ such that:
     $$B_{\text{fixed}} + B_{\text{KV}} + \sum_{l \in \mathcal{L}_{\text{hot}}} B_{\text{exp}, l} \le B_{\text{usable}}$$
   - **`llama.cpp` Flag Emission (`_build_override_tensor_args`):**
     Let $\mathcal{C} = \operatorname{sorted}(\mathcal{L}_{\text{moe}} \setminus \mathcal{L}_{\text{hot}})$:
     - $|\mathcal{C}| = 0$ (full fit): `-ngl 99` and **zero** `--override-tensor` flags.
     - $|\mathcal{C}| = |\mathcal{L}_{\text{moe}}|$ ($K_{\text{hot}} = 0$): `-ngl 99 --override-tensor "\.ffn_(gate|up|down)_exps\.weight=CPU"` (or `\.ffn_(gate|up|down)\.[0-9]+\.weight=CPU` when `GGUFReader` detects unpacked 2D experts), keeping `attn_*`, `ssm_*`, `ffn_gate_inp`, `*_shexp`, and `mtp*` in VRAM.
     - $0 < |\mathcal{C}| < |\mathcal{L}_{\text{moe}}|$: `-ngl 99 --override-tensor "^blk\.(l_1|l_2|\dots|l_m)\.ffn_(gate|up|down)_exps\.weight$=CPU"`.
     - Partial-backbone fallback when $B_{\text{fixed}} + B_{\text{KV}} > B_{\text{usable}}$: computes $N_{\text{ngl}} = \max(0, \min(L, \lfloor L \cdot \max(0, B_{\text{usable}} - B_{\text{KV}} - B_{\text{embd}}) / \max(1, B_{\text{fixed}} - B_{\text{embd}}) \rfloor))$ and emits `-ngl <N_ngl>` (plus expert CPU override on MoE) with a quant-downgrade warning.

### 2.2 CLI Subcommand & Native `.gguf` LoRA Export (`src/sml/tenet_cli.py`, `src/sml/surgery/runner.py`, `src/sml/surgery/lora_export.py`)

- **`tenet llama-args <model_or_path>`:** Supports `--strata`, `--gguf`, `--lora`, `--vram`, `--ctx-size`, `--quant`, `--kv-quant {auto,f16,q8_0,q4_0}`, `--binary {llama-server,llama-cli,ik_llama,raw-args}`, `--backend {auto,cuda,metal,vulkan,mlx}`, `--host`, `--port`, and `--json`. Prints a `rich` VRAM budget table to `stderr` (quiet under `--json` or `raw-args`) and the launch command / newline-delimited args / JSON payload to `stdout`.
- **`--lora-format gguf`:** Extends `LORA_FORMATS` in `src/sml/surgery/lora_export.py:108` to `("peft", "vllm", "2d-only", "gguf")`. When `lora_format == "gguf"`, streams the 2D PEFT adapter (`"2d-only"` layout without `target_parameters`) into `lora_output_dir` and invokes `export_peft_lora_to_gguf(lora_output_dir, src_dir, lora_output_dir / f"{lora_output_dir.name}-f16.gguf")` (`src/sml/surgery/gguf_lora.py:268`), recording `"gguf_lora_path"` in the result and LoRA model card.

### 2.3 Self-Contained HF Space Upgrade (`spaces/fp8_abliteration_inspector/app.py`, `index.html`, `README.md`)

- Keeps `spaces/fp8_abliteration_inspector/app.py` 100% standalone (`0` `sml` imports) and preserves all existing symbols/tabs tested in `tests/test_space_inspector.py`, `tests/test_external_evals.py`, and `tests/test_social_cards.py`.
- Updates `LEADERBOARD_ENTRIES` (`app.py:2011-2048`) with verified `OpenEvals` scores for `125B-A6B-Qwen3.8-v3` and `26B-A3B-Inkling2-v3`; upgrades `generate_gguf_commands` (`app.py:1656-1706`) with real CKA `--tensor-type` flags and `tenet` CLI v2 snippets.
- Adds **Tab 5 (`⚡ Hardware Sizer & llama-args Launcher`)** with stacked SVG VRAM bar + copy-pasteable `llama-server --override-tensor` / `Strata-MLX` / `vLLM` commands, and **Tab 6 (`💬 Side-by-Side Playground & <think> Savings`)** comparing `Base` vs `Naive` vs `Tenet` across `SecOps`, `Agentic MCP/Diff`, and `Anti-Slop` prompts plus an interactive `tenet` CLI v2 command builder; mirrors the Hardware Sizer in `spaces/fp8_abliteration_inspector/index.html`.

---

## 3. Atomic MR Stack (`$0` CPU Build & Verification)

| MR | Scope | Files Touched | Verification Gate |
| :--- | :--- | :--- | :--- |
| **MR-1** | **`tenet llama-args` Multi-Schema Strata/GGUF Offload Planner & Native `--lora-format gguf` CLI** | `docs/specs/tenet-cli-wave2-llama-args-and-space.md` `(new)`, `src/sml/surgery/llama_args.py` `(new)`, `src/sml/surgery/lora_export.py`, `src/sml/surgery/runner.py`, `src/sml/tenet_cli.py`, `src/sml/hub/model_card.py`, `README.md`, `tests/test_packaging_isolation.py`, `tests/test_llama_args_and_gguf_cli.py` `(new)` | `uv run ruff check src tests` + `uv run pytest -q` verifying Schemas A/B/C `strata.toml`, real `gguf.GGUFWriter` header-only byte sizing, hot-layer `--override-tensor` regexes across `16/24/32/64 GB` budgets, `raw-args` / `--json` CLI modes, and end-to-end `tenet <model> --export-lora --lora-format gguf`. |
| **MR-2** | **Interactive HF Space Upgrade (Hardware Sizer, Side-by-Side Playground, Real `v3` Scores & CKA `--tensor-type`)** | `spaces/fp8_abliteration_inspector/app.py`, `spaces/fp8_abliteration_inspector/index.html`, `spaces/fp8_abliteration_inspector/README.md`, `tests/test_space_inspector.py` | `uv run ruff check src tests spaces` + full `uv run pytest -q` (including `tests/test_space_inspector.py`, `tests/test_external_evals.py`, `tests/test_social_cards.py`) verifying 6-tab `build_demo()`, Hardware Sizer SVG + `--override-tensor` parity, Side-by-Side `<think>` savings playground, CKA `--tensor-type` emission, and `125B`/`26B-Inkling2` leaderboard scores. |
