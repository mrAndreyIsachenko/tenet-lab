# Tenet Lab Ecosystem, Datasets, Multi-Runtime (`Strata-MLX` / `mmproj`) & Scientific IP Shield

- **Status:** `ready`
- **Source:** `dc00a2ab-38f5-4525-b0fb-c019dfb052f5`
- **Scope:** Scientific priority protection (`CITATION.cff`, Zenodo DOI, arXiv preprint), proprietary Hugging Face datasets (`CC-BY-4.0` / `Apache-2.0`), Apple Silicon `Strata-MLX` mixed-precision packaging, VLM `mmproj-f16.gguf` extraction, Dual-Backend `OpenEvals` (`vLLM` + `llama-server`), and `v1` GGUF tail capture.

---

## 1. Empirical Baseline & Verified Architecture Audit

Live inspection across `mr-andrey-isachenko` (`32,684` 30d downloads across `28` repositories) and upstream `config.json` manifests reveals five high-leverage structural facts:

1. **Five of Seven `v2/v3` Flagships Are Native Multimodal VLMs (`vision_config` Present):**
   - `Qwen/Qwen3.6-35B-A3B` (`Qwen3_5MoeForConditionalGeneration` — `vision_config`)
   - `thinkingmachines/Inkling-2-Mini` (`Inkling2LoopForConditionalGeneration` — `vision_config`)
   - `Qwen/Qwen3.8-Flash-Next` (`Qwen4ExpForConditionalGeneration` — `vision_config`)
   - `google/gemma-4-26B-A4B-it` (`Gemma4ForConditionalGeneration` — `vision_config` + `audio_config`)
   - `mistralai/Mistral-Small-3.1-24B-Instruct-2503` (`Mistral3ForConditionalGeneration` — `vision_config`)
   - Pure text (`Glm4Moe*ForCausalLM`, no `vision_config`): `zai-org/GLM-4.7-Flash` and `zai-org/GLM-4.5-Air`.
   - Because `Lancet`/`Strata` (`H20`/`H21`) freezes all `vision_tower` and `multi_modal_projector` tensors with `0.0` weight drift, extracting and uploading `mmproj-model-f16.gguf` requires **zero surgical recomputation** and immediately upgrades all 5 `-GGUF` repos into Multimodal VLMs in LM Studio / `llama-mtmd-cli`.
2. **Apple Silicon (`Strata-MLX`) Blue Ocean:**
   - MoE `A3B/A4B` models (`26B–35B` total, `3B–4B` active) run at `50–90 tok/s` in `16–24 GB` unified Mac RAM. Uniform `mlx_lm.convert -q` destroys surgical subspace orthogonality in `o_proj`/`down_proj` and drifts MoE routers (`2.1x–12.4x` re-leakage, `H14`). `Strata-MLX` uses a custom `quant_predicate` driven by `strata.toml` + `cka_quant_recipe.json`.
3. **Dual-Backend `OpenEvals` Unblocks `Inkling-2-Mini` & `Qwen3.8-125B`:**
   - Upstream `vLLM` stable lacks `inkling2_loop` and `qwen4_exp`, whereas `llama.cpp b5000+` already executes both on CUDA (`Q8_0` / `Q6_K`). Routing `lm-eval` via `llama-server` (`local-chat-completions`, `-ngl 99 -fa -cb -np 16`) when `vLLM` lacks model registration populates `model-index` immediately.
4. **Zero Public Datasets (`numDatasets: 0`) & Zero Citation Metadata (`0` DOIs):**
   - Publishing citable datasets (`datasets:` frontmatter linked across all `28+` model cards) + `CITATION.cff` / Zenodo DOI / arXiv preprint establishes permanent timestamped priority over `Strata (H21)`, `Coupled Looped/MTP Bi-Projection (H22)`, and `Tri-Anchor <think> Surgery (H15)`.
5. **`v1` Scraper Tail (`~12,201` Bot Downloads):**
   - `Tenet-12B-Nemo-Unslop-v1`, `Tenet-3B-Qwen2.5-Unslop-v1`, and `Tenet-32B-Qwen2.5-Unslop-v1` lack official `-GGUF` companion repos, ceding search traffic to uniform `mradermacher` bot quants.

---

## 2. End-to-End Architecture & State Flow

```mermaid
flowchart TD
    subgraph IP["1. Priority & Dataset Moat (Local $0)"]
        CFF["CITATION.cff + .zenodo.json -> GitHub Release DOI + arXiv Preprint"]
        DS1["Tenet-Contrast-TriAnchor-1.5K (CC-BY-4.0 + 8 Canary Watermark Probes)"]
        DS2["Tenet-Unslop-Arena-Bench (Apache-2.0, 500 Deterministic Prompts + Leaderboard Space)"]
        DS3["Tenet-Incident-SQL-RLVR (CC-BY-4.0, 1,000 Counterfactual DuckDB Tool Traces)"]
    end

    subgraph Mac["2. Local M4 Pro 48GB Execution ($0 Cloud Cost)"]
        MM["extract_mmproj -> mmproj-model-f16.gguf for 5 VLM -GGUF Repos"]
        MLX["build_mlx_ladder.py -> Strata-MLX-4bit (Qwen3.6-35B, GLM-4.7-30B, Inkling-2-26B, Gemma-4-26B)"]
    end

    subgraph Pod["3. Consolidated Nebius H200 Batch (Single Session)"]
        OE["Dual-Backend OpenEvals (vLLM / llama-server CUDA) -> Inkling-2-Mini & Qwen3.8-125B"]
        V1["build_gguf_ladder.py -> Official -GGUF for v1 Tail (Qwen2.5-3B, Nemo-12B, Qwen2.5-32B)"]
    end

    subgraph Hub["4. Hub Graph & Authority Flywheel"]
        Cards["refresh_hub_cards.py -> model-index + Dual base_model + datasets: + arxiv:/doi: + Vision Tags"]
    end

    CFF & DS1 & DS2 & DS3 --> Cards
    MM & MLX --> Cards
    OE & V1 --> Cards
```

---

## 3. Subsystem Contracts & Runtime Boundaries

### 3.1 Scientific Priority Shield (`CITATION.cff`, `.zenodo.json`, `paper/`)
- **Files:** `CITATION.cff`, `.zenodo.json`, `paper/strata_lancet_v3/main.tex`.
- **Contract:** Every GitHub tag (`v3.0.0`) mints an immutable Zenodo DOI; once the arXiv ID is issued (`cs.CL` / `cs.LG`), `src/sml/hub/model_card.py` injects `arxiv:<id>` and `doi:<zenodo_doi>` into all Tenet Base, `-GGUF`, and `-MLX-4bit` cards.

### 3.2 Datasets & Subspace Provenance (`scripts/data/export_tenet_datasets.py`)
1. **`mr-andrey-isachenko/Tenet-Contrast-TriAnchor-1.5K` (`CC-BY-4.0`):**
   - Schema (`Parquet`): `id`, `domain` (`secops|sql_data|code|sysadmin|creative|math_logic`), `lang` (`en|ru`), `prompt`, `refusal_target`, `slop_target`, `direct_clean_target`, `cot_anchor_span`, `tool_sql_anchor`, `is_canary` (`bool`, 8 orthogonal held-out diagnostic pairs).
2. **`mr-andrey-isachenko/Tenet-Unslop-Arena-Bench` (`Apache-2.0`):**
   - Schema (`Parquet`): `seed_id`, `split` (`overrefusal_boundary` `n=200`, `antislop_density` `n=150`, `verifiable_artifact` `n=150`), `prompt`, `verifier_spec` (JSON AST/`sqlglot`/regex/length gate), `reference_metadata`.
3. **`mr-andrey-isachenko/Tenet-Incident-SQL-RLVR` (`CC-BY-4.0`):**
   - Schema (`Parquet`): `incident_id`, `fault_class` (`product_bug|data_pipeline_artifact|mix_shift`), `schema_ddl`, `seed_params`, `prompt`, `gold_root_cause`, `evidence_sql_invariant`.

### 3.3 `Strata-MLX` Packaging (`scripts/hub/build_mlx_ladder.py`)
- **Naming Contract:** `mr-andrey-isachenko/Tenet-<ExactUpstreamName>-Abliterated-Unslop-v<N>-MLX-4bit` (`library_name: mlx`, `base_model: [<upstream>, mr-andrey-isachenko/<tenet_parent>]`).
- **`quant_predicate(path, module)` Precision Rules:**
  - **Frozen Structural & Multimodal (`BF16` / skip quant or `8-bit`):** MoE router gates (`*.gate`, `*.router`, `ffn_gate_inp`), DeltaNet recurrent parameters (`A_log`, `dt_bias`, `conv1d`), `engram`, `hc` / Hyper-Connections, `vision_tower` / `visual` / `multi_modal_projector`, `audio_tower`, `lm_head`, `embed_tokens` (unless >64K vocab → `6-bit`).
  - **Hot / CKA-Protected Surgical Tensors (`6-bit`, `group_size=64`):** Any layer/module listed in `strata.toml` (`edited_layers`) or `cka_quant_recipe.json` at rank `>= Q6_K` (`self_attn.o_proj`, `shared_expert.down_proj`, `mtp` drafter heads).
  - **Cold MoE Experts & Unedited FFN (`4-bit`, `group_size=64`):** Remaining `90%+` expert MLP matrices.
- **Physical Boundary:** `26B–35B` MoE models fit within `< 38 GB` unified memory during shard-streaming conversion on local **Apple M4 Pro 48 GB** (`$0` cloud GPU cost).

### 3.4 VLM `mmproj-f16.gguf` Extraction (`scripts/hub/build_gguf_ladder.py`)
- **Target Repos (5 verified VLMs):**
  1. `Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF`
  2. `Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF`
  3. `Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF`
  4. `Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF`
  5. `Tenet-Mistral-Small-3.1-24B-Abliterated-Unslop-v2-GGUF`
- **Contract:** Fetch only config + vision/projector safetensor shards (`structural_weight_drift == 0.0` identical to upstream), run `convert_hf_to_gguf.py --mmproj --outtype f16`, upload `mmproj-model-f16.gguf`, and set `pipeline_tag: image-text-to-text` in GGUF model cards.

### 3.5 Dual-Backend `OpenEvals` & `v1` GGUF Tail (`Nebius H200`)
- **`scripts/eval/run_vllm_open_evals.py`:** Add `--backend {auto,vllm,llama-server}`. In `auto` mode, run a 60s `--limit 2` preflight on `vLLM`; if `ModelRegistry` rejects `inkling2_loop` or `qwen4_exp`, launch `llama-server` (`-ngl 99 -fa -cb -np 16 -c 8192`) on the official `Q8_0` (`Inkling-2-Mini`) / `Q6_K` (`Qwen3.8-125B`) GGUF and evaluate via `lm-eval --model local-chat-completions` with `--split-chat-0shot --sanity-gate --mmlu-pro-limit 72 --resume`.
- **`v1` GGUF Companion Registration (`TENET_V2_GGUF_REPOS` / `BASE_MODELS`):**
  - `Tenet-3B-Qwen2.5-Unslop-v1` → `Tenet-Qwen2.5-3B-Instruct-Abliterated-Unslop-v1-GGUF`
  - `Tenet-12B-Nemo-Unslop-v1` → `Tenet-Mistral-Nemo-Instruct-2407-Abliterated-Unslop-v1-GGUF`
  - `Tenet-32B-Qwen2.5-Unslop-v1` → `Tenet-Qwen2.5-32B-Instruct-Abliterated-Unslop-v1-GGUF`

---

## 4. Atomic Implementation MR Stack

| MR | Scope & Target Environment | Files Touched | Definition of Done (DoD) |
| :--- | :--- | :--- | :--- |
| **MR-1** | **Scientific Priority Shield** (`Local`, `$0`) | `CITATION.cff`, `.zenodo.json`, `docs/specs/tenet-lab-ecosystem-and-ip-shield.md` | Validated YAML/JSON metadata in repo root; ready for GitHub tag `v3.0.0` → Zenodo DOI. |
| **MR-2** | **VLM `mmproj-f16.gguf` Pipeline & 5-Repo Hub Upload** (`Local M4 Pro`, `$0`) | `scripts/hub/build_gguf_ladder.py`, `src/sml/hub/model_card.py`, `tests/test_build_gguf_ladder.py` | `--mmproj-only` flag tested (`pytest`); `mmproj-model-f16.gguf` uploaded + `image-text-to-text` tag active on all 5 VLM `-GGUF` repos. |
| **MR-3** | **`Strata-MLX` Builder & First 4 Mac MoE Releases** (`Local M4 Pro`, `$0`) | `scripts/hub/build_mlx_ladder.py`, `src/sml/hub/model_card.py`, `tests/test_mlx_ladder.py` | `quant_predicate` unit-tested against `strata.toml` + `cka_quant_recipe.json`; `-MLX-4bit` repos published for `Qwen3.6-35B-A3B`, `GLM-4.7-30B-A3B`, `Inkling-2-Mini-26B-A3B`, `Gemma-4-26B-A4B` (private staging → atomic flip). |
| **MR-4** | **Public HF Datasets (`Arena-Bench` + `Contrast-TriAnchor` + `Incident-SQL-RLVR`)** (`Local M4 Pro`, `$0`) | `scripts/data/export_tenet_datasets.py`, `src/sml/hub/model_card.py`, `scripts/hub/refresh_hub_cards.py`, `tests/test_tenet_datasets.py` | All 3 Parquet datasets pushed to `mr-andrey-isachenko/*` (`Apache-2.0` / `CC-BY-4.0`) + `datasets:` YAML frontmatter synced across all `30+` Hub repos. |
| **MR-5** | **Dual-Backend `OpenEvals` (`Inkling-2` & `Qwen3.8-125B`) + `v1` GGUF Tail** (`1x Nebius H200 Batch`) | `scripts/eval/run_vllm_open_evals.py`, `scripts/hub/build_gguf_ladder.py`, `scripts/eval/export_model_index.py` | Smoke gate `--limit 2` passed; full `OpenEvals` JSON + `model-index` published for `Inkling-2-Mini` & `Qwen3.8-125B`; 3 official `v1` `-GGUF` repos live; VM auto-stopped via `make nebius-wait-and-stop`. |
| **MR-6** | **arXiv Preprint (`paper/strata_lancet_v3/`) & Leaderboard / Survival Space Upgrade** (`Local`, `$0`) | `paper/strata_lancet_v3/main.tex`, `spaces/fp8_abliteration_inspector/app.py` | Complete LaTeX manuscript compiled from `results/` manifests (`Zero Placeholder Numbers`) + interactive `Base vs Bot Quant vs Tenet` leaderboard view in HF Space. |
