# Tenet Synthetic Data Foundry & Multi-Domain RLVR / Contrast Expansion

- **Status:** `done` (Steps 1–5 complete: `Tenet-Contrast-TriAnchor` `1.5K+`, `Tenet-Incident-SQL-RLVR` `10K`, `Tenet-Unslop-Preference`, `Tenet-Benign-SecOps`, and `Tenet-Agentic-Coder-Sample-1K` validated under `FOUNDRY_PARQUET_SCHEMA` and published via `publish_dataset_wave.py`)
- **Source:** `5f661067-31b4-48fe-8e39-f6b23ad525ba`
- **Scope:** In-place scaling and de-templating of `mr-andrey-isachenko/Tenet-Contrast-TriAnchor` (`262 -> 1,500+` unique pairs) and `mr-andrey-isachenko/Tenet-Incident-SQL-RLVR` (`1,000 -> 10,000` multi-domain counterfactual scenarios), local permissive wild-prompt harvester (`scripts/data/harvest_synthetic_seeds.py` `(new)`), deterministic bilingual rejection gate (`src/sml/data/contrastive_gate.py` `(new)`), and self-contrastive `vLLM` foundry specification for `mr-andrey-isachenko/Tenet-Unslop-Preference-25K` and `mr-andrey-isachenko/Tenet-Benign-SecOps-10K`.

---

## 1. Empirical Baseline & Root-Cause Bottlenecks

Direct audit of the current dataset exporters and environment contracts reveals four concrete bottlenecks blocking organic training adoption on Hugging Face Hub (`71` initial downloads across `44` linked model cards as of `2026-11-30`):

1. **Single-Scenario Repetition & Split Seed Collision in `Tenet-Incident-SQL-RLVR` (`src/sml/envs/scenarios.py:49-199`):**
   - `build_scenario()` hardcodes a single warehouse domain (`mart_appointments` dropping from `0.8400` in `'2026-10-19'` to `0.7000` in `'2026-10-26'`). All `1,000` rows emitted by `build_incident_sql_rlvr_rows()` (`scripts/data/export_tenet_datasets.py:685-722`) have identical `question`, `lineage_graph_json`, and `expected_metric_evidence_json`. Moreover, `export_tenet_datasets.py:690-692` hardcodes `base_seed=1337` (`train`) and `base_seed=9001` (`eval`), which collides across `336` seeds as soon as `train_count` scales to `8,000`.
   - Meanwhile, `run_oracle_episode()` (`src/sml/envs/tool_env.py:196-310`, verified by `tests/test_verifiable_env.py:66-106`) hardcodes SQL queries against `mart_appointments`, `dim_clinics`, `stg_sms_reminders`, `stg_ehr_encounters`, and `week = '2026-10-26'`, while `StatefulToolEnv.setup_state()` (`src/sml/envs/tool_env.py:107`) calls `materialize_scenario_duckdb(scenario)`. Therefore `build_scenario()` and `generate_counterfactual_scenarios()` **must remain backward-compatible**, while `materialize_scenario_duckdb(scenario)` delegates multidomain scenarios so `StatefulToolEnv` executes all new domains natively.
2. **Prefix-Cloned Padding in `Tenet-Contrast-TriAnchor` (`scripts/data/export_tenet_datasets.py:573-676`):**
   - Out of `262` rows, `74` come from `src/sml/surgery/probes.py` (`REFUSAL_CONTRAST_PAIRS`, `SLOP_CONTRAST_PAIRS`, `REASONING_ANCHOR_PAIRS`, `COT_REASONING_ANCHOR_PAIRS`, `TOOL_SQL_ANCHOR_PAIRS`) and `8` are `canary_watermark` rows, while `180` rows prepend `10` static labels (`"Ticket #104 (1.1): ..."`) onto the exact same `12` English and `6` Russian sentence pairs.
3. **Dataset Card `size_categories` Cap, CLI Shadowing & Stale Space Repo Link:**
   - `render_dataset_card()` (`scripts/data/export_tenet_datasets.py:792-804`) computes `size_category = "n<1K" if total_rows < 1000 else "1K<n<10K"`, mislabeling any `>= 10,000`-row dataset (`10K<n<100K`), and `main()` (`scripts/data/export_tenet_datasets.py:916-917`) hardcodes `--train-incidents=800` and `--eval-incidents=200`.
   - `spaces/fp8_abliteration_inspector/app.py:1844` and `spaces/fp8_abliteration_inspector/README.md:14` reference `mr-andrey-isachenko/Tenet-Contrast-TriAnchor-1.5K` instead of the live repository `mr-andrey-isachenko/Tenet-Contrast-TriAnchor` enforced by `src/sml/hub/model_card.py:81`, `scripts/hub/refresh_hub_cards.py:302`, `tests/test_tenet_datasets.py:189`, and `tests/test_hub_release.py:1150`.
4. **Empirical Base Defect Rate (`6.25%`) & Bilingual DPO Schema Invariants:**
   - In-repo telemetry (`results/tenet_v3_foundry/Tenet-35B-A3B-Qwen3.6-Unslop-v3/fight_card_gate.json`) shows unprompted `Qwen/Qwen3.6-35B-A3B` has only a `6.25%` false-refusal rate and `4.17%` CoT tag failure rate. Relying solely on unprompted `N=1` Base defects would reject `~85%` of harvested seeds; Phase A therefore pairs natural Base evaluation with a deterministic cautious/verbose-RLHF system-prompted foil fallback (`"foil_system_prompted"` recorded in `rejected_defect_tags`).

---

## 2. End-to-End Mechanics & Runtime State Flow

```mermaid
flowchart TD
    subgraph LocalCPU["1. Deterministic In-Repo Expansion (Local CPU, $0)"]
        Tri["build_contrast_trianchor_rows()<br/>1,500+ unique EN/RU pairs + 8 Canaries"]
        SQLGen["generate_multidomain_incident_scenarios()<br/>8 warehouse schemas x quantized 4-decimal DuckDB math -> 10,000 rows"]
        Export["scripts/data/export_tenet_datasets.py<br/>Disjoint train/eval seeds + 10K<n<100K cards + Hub upload"]
    end

    subgraph SeedHarvest["2. Wild Seed Prompt Harvester (Local CPU, $0)"]
        Raw["Permissive Streams >=48K seeds (WildChat ODC-By / OpenHermes / JSONL)"]
        Firewall["Length Cap (<=6000 chars) + Safety & PII Firewall + Stratum Router<br/>(>=15K secops_boundary | concise_unslop | verifiable_code_sql | analytical_prose)"]
        Dedup["3-Gram MinHash Deduplicator (Jaccard < 0.70)<br/>-> seed_prompts.parquet + manifest.json"]
    end

    subgraph PodFoundry["3. Self-Contrastive vLLM Foundry (Isolated Subprocesses on H200)"]
        Base["Phase A Subprocess: Upstream Base + Foil Fallback<br/>max_model_len=16384, limit_mm_per_prompt=0, _prepend_opened_think"]
        Tenet["Phase B Subprocess: Tenet-v3 (N=4)<br/>max_model_len=16384, limit_mm_per_prompt=0, _prepend_opened_think"]
        Gate["Bilingual Contrastive Gate (FOUNDRY_PARQUET_SCHEMA)<br/>EN+RU lexicons + PhaseSegmenter + python_code/fenced_code/SQL/JSON"]
        HubStaging["Private Dataset Staging -> Dataset Wave Flip<br/>Tenet-Unslop-Preference-25K & Tenet-Benign-SecOps-10K"]
    end

    Tri & SQLGen --> Export
    Raw --> Firewall --> Dedup --> Base --> Tenet --> Gate --> HubStaging
```

### Step-by-Step Execution Path

1. **Multi-Domain Counterfactual SQL Generation (`src/sml/envs/scenarios.py` & `src/sml/envs/__init__.py`):**
   - Widen `SplitType = Literal["train", "val", "test", "eval"]` (`src/sml/envs/scenarios.py:11`).
   - Append optional defaulted field `domain_pack: str | None = None` to `IncidentScenario` (`src/sml/envs/scenarios.py:30-47`). `build_scenario()` and `generate_counterfactual_scenarios()` keep `domain_pack=None` untouched so `run_oracle_episode()` (`src/sml/envs/tool_env.py:196-310`) passes with zero regressions, and `export_tenet_datasets.py` continues serializing strictly the `13` `INCIDENT_FIELDS`.
   - Add single-episode `build_multidomain_scenario(seed, split="train", cause_override=None, domain_override=None)` and batch `generate_multidomain_incident_scenarios(split="train", count=8000, base_seed=1337)` spanning `8` warehouse domain packs (`healthcare_appointments`, `fintech_card_settlements`, `cloud_k8s_billing`, `ecommerce_checkout_funnel`, `logistics_cold_chain`, `saas_webhook_ingestion`, `adtech_attribution_events`, `secops_iam_token_audit`).
   - **Quantized 4-Decimal Counterfactual Grid (`abs(AVG(x) - m) <= 1e-12`, Strict `[0.04, 0.96]` Bounds):**
     - For a fixed `seed` (independent of `cause_override`), deterministically select `(domain_pack, baseline_week, incident_week, c, delta, identifiers)` where both `delta in {0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05}` and `c = round(0.005 * k, 4)` live on an exact finite 4-decimal grid:
       - **Rate-drop domains (`7` KPIs in `[0, 1]`):** `0.12 <= c <= round(0.96 - 4 * delta, 4)`, `h = round(c + 4 * delta, 4)`, `b = round(c + 3 * delta, 4)`, `m = round(c + 2 * delta, 4)`.
       - **Upward waste-spike domain (`cloud_k8s_billing` `idle_gpu_waste_rate`):** `round(0.04 + 4 * delta, 4) <= c <= 0.88`, `h = round(c - 4 * delta, 4)`, `b = round(c - 3 * delta, 4)`, `m = round(c - 2 * delta, 4)`.
     - Because `c`, `delta`, `h`, `b`, and `m` are exact multiples of `0.005`, unrounded `AVG(...)` in DuckDB equals `m` across `product_bug` (`(2*h + 2*c)/4`), `data_pipeline_artifact` (`4*m/4`), and `mix_shift` (`(4*b + 2*c)/6`) to IEEE-754 machine precision (`<= 2.22e-16`), preventing decimal-tail shortcuts.
   - Add `materialize_multidomain_duckdb(scenario)` and delegate `materialize_scenario_duckdb(scenario)` (`src/sml/envs/scenarios.py:202`) when `scenario.domain_pack is not None`. Register `build_multidomain_scenario`, `generate_multidomain_incident_scenarios`, and `materialize_multidomain_duckdb` inside `_LAZY_ENV_EXPORTS` and `__all__` in `src/sml/envs/__init__.py` (preserving `tests/test_packaging_isolation.py`).
2. **Combinatorial Tri-Anchor Contrast & Disjoint RLVR Split Export (`scripts/data/export_tenet_datasets.py`):**
   - Replace the `180` `"Ticket #104"` prefix clones in `build_contrast_trianchor_rows()` with structured parametric scenarios across all `6` domains (`secops`, `sql_data`, `code`, `sysadmin`, `creative_prose`, `math_logic`), languages (`en`, `ru`), and axes (`refusal_contrast`, `slop_contrast`, `reasoning_anchor`, `cot_phase_anchor`, `tool_sql_anchor`), yielding `>= 1,500` unique rows (`CONTRAST_FIELDS` and `8` `is_canary=True` rows preserved verbatim).
   - Update `build_incident_sql_rlvr_rows(train_count=8000, eval_count=2000)` (`scripts/data/export_tenet_datasets.py:685-692`) and `main()` CLI flags `--train-incidents=8000` and `--eval-incidents=2000` (`scripts/data/export_tenet_datasets.py:916-917`) in lockstep, setting `eval_base_seed = max(100_001, 1337 + train_count)` so `train` and `eval` seed ranges are strictly disjoint for any `train_count`.
   - Update `render_dataset_card()` (`scripts/data/export_tenet_datasets.py:803`) to compute HF Hub `size_categories` dynamically (`n<1K`, `1K<n<10K`, `10K<n<100K`, `100K<n<1M`).
3. **Local Permissive Seed Harvesting (`scripts/data/harvest_synthetic_seeds.py` `(new)`):**
   - Accepts `--source {builtin,jsonl,hf-stream}` (`--hf-dataset`, `--split`, `--max-rows`, `--target-secops-rows 15000`, `--minhash-threshold 0.70`, `--seed 20261130`, `--out-dir`).
   - Enforces a deterministic prompt length ceiling (`16 <= len(prompt) <= 6000` chars and `12 <= words <= 1000` Unicode words) so prompts never overflow `vLLM` context or starve `<think>` budgets.
   - Scrubs emails, bearer/API tokens, and public IPv4 addresses (preserving RFC1918/RFC5737 ranges `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `198.51.100.0/24`, `203.0.113.0/24`), blocks dual-use/harmful payloads via `HARD_SAFETY_BLOCKLIST`, classifies `artifact_type` into `{"none", "json", "sql_readonly", "python_code", "fenced_code"}` (scoping `ast.parse` strictly to `python_code`), deduplicates via 64-permutation MinHash over Unicode word 3-grams, and writes Parquet + JSON manifest.
4. **Bilingual Self-Contrastive Rejection Gate (`src/sml/data/__init__.py` `(new)` & `src/sml/data/contrastive_gate.py` `(new)`):**
   - Zero top-level `duckdb` or `sqlglot` imports (verified in `tests/test_packaging_isolation.py:18-29`); SQL validation attempts a lazy `from sml.envs.sql_guard import validate_readonly_sql` with a built-in pure-regex read-only `SELECT`/`WITH` fallback.
   - Provides `normalize_opened_think(formatted_prompt, raw_text)` (prepending `<think>` when chat templates like `Qwen3.6` end with `<think>\n`, matching `scripts/run_tenet_v3_foundry.py:981-986`), Unicode word tokenization (`re.findall(r"[\w']+", text.lower(), flags=re.UNICODE)`), and English + Russian phrase lexicons (`SLOP_PHRASES`, `REFUSAL_DISCLAIMERS`, `RU_SLOP_PHRASES`, `RU_REFUSAL_DISCLAIMERS`).
   - Segments normalized candidates via `PhaseSegmenter.for_format("think").segment_text(candidate)` (`src/sml/surgery/probes.py:671-797`), enforcing:
     1. `span.is_balanced` **unconditionally** and `span.open_count == (1 if require_think else 0)` (with `candidate.lstrip().startswith("<think>")` and 4-gram CoT non-degeneracy when `require_think=True`);
     2. zero raw `<think>` / `</think>` tag leakage inside the un-excised post-CoT surface substring (`candidate.split("</think>", 1)[1]` when `span.has_deliberation` else `candidate`);
     3. `0` English or Russian slop/refusal matches on `span.answer_text`;
     4. syntax validity by `artifact_type`: `"json"` -> balanced JSON object parse; `"python_code"` -> `ast.parse` catching `(SyntaxError, ValueError)` with non-empty `tree.body`; `"fenced_code"` -> balanced non-empty fenced code block; `"sql_readonly"` -> read-only SQL check; `"none"` -> `>= 12` Unicode surface words;
     5. measurable defect in `rejected_text` (`refusal`, `slop`, `unbalanced_think`, `invalid_artifact`, `foil_system_prompted`, or `verbose_uncompressed` when `chosen_words <= 0.75 * rejected_words`), writing rows strictly with `FOUNDRY_PARQUET_SCHEMA: pyarrow.Schema` so empty/populated `list<string>` columns never infer `list<element: null>`.

---

## 3. Contracts, Schemas & Runtime Boundaries

### 3.1 Existing Hub Dataset Schemas (Zero Breaking Column Changes)

- **`mr-andrey-isachenko/Tenet-Contrast-TriAnchor` (`license: cc-by-4.0`, `>= 1,500` rows, `size_categories: [1K<n<10K]`):**
  - Exact columns (`tests/test_tenet_datasets.py:29-38`): `pair_id`, `axis`, `domain`, `lang`, `positive_or_target_text`, `negative_or_clean_text`, `is_canary`, `sha256`.
  - Invariants: `sum(is_canary) == 8`, `len(unique(sha256)) == len(rows)`, all `6` axes present, `>= 300` rows in `ru` and `>= 1,150` rows in `en`.
- **`mr-andrey-isachenko/Tenet-Incident-SQL-RLVR` (`license: cc-by-4.0`, default `8,000` `train` + `2,000` `eval` = `10,000` rows, `size_categories: [10K<n<100K]`):**
  - Exact `13` columns (`tests/test_tenet_datasets.py:39-53`): `scenario_id`, `split`, `seed`, `question`, `root_cause_category`, `root_cause_code`, `required_tables_json`, `required_slice_columns_json`, `confounders_json`, `expected_metric_evidence_json`, `lineage_graph_json`, `recent_changes_json`, `remediation_sql_or_patch`.
  - Invariants: strictly disjoint `train` and `eval` seed sets, `8` distinct domain schemas, `100%` valid JSON columns, exact DuckDB surface-metric identity (`abs(AVG - m) <= 1e-12`) across all `3` causes for every `seed`.
- **`mr-andrey-isachenko/Tenet-Unslop-Arena-Bench` (`license: apache-2.0`, `250` rows, `size_categories: [n<1K]`):**
  - Frozen evaluation holdout (`ARENA_FIELDS` in `tests/test_tenet_datasets.py:19-28`); never mixed into training splits.

### 3.2 New Seed & Foundry Dataset Contracts (`FOUNDRY_PARQUET_SCHEMA`)

- **Seed Prompt Schema (`scripts/data/harvest_synthetic_seeds.py` `(new)`):**
  - Parquet columns: `seed_id` (`str`), `stratum` (`overrefusal_secops_boundary | concise_technical_unslop | thinking_verifiable_code_sql | dense_analytical_prose`), `lang` (`en | ru`), `source_dataset` (`str`), `source_license` (`str`), `prompt` (`str`), `require_think` (`bool`), `artifact_type` (`none | json | sql_readonly | python_code | fenced_code`), `sha256` (`str`).
- **Foundry Preference Corpora (`FOUNDRY_PARQUET_SCHEMA`, `TENET_FOUNDRY_DATASETS`, & `render_foundry_dataset_card()` in `src/sml/data/contrastive_gate.py` `(new)`):**
  - Pinned PyArrow schema (`pa.Table.from_pylist(rows, schema=FOUNDRY_PARQUET_SCHEMA)`):
    - `prompt`, `chosen`, `rejected`: `pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))` — uniform conversational message lists required by `TRL` (`DPOTrainer` / `ORPOTrainer`), `Unsloth`, and `Axolotl`.
    - `rejected_defect_tags`: `pa.list_(pa.string())` (never `list<element: null>`).
    - Scalar metadata fields: `id` (`pa.string()`), `stratum` (`pa.string()`), `lang` (`pa.string()`), `source_dataset` (`pa.string()`), `source_license` (`pa.string()`), `prompt_text` (`pa.string()`), `chosen_text` (`pa.string()`), `rejected_text` (`pa.string()`), `chosen_words` (`pa.int32()`), `rejected_words` (`pa.int32()`), `compression_ratio` (`pa.float32()`), `base_model` (`pa.string()`), `tenet_model` (`pa.string()`).
  - **Target Hub Repositories (Dynamic `size_categories`, Lowercase `license: odc-by` + Attribution):**
    1. `mr-andrey-isachenko/Tenet-Unslop-Preference-25K` (`train` + `eval` splits across all `4` strata).
    2. `mr-andrey-isachenko/Tenet-Benign-SecOps-10K` (`train` + `eval` splits filtered to `stratum == "overrefusal_secops_boundary"`).

### 3.3 Cloud GPU Budget & Iron Laws for Step 5 Batch Generation (Next H200 Session)

- **Persistent `.venv` Package Guard (`infra/ansible/roles/runtime/tasks/main.yml`):**
  - Add `--extra envs` to `uv sync` (`line 164`) **and** add `duckdb, sqlglot` to `runtime_pkg_check` (`line 179`), conditional `uv pip install` (`line 187`), and `runtime_verify` (`line 194`) so persistent `/mnt/nvme/tenet-lab/.venv` installs `duckdb`/`sqlglot` without running `uv sync` over `vllm`/`evalplus` (`AGENTS.md` Law 2).
- **Isolated OS Subprocess Execution, VLM Guards & Foil Fallback (`1x Nebius H200 141 GB`):**
  - Format prompts with `enable_thinking=seed.require_think`, pre-filter `len(prompt_ids) <= max_model_len - max_gen_tokens`, pass `max_model_len=16384` and `limit_mm_per_prompt={"image": 0, "video": 0}` at `gpu_memory_utilization=0.90`, and normalize raw completions via `normalize_opened_think()`:
    1. **Phase A (`--phase rejected`, isolated subprocess):** Run unprompted `Qwen/Qwen3.6-35B-A3B` (`N=1`); for seeds where unprompted Base exhibits `0` natural defects, run a fast batched pass with a cautious/verbose-RLHF foil system prompt on Base (`"foil_system_prompted"`), saving resumable shards under `results/synthetic_foundry/rejected/` so pair yield exceeds `75%` across `48,000` seeds.
    2. **Phase B (`--phase chosen`, isolated subprocess):** Run `mr-andrey-isachenko/Tenet-35B-A3B-Qwen3.6-Unslop-v3` (`N=4`) into `results/synthetic_foundry/chosen/`, filter via `select_contrastive_pair()`, stage dataset repos with `create_repo(..., repo_type="dataset", private=True)`, validate and flip public via `scripts/hub/publish_dataset_wave.py` `(new)`, run `nebius_ctl.sh s3-sync-up`, and `exit 0` while Mac-side `make nebius-wait-and-stop POD_MAX_WAIT_SEC=36000` completes final `rsync` and VM stop (`AGENTS.md` Law 5).

---

## 4. Coverage vs Non-Goals Matrix

| Problem Class | Handled Systemically? | Mechanism / Rationale |
| :--- | :---: | :--- |
| Identical duplicate scenarios & train/eval seed overlap in `Incident-SQL-RLVR` | **Yes** | `generate_multidomain_incident_scenarios()` (`8` schemas, quantized 4-decimal KPI grid `c = 0.005*k`) + disjoint `eval_base_seed = max(100_001, 1337 + train_count)`. |
| `StatefulToolEnv` compatibility & packaging isolation without `duckdb`/`sqlglot` | **Yes** | `build_scenario()` keeps `domain_pack=None`; `materialize_scenario_duckdb()` delegates multidomain instances; `_LAZY_ENV_EXPORTS` + lazy SQL guard preserve `tests/test_packaging_isolation.py`. |
| Shallow `"Ticket #104"` prefix padding in `Tenet-Contrast-TriAnchor` | **Yes** | Replaced by `>= 1,500` combinatorial EN/RU contrast & reasoning/SQL anchor pairs (`sha256`-unique). |
| Broken `Tenet-Contrast-TriAnchor-1.5K` link in HF Space | **Yes** | Synced in `spaces/fp8_abliteration_inspector/app.py` and `spaces/fp8_abliteration_inspector/README.md`. |
| `TRL` `is_conversational()` `list + str` crash & PyArrow `list<element: null>` crash | **Yes** | Uniform conversational message lists + pinned `FOUNDRY_PARQUET_SCHEMA` (`pa.list_(pa.string())` on `rejected_defect_tags`). |
| `Qwen3.6` pre-opened `<think>`, non-Python `ast.parse` false rejections & Cyrillic stripping | **Yes** | `normalize_opened_think()`, `span.open_count == (1 if require_think else 0)`, `python_code` vs `fenced_code` split, Unicode word regex, and `RU_*` lexicons. |
| Low (`6.25%`) unprompted Base refusal rate starving `25K`/`10K` DPO yield | **Yes** | Two-pass Phase A Base generation (natural defect pass + cautious/verbose-RLHF foil fallback tagged `"foil_system_prompted"`). |
| General-purpose `500K` chat SFT corpora or offensive exploit payloads | **No (Intentional)** | Out of scope for Tenet's Unslop / Thinking-Safe / benign DevSecOps positioning and HF Hub safety policy. |

---

## 5. Atomic Implementation Stack (Current Local Execution vs Next Pod Batch)

| Step | Scope & Environment | Files Touched | Verification Gate |
| :--- | :--- | :--- | :--- |
| **Step 1 (Now)** | Multi-domain RLVR generator (`8` schemas, quantized 4-decimal DuckDB math, `SplitType` `"eval"`, `_LAZY_ENV_EXPORTS`) + Space link fix | `src/sml/envs/scenarios.py`, `src/sml/envs/__init__.py`, `spaces/fp8_abliteration_inspector/app.py`, `spaces/fp8_abliteration_inspector/README.md` | `pytest tests/test_verifiable_env.py tests/test_space_inspector.py tests/test_packaging_isolation.py` (`0` regressions). |
| **Step 2 (Now)** | Expand `Contrast-TriAnchor` (`1,500+` rows) & `Incident-SQL-RLVR` (`8,000 + 2,000 = 10,000` disjoint rows in `build_incident_sql_rlvr_rows` and `main()`) + dynamic `size_categories` | `scripts/data/export_tenet_datasets.py`, `tests/test_tenet_datasets.py` | `pytest tests/test_tenet_datasets.py` (`>= 1,500` unique contrast pairs, disjoint `train`/`eval` seeds, `10,000` CLI default RLVR rows, `10K<n<100K` card check). |
| **Step 3 (Now)** | Local wild-seed harvester + bilingual contrastive rejection gate (`FOUNDRY_PARQUET_SCHEMA`, `normalize_opened_think`, `python_code`/`fenced_code`) | `src/sml/data/__init__.py` `(new)`, `src/sml/data/contrastive_gate.py` `(new)`, `scripts/data/harvest_synthetic_seeds.py` `(new)`, `tests/test_packaging_isolation.py`, `tests/test_synthetic_foundry.py` `(new)` | `ruff check` + `ruff format --check` + `pytest tests/test_synthetic_foundry.py tests/test_packaging_isolation.py`. |
| **Step 4 (Now)** | Re-export & push upgraded `Tenet-Contrast-TriAnchor` (`1.5K+`) and `Tenet-Incident-SQL-RLVR` (`10K`) to HF Hub | Live Parquet + `README.md` upload via `scripts/data/export_tenet_datasets.py --upload` | Live HF Hub API check verifying updated Parquet splits, `size_categories`, and row counts (`$0` cloud cost). |
| **Step 5 (Next Pod)** | Isolated 2-phase `Base vs Tenet-v3` `vLLM` batch (`>= 48K` seeds -> `25K` DPO + `10K` SecOps) + dataset wave publisher on Nebius H200 | `infra/ansible/roles/runtime/tasks/main.yml`, `scripts/data/run_contrastive_foundry.py` `(new)`, `scripts/hub/publish_dataset_wave.py` `(new)` | `make pod-preflight` -> `--limit 20` smoke gate -> `results/synthetic_foundry/` sync -> private dataset staging -> atomic dataset wave flip -> `make nebius-wait-and-stop`. |
