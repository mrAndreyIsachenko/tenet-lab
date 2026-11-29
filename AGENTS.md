# Small Model Lab — Agent Operating Rules & Cloud GPU Pod Protocol

These rules are **mandatory** for every agent session operating in `/Users/mr_a_i/Developer/personal/Small Model Lab`. They exist to prevent lost GPU compute hours, lost artifacts on pod termination, unverified multi-hour blind runs, and LLM token burn from polling loops.

---

## 1. Unified Entry Point — agent-harness

All delegation and pod operations go through `agent-harness` (`/Users/mr_a_i/Developer/personal/Harness`):

- **`harness run` — delegating code edits:** `openrouter/z-ai/glm-5.3-flash`, max 1–3 files per call, exact absolute file paths and symbol names, no `find`/`glob`, only the listed files. Always review `git diff` and run `pytest` in the main session after the worker exits.
- **`harness pod` — all cloud GPU pod operations** (training, Tenet Foundry, OpenEvals, H18/H19 benchmarks), exposed via Makefile targets:
  - `make pod-preflight POD_HOST=<host>` → `harness pod preflight --host ... --workdir ... --min-free-vram-mib 6144`
  - `make pod-sync-daemon POD_HOST=<host>` → `harness pod sync ... --daemon --interval 60`
  - `make pod-sync-stop POD_HOST=<host>` → `harness pod sync ... --stop`
  - `make pod-launch POD_HOST=<host> POD_CMD=<command>` → `harness pod launch --stagger-vram-mib 6144 [--on-checkpoint ...] -- <command>`
  - `make pod-wait POD_HOST=<host>` → `harness pod wait --max-wait-sec 180`

## 2. The 5 Iron Laws of Cloud GPU Pods (Training, Weight Surgery, OpenEvals, H18/H19)

### Law 1 — Pre-Flight & VRAM / ETA Budget Before Any Run
Before launching any GPU workload on a remote pod, you **MUST** run `make pod-preflight POD_HOST=<host> POD_PORT=<port>` and present a concise budget table:
1. **Hardware Passport:** GPU model, count, total VRAM per card, compute capability (`sm_90`, `sm_100`, `sm_103`), and free disk space on `/workspace`.
2. **VRAM Allocation & KV-Cache Budget:**
   - Every `vLLM` worker requires large pure KV-cache headroom (`>= 40 GiB` for `4B/8B`, `>= 100 GiB` for `32B`) for high-throughput continuous batching (`15–50 it/s`):
     $$\text{VRAM}_{\text{worker}} = \text{Weights}_{\text{bf16}} + \text{CUDA Graphs / Activations} + \text{KV Cache}$$
   - On a single `B300 275 GB`, **never** run `4B + 8B + 32B` simultaneously (`32B` at `0.45` leaves only `3.6 GiB` KV cache and degrades 55x). Instead:
     1. Run `4B (0.42)` + `8B (0.48)` in parallel (`~100–110 GiB` pure KV cache each → ~10 min total).
     2. Then run `32B (0.90)` **exclusively** (`~130 GiB` pure KV cache → ~15 min for all 3 arms).
   - **NEVER** initialize multiple `vLLM EngineCore` instances at the exact same second on the same GPU. Use **staggered startup** (`harness pod launch --stagger-vram-mib 6144`).
3. **ETA Table & Fail-Fast Pipeline Order:**
   - Always run fast steps (`h18_audit`, `h18_h19_bench`, `export_model_index.py`, `summarize_h100_v3_suite.py`) **first** before long `vLLM` runs (`STEPS="h18_audit,h18_h19_bench,eval_v2,tenet_v3"`).
   - Remember: in `lm-eval`, `mmlu_pro` is a group of **14 subtasks**, so `--limit N` applies **per subtask** (`14 × N` total questions). Always pass `--mmlu-pro-limit 72` (`14 × 72 = 1008`).

### Law 2 — Mandatory 60-Second Smoke Gate (`--limit 2`), Chat-0Shot Split & Sanity Gate
After any environment setup, package install, or script modification on a pod:
- **NEVER** launch a `--suite full` run before passing a 60-second smoke check (`--limit 2 --mmlu-pro-limit 2`) and verifying:
  1. `UV_NO_SYNC=1 SKIP_UV_SYNC=1` is exported so `uv run` does not uninstall `vllm` / `evalplus`;
  2. `.env` (`HF_TOKEN`) is loaded and gated datasets (`gpqa_diamond_zeroshot`) authenticate cleanly;
  3. `0-shot` instruction tasks (`ifeval`, `hendrycks_math500`) run with `--split-chat-0shot` (`--apply_chat_template`, `enable_thinking=False`, `max_gen_toks=1280`) and `--sanity-gate` so `vLLM` stops immediately on task stop sequences / `<|im_end|>` instead of looping to 8192 tokens, and aborts immediately if `math_500 <= 5%` or `ifeval_strict <= 10%`.

### Law 3 — Continuous Pull, Immediate Publish & Auto-Stop Pod (`runpodctl stop pod`)
- **At the exact moment a pod job starts**, start the local sync daemon on the Mac (`make pod-sync-daemon POD_HOST=<host>` → `harness pod sync --daemon --interval 60`).
- The daemon runs purely in local bash (**0 LLM tokens**) and pulls `results/external_evals/`, `results/tenet_releases/`, `results/h18_nvfp4_quant_snap/`, and `results/h19_loop_unrolled_lancet/` every 60 seconds (`POD_PATHS=results`).
- **Never wait for the end of a multi-model batch to save or publish results:** as soon as any single model (`4B`, `8B`, `32B`) finishes, immediately run `export_model_index.py`, sync the canonical JSON to Mac, and push updated artifacts/model cards to Hugging Face (`hf upload`).
- **Auto-Stop Pod When Finished:** As soon as all artifacts are synced to Mac and pushed to Hugging Face, stop the sync daemon (`make pod-sync-stop POD_HOST=<host>`) and immediately pause/stop the pod (`--auto-stop-pod` / `runpodctl stop pod "${RUNPOD_POD_ID}"`) so zero idle GPU billing occurs.

### Law 4 — Granular `per-arm` & `per-subtask` Resume + Automatic Retry
- Always run `scripts/eval/run_vllm_open_evals.py` with `--resume` (and `--max-retries 2`).
- Completed arms (`raw/<arm>/arm_summary.json` with `status == "ok"` and non-empty `scores`, JSON-validated) and completed subtasks (`raw/<arm>` main suite JSON or `raw/<arm>/mmlu_pro` JSON) must **never** be recomputed from scratch on restart.
- Retry workers start with `start_new_session=True` and are terminated via `os.killpg(..., signal.SIGKILL)` so no orphaned GPU processes linger.
- Always stream live `lm-eval` progress to the worker log file so `tail -n 20 /workspace/b300_*.log` shows real-time `tqdm` prompt counts and `tok/s`.

### Law 5 — Zero-Token Autonomous Supervision (`No schedule / manage_task Loops & No 180s Babysitting`)
- **STRICTLY FORBIDDEN:**
  1. Using `schedule` (`*/15 * * * *`) or repeated `manage_task` turns in the main LLM session to poll `nvidia-smi` or `tail` logs.
  2. Setting short 180s timeouts (`POD_MAX_WAIT_SEC=180` or `NotificationTimeoutSeconds=120`) and stopping to ask the user *"Продолжай / Continue?"* while a pod job is `RUNNING`. Every wakeup re-bills 150K+ tokens and forces human babysitting.
- **Autonomous Full-Run Rule (NEVER kill the VM inside `{worker}` before `DONE` is synced!):**
  1. **Root-cause rule:** Never put `nebius_ctl.sh stop` or `shutdown -h now` inside `{worker}`'s `EXIT` trap! Killing the VM inside `{worker}` kills SSH *before* `harness pod launch` writes `{"status": "DONE"}` to `results/.pod_status.json` and *before* `pod-wait` runs its final `rsync`. Instead, `{worker}` only runs `nebius_ctl.sh s3-sync-up` and exits `0` (`DONE`), `2`/`78` (`EX_CONFIG` deterministic fast-fail without retries), or `1` (transient `RETRYING`); `tenet-idle-watchdog.service` on the VM enforces a lease-based fallback (`results/.pod_status.json` + `.env.runtime`, writing `results/.pod_stop_reason.json` — never `pgrep` regex allowlists).
  2. **Lease, Stall & Preemption Self-Healing (`Lifecycle v2`):** Wait and auto-stop from the **Mac** in one atomic background command via **`make nebius-wait-and-stop POD_MAX_WAIT_SEC=36000 [POD_RELAUNCH_CMD='<idempotent cmd>']`** (`WaitMsBeforeAsync: 5000`, **omit `NotificationTimeoutSeconds`**). `harness pod wait` treats `RETRYING` as non-terminal, returns `0` (`DONE` → final sync + `nebius_ctl.sh stop`), `1` (`ERROR` → stops VM when `POD_STOP_ON_ERROR=1`, or keeps VM warm under `--grace-on-error-sec` when `POD_STOP_ON_ERROR=0` for interactive hotfixes), `124` (`WAIT_TIMEOUT` → never kills a live `RUNNING` VM unless `POD_KILL_ON_TIMEOUT=1`), and `125` (`HOST_STOPPED` → `nebius_ctl.sh wait-and-stop` automatically restarts a Spot-preempted VM and relaunches `POD_RELAUNCH_CMD` up to `POD_MAX_PREEMPT_RECOVERIES=3` times).

---

## 3. Coding, Delegation & Context Hygiene Rules

1. **Delegate mechanical multi-line code edits to `harness run` (`openrouter/z-ai/glm-5.3-flash`):**
   - Max 1–3 files per call; pass exact absolute paths, function names, and `/Users/mr_a_i/Developer/personal/Small Model Lab/.venv/bin/pytest`; instruct the worker to read/edit only the listed files (no `find`/`glob`).
   - Always review `git diff` and run `uv run ruff check`, `uv run ruff format --check`, and `uv run pytest -q` in the main session after edits.
2. **Isolate multi-file codebase exploration in `research` subagents (`Model: "flash"`):**
   - Never perform >3 exploratory `read_file` calls in the main session.
   - Always pass bounded `StartLine` and `EndLine` windows on files over 150 lines.

---

## 4. Release Cadence & Versioning Policy (`Tenet` Model Family)

To prevent version inflation (`v1 → v2 → v3` on every iterative run or benchmark fix) and match industry AI lab standards (Qwen, AllenAI/OLMo, Nous Research):

1. **No Version Bump (Same `vN`, Model Card / Quant Artifact Update Only):**
   - Re-running or expanding external evaluations (`OpenEvals`, `--split-chat-0shot`, `EvalPlus`), fixing harness flags, or publishing new quantization formats (`CKA-Q4_K_M`, `i1-CKA-Q4_K_M`, `FP8`, `NVFP4`) on unchanged base surgical recipes **never** increments the version number. Update the existing Model Card / JSON index or publish format suffixes under the same `vN`.
2. **Minor / Point Revision (`v3.1`, `v3.2` — at most once every 2–4 weeks):**
   - Used for recipe calibration improvements within the same algorithmic paradigm (e.g., SCR threshold tuning, layer-selection refinement, GRPO length-window calibration, or adding a new scale within an existing generation) that demonstrate a verified `+2–3 pp` gain on OpenEvals with zero regression on existing gates.
   - Internal exploratory runs and ablations stay in `results/` under descriptive run IDs (`h18_...`, `rc1`, `pilot`) and are **not** minted as new public major versions.
3. **Major Generation (`v3`, `v4` — every 2–6 months, paradigm shift only):**
   - Reserved strictly for fundamental algorithmic or architectural leaps verified across the full scale ladder (`4B / 8B / 24B–32B+`), where a new pre-registered hypothesis stack systematically outperforms the current generation across both Arena/unslop gates and full `OpenEvals`:
     - **`v1`:** Dual-Anchor Bi-Projected Lancet (`H9`) + Subspace-Safe GRPO (`H10`) + FP8 Crest Readiness (`H11`) on non-thinking models (`Qwen2.5`, `Llama-3.1`, `Mistral-Nemo`).
     - **`v2` (Current Frozen Generation):** Thinking-Safe Phase-Segmented Tri-Anchor Lancet (`H15`) + Dual-Window Length-Calibrated GRPO (`H16`) + CKA-GGUF (`H14`) + Cross-Family Dense & Router-Frozen MoE Streaming Quant-Snap Surgery (`H18` + `H20`) across `Qwen3-4B/8B/14B/32B`, `Mistral-Small-3.1-24B`, and `Gemma-4-26B-A4B MoE`.
     - **`v3` (Future Gate):** Requires a verified next-generation paradigm (e.g., Closed-Loop Activation-Guided MoE routing + Online Unslop GRPO + full `H18` block-16 crest gate closure `< 3.20` + native `FP8`/`NVFP4`/`CKA-GGUF` release artifacts).
4. **Hugging Face Anti-Bot Staging & SEO Naming Protocol (`v3.1+` / `v4+`):**
   - **Private Staging & Atomic Release:** Always stage new `Base` and `GGUF` repositories with `private=True` (default in `run_tenet_v3_foundry.py` and `build_gguf_ladder.py`) until `OpenEvals`, `foundry_summary.json`, and the full `CKA + imatrix GGUF` ladder are uploaded and validated; then flip the entire wave public atomically via `scripts/hub/publish_release_wave.py`. Never expose bare `safetensors` checkpoints before official GGUFs are ready (prevents scraper bots like `mradermacher` from stealing the first 30–46 hours of traffic).
   - **Full SEO Naming for New Base Repos:** Because private staging + atomic release eliminates the bot head-start, **new** base `safetensors` repositories (`v3.1+` / `v4+`) should use full SEO names matching the exact upstream model name (preserving hyphens) + `Abliterated` (e.g., `Tenet-<ExactUpstreamName>-Abliterated-Unslop-vN`), just like official GGUF companion repos.
   - **Never `move_repo` Existing `v3` Base Repos & Single Upstream `base_model` in GGUFs:** Do not rename already-published `v3` base `safetensors` repos (avoids breaking existing links and re-triggering scrapers), and always emit a single upstream `base_model: <upstream>` in GGUF frontmatter (with `base_model_relation: quantized`) so HF Hub never drops the upstream *Quantizations* tree link.
