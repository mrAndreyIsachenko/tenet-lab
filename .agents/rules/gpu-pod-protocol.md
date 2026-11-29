---
trigger: always_on
description: Mandatory Cloud GPU Pod Protocol for Small Model Lab via agent-harness (VRAM/ETA pre-flight, 60s smoke gate, 60s sync daemon with immediate publish, per-arm/per-subtask resume, and zero LLM-token supervision).
---

# Small Model Lab — Cloud GPU Pod Protocol

Always follow `/Users/mr_a_i/Developer/personal/Small Model Lab/AGENTS.md`. All pod operations go through the unified `agent-harness` entry point (`/Users/mr_a_i/Developer/personal/Harness`), exposed via Makefile targets:

- `make pod-preflight POD_HOST=<host>` → `harness pod preflight`
- `make pod-sync-daemon POD_HOST=<host>` → `harness pod sync --daemon`
- `make pod-sync-stop POD_HOST=<host>` → `harness pod sync --stop`
- `make pod-launch POD_HOST=<host> POD_CMD=<command>` → `harness pod launch`
- `make pod-wait POD_HOST=<host>` → `harness pod wait`

## 5 Iron Laws

1. **Pre-Flight, KV-Cache Headroom & Fail-Fast Order:** Run `make pod-preflight` before any pod run and present a budget table. Never start multiple `vLLM EngineCore` workers simultaneously — `harness pod launch --stagger-vram-mib` staggers startups. On a 275 GB B300, run `4B (0.42)` + `8B (0.48)` in parallel (`~100+ GiB` pure KV cache each), and then `32B (0.90)` **exclusively** (`~130 GiB` pure KV cache) — never run `32B` at `0.45` alongside `4B`+`8B`. Run fast steps (`h18_audit`, `h18_h19_bench`, exporters) **first** before long `vLLM` runs. Always pass `--mmlu-pro-limit 72` (1008 questions across 14 subtasks), never `1000`.
2. **60-Second Smoke Gate, Chat-0Shot Split & Sanity Gate:** After any environment/code change, verify with `--limit 2 --mmlu-pro-limit 2` and `UV_NO_SYNC=1 SKIP_UV_SYNC=1`. Always run `0-shot` instruction tasks (`ifeval`, `hendrycks_math500`) with `--split-chat-0shot` (`--apply_chat_template`, `enable_thinking=False`, `max_gen_toks=1280`) and `--sanity-gate` so any `0.0%` metric or runaway token-wall loop aborts immediately on the first subtask.
3. **Continuous Pull, Immediate Publish & Auto-Stop Pod:** Start `make pod-sync-daemon` (60s local rsync daemon, 0 LLM tokens) at pod launch. After each individual model completes, immediately run `export_model_index.py`, sync to Mac, and `hf upload` — never wait for the whole batch. As soon as all models are synced and published, stop the sync daemon and pause/stop the pod (`--auto-stop-pod` / `runpodctl stop pod "${RUNPOD_POD_ID}"`) to halt GPU billing immediately.
4. **Granular Resume, Stall Breaker & Deterministic Fast-Fail:** Always run `run_vllm_open_evals.py` with `--resume` and `--max-retries 2` (`setsid` process-group isolation + `--stall-timeout-sec 1200` + `--min-free-ram-mib 8192` preflight). Workers return `78` (`EX_CONFIG`) or `2` on deterministic config/gate failures to skip wasted retries; `RETRYING` is non-terminal in `harness pod wait`.
5. **Zero-Token Lease-Driven Supervision & Spot Self-Healing:** Strictly no `schedule`, no repeated `manage_task` polling, no 180s timeouts, no `pgrep` watchdog allowlists, and **never** call `nebius_ctl.sh stop` / `shutdown` inside `{worker}`'s `EXIT` trap. In-VM `idle_watchdog.sh` validates the live `.pod_status.json` lease + `.env.runtime` and writes `.pod_stop_reason.json` before stopping. On the Mac, run **`make nebius-wait-and-stop POD_MAX_WAIT_SEC=36000 [POD_RELAUNCH_CMD='...']`** (`WaitMsBeforeAsync: 5000`, **omit `NotificationTimeoutSeconds`**): `wait` returns `0` (`DONE` → sync + stop), `1` (`ERROR` → stop when `POD_STOP_ON_ERROR=1`, or hold warm when `0`), `124` (`WAIT_TIMEOUT` → never kills a running VM), and `125` (`HOST_STOPPED` → auto-restarts & relaunches Spot-preempted runs up to `POD_MAX_PREEMPT_RECOVERIES=3` times).

## Context Hygiene

Isolate multi-file codebase exploration in a `research` subagent (`Model: "flash"`). Use bounded `read_file` with `StartLine`/`EndLine` on files over 150 lines; never perform more than 3 exploratory reads in the main session.
