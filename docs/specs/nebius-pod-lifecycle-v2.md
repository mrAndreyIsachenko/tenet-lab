# Nebius Pod Lifecycle v2 — Lease-Driven Supervision & Self-Healing Wave Runner

- **Status:** `done`
- **Source:** `b5900c4b-2318-4fbb-b406-305f77236731`
- **Repositories:**
  - `Harness` (`/Users/mr_a_i/Developer/personal/Harness`) — MR 1
  - `Small Model Lab` (`/Users/mr_a_i/Developer/personal/Small Model Lab`) — MR 2

---

## 1. Forensic Context (Why v1 Experienced Unplanned Pod Shutdowns)

Across the `Wave 2` (`2026-11-27..28`) and `GGUF Wave Execution` (`2026-11-28..29`) sessions, archived logs in `results/logs/worker_*.log` exposed four structural failure modes:

1. **`CHECKPOINT` Suicide Race (`Harness` + `Makefile`):**
   - `build_supervisor_script()` in `harness/pod.py` writes `{"status": "CHECKPOINT"}` between retry attempts (`sleep 5`), while `wait()` in `harness/pod.py` treats `"CHECKPOINT"` as a **terminal** status returning `0`.
   - Whenever `wait()`'s 15s SSH poll hits that 5s window, `wait()` exits `0` and `Makefile:nebius-wait-and-stop` immediately invokes `nebius_ctl.sh stop`, shutting down the VM seconds into retry attempt `2/3` (`worker_20261127T200014Z.log`, `worker_20261129T060007Z.log`).
   - Similarly, `wait()` returns `0` when `max_wait_sec` expires while `status == "RUNNING"`, causing `nebius-wait-and-stop` to terminate healthy long-running jobs at the timeout boundary.
2. **2nd-Strike Whack-a-Mole Watchdog + Stale Instance ID on Reconfigure (`Small Model Lab`):**
   - `scripts/remote/idle_watchdog.sh` uses a hardcoded `pgrep -f "..."` allowlist (already patched twice in commits `d6d5d4d` and `70fd617`) that misses new orchestrators (`run_wave.py`, `llama-imatrix`, `hf download/upload`, `multiprocessing.spawn` children) during `>10–15 min` CPU/IO phases with `<5%` GPU utilization.
   - `nebius_ctl.sh reconfigure` deletes the VM shell and creates a new `computeinstance-...` ID, updating local `.env.nebius` on the Mac while leaving `/mnt/nvme/tenet-lab/.env` and `tenet-idle-watchdog.service` on the VM pointing at the **deleted** instance ID — forcing fallback to `sudo shutdown -h now` with zero stop-reason telemetry.
   - When Nebius reclaims a `--preemptible` (`Spot`) H200 VM (`worker_20261127T225053Z.log`, `worker_20261128T085357Z.log`), `wait()` returns `0` (`HOST_STOPPED`) instead of surfacing a distinct preemption code for bounded auto-restart + `--resume`.
3. **Blind Retries on Deterministic Failures & Cold-Boot Churn:**
   - Deterministic failures (`argparse` exit `2`, `EX_CONFIG = 78`, `ValueError`, missing files) trigger `max_retries=2` (3 full executions) and then unconditionally stop the VM (`6` full cold-boot cycles in `GGUF Wave`, wiping 200+ GB of Linux page cache on each fix).
4. **Silent `Dl+` Page-Cache Thrashing & Missing Hybrid Linear-Attention Kernels:**
   - `worker_20261129T004244Z.log` stalled in kernel `Dl+` page-cache thrashing (`GPU=0%`, zero log growth) for 65 minutes while `pod wait` reported `RUNNING`.
   - `worker_20261127T225053Z.log` fell back to slow reference PyTorch implementations for `Qwen3.6` / `Qwen3.8` during H21/H22 surgery because `causal-conv1d` and `flash-linear-attention` were absent in the VM `.venv`.

---

## 2. End-to-End Mechanics & State Machine

```mermaid
stateDiagram-v2
    [*] --> PREFLIGHT: pod preflight (VRAM + MemAvailable + NVMe + HF_TOKEN)
    PREFLIGHT --> STARTING: pod launch (syncs .env.runtime, starts tmux supervisor)
    STARTING --> RUNNING: Worker spawned in own setsid PGID + 15s lease heartbeat

    RUNNING --> RETRYING: Transient failure (rc not in {0, 2, 78}, attempt <= max_retries)
    RETRYING --> RUNNING: Intermediate rsync + checkpoint_hook + 5s backoff (non-terminal)

    RUNNING --> STALLED: 0 log byte growth & max GPU util < 2% for > stall_timeout_sec
    STALLED --> RETRYING: Dump ps/dmesg diagnostics + kill -9 -worker_pgid

    RUNNING --> HOST_STOPPED: 4 consecutive SSH transport failures while status == RUNNING
    HOST_STOPPED --> STARTING: Spot preemption auto-recovery (nebius start + relaunch, <= N=3)

    RUNNING --> DONE: Worker rc == 0
    RUNNING --> ERROR: Deterministic rc in {2, 78} OR retries exhausted
    ERROR --> LEASE_GRACE: grace_on_error_sec > 0 (interactive mode holds VM warm)
    LEASE_GRACE --> STOPPED: Grace expires -> idle_watchdog stops VM
    DONE --> STOPPED: Final rsync + s3-sync-down + nebius_ctl.sh stop (.pod_stop_reason.json)
    ERROR --> STOPPED: Unattended mode (POD_STOP_ON_ERROR=1) -> rsync + nebius_ctl.sh stop
```

### Runtime Execution Sequence
1. **Env & Identity Sync (`nebius_ctl.sh`):**
   - `nebius_ctl.sh` preserves Nebius Spot API rules: on `--preemptible` (`want_preempt == "1"`), `spec.service_account_id` is **omitted** (Nebius Spot instances reject or null out attached SAs and rely on `/home/ubuntu/.nebius/tenet-sa-credentials.json` on the boot SSD); on `--on-demand` (`want_preempt == "0"`), non-empty `sa_id` is preserved in `spec.service_account_id`.
   - Whenever `nebius_ctl.sh preflight` runs (or `reconfigure --running` reaches SSH), it atomically writes `/mnt/nvme/tenet-lab/.env.runtime` on the VM containing the current `NEBIUS_INSTANCE_ID` and `NEBIUS_PROJECT_ID`.
2. **Supervisor & Lease Heartbeat (`harness/pod.py`):**
   - `build_supervisor_script()` launches `{worker}` in its own session/process group (`setsid "$@" & WORKER_PID=$!`) so retries and stall-kills terminate the entire process group (`kill -TERM -"$WORKER_PID" 2>/dev/null; sleep 2; kill -KILL -"$WORKER_PID" 2>/dev/null`), leaving zero orphaned `vLLM EngineCore` or `multiprocessing.spawn` children.
   - While `{worker}` is alive, a lightweight loop inside the supervisor updates `results/.pod_status.json` atomically (`tmp` + `mv`) every `15s` with `status`, `attempt`, `max_attempts`, `supervisor_pid`, `worker_pgid`, `updated_at`, `log_bytes` (combined byte size of `results/worker.log` and newest `lm_eval_live.log`), and `last_progress_at`.
   - **Stall Breaker:** If `stall_timeout_sec > 0` (default `1200s` = 20m) and `now - last_progress_at >= stall_timeout_sec` while `max(utilization.gpu) < 2%`, the supervisor appends `[supervisor] STALL DETECTED` + `ps -eo pid,pgid,stat,rss,pcpu,args` + `cat /proc/pressure/memory /proc/pressure/io` to `results/worker.log`, kills `-$WORKER_PID`, and treats the attempt as `rc=124` (eligible for retry up to `max_retries`).
   - **Fast-Fail on Deterministic Errors:** If `{worker}` exits with `rc == 2` (`argparse`/usage) or `rc == 78` (`EX_CONFIG` / deterministic configuration or gate contract error), the supervisor **skips remaining retries** and transitions straight to `ERROR` (or `LEASE_GRACE` when `grace_on_error_sec > 0`).
   - **Retry Transition:** On retryable failure (`attempt <= max_retries`), supervisor writes `status = "RETRYING"` (never `"CHECKPOINT"` as a terminal state), runs `{checkpoint_hook}`, sleeps `5s`, and starts the next attempt (`status = "RUNNING"`).
3. **In-VM Lease Watchdog (`scripts/remote/idle_watchdog.sh`):**
   - The `pgrep -f` process-name regex allowlist is **removed completely**.
   - Every `60s`, `idle_watchdog.sh` re-sources `/mnt/nvme/tenet-lab/.env.runtime` (if present) so `NEBIUS_INSTANCE_ID` is always current without restarting `systemd`.
   - The VM is considered **ACTIVE** (`IDLE_COUNT=0`) if **either**:
     1. `max(utilization.gpu) >= UTIL_THRESHOLD_PCT` (default `5%`), **OR**
     2. `results/.pod_status.json` has `status` in `{"STARTING", "RUNNING", "RETRYING", "LEASE_GRACE"}`, `updated_at` is fresher than `120s`, `kill -0 "$supervisor_pid"` succeeds, **and** `(now - last_progress_at) < 2700` (`45 min` hard ceiling against wedged leases).
   - Otherwise `IDLE_COUNT` increments; once `IDLE_COUNT >= MAX_IDLE_MINUTES` (default `15`), `idle_watchdog.sh` writes `results/.pod_stop_reason.json` (`actor: "idle_watchdog"`), runs a bounded `timeout 45 bash scripts/remote/nebius_ctl.sh s3-sync-up || true`, and stops the instance via `nebius --profile tenet-sa compute instance stop --id "$NEBIUS_INSTANCE_ID"` (resolving ID via `nebius --profile tenet-sa compute instance list --parent-id "$NEBIUS_PROJECT_ID"` if `NEBIUS_INSTANCE_ID` is empty, before falling back to `sudo shutdown -h now`).
4. **Blocking Monitor & Preemption Self-Healing (`harness pod wait` + `nebius_ctl.sh wait-and-stop`):**
   - `harness pod wait` treats **only** `DONE` (`return 0`) and `ERROR` / `LEASE_GRACE` (`return 1`) as terminal states.
   - When `wait()` observes `RETRYING`, it triggers an opportunistic single-pass `sync_pods(..., once=True)` (at most once per retry transition) and **continues waiting**.
   - When `max_wait_sec` is reached while non-terminal, `wait()` returns **`124`** (`EXIT_WAIT_TIMEOUT`).
   - When `max_unreachable_polls` consecutive SSH transport errors occur:
     - If cached local `results/.pod_status.json` already has `DONE` -> `return 0`; if `ERROR` -> `return 1`.
     - Otherwise -> `return 125` (`EXIT_HOST_STOPPED`).
   - `nebius_ctl.sh wait-and-stop` wraps `harness pod wait` in a bounded preemption-recovery loop (`MAX_PREEMPT_RECOVERIES=${POD_MAX_PREEMPT_RECOVERIES:-3}`):
     - **`rc == 0` (`DONE`):** stops sync daemon, runs `s3-sync-down`, writes local `results/.pod_stop_reason.json` (`actor: "mac_wait_and_stop", reason: "status_done"`), calls `cmd_stop`, exits `0`.
     - **`rc == 1` (`ERROR`):** stops sync daemon, runs `s3-sync-down`. If `POD_STOP_ON_ERROR=${POD_STOP_ON_ERROR:-1}` is `1`, writes `reason: "status_error"`, calls `cmd_stop`, exits `1`. If `POD_STOP_ON_ERROR=0`, leaves the VM warm under `LEASE_GRACE` and exits `1` immediately so the engineer/agent can hot-patch without a 5-minute cold boot.
     - **`rc == 124` (`WAIT_TIMEOUT`):** does **NOT** stop the running VM unless `POD_KILL_ON_TIMEOUT=1`; wakes up the caller with `exit 124`.
     - **`rc == 125` (`HOST_STOPPED`):** queries Nebius API state (`STOPPED`), verifies `POD_CMD` is non-empty (or re-attaches/relaunches `POD_CMD` if provided via `POD_RELAUNCH_CMD`) and `preempt_count < MAX_PREEMPT_RECOVERIES` and remote/local `.pod_stop_reason.json` was **not** `idle_watchdog`: increments `preempt_count`, runs `cmd_start`, waits up to `300s` for SSH readiness, syncs `.env.runtime`, re-launches `POD_RELAUNCH_CMD`, and resumes `pod wait`! (If `POD_RELAUNCH_CMD` is empty, logs preemption clearly in `.pod_stop_reason.json` and exits `125`).

---

## 3. Contracts & Schemas

### 3.1 `results/.pod_status.json`
```json
{
  "status": "RUNNING",
  "attempt": 1,
  "max_attempts": 3,
  "supervisor_pid": 4182,
  "worker_pgid": 4199,
  "started_at": "2026-11-29T12:00:00Z",
  "updated_at": "2026-11-29T12:14:30Z",
  "log_bytes": 1849201,
  "last_progress_at": "2026-11-29T12:14:28Z",
  "last_exit_code": null,
  "grace_until": null
}
```

### 3.2 `results/.pod_stop_reason.json`
```json
{
  "actor": "mac_wait_and_stop",
  "reason": "status_done",
  "instance_id": "computeinstance-e00dfb4pwzg46867jz",
  "preempt_recoveries": 0,
  "timestamp_utc": "2026-11-29T12:20:00Z"
}
```

### 3.3 Exit Code Contract

| Component | Exit Code | Constant / Meaning | Caller Action |
| :--- | :---: | :--- | :--- |
| Worker (`run_wave.py`, `foundry`, `build_gguf_ladder.py`) | `0` | `OK` | Mark `DONE` |
| Worker | `2`, `78` | `EX_USAGE` / `EX_CONFIG` (deterministic) | Skip retries $\to$ `ERROR` / `LEASE_GRACE` |
| Worker | `1`, `124`, `134`, `137`, ... | Transient / Stall-killed | `RETRYING` up to `max_retries`, then `ERROR` |
| `harness pod wait` | `0` | `DONE` | Final sync + `nebius stop` |
| `harness pod wait` | `1` | `ERROR` / `LEASE_GRACE` | Final sync + conditional `nebius stop` (`POD_STOP_ON_ERROR`) |
| `harness pod wait` | `124` | `EXIT_WAIT_TIMEOUT` | Keep VM alive (unless `POD_KILL_ON_TIMEOUT=1`), alert caller |
| `harness pod wait` | `125` | `EXIT_HOST_STOPPED` | Inspect Nebius API; auto-restart & relaunch if Spot-preempted |

### 3.4 Preflight & VM Runtime Additions
- **`harness pod preflight` (`--min-free-ram-mib`, default `8192`):** Queries `/proc/meminfo` (`MemAvailable`) alongside `nvidia-smi` free VRAM, `/mnt/nvme` free disk, and `HF_TOKEN`, printing system RAM headroom in the passport summary and failing preflight if `MemAvailable < min_free_ram_mib`.
- **Ansible `runtime` role (`infra/ansible/roles/runtime/tasks/main.yml`):** Best-effort installation of `flash-linear-attention` (`fla`) and `causal-conv1d` (`--no-build-isolation` with graceful warning fallback if wheel/CUDA compilation is unavailable) so `Qwen3.6` / `Qwen3.8` hybrid linear-attention layers avoid slow PyTorch reference execution during H21/H22 calibration.

---

## 4. Coverage & Non-Goals Matrix

| Failure Class | Systemically Covered? | Mechanism / Rationale |
| :--- | :---: | :--- |
| VM killed 2s into retry attempt (`CHECKPOINT` race) | **Yes** | `RETRYING` is non-terminal in `pod wait`; triggers single opportunistic sync and keeps waiting. |
| VM killed at `POD_MAX_WAIT_SEC` while `RUNNING` | **Yes** | `pod wait` exits `124` (`EXIT_WAIT_TIMEOUT`); `wait-and-stop` refuses to stop a live VM by default. |
| `idle_watchdog` killing CPU surgery, `hf download/upload`, or new scripts | **Yes** | `pgrep -f` allowlist deleted; replaced by cryptographic/PID-verified `.pod_status.json` lease + progress timestamp. |
| Stale `NEBIUS_INSTANCE_ID` inside VM after `nebius_ctl.sh reconfigure` | **Yes** | `.env.runtime` written on `preflight`/`reconfigure` and sourced dynamically on every watchdog tick + API name/project fallback. |
| Nebius Spot (`--preemptible`) reclamation mid-wave | **Yes** | `pod wait` returns `125` (`EXIT_HOST_STOPPED`); `nebius_ctl.sh wait-and-stop` restarts VM and re-runs idempotent `POD_RELAUNCH_CMD` up to 3 times. |
| 60+ min silent `Dl+` page-cache thrashing or NCCL hang | **Yes** | Supervisor stall-breaker (`0` log byte delta + `<2%` GPU util for `20m`) logs PSI/process state and `SIGKILL`s `-worker_pgid`. |
| 3x wasted retries + 5m cold reboot on syntax/config bugs | **Yes** | `rc in {2, 78}` bypasses retries; `POD_STOP_ON_ERROR=0` holds `LEASE_GRACE` (`15m`) for instant hotfix. |
| Hardware loss of `NETWORK_SSD_NON_REPLICATED` scratch volume | **No (Non-Goal)** | Mitigated by per-model `hf upload`, 60s Mac `pod-sync-daemon`, and `tenet-s3-sync.timer` while preserving NVMe throughput/cost. |
| Sub-step checkpointing inside a single `llama-quantize` file | **No (Non-Goal)** | Resume granularity is per completed quant shard (`--skip-existing-remote`), `BF16.gguf`, `imatrix.gguf`, and per `lm-eval` subtask (`--resume`). |

---

## 5. Atomic Implementation Plan (2 MRs)

1. **MR 1 — `Harness` (`harness/pod.py`, `harness/cli.py`, `tests/test_harness.py`):**
   - Implement `RETRYING` vs `DONE`/`ERROR`, `setsid` PGID management, 15s `.pod_status.json` heartbeat + `log_bytes` stall breaker (`--stall-timeout-sec`, default `1200`), deterministic fast-fail (`rc in {2, 78}`), `--grace-on-error-sec` (`LEASE_GRACE`), `preflight` `--min-free-ram-mib`, and `wait()` exit codes (`0`, `1`, `124`, `125`).
   - Update & expand `PodTests` in `tests/test_harness.py`.
2. **MR 2 — `Small Model Lab` (`scripts/remote/idle_watchdog.sh`, `scripts/remote/nebius_ctl.sh`, `scripts/remote/run_wave.py`, `Makefile`, Ansible `runtime`/`systemd_guards`, `AGENTS.md`, `tests/test_nebius_*.py`, `tests/test_run_wave.py`):**
   - Replace `pgrep -f` watchdog with lease + `.pod_stop_reason.json` + `.env.runtime` dynamic reload.
   - Sync `.env.runtime` in `nebius_ctl.sh` (`preflight` + `reconfigure`), preserve `sa_id` only on `--on-demand`, and add `nebius_ctl.sh wait-and-stop` with Spot preemption auto-recovery (`POD_MAX_PREEMPT_RECOVERIES=3`, `POD_RELAUNCH_CMD`, `POD_STOP_ON_ERROR`).
   - Propagate `EX_CONFIG = 78` in `run_wave.py` when a child exits `2` or `78`.
   - Add best-effort `causal-conv1d` + `flash-linear-attention` install step in Ansible `runtime` role and update `test_nebius_iac.py` / `test_nebius_and_strata_infra.py` / `test_run_wave.py`.
