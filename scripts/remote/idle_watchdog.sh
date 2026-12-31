#!/usr/bin/env bash
# Lease-based GPU idle watchdog: stops the instance when the GPU is idle AND no
# active pod lease (results/.pod_status.json or results/.pod_leases/*.json)
# protects the VM. Replaces the old hardcoded pgrep allowlist, which could never
# cover new scripts.
# Usage: nohup ./scripts/remote/idle_watchdog.sh 15 5 > watchdog.log 2>&1 &
set -euo pipefail
export PATH="$PATH:$HOME/.nebius/bin:/home/ubuntu/.nebius/bin:/usr/local/bin"

MAX_IDLE_MINUTES="${1:-15}"
UTIL_THRESHOLD_PCT="${2:-5}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-60}"
IDLE_COUNT=0
TENET_WORKDIR="${TENET_WORKDIR:-/mnt/nvme/tenet-lab}"
RESULTS_DIR="${RESULTS_DIR:-/mnt/nvme/tenet-lab/results}"
POD_STATUS_FILE="${RESULTS_DIR}/.pod_status.json"
POD_LEASES_DIR="${RESULTS_DIR}/.pod_leases"
POD_STOP_REASON_FILE="${RESULTS_DIR}/.pod_stop_reason.json"
STALE_LEASE_SEC=120          # lease expires if updated_at older than this
STALL_CEILING_SEC=2700       # 45m without progress also breaks the lease

echo "[sml-watchdog] Monitoring utilization every ${CHECK_INTERVAL_SEC}s (shutdown after ${MAX_IDLE_MINUTES}m < ${UTIL_THRESHOLD_PCT}% and no active lease)."

# Lease is active when a supervisor is provably working the VM:
# - status is a live phase (STARTING/RUNNING/RETRYING/LEASE_GRACE)
# - the status file was refreshed recently (<= STALE_LEASE_SEC)
# - supervisor_pid, when present (>0), is a live process
# - last_progress_at is within the 45m stall ceiling
# Inspects every *.json lease in POD_LEASES_DIR plus the legacy POD_STATUS_FILE.
lease_is_active() {
    python3 - "${POD_LEASES_DIR}" "${POD_STATUS_FILE}" "${STALE_LEASE_SEC}" "${STALL_CEILING_SEC}" <<'PY' || return 1
import glob
import json
import os
import sys
import time
from datetime import datetime

def parse_ts(value):
    if not value:
        return 0.0
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0

leases_dir, status_path, stale_sec, stall_sec = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
candidates = []
if os.path.isdir(leases_dir):
    candidates.extend(sorted(glob.glob(os.path.join(leases_dir, "*.json"))))
if os.path.isfile(status_path):
    candidates.append(status_path)
if not candidates:
    sys.exit(1)

now = time.time()
for path in candidates:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        continue
    if not isinstance(data, dict):
        continue
    if data.get("status") not in {"STARTING", "RUNNING", "RETRYING", "LEASE_GRACE"}:
        continue
    if now - parse_ts(data.get("updated_at")) > stale_sec:
        continue
    pid = data.get("supervisor_pid") or 0
    if isinstance(pid, int) and pid > 0:
        try:
            os.kill(pid, 0)
        except OSError:
            continue
    progress_ts = parse_ts(
        data.get("last_progress_at") or data.get("started_at") or data.get("updated_at")
    )
    if now - progress_ts >= stall_sec:
        continue
    sys.exit(0)
sys.exit(1)
PY
}

# Return 0 if any candidate lease looks stalled (live status, fresh heartbeat,
# but no progress for STALL_CEILING_SEC) so the stop reason can be audited.
any_lease_stalled() {
    python3 - "${POD_LEASES_DIR}" "${POD_STATUS_FILE}" "${STALE_LEASE_SEC}" "${STALL_CEILING_SEC}" <<'PY' || return 1
import glob
import json
import os
import sys
import time
from datetime import datetime

def parse_ts(value):
    if not value:
        return 0.0
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0

leases_dir, status_path, stale_sec, stall_sec = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
candidates = []
if os.path.isdir(leases_dir):
    candidates.extend(sorted(glob.glob(os.path.join(leases_dir, "*.json"))))
if os.path.isfile(status_path):
    candidates.append(status_path)

now = time.time()
for path in candidates:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        continue
    if not isinstance(data, dict):
        continue
    if data.get("status") not in {"STARTING", "RUNNING", "RETRYING"}:
        continue
    if now - parse_ts(data.get("updated_at")) > stale_sec:
        continue
    progress_ts = parse_ts(
        data.get("last_progress_at") or data.get("started_at") or data.get("updated_at")
    )
    if progress_ts > 0 and now - progress_ts >= stall_sec:
        sys.exit(0)
sys.exit(1)
PY
}

# Safe CPU utilization sampler for CPU-only nodes (no nvidia-smi).
# Emits an integer percentage in 0..100, defaulting to 0 on any error.
sample_cpu_util() {
    if [[ -n "${POD_CPU_UTIL_FILE:-}" && -f "${POD_CPU_UTIL_FILE}" ]]; then
        local val
        if ! val="$(tr -dc '0-9' < "${POD_CPU_UTIL_FILE}" 2>/dev/null)"; then
            val=""
        fi
        echo "${val:-0}"
        return 0
    fi
    python3 - <<'PY' 2>/dev/null || echo 0
import os
import subprocess
import time

if os.path.exists("/proc/stat"):
    def read():
        with open("/proc/stat", encoding="utf-8") as fh:
            parts = fh.readline().split()[1:]
        vals = [int(x) for x in parts]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        return sum(vals), idle
    try:
        t1, i1 = read()
        time.sleep(0.15)
        t2, i2 = read()
        dt = t2 - t1
        di = i2 - i1
        if dt <= 0:
            print(0)
        else:
            print(max(0, min(100, int(round(100.0 * (dt - di) / dt)))))
    except Exception:
        print(0)
else:
    try:
        pgid = str(os.getpgrp())
        out = subprocess.run(
            ["ps", "-A", "-o", "%cpu=,pgid=,args="],
            capture_output=True, text=True, timeout=5,
        )
        total = 0.0
        for line in out.stdout.splitlines():
            parts = line.strip().split(None, 2)
            if len(parts) < 3:
                continue
            cpu_s, pg, cmd = parts
            if pg != pgid:
                continue
            base = os.path.basename(cmd.split()[0]) if cmd.split() else ""
            if base in ("ps", "python", "python3") or base.startswith("python"):
                continue
            try:
                total += float(cpu_s)
            except ValueError:
                continue
        cpus = os.cpu_count() or 1
        print(max(0, min(100, int(round(total / cpus)))))
    except Exception:
        print(0)
PY
}

write_stop_reason() {
    # Atomic write of the stop audit record consumed by mac-side tooling.
    python3 - "${POD_STOP_REASON_FILE}" "${1:-idle_gpu}" "${2:-}" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone

target, reason, instance_id = sys.argv[1], sys.argv[2], sys.argv[3]
payload = {
    "actor": "idle_watchdog",
    "reason": reason,
    "instance_id": instance_id,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
}
parent = os.path.dirname(target)
if parent:
    os.makedirs(parent, exist_ok=True)
tmp = f"{target}.tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2)
os.replace(tmp, target)
PY
}

while true; do
    # Re-source the runtime env on every tick so NEBIUS_INSTANCE_ID /
    # NEBIUS_PROJECT_ID survive a VM shell reconfigure without systemd restart.
    if [[ -f "${TENET_WORKDIR}/.env.runtime" ]]; then
        # shellcheck disable=SC1091
        if ! . "${TENET_WORKDIR}/.env.runtime"; then
            echo "[sml-watchdog] Warning: failed to source ${TENET_WORKDIR}/.env.runtime" >&2
        fi
    fi

    if [[ "${POD_PROFILE:-}" != "cpu-bounty" ]] \
        && command -v nvidia-smi >/dev/null 2>&1 \
        && GPU_RAW="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null)" \
        && [[ -n "${GPU_RAW}" ]]; then
        DEFAULT_STOP_REASON="idle_gpu"
        UTIL="$(printf '%s\n' "${GPU_RAW}" | awk '{ if ($1+0 > max) max=$1+0 } END { print max+0 }')"
    else
        DEFAULT_STOP_REASON="idle_cpu"
        UTIL="$(sample_cpu_util)"
    fi

    if [[ "${UTIL}" -ge "${UTIL_THRESHOLD_PCT}" ]] || lease_is_active; then
        IDLE_COUNT=0
    else
        IDLE_COUNT=$((IDLE_COUNT + 1))
        echo "[sml-watchdog] Utilization ${UTIL}% < ${UTIL_THRESHOLD_PCT}%, no active lease (${IDLE_COUNT}/${MAX_IDLE_MINUTES})"
        if [[ "${IDLE_COUNT}" -ge "${MAX_IDLE_MINUTES}" ]]; then
            echo "[sml-watchdog] Idle limit reached. Recording stop reason and shutting down instance."
            INSTANCE_ID="${NEBIUS_INSTANCE_ID:-}"
            PROJECT_ID="${NEBIUS_PROJECT_ID:-}"

            # Resolve the instance id from the Nebius API when .env.runtime is stale.
            if [[ -z "${INSTANCE_ID}" && -n "${PROJECT_ID}" ]] && command -v nebius >/dev/null 2>&1; then
                if ! INSTANCE_ID="$(nebius --profile tenet-sa compute instance list --parent-id "${PROJECT_ID}" --format json 2>/dev/null \
                    | python3 -c 'import json, sys; d = json.load(sys.stdin); items = d.get("items", []) if isinstance(d, dict) else d; print(items[0]["metadata"]["id"] if items else "")')"; then
                    INSTANCE_ID=""
                fi
            fi

            python3 -c 'import os, sys; os.makedirs(sys.argv[1], exist_ok=True)' "${RESULTS_DIR}"
            STOP_REASON="${DEFAULT_STOP_REASON}"
            if any_lease_stalled; then
                STOP_REASON="worker_stalled"
            fi
            write_stop_reason "${STOP_REASON}" "${INSTANCE_ID}"

            # Best-effort final results sync before the VM disappears.
            CTL="${TENET_WORKDIR}/scripts/remote/nebius_ctl.sh"
            if [[ -f "${CTL}" ]]; then
                if ! timeout 45 bash "${CTL}" s3-sync-up; then
                    echo "[sml-watchdog] Warning: final s3-sync-up failed; continuing shutdown." >&2
                fi
            fi

            if [[ -n "${INSTANCE_ID}" ]] && command -v nebius >/dev/null 2>&1; then
                if nebius --profile tenet-sa compute instance stop --id "${INSTANCE_ID}"; then
                    echo "[sml-watchdog] Instance ${INSTANCE_ID} stopped via Nebius API (tenet-sa profile)."
                    exit 0
                fi
                echo "[sml-watchdog] Nebius API stop failed; falling back to local shutdown."
            fi
            if command -v runpodctl >/dev/null 2>&1 && [[ -n "${RUNPOD_POD_ID:-}" ]]; then
                runpodctl stop pod "${RUNPOD_POD_ID}"
            else
                sudo shutdown -h now || poweroff || kill -TERM 1
            fi
            exit 0
        fi
    fi
    sleep "${CHECK_INTERVAL_SEC}"
done
