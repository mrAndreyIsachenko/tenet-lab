#!/usr/bin/env bash
# Lease-based GPU idle watchdog: stops the instance when the GPU is idle AND no
# active pod lease (results/.pod_status.json) protects the VM. Replaces the old
# hardcoded pgrep allowlist, which could never cover new scripts.
# Usage: nohup ./scripts/remote/idle_watchdog.sh 15 5 > watchdog.log 2>&1 &
set -euo pipefail
export PATH="$HOME/.nebius/bin:/home/ubuntu/.nebius/bin:/usr/local/bin:$PATH"

MAX_IDLE_MINUTES="${1:-15}"
UTIL_THRESHOLD_PCT="${2:-5}"
CHECK_INTERVAL_SEC=60
IDLE_COUNT=0
TENET_WORKDIR="${TENET_WORKDIR:-/mnt/nvme/tenet-lab}"
RESULTS_DIR="${RESULTS_DIR:-/mnt/nvme/tenet-lab/results}"
POD_STATUS_FILE="${RESULTS_DIR}/.pod_status.json"
POD_STOP_REASON_FILE="${RESULTS_DIR}/.pod_stop_reason.json"
STALE_LEASE_SEC=120          # lease expires if updated_at older than this
STALL_CEILING_SEC=2700       # 45m without progress also breaks the lease

echo "[sml-watchdog] Monitoring GPU utilization every ${CHECK_INTERVAL_SEC}s (shutdown after ${MAX_IDLE_MINUTES}m < ${UTIL_THRESHOLD_PCT}% and no active lease)."

# Lease is active when a supervisor is provably working the VM:
# - status is a live phase (STARTING/RUNNING/RETRYING/LEASE_GRACE)
# - the status file was refreshed recently (<= STALE_LEASE_SEC)
# - supervisor_pid, when present (>0), is a live process
# - last_progress_at is within the 45m stall ceiling
lease_is_active() {
    [[ -f "${POD_STATUS_FILE}" ]] || return 1
    python3 - "${POD_STATUS_FILE}" "${STALE_LEASE_SEC}" "${STALL_CEILING_SEC}" <<'PY' || return 1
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

path, stale_sec, stall_sec = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
try:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
except (OSError, ValueError):
    sys.exit(1)

if data.get("status") not in {"STARTING", "RUNNING", "RETRYING", "LEASE_GRACE"}:
    sys.exit(1)
now = time.time()
if now - parse_ts(data.get("updated_at")) > stale_sec:
    sys.exit(1)
pid = data.get("supervisor_pid") or 0
if isinstance(pid, int) and pid > 0:
    try:
        os.kill(pid, 0)
    except OSError:
        sys.exit(1)
progress_ts = parse_ts(
    data.get("last_progress_at") or data.get("started_at") or data.get("updated_at")
)
if now - progress_ts >= stall_sec:
    sys.exit(1)
sys.exit(0)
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
        . "${TENET_WORKDIR}/.env.runtime" || true
    fi

    UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | awk '{ if ($1 > max) max=$1 } END { print max+0 }')

    if [[ "${UTIL}" -ge "${UTIL_THRESHOLD_PCT}" ]] || lease_is_active; then
        IDLE_COUNT=0
    else
        IDLE_COUNT=$((IDLE_COUNT + 1))
        echo "[sml-watchdog] GPU utilization ${UTIL}% < ${UTIL_THRESHOLD_PCT}%, no active lease (${IDLE_COUNT}/${MAX_IDLE_MINUTES})"
        if [[ "${IDLE_COUNT}" -ge "${MAX_IDLE_MINUTES}" ]]; then
            echo "[sml-watchdog] Idle limit reached. Recording stop reason and shutting down instance."
            INSTANCE_ID="${NEBIUS_INSTANCE_ID:-}"
            PROJECT_ID="${NEBIUS_PROJECT_ID:-}"

            # Resolve the instance id from the Nebius API when .env.runtime is stale.
            if [[ -z "${INSTANCE_ID}" && -n "${PROJECT_ID}" ]] && command -v nebius >/dev/null 2>&1; then
                INSTANCE_ID="$(nebius --profile tenet-sa compute instance list --parent-id "${PROJECT_ID}" --format json 2>/dev/null \
                    | python3 -c 'import json, sys; d = json.load(sys.stdin); items = d.get("items", []) if isinstance(d, dict) else d; print(items[0]["metadata"]["id"] if items else "")' || true)"
            fi

            mkdir -p "${RESULTS_DIR}"
            STOP_REASON="idle_gpu"
            if [[ -f "${POD_STATUS_FILE}" ]] && python3 -c 'import json,sys,time; from datetime import datetime; d=json.load(open(sys.argv[1])); u=d.get("updated_at") or ""; p=d.get("last_progress_at") or d.get("started_at") or ""; uts=datetime.fromisoformat(u.replace("Z","+00:00")).timestamp() if u else 0; pts=datetime.fromisoformat(p.replace("Z","+00:00")).timestamp() if p else 0; now=time.time(); sys.exit(0 if d.get("status") in {"STARTING","RUNNING","RETRYING"} and now-uts<=float(sys.argv[2]) and pts>0 and now-pts>=float(sys.argv[3]) else 1)' "${POD_STATUS_FILE}" "${STALE_LEASE_SEC}" "${STALL_CEILING_SEC}" 2>/dev/null; then
                STOP_REASON="worker_stalled"
            fi
            write_stop_reason "${STOP_REASON}" "${INSTANCE_ID}"

            # Best-effort final results sync before the VM disappears.
            CTL="${TENET_WORKDIR}/scripts/remote/nebius_ctl.sh"
            if [[ -f "${CTL}" ]]; then
                timeout 45 bash "${CTL}" s3-sync-up || true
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
