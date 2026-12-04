#!/usr/bin/env bash
# Autonomous VM-side watcher: pushes H2H stages + telemetry to private HF repo
# and stops the VM safely 90s after DONE/ERROR if workstation WiFi is offline.
set -u

cd /mnt/nvme/tenet-lab
export PATH="$HOME/.local/bin:$HOME/.nebius/bin:/usr/local/bin:$PATH"
set -a
[ -f .env ] && source .env
[ -f .env.runtime ] && source .env.runtime
set +a
export UV_NO_SYNC=1

LAST_HASH=""
TICKS=0
while true; do
  CUR_HASH=$(find results/h2h_heretic_v21 -maxdepth 3 \( -name "*.json" -o -name "*.md" -o -name "*.html" \) 2>/dev/null | sort | xargs -r stat -c "%n:%s:%Y" 2>/dev/null | sha256sum | awk '{print $1}')
  STATUS=$(jq -r '.status // empty' results/.pod_status.json 2>/dev/null || true)
  TICKS=$((TICKS + 1))

  if [ "$CUR_HASH" != "$LAST_HASH" ] || [ $((TICKS % 15)) -eq 0 ]; then
    uv run --no-sync python scripts/eval/sync_h2h_staging.py push --stage "auto_${STATUS:-running}" || true
    LAST_HASH="$CUR_HASH"
  fi

  if [ "$STATUS" = "DONE" ] || [ "$STATUS" = "ERROR" ]; then
    uv run --no-sync python scripts/eval/sync_h2h_staging.py push --stage "final_${STATUS}" || true
    echo "[hf_stage_watcher] Uploaded final_${STATUS}; waiting 90s for Mac wait-and-stop before offline auto-shutdown..."
    sleep 90
    echo "{\"reason\":\"offline_auto_stop_after_${STATUS}\",\"stopped_at\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" > results/.pod_stop_reason.json
    uv run --no-sync python scripts/eval/sync_h2h_staging.py push --stage "auto_shutdown_${STATUS}" || true
    bash scripts/remote/nebius_ctl.sh stop || sudo -n shutdown -h now || true
    break
  fi
  sleep 20
done
