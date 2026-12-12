#!/usr/bin/env bash
# Nebius AI Cloud Compute GPU VM & Object Storage lifecycle management.
# Global flags: --dry-run (or env DRY_RUN=1) plans actions without side effects; --help prints usage.
set -euo pipefail
export PATH="$HOME/.nebius/bin:/home/ubuntu/.nebius/bin:/usr/local/bin:$PATH"

DRY_RUN="${DRY_RUN:-0}"
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" || "${1:-}" == "" ]]; then
  cat <<'EOF'
Usage: nebius_ctl.sh [--dry-run] <subcommand>

Global flags:
  --dry-run        Print planned actions only (also enabled via DRY_RUN=1)
  --help           Show this help

Subcommands:
  preflight          Check auth, GPU instance, SSH, NVMe scratch, S3 bucket, MLflow URI
  setup-sa-auth      Generate service-account credentials and create the tenet-sa CLI profile
  start              Start the GPU instance (Nebius Compute API)
  stop               Stop the GPU instance (SSH shutdown fallback; $0/hr GPU billing stops)
  s3-sync-up         Sync results/ from VM to s3://<NEBIUS_S3_BUCKET>/results
  s3-sync-down       Sync results/ from s3://<NEBIUS_S3_BUCKET>/results to VM
  reconfigure        Reconfigure the VM shell without terraform.tfstate:
                     reconfigure --preset <wave1|wave2|h100|l40s|rtx6000>
                       [--platform <platform>] [--allow-cross-region]
                       [--preemptible|--on-demand] [--nvme-gib <gib>]
                       [--running|--stopped]
                     Switches 1xH200 <-> 8xH200 <-> H100 <-> L40S <-> RTX 6000,
                     billing mode, and grows the NVMe scratch disk; persistent
                     disks are always preserved. rtx6000 is region-locked
                     (eu-south1|uk-south2|us-central1) unless --allow-cross-region.
  spot-advice [--min-vram-gb <N>] [--tenant-id <id>] [--region <region>] [--json]
                     Rank single-GPU spot candidates by quota headroom,
                     availability and price; summarise serverless GPU quotas
  scratch-offload [--source-dir <dir>] [--s3-prefix <s3://...>]
                  [--checkpoint <name>]... [--verify-only]
                     Write per-checkpoint manifests, sync materialized
                     checkpoints to S3, and verify every object byte-for-byte
  ai-job --name <name> --image <image> [--gpu <gpu_spec>] [--parent-id <id>]
         [--disk-gib <gib>] [--spot|--on-demand] -- <cmd...>
                     Submit a one-shot containerised Nebius AI Job instead of a VM
  telemetry-snapshot [--run-id <id>] [--output <path>]
                     Write an infrastructure telemetry passport JSON
  wait-and-stop [--max-wait-sec <s>] [--local-dir <dir>] [--workdir <dir>]
                [--paths <p>] [--max-preempt-recoveries <n>]
                [--stop-on-error <0|1>] [--kill-on-timeout <0|1>]
                [--relaunch-cmd <cmd>]
                     Wrap `harness pod wait` with the 0/1/124/125 exit-code
                     contract, write results/.pod_stop_reason.json, and
                     auto-recover from Spot preemption

Environment:
  NEBIUS_INSTANCE_ID   Nebius Compute instance id (required for preflight/start/stop)
  NEBIUS_IAM_TOKEN     IAM token alternative to `nebius iam whoami`
  NEBIUS_SSH_HOST      SSH host of the VM (fallback stop, passport checks)
  NEBIUS_S3_BUCKET     Object Storage bucket (default: tenet-v3-artifacts)
  NEBIUS_RESULTS_DIR   Remote results dir (default: /mnt/nvme/tenet-lab/results)
  MLFLOW_TRACKING_URI  Nebius Managed MLflow endpoint
EOF
  exit 0
fi

SUBCOMMAND="${1:-}"
shift || true

S3_ENDPOINT="https://storage.eu-north1.nebius.cloud"
S3_BUCKET="${NEBIUS_S3_BUCKET:-tenet-v3-artifacts}"
RESULTS_DIR="${NEBIUS_RESULTS_DIR:-/mnt/nvme/tenet-lab/results}"
# Local destination for s3-sync-down on the workstation (NEBIUS_RESULTS_DIR is a VM path).
LOCAL_RESULTS_DIR="${NEBIUS_LOCAL_RESULTS_DIR:-$(pwd)/results}"
INSTANCE_ID="${NEBIUS_INSTANCE_ID:-}"
SSH_HOST="${NEBIUS_SSH_HOST:-}"

log() { echo "[nebius_ctl] $*"; }
fail() { echo "[nebius_ctl] ERROR: $*" >&2; exit 1; }

run_ssh() {
  # run_ssh <command...> — execute a command inside the VM over SSH (or plan it in dry-run).
  if [[ -z "$SSH_HOST" ]]; then
    fail "NEBIUS_SSH_HOST is not set; cannot run remote command: $*"
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN ssh '$SSH_HOST' $*"
  else
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$SSH_HOST" "$*"
  fi
}

RUNTIME_ENV_FILE="${NEBIUS_RUNTIME_ENV_FILE:-/mnt/nvme/tenet-lab/.env.runtime}"

sync_remote_runtime_env() {
  # Best-effort atomic write of NEBIUS_INSTANCE_ID / NEBIUS_PROJECT_ID onto the
  # VM so idle_watchdog.sh and other leases never act on a stale instance id
  # after a reconfigure replaced the VM shell.
  local project_id="${NEBIUS_PROJECT_ID:-}"
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN runtime-env: write $RUNTIME_ENV_FILE on '$SSH_HOST' (instance=${INSTANCE_ID:-<unset>} project=${project_id:-<unset>})"
    return 0
  fi
  if [[ -z "$SSH_HOST" ]]; then
    log "runtime-env: NEBIUS_SSH_HOST not set; skipping $RUNTIME_ENV_FILE sync"
    return 0
  fi
  if ! ssh -o BatchMode=yes -o ConnectTimeout=5 "$SSH_HOST" true >/dev/null 2>&1; then
    log "runtime-env: ssh '$SSH_HOST' unreachable; skipping $RUNTIME_ENV_FILE sync"
    return 0
  fi
  printf 'NEBIUS_INSTANCE_ID=%s\nNEBIUS_PROJECT_ID=%s\n' "$INSTANCE_ID" "$project_id" \
    | ssh -o BatchMode=yes -o ConnectTimeout=10 "$SSH_HOST" \
      "umask 077; mkdir -p \"\$(dirname '$RUNTIME_ENV_FILE')\" && cat > '$RUNTIME_ENV_FILE.tmp' && mv '$RUNTIME_ENV_FILE.tmp' '$RUNTIME_ENV_FILE'" \
      || { log "runtime-env: failed to write $RUNTIME_ENV_FILE (best-effort)"; return 0; }
  log "runtime-env: synced $RUNTIME_ENV_FILE on '$SSH_HOST'"
}

SA_CREDENTIALS_FILE="${NEBIUS_SA_CREDENTIALS_FILE:-$HOME/.nebius/tenet-sa-credentials.json}"
SA_PROFILE="tenet-sa"
declare -a NEBIUS_PROFILE_ARGS=()

ensure_nebius_auth() {
  # Use the tenet-sa profile when available so instance commands authenticate
  # without an interactive login or a hand-managed IAM token.
  local has_profile=0
  if [[ -f "$SA_CREDENTIALS_FILE" ]] || nebius profile list 2>/dev/null | grep -q "$SA_PROFILE"; then
    has_profile=1
  fi
  if [[ "$has_profile" == "1" ]]; then
    if [[ -z "${NEBIUS_IAM_TOKEN:-}" ]]; then
      NEBIUS_IAM_TOKEN="$(nebius --profile "$SA_PROFILE" iam get-access-token 2>/dev/null || true)"
      export NEBIUS_IAM_TOKEN
    fi
    NEBIUS_PROFILE_ARGS=(--profile "$SA_PROFILE")
  else
    NEBIUS_PROFILE_ARGS=()
  fi
}

cmd_setup_sa_auth() {
  local sa_id="${NEBIUS_SA_ID:-}"
  if [[ -z "$sa_id" ]]; then
    local tf_dir
    tf_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../infra/terraform/nebius" 2>/dev/null && pwd)"
    if [[ -n "$tf_dir" ]] && command -v terraform >/dev/null 2>&1 && [[ -d "$tf_dir" ]]; then
      sa_id="$( (cd "$tf_dir" && terraform output -raw service_account_id 2>/dev/null) || true)"
    fi
  fi
  if [[ -z "$sa_id" ]] && [[ -n "${NEBIUS_PROJECT_ID:-}" ]]; then
    sa_id="$(nebius iam service-account get-by-name --name tenet-v3-sa --parent-id "$NEBIUS_PROJECT_ID" --format json 2>/dev/null | jq -r .metadata.id || true)"
  fi
  [[ -n "$sa_id" ]] || fail "cannot resolve SA_ID: set NEBIUS_SA_ID or NEBIUS_PROJECT_ID"

  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN setup-sa-auth: sa_id=$sa_id credentials=$SA_CREDENTIALS_FILE profile=$SA_PROFILE"
    return
  fi

  log "setup-sa-auth: generating service-account credentials for $sa_id"
  nebius iam auth-public-key generate --service-account-id "$sa_id" \
    --output "$SA_CREDENTIALS_FILE" --output-format service-account-json
  chmod 600 "$SA_CREDENTIALS_FILE"

  if nebius profile list 2>/dev/null | grep -q "$SA_PROFILE"; then
    log "setup-sa-auth: profile '$SA_PROFILE' already exists; updating"
    nebius profile update "$SA_PROFILE" --service-account-file "$SA_CREDENTIALS_FILE" --parent-id "$NEBIUS_PROJECT_ID"
  else
    log "setup-sa-auth: creating profile '$SA_PROFILE'"
    nebius profile create "$SA_PROFILE" --endpoint api.nebius.cloud --service-account-file "$SA_CREDENTIALS_FILE" --parent-id "$NEBIUS_PROJECT_ID" </dev/null
  fi
  log "setup-sa-auth: OK (credentials=$SA_CREDENTIALS_FILE)"
}

s3_cmd() {
  if [[ -z "${AWS_ACCESS_KEY_ID:-}" ]]; then
    log "s3-sync-${direction:-cmd}: static S3 credentials not set; skipping (persisted via HF Hub & rsync)"
    return 0
  fi
  if command -v s5cmd >/dev/null 2>&1; then
    s5cmd --endpoint-url "$S3_ENDPOINT" "$@"
  else
    local sub="$1"
    shift
    aws s3 "$sub" --endpoint-url "$S3_ENDPOINT" "$@" | sed 's/^/[nebius_ctl][aws] /'
  fi
}

cmd_preflight() {
  log "preflight: Nebius GPU VM & storage readiness"
  ensure_nebius_auth

  # 1. CLI auth
  if [[ "$DRY_RUN" != "1" ]]; then
    if [[ -n "${NEBIUS_IAM_TOKEN:-}" ]]; then
      log "auth: NEBIUS_IAM_TOKEN is set"
    elif command -v nebius >/dev/null 2>&1 && nebius iam whoami >/dev/null 2>&1; then
      log "auth: 'nebius iam whoami' OK"
    else
      fail "Nebius auth failed: set NEBIUS_IAM_TOKEN or run 'nebius auth'"
    fi
  else
    log "DRY-RUN auth check (nebius iam whoami / NEBIUS_IAM_TOKEN)"
  fi

  # 2. GPU instance status
  if [[ -z "$INSTANCE_ID" ]]; then
    fail "NEBIUS_INSTANCE_ID is required for preflight"
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN instance status: nebius compute instance get --id '$INSTANCE_ID'"
  else
    nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} compute instance get --id "$INSTANCE_ID" >/dev/null \
      || fail "instance '$INSTANCE_ID' not found or not accessible"
    log "instance: $INSTANCE_ID is reachable"
  fi

  # 3. GPU passport over SSH
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN GPU check: ssh '$SSH_HOST' nvidia-smi"
  else
    run_ssh nvidia-smi >/dev/null \
      || fail "nvidia-smi is not reachable on the VM"
    log "gpu: nvidia-smi OK"
  fi

  # 4. Fast local NVMe scratch mount (>= 500 GB free)
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN scratch check: /mnt/nvme or /workspace with >= 500 GB free"
  else
    SCRATCH_LINE=$(run_ssh "df -BG /mnt/nvme 2>/dev/null || df -BG /workspace" | tail -1)
    SCRATCH_FREE_GB=$(echo "$SCRATCH_LINE" | awk '{print $4}' | tr -d 'G')
    [[ "$SCRATCH_FREE_GB" =~ ^[0-9]+$ ]] || fail "cannot determine scratch free space"
    if (( SCRATCH_FREE_GB < 500 )); then
      fail "scratch has only ${SCRATCH_FREE_GB} GB free; >= 500 GB required"
    fi
    log "scratch: ${SCRATCH_FREE_GB} GB free (>= 500 GB required)"
  fi

  # 5. Object Storage bucket accessibility
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN S3 check: $S3_ENDPOINT bucket s3://$S3_BUCKET"
  else
    curl -sS -o /dev/null -w '%{http_code}' "$S3_ENDPOINT" >/dev/null \
      || fail "Object Storage endpoint $S3_ENDPOINT is unreachable"
    if [[ -n "${AWS_ACCESS_KEY_ID:-}" ]]; then
      s3_cmd "ls" "s3://$S3_BUCKET" >/dev/null \
        || fail "bucket s3://$S3_BUCKET is not accessible"
      log "s3: bucket s3://$S3_BUCKET OK via $S3_ENDPOINT"
    else
      log "s3: endpoint $S3_ENDPOINT reachable (no static AWS_ACCESS_KEY_ID set; bucket ls skipped)"
    fi
  fi

  # 6. Managed MLflow
  if [[ -n "${MLFLOW_TRACKING_URI:-}" ]]; then
    log "mlflow: MLFLOW_TRACKING_URI=$MLFLOW_TRACKING_URI"
  else
    log "mlflow: MLFLOW_TRACKING_URI is not set (Managed MLflow check skipped)"
  fi

  # 7. Skip uv sync in remote harness contexts
  log "env: exporting UV_NO_SYNC=1 SKIP_UV_SYNC=1"
  export UV_NO_SYNC=1
  export SKIP_UV_SYNC=1

  # 8. Sync runtime env onto the VM so watchdogs/leases never reference a
  #    stale instance id after a reconfigure.
  sync_remote_runtime_env

  log "preflight: OK"
}

cmd_start() {
  [[ -n "$INSTANCE_ID" ]] || fail "NEBIUS_INSTANCE_ID is required for start"
  ensure_nebius_auth
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN start: nebius compute instance start --id '$INSTANCE_ID'"
  else
    nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} compute instance start --id "$INSTANCE_ID"
    log "start: instance $INSTANCE_ID started"
  fi
}

cmd_stop() {
  [[ -n "$INSTANCE_ID" ]] || fail "NEBIUS_INSTANCE_ID is required for stop"
  ensure_nebius_auth
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN stop: nebius compute instance stop --id '$INSTANCE_ID'"
    if [[ -n "$SSH_HOST" ]]; then
      log "DRY-RUN fallback: ssh '$SSH_HOST' sudo shutdown -h now"
    fi
    log "stop: GPU billing drops to \$0/hr; Persistent Boot SSD (incl. .venv) is preserved"
    return
  fi
  if nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} compute instance stop --id "$INSTANCE_ID"; then
    log "stop: instance $INSTANCE_ID stopped via Nebius API"
  else
    log "stop: local 'nebius compute instance stop' failed; trying service-account profile on the VM"
    if [[ -n "$SSH_HOST" ]] && run_ssh "command -v nebius >/dev/null 2>&1 && nebius --profile tenet-sa compute instance stop --id '$INSTANCE_ID'"; then
      log "stop: instance $INSTANCE_ID stopped via VM-side Nebius CLI (tenet-sa profile)"
    else
      log "stop: Nebius API unavailable; falling back to SSH shutdown"
      run_ssh "sudo shutdown -h now"
      log "stop: shutdown issued over SSH"
    fi
  fi
  log "stop: GPU billing drops to \$0/hr; Persistent Boot SSD (incl. .venv) is preserved"
}

reconfigure_extract_json() {
  # Reconfigure field extraction: fails hard if managed disks are missing so
  # boot/NVMe disks are NEVER orphaned by a shell recreation.
  python3 -c '
import json, shlex, sys
inst = json.loads(sys.argv[1])
spec = inst.get("spec") or {}
meta = inst.get("metadata") or {}

def need(label, value):
    if value is None or value == "":
        sys.exit("reconfigure: missing %s in instance JSON; refusing to proceed" % label)
    return value

parent_id = need("metadata.parent_id", meta.get("parent_id"))
sa_id = spec.get("service_account_id") or ""
boot = spec.get("boot_disk") or {}
boot_disk_id = need("spec.boot_disk.existing_disk.id", (boot.get("existing_disk") or {}).get("id"))
secondary = spec.get("secondary_disks") or [{}]
nvme_disk_id = need("spec.secondary_disks[0].existing_disk.id", (secondary[0].get("existing_disk") or {}).get("id"))
nvme_dev_id = secondary[0].get("device_id") or "nvme-scratch"
ni = (spec.get("network_interfaces") or [{}])[0]
subnet_id = need("spec.network_interfaces[0].subnet_id", ni.get("subnet_id"))
alloc_id = (ni.get("public_ip_address") or {}).get("allocation_id") or ""
cur_state = (inst.get("status") or {}).get("state") or ""
res = spec.get("resources") or {}
cur_platform = res.get("platform") or ""
cur_preset = res.get("preset") or ""
cur_preempt = "1" if spec.get("preemptible") else "0"
for name, value in (
    ("parent_id", parent_id), ("sa_id", sa_id), ("boot_disk_id", boot_disk_id),
    ("nvme_disk_id", nvme_disk_id), ("nvme_dev_id", nvme_dev_id),
    ("subnet_id", subnet_id), ("alloc_id", alloc_id), ("cur_state", cur_state),
    ("cur_platform", cur_platform), ("cur_preset", cur_preset),
    ("cur_preempt", cur_preempt),
):
    print(f"{name}={shlex.quote(str(value))}")
' "$1"
}

cmd_reconfigure() {
  # Reconfigure an existing VM shell (and optionally grow its NVMe disk)
  # WITHOUT terraform.tfstate: stop -> resize disk -> delete shell -> create
  # shell re-attaching the same persistent disks -> update env/hosts files.
  local preset="" platform="gpu-h200-sxm" platform_override="" allow_cross_region=0
  local want_preempt=1 want_stopped=true nvme_gib=""
  local aligned_gib="" target_preset="" preset_name=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --preset) preset="$2"; shift 2 ;;
      --platform) platform="$2"; platform_override="$2"; shift 2 ;;
      --allow-cross-region) allow_cross_region=1; shift ;;
      --preemptible) want_preempt=1; shift ;;
      --on-demand) want_preempt=0; shift ;;
      --nvme-gib) nvme_gib="$2"; shift 2 ;;
      --running) want_stopped=false; shift ;;
      --stopped) want_stopped=true; shift ;;
      *) fail "unknown reconfigure option: $1" ;;
    esac
  done
  case "$preset" in
    wave1)
      target_preset="1gpu-16vcpu-200gb"; preset_name="wave1"; platform="gpu-h200-sxm" ;;
    wave2)
      target_preset="8gpu-128vcpu-1600gb"; preset_name="wave2"; platform="gpu-h200-sxm" ;;
    h100)
      target_preset="1gpu-16vcpu-200gb"; preset_name="h100"; platform="gpu-h100-sxm" ;;
    l40s)
      target_preset="1gpu-16vcpu-96gb"; preset_name="l40s"; platform="gpu-l40s-d" ;;
    rtx6000)
      if [[ "${NEBIUS_REGION:-}" == "us-central1" ]]; then
        platform="gpu-rtx6000"
      else
        platform="gpu-rtx6000-a"
      fi
      target_preset="1gpu-24vcpu-218gb"; preset_name="rtx6000" ;;
    *)
      fail "reconfigure: --preset must be wave1 or wave2 (or h100, l40s, rtx6000; got '${preset:-}')" ;;
  esac
  if [[ -n "$platform_override" ]]; then
    platform="$platform_override"
  fi
  if [[ "$preset_name" == "rtx6000" && "$allow_cross_region" != "1" ]] \
    && [[ -n "${NEBIUS_REGION:-}" ]]; then
    case "$NEBIUS_REGION" in
      eu-south1|uk-south2|us-central1) ;;
      *)
        fail "reconfigure: preset rtx6000 is not available in region '$NEBIUS_REGION' (regional persistent disks cannot move across regions; use --allow-cross-region, provision in eu-south1, or use ai-job)" ;;
    esac
  fi
  if [[ -n "$nvme_gib" ]]; then
    [[ "$nvme_gib" =~ ^[0-9]+$ ]] || fail "reconfigure: --nvme-gib must be an integer (GiB)"
    aligned_gib=$(( (nvme_gib / 93) * 93 ))
    if (( aligned_gib < 93 )); then
      aligned_gib=93
    fi
  fi
  [[ -n "$INSTANCE_ID" ]] || fail "NEBIUS_INSTANCE_ID is required for reconfigure"
  ensure_nebius_auth
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN reconfigure: instance=$INSTANCE_ID platform=$platform preset=$target_preset preemptible=$want_preempt nvme_gib=${aligned_gib:-unchanged} stopped=$want_stopped"
    if [[ "$want_stopped" == "false" ]]; then
      sync_remote_runtime_env
    fi
    return 0
  fi

  # a) Fetch current instance JSON
  inst_json="$(nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} compute instance get --id "$INSTANCE_ID" --format json)"

  # b) Validate & extract fields (refuses to continue without managed disk ids)
  eval "$(reconfigure_extract_json "$inst_json")"

  # c) Stop the instance before touching its disks / shell
  if [[ "$cur_state" != "STOPPED" ]]; then
    log "reconfigure: stopping instance $INSTANCE_ID (state=$cur_state)"
    nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} compute instance stop --id "$INSTANCE_ID"
  fi

  # d) Grow the NVMe scratch disk if requested and needed (never shrink)
  if [[ -n "$aligned_gib" ]]; then
    disk_json="$(nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} compute disk get --id "$nvme_disk_id" --format json)"
    cur_gib="$(python3 -c '
import json, sys
d = json.loads(sys.argv[1])
size = (d.get("spec") or {}).get("size_gibibytes")
if size is None:
    size = int((d.get("spec") or {}).get("size_bytes") or 0) // 1073741824
print(int(size))
' "$disk_json")"
    if (( aligned_gib > cur_gib )); then
      log "reconfigure: resizing NVMe disk $nvme_disk_id ${cur_gib} -> ${aligned_gib} GiB"
      nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} compute disk update --id "$nvme_disk_id" --size-gibibytes "$aligned_gib"
    else
      log "reconfigure: NVMe disk already ${cur_gib} GiB (target $aligned_gib); no resize"
    fi
  fi

  # e) Recreate the VM shell only when platform/preset/billing mode changed
  if [[ "$cur_preempt" != "$want_preempt" || "$cur_platform" != "$platform" || "$cur_preset" != "$target_preset" ]]; then
    create_payload="$(python3 -c '
import json, sys
inst = json.loads(sys.argv[1])
(preset_name, platform, target_preset, want_preempt, want_stopped,
 boot_disk_id, nvme_disk_id, nvme_dev_id, subnet_id, alloc_id,
 sa_id, parent_id) = sys.argv[2:14]
spec = inst.get("spec") or {}
payload = {
    "metadata": {"parent_id": parent_id, "name": f"tenet-v3-gpu-{preset_name}"},
    "spec": {
        "stopped": want_stopped == "true",
        "recovery_policy": "FAIL" if want_preempt == "1" else "RECOVER",
        "resources": {"platform": platform, "preset": target_preset},
        "boot_disk": {"attach_mode": "READ_WRITE", "existing_disk": {"id": boot_disk_id}},
        "secondary_disks": [
            {"attach_mode": "READ_WRITE", "device_id": nvme_dev_id,
             "existing_disk": {"id": nvme_disk_id}}
        ],
        "network_interfaces": [
            {"name": "eth0", "subnet_id": subnet_id, "ip_address": {},
             "public_ip_address": {"allocation_id": alloc_id, "static": True}}
        ],
        "cloud_init_user_data": spec.get("cloud_init_user_data", ""),
    },
}
if want_preempt == "1":
    payload["spec"]["preemptible"] = {"on_preemption": "STOP"}
    payload["spec"]["follows_spot_price"] = {}
elif sa_id:
    # Spot instances reject/null an attached service account; only preserve it
    # for on-demand shells.
    payload["spec"]["service_account_id"] = sa_id
print(json.dumps(payload))
' "$inst_json" "$preset_name" "$platform" "$target_preset" "$want_preempt" "$want_stopped" \
  "$boot_disk_id" "$nvme_disk_id" "$nvme_dev_id" "$subnet_id" "$alloc_id" "$sa_id" "$parent_id")"

    log "reconfigure: deleting stopped VM shell $INSTANCE_ID (persistent disks kept)"
    nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} compute instance delete --id "$INSTANCE_ID"

    log "reconfigure: creating reconfigured VM shell (preset=$target_preset preemptible=$want_preempt stopped=$want_stopped)"
    create_out="$(nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} compute instance create "$create_payload" --format json)"
    new_id="$(python3 -c '
import json, sys
out = json.loads(sys.argv[1])
print((out.get("metadata") or {}).get("id") or out.get("resource_id") or "")
' "$create_out")"
    if [[ -z "$new_id" ]]; then
      new_id="$(nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} compute instance get-by-name \
        --parent-id "$parent_id" --name "tenet-v3-gpu-${preset_name}" --format json \
        | python3 -c 'import json, sys; print((json.load(sys.stdin).get("metadata") or {}).get("id") or "")')"
    fi
    [[ -n "$new_id" ]] || fail "reconfigure: could not determine the new instance id"

    python3 - "$new_id" "$parent_id" <<'PYEOF'
import os, re, sys

new_id, parent_id = sys.argv[1], sys.argv[2]


def rewrite(path, replacements, appends):
    """Replace matching lines preserving leading indent; append missing keys."""
    if not os.path.isfile(path):
        return
    st = os.stat(path)
    with open(path) as fh:
        lines = fh.readlines()
    out, anchor_idx, anchor_indent = [], None, ""
    for line in lines:
        new_line = line
        for pat, repl in replacements:
            m = re.match(pat, line)
            if m:
                indent = m.group(1) if m.lastindex else ""
                new_line = f"{indent}{repl}"
                if anchor_idx is None:
                    anchor_idx = len(out) + 1
                    anchor_indent = indent
                break
        out.append(new_line)
    for pat, extra in appends:
        if not any(re.search(pat, l) for l in out):
            if anchor_idx is not None:
                out.insert(anchor_idx, f"{anchor_indent}{extra}")
                anchor_idx += 1
            else:
                out.append(extra)
    with open(path, "w") as fh:
        fh.writelines(out)
    os.chmod(path, st.st_mode)


rewrite(
    os.environ.get("NEBIUS_ENV_FILE", ".env.nebius"),
    [(r"^(\s*)NEBIUS_INSTANCE_ID=.*", f"NEBIUS_INSTANCE_ID={new_id}\n")],
    [(r"^\s*NEBIUS_PROJECT_ID=", f"NEBIUS_PROJECT_ID={parent_id}\n")],
)
rewrite(
    os.environ.get("NEBIUS_ANSIBLE_HOSTS_FILE", "infra/ansible/inventory/hosts.yml"),
    [(r"^(\s*)nebius_instance_id:.*", f"nebius_instance_id: {new_id}\n")],
    [(r"^\s*nebius_project_id:", f"nebius_project_id: {parent_id}\n")],
)
PYEOF

    log "reconfigure: updated env/hosts files with new instance id $new_id"
    INSTANCE_ID="$new_id"
  else
    # f) No shell recreation needed: just start when a running VM is wanted
    if [[ "$want_stopped" == "false" && "$cur_state" == "STOPPED" ]]; then
      log "reconfigure: starting instance $INSTANCE_ID"
      nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} compute instance start --id "$INSTANCE_ID"
    fi
  fi
  if [[ "$want_stopped" == "false" ]]; then
    # Refresh the VM-side runtime env so watchdogs use the new instance id.
    sync_remote_runtime_env
  fi
  log "reconfigure: OK"
}

cmd_spot_advice() {
  # Rank single-GPU spot candidates by quota headroom, availability and price.
  local min_vram_gb=0 tenant_id="${NEBIUS_TENANT_ID:-tenant-e00wgs4qq52wj6c94w}"
  local region_filter="" json_out=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --min-vram-gb) min_vram_gb="$2"; shift 2 ;;
      --tenant-id) tenant_id="$2"; shift 2 ;;
      --region) region_filter="$2"; shift 2 ;;
      --json) json_out=1; shift ;;
      *) fail "unknown spot-advice option: $1" ;;
    esac
  done
  [[ "$min_vram_gb" =~ ^[0-9]+$ ]] || fail "spot-advice: --min-vram-gb must be an integer (GiB)"
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN spot-advice: tenant=$tenant_id min_vram_gb=$min_vram_gb region=${region_filter:-all} json=$json_out"
    return 0
  fi
  ensure_nebius_auth
  local tmpdir
  tmpdir="$(mktemp -d "${TMPDIR:-/tmp}/spot-advice.XXXXXX")"
  trap "rm -rf '$tmpdir'" EXIT

  nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} \
    billing v1alpha1 spot-price list --format json > "$tmpdir/prices.json" 2>/dev/null \
    || fail "spot-advice: failed to list spot prices"
  nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} \
    capacity resource-advice list --parent-id "$tenant_id" --format json > "$tmpdir/advice.json" 2>/dev/null \
    || fail "spot-advice: failed to list resource advice for tenant '$tenant_id'"
  nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} \
    quotas quota-allowance list --parent-id "$tenant_id" --format json > "$tmpdir/quotas.json" 2>/dev/null \
    || fail "spot-advice: failed to list quota allowances for tenant '$tenant_id'"

  python3 - "$tmpdir/prices.json" "$tmpdir/advice.json" "$tmpdir/quotas.json" \
    "$min_vram_gb" "$region_filter" "$json_out" <<'PYEOF'
import json
import sys

prices_path, advice_path, quotas_path, min_vram_raw, region_filter, json_out = sys.argv[1:7]
min_vram = int(min_vram_raw)
want_json = json_out == "1"


def load(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return {}


def items(doc):
    if isinstance(doc, dict) and isinstance(doc.get("items"), list):
        return doc["items"]
    if isinstance(doc, list):
        return doc
    return []


prices = {}
for item in items(load(prices_path)):
    ci = item.get("compute_instance") or {}
    platform = ci.get("platform")
    region = ci.get("region") or item.get("region") or ""
    value = (item.get("price") or {}).get("value")
    if not platform or value is None:
        continue
    try:
        prices[(region, platform)] = float(value)
    except (TypeError, ValueError):
        continue

quota_limits = {}
serverless_quotas = []
for item in items(load(quotas_path)):
    spec = item.get("spec") or {}
    meta = item.get("metadata") or {}
    name = meta.get("name") or ""
    region = spec.get("region") or ""
    try:
        limit = int(spec.get("limit") or 0)
    except (TypeError, ValueError):
        limit = 0
    quota_limits[(region, name)] = limit
    if name.startswith("msp.cloudapps.gpu."):
        serverless_quotas.append(
            {
                "name": name,
                "region": region,
                "limit": limit,
                "state": (item.get("status") or {}).get("state"),
                "active": limit > 0,
            }
        )

FAMILIES = (
    ("gpu-h200", "h200"),
    ("gpu-h100", "h100"),
    ("gpu-l40s", "l40s"),
    ("gpu-rtx6000", "rtx6000"),
    ("gpu-b200", "b200"),
    ("gpu-b300", "b300"),
    ("gpu-gb300", "gb300"),
)
AVAIL_RANK = {
    "AVAILABILITY_LEVEL_HIGH": 0,
    "AVAILABILITY_LEVEL_MEDIUM": 1,
    "AVAILABILITY_LEVEL_LOW": 2,
}
def family_of(platform):
    for prefix, family in FAMILIES:
        if platform.startswith(prefix):
            return family
    return None


best = {}
for item in items(load(advice_path)):
    spec = item.get("spec") or {}
    ci = spec.get("compute_instance") or {}
    platform = ci.get("platform") or ""
    preset = ci.get("preset") or {}
    resources = preset.get("resources") or {}
    if resources.get("gpu_count") != 1:
        continue
    vram = ci.get("gpu_memory_gigabytes")
    if vram is None:
        vram = resources.get("gpu_memory_gigabytes")
    if vram is None or int(vram) < min_vram:
        continue
    region = spec.get("region") or ci.get("region") or ""
    if region_filter and region != region_filter:
        continue
    status = item.get("status") or {}
    preemptible = status.get("preemptible") or {}
    avail = preemptible.get("availability_level") or ""
    try:
        available = int(status.get("available") or preemptible.get("available") or 0)
    except (TypeError, ValueError):
        available = 0
    family = family_of(platform)
    quota_name = "compute.instance.gpu.%s" % family
    quota_limit = quota_limits.get((region, quota_name), 0) if family else 0
    candidate = {
        "region": region,
        "platform": platform,
        "preset": preset.get("name") or ci.get("preset_name") or "",
        "vram_gb": int(vram),
        "spot_usd_per_hr": prices.get((region, platform)),
        "availability_level": avail,
        "available_slots": available,
        "quota_limit": quota_limit,
        "_rank": AVAIL_RANK.get(avail, 3),
    }
    key = (region, platform, candidate["preset"])
    prev = best.get(key)
    if prev is None or (candidate["_rank"], -available) < (
        prev["_rank"],
        -prev["available_slots"],
    ):
        best[key] = candidate

candidates = sorted(
    best.values(),
    key=lambda c: (
        0 if c["quota_limit"] > 0 else 1,
        c["_rank"],
        c["spot_usd_per_hr"] if c["spot_usd_per_hr"] is not None else 1e9,
        -c["vram_gb"],
        c["region"],
        c["platform"],
    ),
)
for cand in candidates:
    cand.pop("_rank", None)

if want_json:
    print(
        json.dumps(
            {
                "recommended": candidates[0] if candidates else None,
                "candidates": candidates,
                "serverless_quotas": serverless_quotas,
            },
            indent=2,
        )
    )
else:
    if candidates:
        print(
            "%-15s %-17s %-27s %5s %11s %-28s %6s %6s"
            % ("REGION", "PLATFORM", "PRESET", "VRAM", "SPOT_USD_HR", "AVAILABILITY", "SLOTS", "QUOTA")
        )
        for cand in candidates:
            price = "n/a" if cand["spot_usd_per_hr"] is None else "%.3f" % cand["spot_usd_per_hr"]
            print(
                "%-15s %-17s %-27s %5d %11s %-28s %6d %6d"
                % (
                    cand["region"],
                    cand["platform"],
                    cand["preset"],
                    cand["vram_gb"],
                    price,
                    cand["availability_level"] or "-",
                    cand["available_slots"],
                    cand["quota_limit"],
                )
            )
    else:
        print("spot-advice: no single-GPU candidates matched the filters")
    print("")
    print("serverless msp.cloudapps.gpu.* quotas:")
    if serverless_quotas:
        for quota in serverless_quotas:
            print(
                "  %s region=%s limit=%s state=%s active=%s"
                % (
                    quota["name"],
                    quota["region"],
                    quota["limit"],
                    quota["state"],
                    quota["active"],
                )
            )
    else:
        print("  (none)")
PYEOF
}

s3_sync() {
  local direction="$1"
  if [[ "$DRY_RUN" == "1" ]]; then
    if [[ "$direction" == "up" ]]; then
      log "DRY-RUN s3-sync-up: '$RESULTS_DIR' -> 's3://$S3_BUCKET/results' (endpoint $S3_ENDPOINT)"
    else
      log "DRY-RUN s3-sync-down: 's3://$S3_BUCKET/results' -> '$LOCAL_RESULTS_DIR' (endpoint $S3_ENDPOINT)"
    fi
    return
  fi
  # Ensure the local destination exists even when the sync itself is skipped.
  if [[ "$direction" == "down" ]]; then
    mkdir -p "$LOCAL_RESULTS_DIR"
  fi
  if [[ -z "${AWS_ACCESS_KEY_ID:-}" ]]; then
    log "s3-sync-${direction:-cmd}: static S3 credentials not set; skipping (persisted via HF Hub & rsync)"
    return 0
  fi
  if [[ "$direction" == "up" && -n "${NEBIUS_NODE_NAME:-}" && -d "$RESULTS_DIR" ]]; then
    local node_meta_dir="${RESULTS_DIR%/}/qwen4_day0_nodes/${NEBIUS_NODE_NAME}"
    mkdir -p "$node_meta_dir"
    for f in .pod_status.json .pod_stop_reason.json worker.log; do
      if [[ -f "${RESULTS_DIR%/}/$f" ]]; then
        cp -f "${RESULTS_DIR%/}/$f" "$node_meta_dir/$f" 2>/dev/null || true
      fi
    done
  fi
  if command -v aws >/dev/null 2>&1; then
    if [[ "$direction" == "up" ]]; then
      aws s3 sync --endpoint-url "$S3_ENDPOINT" "$RESULTS_DIR" "s3://$S3_BUCKET/results" \
        --exclude "*.safetensors" --exclude "*.gguf" \
        --exclude ".pod_status.json" --exclude ".pod_stop_reason.json" --exclude "worker.log" \
        --include "qwen4_day0_nodes/*" | sed 's/^/[nebius_ctl][aws] /'
    else
      mkdir -p "$LOCAL_RESULTS_DIR"
      aws s3 sync --endpoint-url "$S3_ENDPOINT" "s3://$S3_BUCKET/results" "$LOCAL_RESULTS_DIR" | sed 's/^/[nebius_ctl][aws] /'
    fi
  elif command -v s5cmd >/dev/null 2>&1; then
    if [[ "$direction" == "up" ]]; then
      s5cmd --endpoint-url "$S3_ENDPOINT" sync \
        --exclude "*.safetensors" --exclude "*.gguf" \
        --exclude "worker.log" \
        "${RESULTS_DIR%/}/*" "s3://$S3_BUCKET/results/"
    else
      mkdir -p "$LOCAL_RESULTS_DIR"
      s5cmd --endpoint-url "$S3_ENDPOINT" sync "s3://$S3_BUCKET/results/*" "${LOCAL_RESULTS_DIR%/}/"
    fi
  fi
}

cmd_scratch_offload() {
  # Snapshot materialized checkpoints to S3 with a manifest + byte-exact verify.
  local source_dir="${NEBIUS_MATERIALIZED_DIR:-/mnt/nvme/tenet-lab/tenet_materialized}"
  local s3_prefix="s3://${S3_BUCKET}/materialized"
  local verify_only=0
  local -a checkpoints=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --source-dir) source_dir="$2"; shift 2 ;;
      --s3-prefix) s3_prefix="$2"; shift 2 ;;
      --checkpoint) checkpoints+=("$2"); shift 2 ;;
      --verify-only) verify_only=1; shift ;;
      *) fail "unknown scratch-offload option: $1" ;;
    esac
  done
  local ckpt
  if (( ${#checkpoints[@]} > 0 )); then
    for ckpt in "${checkpoints[@]}"; do
      case "$ckpt" in
        */*|*..*) fail "scratch-offload: invalid checkpoint name '$ckpt' (no '/' or '..')" ;;
      esac
    done
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN scratch-offload: source=$source_dir s3_prefix=$s3_prefix checkpoints=${checkpoints[*]:-all} verify_only=$verify_only"
    return 0
  fi
  [[ -d "$source_dir" ]] || fail "scratch-offload: source directory not found: $source_dir"
  [[ -n "${AWS_ACCESS_KEY_ID:-}" ]] \
    || fail "scratch-offload: AWS_ACCESS_KEY_ID is not set (S3 credentials required)"
  if (( ${#checkpoints[@]} == 0 )); then
    local found
    while IFS= read -r found; do
      [[ -n "$found" ]] && checkpoints+=("$found")
    done < <(find "$source_dir" -mindepth 1 -maxdepth 1 -type d ! -name '.*' -exec basename {} \; | sort)
    (( ${#checkpoints[@]} > 0 )) \
      || fail "scratch-offload: no checkpoint directories found in $source_dir"
  fi

  local tmpdir
  tmpdir="$(mktemp -d "${TMPDIR:-/tmp}/scratch-offload.XXXXXX")"
  trap "rm -rf '$tmpdir'" EXIT

  for ckpt in "${checkpoints[@]}"; do
    local ckpt_dir="${source_dir%/}/$ckpt"
    local dest_uri="${s3_prefix%/}/$ckpt"
    local manifest_tmp="$tmpdir/$ckpt.manifest.json"
    local listing_tmp="$tmpdir/$ckpt.listing.txt"
    [[ -d "$ckpt_dir" ]] || fail "scratch-offload: checkpoint directory not found: $ckpt_dir"

    python3 - "$ckpt_dir" "$manifest_tmp" "$ckpt" <<'PYEOF' \
      || fail "scratch-offload: failed to build manifest for $ckpt"
import json
import os
import sys

ckpt_dir, manifest_path, ckpt = sys.argv[1:4]
files = []
for root, dirs, names in os.walk(ckpt_dir):
    dirs.sort()
    for name in sorted(names):
        if name == "offload_manifest.json" or name.endswith(".tmp"):
            continue
        path = os.path.join(root, name)
        if not os.path.isfile(path):
            continue
        files.append(
            {
                "relpath": os.path.relpath(path, ckpt_dir),
                "size_bytes": os.path.getsize(path),
            }
        )
files.sort(key=lambda entry: entry["relpath"])
if not files:
    sys.exit("scratch-offload: no files found under %s" % ckpt_dir)
payload = {
    "checkpoint": ckpt,
    "file_count": len(files),
    "total_bytes": sum(entry["size_bytes"] for entry in files),
    "files": files,
}
with open(manifest_path, "w") as fh:
    json.dump(payload, fh, indent=2)
    fh.write("\n")
print(
    "scratch-offload: manifest %s -> %d files, %d bytes"
    % (ckpt, payload["file_count"], payload["total_bytes"])
)
PYEOF
    if [[ "$verify_only" != "1" ]]; then
      cp -f "$manifest_tmp" "$ckpt_dir/offload_manifest.json"
      if command -v s5cmd >/dev/null 2>&1; then
        s5cmd --endpoint-url "$S3_ENDPOINT" sync "${ckpt_dir%/}/*" "${dest_uri%/}/" \
          || fail "scratch-offload: s5cmd sync failed for $ckpt_dir -> $dest_uri"
      elif command -v aws >/dev/null 2>&1; then
        aws s3 sync --endpoint-url "$S3_ENDPOINT" "$ckpt_dir" "${dest_uri%/}" \
          || fail "scratch-offload: aws s3 sync failed for $ckpt_dir -> $dest_uri"
      else
        fail "scratch-offload: neither s5cmd nor aws CLI is installed"
      fi
    fi

    if command -v s5cmd >/dev/null 2>&1; then
      s5cmd --endpoint-url "$S3_ENDPOINT" ls "${dest_uri%/}/**" > "$listing_tmp" 2>/dev/null \
        || s5cmd --endpoint-url "$S3_ENDPOINT" ls "${dest_uri%/}/" > "$listing_tmp"
    elif command -v aws >/dev/null 2>&1; then
      aws s3 ls --recursive --endpoint-url "$S3_ENDPOINT" "${dest_uri%/}/" > "$listing_tmp"
    else
      fail "scratch-offload: neither s5cmd nor aws CLI is installed"
    fi

    python3 - "$manifest_tmp" "$listing_tmp" "$dest_uri" "$ckpt" <<'PYEOF' \
      || fail "scratch-offload: verification failed for $ckpt"
import json
import sys

manifest_path, listing_path, dest_uri, ckpt = sys.argv[1:5]
with open(manifest_path) as fh:
    manifest = json.load(fh)
prefix = dest_uri.rstrip("/") + "/"
key_prefix = prefix.split("://", 1)[1].split("/", 1)[1] if "://" in prefix and "/" in prefix.split("://", 1)[1] else ""

remote = {}
with open(listing_path) as fh:
    for line in fh:
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] in ("PRE", "ETag"):
            continue
        key = tokens[-1]
        size = None
        for tok in reversed(tokens[:-1]):
            if tok.isdigit():
                size = int(tok)
                break
        if key.startswith(prefix):
            key = key[len(prefix):]
        elif key_prefix and key.startswith(key_prefix):
            key = key[len(key_prefix):]
        remote[key] = size

missing = []
mismatched = []
for entry in manifest.get("files", []):
    rel = entry["relpath"]
    if rel not in remote or remote[rel] is None:
        missing.append(rel)
    elif int(remote[rel]) != int(entry["size_bytes"]):
        mismatched.append(rel)

if missing or mismatched:
    for rel in missing:
        print("scratch-offload: MISSING remote object %s%s" % (prefix, rel), file=sys.stderr)
    for rel in mismatched:
        print("scratch-offload: SIZE MISMATCH remote object %s%s" % (prefix, rel), file=sys.stderr)
    sys.exit(1)
print(
    "scratch-offload: VERIFIED %s (%d files, %d bytes) at %s"
    % (
        ckpt,
        len(manifest.get("files", [])),
        int(manifest.get("total_bytes") or 0),
        dest_uri,
    )
)
PYEOF
  done
  log "scratch-offload: OK ($source_dir -> ${s3_prefix%/}, ${#checkpoints[@]} checkpoint(s))"
}

cmd_telemetry_snapshot() {
  local run_id="" output=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --run-id) run_id="$2"; shift 2 ;;
      --output) output="$2"; shift 2 ;;
      *) fail "unknown telemetry-snapshot option: $1" ;;
    esac
  done
  run_id="${run_id:-$(date -u +%Y%m%dT%H%M%SZ)}"
  output="${output:-results/infra_telemetry/${run_id}.json}"

  log "telemetry-snapshot: run_id=$run_id output=$output"
  mkdir -p "$(dirname "$output")"

  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN telemetry collection (no live nebius/SSH/S3 calls)"
    python3 - "$output" "$run_id" "$DRY_RUN" <<'PYEOF'
import json, sys
from datetime import datetime, timezone

output, run_id, dry_run = sys.argv[1], sys.argv[2], sys.argv[3]
passport = {
    "run_id": run_id,
    "provider": "nebius",
    "gpu_model": None,
    "nvme_read_mb_s": None,
    "s3_upload_gb_s": None,
    "instance_uptime_min": None,
    "estimated_cost_usd": None,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "dry_run": dry_run == "1",
}
with open(output, "w") as fh:
    json.dump(passport, fh, indent=2)
    fh.write("\n")
PYEOF
  else
    local gpu_model="" nvme_mb_s="" uptime_sec=""
    if [[ -n "$SSH_HOST" ]]; then
      gpu_model="$(run_ssh "nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd ',' -" 2>/dev/null || true)"
      nvme_mb_s="$(run_ssh "python3 -c 'import time; p=\"/mnt/nvme/.bench_tmp\"; open(p,\"wb\").write(b\"0\"*67108864) if True else None; t0=time.perf_counter(); open(p,\"rb\").read(); dt=max(time.perf_counter()-t0,1e-6); import os; os.remove(p); print(round(64.0/dt,1))'" 2>/dev/null || true)"
      uptime_sec="$(run_ssh "awk '{print \$1}' /proc/uptime" 2>/dev/null || true)"
    elif command -v nvidia-smi >/dev/null 2>&1; then
      gpu_model="$(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd ',' - 2>/dev/null || true)"
      uptime_sec="$(awk '{print $1}' /proc/uptime 2>/dev/null || true)"
    fi
    python3 - "$output" "$run_id" "$gpu_model" "$nvme_mb_s" "$uptime_sec" <<'PYEOF'
import json, sys
from datetime import datetime, timezone

output, run_id, gpu_model, nvme_mb_s, uptime_sec = sys.argv[1:6]
uptime_min = round(float(uptime_sec) / 60.0, 2) if uptime_sec else None
nvme_val = float(nvme_mb_s) if nvme_mb_s else None
passport = {
    "run_id": run_id,
    "provider": "nebius",
    "gpu_model": gpu_model or None,
    "nvme_read_mb_s": nvme_val,
    "s3_upload_gb_s": None,
    "instance_uptime_min": uptime_min,
    "estimated_cost_usd": round((uptime_min / 60.0) * 3.50, 2) if uptime_min is not None else None,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "dry_run": False,
}
with open(output, "w") as fh:
    json.dump(passport, fh, indent=2)
    fh.write("\n")
PYEOF
  fi
  log "telemetry-snapshot: wrote $output"
}

cmd_ai_job() {
  # Submit a one-shot Nebius AI Job (container + GPUs) instead of a VM shell.
  local name="" image="" gpu="h100:1" disk_gib="100" want_spot=1
  local parent_id="${NEBIUS_PROJECT_ID:-}"
  local -a cmd_tokens=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --name) name="$2"; shift 2 ;;
      --image) image="$2"; shift 2 ;;
      --gpu) gpu="$2"; shift 2 ;;
      --parent-id) parent_id="$2"; shift 2 ;;
      --disk-gib) disk_gib="$2"; shift 2 ;;
      --spot) want_spot=1; shift ;;
      --on-demand) want_spot=0; shift ;;
      --) shift; cmd_tokens=("$@"); break ;;
      *) fail "unknown ai-job option: $1 (use -- before the container command)" ;;
    esac
  done
  [[ -n "$name" ]] || fail "ai-job: --name is required"
  [[ -n "$image" ]] || fail "ai-job: --image is required"
  (( ${#cmd_tokens[@]} > 0 )) || fail "ai-job: container command is required after --"
  [[ "$disk_gib" =~ ^[0-9]+$ ]] || fail "ai-job: --disk-gib must be an integer (GiB)"
  local joined_cmd
  joined_cmd="$(printf '%q ' "${cmd_tokens[@]}")"
  joined_cmd="${joined_cmd% }"

  ensure_nebius_auth
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN ai-job: name=$name image=$image gpu=$gpu spot=$want_spot cmd=$joined_cmd"
    return 0
  fi

  local -a args=(ai job create --async --format json --name "$name" --image "$image")
  args+=(--gpu "$gpu" --disk-size "${disk_gib}Gi")
  if [[ -n "$parent_id" ]]; then
    args+=(--parent-id "$parent_id")
  fi
  if [[ "$want_spot" == "1" ]]; then
    args+=(--preemptible --follows-spot-price)
  else
    args+=(--on-demand)
  fi
  args+=(--container-command /bin/bash --args "-lc $joined_cmd")
  log "ai-job: creating '$name' image=$image gpu=$gpu spot=$want_spot"
  nebius ${NEBIUS_PROFILE_ARGS[@]+"${NEBIUS_PROFILE_ARGS[@]}"} "${args[@]}" \
    || fail "ai-job: failed to create job '$name'"
}

stop_reason_file() {
  echo "${POD_LOCAL_DIR_ABS%/}/results/.pod_stop_reason.json"
}

pod_stop_reason_actor() {
  local f sf
  f="$(stop_reason_file)"
  sf="${POD_LOCAL_DIR_ABS%/}/results/.pod_status.json"
  [[ -f "$f" ]] || return 0
  python3 - "$f" "$sf" <<'PYEOF' 2>/dev/null || true
import json, os, sys
from datetime import datetime

def ts(val):
    if not val:
        return 0.0
    try:
        return datetime.fromisoformat(str(val).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0

try:
    reason = json.load(open(sys.argv[1]))
except Exception:
    print("")
    raise SystemExit(0)

if os.path.isfile(sys.argv[2]):
    try:
        status = json.load(open(sys.argv[2]))
        started = ts(status.get("started_at"))
        stopped = ts(reason.get("timestamp_utc"))
        if started > 0 and stopped > 0 and stopped < started:
            print("")
            raise SystemExit(0)
    except Exception:
        pass
print(reason.get("actor") or "")
PYEOF
}

write_pod_stop_reason() {
  # write_pod_stop_reason <reason> <actor> <recoveries>
  local reason="$1" actor="${2:-mac_wait_and_stop}" recoveries="${3:-0}"
  local out
  out="$(stop_reason_file)"
  mkdir -p "$(dirname "$out")"
  python3 - "$out" "$actor" "$reason" "$INSTANCE_ID" "$recoveries" <<'PYEOF'
import json, sys
from datetime import datetime, timezone

out, actor, reason, instance_id, recoveries = sys.argv[1:6]
payload = {
    "actor": actor,
    "reason": reason,
    "instance_id": instance_id,
    "preempt_recoveries": int(recoveries or 0),
    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
with open(out, "w") as fh:
    json.dump(payload, fh, indent=2)
    fh.write("\n")
PYEOF
  log "wait-and-stop: wrote $out (actor=$actor reason=$reason)"
}

wait_and_stop_syncs() {
  local harness_cmd="$1" workdir="$2" paths="$3"
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY-RUN wait-and-stop: $harness_cmd pod sync --host '$SSH_HOST' --remote-dir '$workdir' --local-dir '${POD_LOCAL_DIR_ABS}' --paths '$paths' --stop"
    log "DRY-RUN wait-and-stop: s3-sync-down to '${POD_LOCAL_DIR_ABS%/}/results'"
    return 0
  fi
  $harness_cmd pod sync --host "$SSH_HOST" --remote-dir "$workdir" \
    --local-dir "$POD_LOCAL_DIR_ABS" --paths "$paths" --stop || true
  LOCAL_RESULTS_DIR="${POD_LOCAL_DIR_ABS%/}/results"
  s3_sync down || true
}

wait_for_ssh_ready() {
  local attempts="${1:-60}"
  local i
  [[ -n "$SSH_HOST" ]] || return 0
  for ((i = 0; i < attempts; i++)); do
    if ssh -o BatchMode=yes -o ConnectTimeout=5 "$SSH_HOST" true >/dev/null 2>&1; then
      return 0
    fi
    sleep "${POD_SSH_POLL_SEC:-10}"
  done
  return 1
}

cmd_wait_and_stop() {
  # Wraps `harness pod wait` with the exit-code contract from
  # docs/specs/nebius-pod-lifecycle-v2.md §2.4 (0/1/124/125) and bounded Spot
  # preemption auto-recovery.
  local max_wait_sec="${POD_MAX_WAIT_SEC:-14400}"
  local local_dir="${POD_LOCAL_DIR:-$(pwd)}"
  local workdir="${POD_WORKDIR:-/mnt/nvme/tenet-lab}"
  local paths="${POD_PATHS:-results}"
  local max_recoveries="${POD_MAX_PREEMPT_RECOVERIES:-3}"
  local stop_on_error="${POD_STOP_ON_ERROR:-1}"
  local kill_on_timeout="${POD_KILL_ON_TIMEOUT:-0}"
  local relaunch_cmd="${POD_RELAUNCH_CMD:-}"
  local session="${POD_SESSION:-sml_pod}"
  local max_idle_gpu_sec="${POD_MAX_IDLE_GPU_SEC:-0}"
  local harness_cmd="${HARNESS:-harness}"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --max-wait-sec) max_wait_sec="$2"; shift 2 ;;
      --max-idle-gpu-sec) max_idle_gpu_sec="$2"; shift 2 ;;
      --local-dir) local_dir="$2"; shift 2 ;;
      --workdir) workdir="$2"; shift 2 ;;
      --paths) paths="$2"; shift 2 ;;
      --max-preempt-recoveries) max_recoveries="$2"; shift 2 ;;
      --stop-on-error) stop_on_error="$2"; shift 2 ;;
      --kill-on-timeout) kill_on_timeout="$2"; shift 2 ;;
      --relaunch-cmd) relaunch_cmd="$2"; shift 2 ;;
      *) fail "unknown wait-and-stop option: $1" ;;
    esac
  done

  POD_LOCAL_DIR_ABS="$local_dir"
  local recoveries=0 rc=0 prior_actor=""

  while :; do
    log "wait-and-stop: waiting for pod (max_wait_sec=$max_wait_sec local_dir=$local_dir)"
    rc=0
    if [[ "$DRY_RUN" == "1" ]]; then
      log "DRY-RUN wait-and-stop: $harness_cmd pod wait --host '$SSH_HOST' --workdir '$workdir' --max-wait-sec '$max_wait_sec' --local-dir '$local_dir'"
    else
      local extra_wait_args=(--session "$session")
      if [[ "${max_idle_gpu_sec:-0}" -gt 0 ]] 2>/dev/null; then
        extra_wait_args+=(--max-idle-gpu-sec "$max_idle_gpu_sec")
      fi
      local poll_sec="${POD_POLL_INTERVAL_SEC:-35}"
      $harness_cmd pod wait --host "$SSH_HOST" --workdir "$workdir" \
        --max-wait-sec "$max_wait_sec" --poll-interval-sec "$poll_sec" \
        --local-dir "$local_dir" \
        ${extra_wait_args[@]+"${extra_wait_args[@]}"} || rc=$?
    fi

    case "$rc" in
      0)
        log "wait-and-stop: pod reported DONE (rc=0)"
        wait_and_stop_syncs "$harness_cmd" "$workdir" "$paths"
        write_pod_stop_reason "status_done" "mac_wait_and_stop" "$recoveries"
        cmd_stop
        exit 0
        ;;
      1)
        log "wait-and-stop: pod reported ERROR (rc=1)"
        wait_and_stop_syncs "$harness_cmd" "$workdir" "$paths"
        if [[ "$stop_on_error" == "1" ]]; then
          write_pod_stop_reason "status_error" "mac_wait_and_stop" "$recoveries"
          cmd_stop
        else
          log "wait-and-stop: POD_STOP_ON_ERROR=0 -> leaving VM warm (LEASE_GRACE)"
        fi
        exit 1
        ;;
      124)
        log "wait-and-stop: WAIT_TIMEOUT (rc=124)"
        if [[ "$kill_on_timeout" == "1" ]]; then
          wait_and_stop_syncs "$harness_cmd" "$workdir" "$paths"
          write_pod_stop_reason "wait_timeout" "mac_wait_and_stop" "$recoveries"
          cmd_stop
        else
          log "wait-and-stop: VM left running (set POD_KILL_ON_TIMEOUT=1 to stop it)"
        fi
        exit 124
        ;;
      125)
        log "wait-and-stop: HOST_STOPPED (rc=125)"
        if [[ "$DRY_RUN" != "1" ]]; then
          LOCAL_RESULTS_DIR="${POD_LOCAL_DIR_ABS%/}/results"
          s3_sync down || true
        fi
        prior_actor="$(pod_stop_reason_actor)"
        if [[ "$prior_actor" == "idle_watchdog" ]]; then
          log "wait-and-stop: stop reason is idle_watchdog; not recovering"
          exit 125
        fi
        if [[ -z "$relaunch_cmd" ]]; then
          log "wait-and-stop: no POD_RELAUNCH_CMD; logging Spot preemption and exiting"
          write_pod_stop_reason "spot_preempted" "mac_wait_and_stop" "$recoveries"
          exit 125
        fi
        if (( recoveries >= max_recoveries )); then
          log "wait-and-stop: preemption recoveries exhausted ($recoveries/$max_recoveries)"
          write_pod_stop_reason "spot_preempted" "mac_wait_and_stop" "$recoveries"
          exit 125
        fi
        recoveries=$((recoveries + 1))
        log "wait-and-stop: Spot preemption recovery $recoveries/$max_recoveries"
        cmd_start
        if ! wait_for_ssh_ready 60; then
          log "wait-and-stop: VM did not become SSH-reachable after restart"
          write_pod_stop_reason "spot_preempted" "mac_wait_and_stop" "$recoveries"
          exit 125
        fi
        sync_remote_runtime_env
        if [[ "$DRY_RUN" == "1" ]]; then
          log "DRY-RUN wait-and-stop: $harness_cmd pod launch --host '$SSH_HOST' --workdir '$workdir' --session '$session' -- bash -lc '$relaunch_cmd'"
        else
          $harness_cmd pod launch --host "$SSH_HOST" --workdir "$workdir" \
            --session "$session" -- bash -lc "$relaunch_cmd"
        fi
        ;;
      *)
        log "wait-and-stop: unexpected pod wait rc=$rc; propagating"
        exit "$rc"
        ;;
    esac
  done
}

case "$SUBCOMMAND" in
  preflight)          cmd_preflight ;;
  start)              cmd_start ;;
  stop)               cmd_stop ;;
  setup-sa-auth)      cmd_setup_sa_auth ;;
  s3-sync-up)         s3_sync up ;;
  s3-sync-down)       s3_sync down ;;
  reconfigure)        cmd_reconfigure "$@" ;;
  spot-advice)        cmd_spot_advice "$@" ;;
  scratch-offload)    cmd_scratch_offload "$@" ;;
  ai-job)             cmd_ai_job "$@" ;;
  telemetry-snapshot) cmd_telemetry_snapshot "$@" ;;
  wait-and-stop)      cmd_wait_and_stop "$@" ;;
  *)                  fail "unknown subcommand: $SUBCOMMAND (use --help)" ;;
esac
