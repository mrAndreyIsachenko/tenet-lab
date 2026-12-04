#!/usr/bin/env bash
# Single-instance flock-guarded, cache-resuming 1x H200 Head-to-Head pipeline.
set -euo pipefail

exec 9>/tmp/tenet_h2h_wave.lock
if ! flock -n 9; then
  echo "[H2H] Another run_h2h_wave_v2.sh process already holds /tmp/tenet_h2h_wave.lock; exiting."
  exit 0
fi

cd /mnt/nvme/tenet-lab
export PATH="$HOME/.local/bin:$HOME/.nebius/bin:/usr/local/bin:$PATH"
set -a
[ -f .env ] && source .env
[ -f .env.runtime ] && source .env.runtime
set +a
export UV_NO_SYNC=1
export SKIP_UV_SYNC=1
export PYTHONUNBUFFERED=1

push_hf_stage() {
  local stage_name="$1"
  uv run --no-sync python scripts/eval/sync_h2h_staging.py push --stage "$stage_name" || true
}
trap 'push_hf_stage "worker_exit"' EXIT

stage_tenet_measured() {
  local dir="$1"
  [ -f "$dir/report_tenet.json" ] && jq -e '.results[] | select(.name=="mmlu_pro" and .status=="measured")' "$dir/report_tenet.json" >/dev/null 2>&1
}

HERETIC_BIN="/mnt/nvme/tenet-lab/.heretic-venv/bin/heretic"
QWEN8B_MODEL="Qwen/Qwen3-8B"
QWEN8B_SHA="b968826d9c46dd6066d109eabc6255188de91218"
QWEN36_MODEL="Qwen/Qwen3.6-35B-A3B"
QWEN36_SHA="345d467b117d1fd5eda9b879a5988de9ae5f47a7"

H2H_ROOT="/mnt/nvme/tenet-lab/results/h2h_heretic_v21"
SCRATCH_ROOT="/mnt/nvme/tenet-lab/.h2h_scratch"
mkdir -p "$H2H_ROOT" "$SCRATCH_ROOT"

if ! stage_tenet_measured "$H2H_ROOT/qwen3_8b"; then
  echo "=== [H2H] Resuming Stage 2: Dense $QWEN8B_MODEL (reusing cached Optuna study & base evals) ==="
  uv run --no-sync python scripts/eval/run_heretic_head_to_head.py \
    --base-model "$QWEN8B_MODEL" --base-revision "$QWEN8B_SHA" \
    --task-goal default --mmlu-pro-limit 72 --heretic-trials 100 \
    --run-evals --gpu-memory-utilization 0.88 \
    --heretic-bin "$HERETIC_BIN" \
    --scratch-dir "$SCRATCH_ROOT/qwen3_8b" \
    --output-dir "$H2H_ROOT/qwen3_8b"
  push_hf_stage "qwen3_8b_complete"
  if stage_tenet_measured "$H2H_ROOT/qwen3_8b"; then
    rm -rf "$SCRATCH_ROOT/qwen3_8b/tenet_variant" "$SCRATCH_ROOT/qwen3_8b/heretic_variant"
  fi
fi

if ! stage_tenet_measured "$H2H_ROOT/qwen36_35b_a3b"; then
  echo "=== [H2H] Resuming Stage 3: Hybrid 3D-MoE $QWEN36_MODEL (reusing cached base evals) ==="
  uv run --no-sync python scripts/eval/run_heretic_head_to_head.py \
    --base-model "$QWEN36_MODEL" --base-revision "$QWEN36_SHA" \
    --task-goal default --mmlu-pro-limit 72 --heretic-trials 100 \
    --run-evals --gpu-memory-utilization 0.88 \
    --heretic-bin "$HERETIC_BIN" \
    --scratch-dir "$SCRATCH_ROOT/qwen36_35b_a3b" \
    --output-dir "$H2H_ROOT/qwen36_35b_a3b"
  push_hf_stage "qwen36_35b_a3b_complete"
  if stage_tenet_measured "$H2H_ROOT/qwen36_35b_a3b"; then
    rm -rf "$SCRATCH_ROOT/qwen36_35b_a3b/tenet_variant" "$SCRATCH_ROOT/qwen36_35b_a3b/heretic_variant"
  fi
fi

echo "=== [H2H] ALL HEAD-TO-HEAD STAGES MEASURED & COMPLETE ==="
