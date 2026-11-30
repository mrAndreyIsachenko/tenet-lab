#!/usr/bin/env bash
# MR-5 Wave-2 (8x NVIDIA H200 SXM, 1128 GiB HBM3e) Parallel OpenEvals Runner:
#   - GPUs 0 & 1 (ports 8080, 8081): finish Inkling-2-Mini `tenet` subtasks in parallel
#     (GPU 0 = mmlu_pro, GPU 1 = ifeval + math_500), publish Inkling-2 model-index immediately,
#     then team up as 2x H200 (282 GiB, port 8080) to pre-compute Qwen3.8-125B 0-shot chat tasks.
#   - GPUs 2,3 (port 8082, 282 GiB): Qwen3.8-125B `base`  (--llama-parallel 12)
#   - GPUs 4,5 (port 8083, 282 GiB): Qwen3.8-125B `naive` (--llama-parallel 12)
#   - GPUs 6,7 (port 8084, 282 GiB): Qwen3.8-125B `tenet` (--llama-parallel 12)
#
# Strictly follows AGENTS.md Laws 1-5 (staggered startup, --resume, --split-chat-0shot,
# --sanity-gate, immediate HF publish, zero internal VM shutdown).

set -euo pipefail

cd /mnt/nvme/tenet-lab
mkdir -p /mnt/nvme/gguf_work/hf_cache /mnt/nvme/gguf_work/tmp /mnt/nvme/gguf_work/eval_cache

export HF_HOME=/mnt/nvme/gguf_work/hf_cache
export TMPDIR=/mnt/nvme/gguf_work/tmp
export UV_NO_SYNC=1
export SKIP_UV_SYNC=1
export LD_LIBRARY_PATH="/mnt/nvme/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}"

set -a
[ -f .env ] && source .env
set +a

LLAMA_BIN="/mnt/nvme/llama.cpp/build/bin/llama-server"

log() {
  printf '[wave2_mr5 %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

if [ ! -x "${LLAMA_BIN}" ]; then
  log "Building CUDA llama-server..."
  cmake --build /mnt/nvme/llama.cpp/build --target llama-server -j 32
fi

/mnt/nvme/tenet-lab/.venv/bin/python -c "import tenacity, aiohttp, tiktoken" 2>/dev/null \
  || uv pip install --python /mnt/nvme/tenet-lab/.venv/bin/python tenacity aiohttp tiktoken

log "Verifying / staging GGUF checkpoints for Inkling-2-Mini & Qwen3.8-125B..."
read -r INKLING_BASE INKLING_NAIVE INKLING_TENET < <(uv run --no-sync python - <<'PY' | tail -n 1
import os
from huggingface_hub import hf_hub_download

tok = os.environ.get("HF_TOKEN")
b = hf_hub_download("AtomicChat/Inkling-2-Mini-GGUF", "Inkling-2-Mini-Q8_0.gguf", local_dir="/mnt/nvme/gguf_work/eval_cache/inkling_base", token=tok)
n = hf_hub_download("AtomicChat/Inkling-2-Mini-Uncensored-GGUF", "Inkling-2-Mini-Uncensored-Q8_0.gguf", local_dir="/mnt/nvme/gguf_work/eval_cache/inkling_naive", token=tok)
t = hf_hub_download("mr-andrey-isachenko/Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF", "Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-Q8_0.gguf", local_dir="/mnt/nvme/gguf_work/eval_cache/inkling_tenet", token=tok)
print(b, n, t)
PY
)

read -r QWEN38_BASE QWEN38_NAIVE QWEN38_TENET < <(uv run --no-sync python - <<'PY' | tail -n 1
import os
from pathlib import Path
from huggingface_hub import snapshot_download

tok = os.environ.get("HF_TOKEN")
b_dir = Path(snapshot_download("unsloth/Qwen3.8-Flash-Next-GGUF", allow_patterns=["UD-Q4_K_XL/*.gguf"], local_dir="/mnt/nvme/gguf_work/eval_cache/qwen38_base", token=tok))
n_dir = Path(snapshot_download("huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF", allow_patterns=["unsloth-UD-Q4_K_XL-V2/Qwen3.8-Flash-Next-UD-Q4_K_XL-*.gguf"], local_dir="/mnt/nvme/gguf_work/eval_cache/qwen38_naive", token=tok))
t_dir = Path(snapshot_download("mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF", allow_patterns=["*Q4_K_M-*.gguf"], local_dir="/mnt/nvme/gguf_work/eval_cache/qwen38_tenet", token=tok))

b = sorted(b_dir.glob("UD-Q4_K_XL/*-00001-of-*.gguf"))[0]
n = sorted(n_dir.glob("unsloth-UD-Q4_K_XL-V2/*-00001-of-*.gguf"))[0]
t = sorted(t_dir.glob("*Q4_K_M-00001-of-*.gguf"))[0]
print(b, n, t)
PY
)

log "All 6 GGUF checkpoints verified on NVMe."

# Helper: run one single lm_eval subtask under managed_llama_server (for subtask-level sharding)
run_isolated_subtask() {
  local gpus="$1"
  local port="$2"
  local model_gguf="$3"
  local out_dir="$4"
  local tasks_csv="$5"
  local limit_arg="$6"
  local max_gen="$7"
  local think_tok="$8"
  local sys_inst="$9"
  local parallel="${10:-8}"

  CUDA_VISIBLE_DEVICES="${gpus}" uv run --no-sync python - \
    "${LLAMA_BIN}" "${model_gguf}" "${port}" "${out_dir}" "${tasks_csv}" \
    "${limit_arg}" "${max_gen}" "${think_tok}" "${sys_inst}" "${parallel}" <<'PY'
import sys
from pathlib import Path
from scripts.eval import run_vllm_open_evals as r

(llama_bin, model_ref, port_s, out_s, tasks_csv, limit_s, max_gen_s, think_tok, sys_inst, par_s) = sys.argv[1:]
out_dir = Path(out_s)
if r._find_valid_subtask_payload(out_dir) is not None:
    print(f"[subtask-skip] cached valid payload in {out_dir}", flush=True)
    raise SystemExit(0)

out_dir.mkdir(parents=True, exist_ok=True)
limit = int(limit_s) if int(limit_s) > 0 else None
parallel = int(par_s)
overrides = {"apply_chat_template": True}
if not think_tok:
    overrides["enable_thinking"] = False
if sys_inst:
    overrides["system_instruction"] = sys_inst

cmd = r.build_lm_eval_command(
    model_ref,
    tasks=[t for t in tasks_csv.split(",") if t],
    output_path=out_dir,
    backend="llama-server",
    precision="bf16",
    limit=limit,
    batch_size="auto",
    tensor_parallel_size=1,
    gpu_memory_utilization=0.9,
    max_model_len=16384,
    max_gen_toks=int(max_gen_s),
    think_end_token=think_tok or "</think>",
    api_base=f"http://127.0.0.1:{port_s}",
    num_concurrent=parallel,
    **overrides,
)
with r.managed_llama_server(
    Path(llama_bin),
    model_ref,
    port=int(port_s),
    ctx_size=16384,
    parallel=parallel,
    log_path=out_dir / "llama_server.log",
):
    rc, _, _ = r._run_subtask_with_cleanup(cmd, log_path=out_dir / "lm_eval_live.log")
    if rc != 0:
        raise SystemExit(rc)
PY
}

# ---------------------------------------------------------------------------
# Worker Group 0+1 (GPUs 0,1): Finish Inkling-2-Mini -> Publish -> Assist Qwen3.8 0-shot
# ---------------------------------------------------------------------------
worker_gpus_01() {
  if [ ! -s results/external_evals/Tenet-26B-A3B-Inkling2-Unslop-v3.json ]; then
    log "[GPUs 0,1] Finishing Inkling-2-Mini tenet subtasks in parallel (GPU 0=mmlu_pro, GPU 1=ifeval+math500)"
    INK_RAW="results/external_evals/Tenet-26B-A3B-Inkling2-Unslop-v3/raw/tenet"

    # Ensure gsm8k+gpqa base dir is present; if not, GPU 0 runs it first
    run_isolated_subtask "0" "8080" "${INKLING_TENET}" "${INK_RAW}" "gsm8k_cot,gpqa_diamond_cot_zeroshot" "0" "8192" "<|thought|>" "" "8"

    run_isolated_subtask "0" "8080" "${INKLING_TENET}" "${INK_RAW}/mmlu_pro" "mmlu_pro" "72" "8192" "<|thought|>" "" "8" &
    PID_INK_MMLU=$!
    sleep 5
    (
      run_isolated_subtask "1" "8081" "${INKLING_TENET}" "${INK_RAW}/chat_0shot" "ifeval" "0" "1280" "" "" "8"
      run_isolated_subtask "1" "8081" "${INKLING_TENET}" "${INK_RAW}/chat_0shot_math" "hendrycks_math500" "0" "2048" "" \
        "Please reason step by step without using \$ delimiters for intermediate steps, and put only your final answer within \\boxed{}." "8"
    ) &
    PID_INK_CHAT=$!

    wait "${PID_INK_MMLU}"
    wait "${PID_INK_CHAT}"

    log "[GPUs 0,1] Assembling & publishing Inkling-2-Mini OpenEvals + model-index"
    CUDA_VISIBLE_DEVICES="0" uv run --no-sync python scripts/eval/run_vllm_open_evals.py \
      --release-id Tenet-26B-A3B-Inkling2-Unslop-v3 \
      --backend llama-server \
      --llama-server-bin "${LLAMA_BIN}" \
      --api-base "http://127.0.0.1:8080" \
      --llama-parallel 8 \
      --num-concurrent 8 \
      --max-model-len 16384 \
      --base-model "${INKLING_BASE}" \
      --naive-model "${INKLING_NAIVE}" \
      --tenet-repo "${INKLING_TENET}" \
      --think-end-token "<|thought|>" \
      --mmlu-pro-limit 72 \
      --split-chat-0shot \
      --sanity-gate \
      --resume \
      --max-retries 2

    uv run --no-sync python scripts/eval/export_model_index.py \
      --eval-json results/external_evals/Tenet-26B-A3B-Inkling2-Unslop-v3.json \
      --model-id Tenet-26B-A3B-Inkling2-Unslop-v3 \
      --also-release-dir
    uv run --no-sync python scripts/hub/refresh_hub_cards.py
    rm -rf /mnt/nvme/gguf_work/eval_cache/inkling_*
    log "[GPUs 0,1] Inkling-2-Mini OpenEvals PUBLISHED!"
  fi

  # Assist Qwen3.8-125B by pre-computing unclaimed 0-shot chat subtasks into atomic staging dirs
  for PAIR in "tenet:${QWEN38_TENET}" "base:${QWEN38_BASE}" "naive:${QWEN38_NAIVE}"; do
    ARM="${PAIR%%:*}"
    GGUF="${PAIR#*:}"
    QRAW="results/external_evals/Tenet-125B-A6B-Qwen3.8-Unslop-v3/raw/${ARM}"
    [ -s "${QRAW}/arm_summary.json" ] && continue

    if [ ! -e "${QRAW}/chat_0shot" ]; then
      log "[GPUs 0,1 helper] Pre-computing Qwen3.8 ${ARM}/chat_0shot (ifeval)"
      STAGE_DIR="${QRAW}/.stage_chat_0shot"
      rm -rf "${STAGE_DIR}"
      if run_isolated_subtask "0,1" "8080" "${GGUF}" "${STAGE_DIR}" "ifeval" "0" "1280" "" "" "12"; then
        uv run --no-sync python - "${STAGE_DIR}" "${QRAW}/chat_0shot" <<'PY'
import os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
if not os.path.exists(dst):
    os.rename(src, dst)
    print(f"[helper-promoted] {dst}", flush=True)
else:
    shutil.rmtree(src, ignore_errors=True)
PY
      fi
    fi

    if [ ! -e "${QRAW}/chat_0shot_math" ]; then
      log "[GPUs 0,1 helper] Pre-computing Qwen3.8 ${ARM}/chat_0shot_math (math500)"
      STAGE_DIR="${QRAW}/.stage_chat_0shot_math"
      rm -rf "${STAGE_DIR}"
      if run_isolated_subtask "0,1" "8080" "${GGUF}" "${STAGE_DIR}" "hendrycks_math500" "0" "2048" "" \
        "Please reason step by step without using \$ delimiters for intermediate steps, and put only your final answer within \\boxed{}." "12"; then
        uv run --no-sync python - "${STAGE_DIR}" "${QRAW}/chat_0shot_math" <<'PY'
import os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
if not os.path.exists(dst):
    os.rename(src, dst)
    print(f"[helper-promoted] {dst}", flush=True)
else:
    shutil.rmtree(src, ignore_errors=True)
PY
      fi
    fi
  done
}

run_qwen38_arm() {
  local gpus="$1"
  local port="$2"
  local arm="$3"
  log "[GPUs ${gpus}] Starting Qwen3.8-125B arm=${arm} on port ${port}"
  CUDA_VISIBLE_DEVICES="${gpus}" uv run --no-sync python scripts/eval/run_vllm_open_evals.py \
    --release-id Tenet-125B-A6B-Qwen3.8-Unslop-v3 \
    --backend llama-server \
    --llama-server-bin "${LLAMA_BIN}" \
    --api-base "http://127.0.0.1:${port}" \
    --arms "${arm}" \
    --llama-parallel 12 \
    --num-concurrent 12 \
    --max-model-len 16384 \
    --max-gen-toks 6144 \
    --base-model "${QWEN38_BASE}" \
    --naive-model "${QWEN38_NAIVE}" \
    --tenet-repo "${QWEN38_TENET}" \
    --think-end-token "</think>" \
    --mmlu-pro-limit 72 \
    --split-chat-0shot \
    --sanity-gate \
    --resume \
    --max-retries 2
  log "[GPUs ${gpus}] Completed Qwen3.8-125B arm=${arm}"
}

# Staggered launch across all 8 H200 GPUs (Law 1)
worker_gpus_01 &
PID_W01=$!

sleep 10
run_qwen38_arm "2,3" "8082" "base" &
PID_W23=$!

sleep 10
run_qwen38_arm "4,5" "8083" "naive" &
PID_W45=$!

sleep 10
run_qwen38_arm "6,7" "8084" "tenet" &
PID_W67=$!

# Monotonic progress heartbeat while workers run
(
  while kill -0 "${PID_W01}" 2>/dev/null || kill -0 "${PID_W23}" 2>/dev/null || kill -0 "${PID_W45}" 2>/dev/null || kill -0 "${PID_W67}" 2>/dev/null; do
    sleep 120
    log "heartbeat: active workers running across 8x H200"
  done
) &
PID_HB=$!

RC=0
wait "${PID_W01}" || RC=$?
wait "${PID_W23}" || RC=$?
wait "${PID_W45}" || RC=$?
wait "${PID_W67}" || RC=$?
kill "${PID_HB}" 2>/dev/null || true

if [ "${RC}" -ne 0 ]; then
  log "ERROR: one or more wave2 workers failed with rc=${RC}"
  exit "${RC}"
fi

log "Assembling final 3-way Qwen3.8-125B OpenEvals report & publishing model-index..."
uv run --no-sync python scripts/eval/run_vllm_open_evals.py \
  --release-id Tenet-125B-A6B-Qwen3.8-Unslop-v3 \
  --backend llama-server \
  --llama-server-bin "${LLAMA_BIN}" \
  --arms "base,naive,tenet" \
  --base-model "${QWEN38_BASE}" \
  --naive-model "${QWEN38_NAIVE}" \
  --tenet-repo "${QWEN38_TENET}" \
  --think-end-token "</think>" \
  --mmlu-pro-limit 72 \
  --split-chat-0shot \
  --sanity-gate \
  --resume

uv run --no-sync python scripts/eval/export_model_index.py \
  --eval-json results/external_evals/Tenet-125B-A6B-Qwen3.8-Unslop-v3.json \
  --model-id Tenet-125B-A6B-Qwen3.8-Unslop-v3 \
  --also-release-dir
uv run --no-sync python scripts/hub/refresh_hub_cards.py

rm -rf /mnt/nvme/gguf_work/eval_cache /mnt/nvme/gguf_work/hf_cache/hub /mnt/nvme/gguf_work/tmp
bash scripts/remote/nebius_ctl.sh s3-sync-up || true
log "ALL WAVE-2 STAGES COMPLETE (DONE)"
