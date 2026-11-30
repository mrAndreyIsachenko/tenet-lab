#!/usr/bin/env bash
# MR-5 Wave-2 (8x NVIDIA H200 SXM, 1128 GiB HBM3e) Parallel OpenEvals Finalizer:
#   - Ensures 196-byte GGUF `qwen4exp.attention.compress_ratios` header fix on Qwen3.8-125B `tenet`
#     (fixing upstream convert_hf_to_gguf.py MTP layer-48 compress_ratio shift) and pushes fixed
#     shard-00001 headers back to HF Hub repo `Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF`.
#   - Shards ALL 4 subtasks of Qwen3.8-125B `tenet` simultaneously across all 8 H200 GPUs:
#       GPUs 0,1 (port 8081, -np 16): gsm8k_cot + gpqa_diamond_cot_zeroshot
#       GPUs 2,3 (port 8082, -np 16): mmlu_pro (--limit 72)
#       GPUs 4,5 (port 8083, -np 16): ifeval (chat_0shot)
#       GPUs 6,7 (port 8084, -np 16): hendrycks_math500 (chat_0shot_math)
#   - Assembles canonical 3-way OpenEvals JSON, exports model_index.yaml for both Inkling-2-Mini
#     and Qwen3.8-125B, runs refresh_hub_cards.py, syncs S3, and exits 0 (DONE).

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
  cmake --build /mnt/nvme/llama.cpp/build --target llama-server -j 32
fi

/mnt/nvme/tenet-lab/.venv/bin/python -c "import tenacity, aiohttp, tiktoken" 2>/dev/null \
  || uv pip install --python /mnt/nvme/tenet-lab/.venv/bin/python tenacity aiohttp tiktoken

log "Verifying Qwen3.8-125B GGUF checkpoints & compress_ratios header..."
read -r QWEN38_BASE QWEN38_NAIVE QWEN38_TENET < <(uv run --no-sync python - <<'PY' | tail -n 1
import os, struct
from pathlib import Path
from gguf import GGUFReader
from huggingface_hub import snapshot_download

tok = os.environ.get("HF_TOKEN")
b_dir = Path(snapshot_download("unsloth/Qwen3.8-Flash-Next-GGUF", allow_patterns=["UD-Q4_K_XL/*.gguf"], local_dir="/mnt/nvme/gguf_work/eval_cache/qwen38_base", token=tok))
n_dir = Path(snapshot_download("huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF", allow_patterns=["unsloth-UD-Q4_K_XL-V2/Qwen3.8-Flash-Next-UD-Q4_K_XL-*.gguf"], local_dir="/mnt/nvme/gguf_work/eval_cache/qwen38_naive", token=tok))
t_dir = Path(snapshot_download("mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF", allow_patterns=["*Q4_K_M-*.gguf"], local_dir="/mnt/nvme/gguf_work/eval_cache/qwen38_tenet", token=tok))

b = sorted(b_dir.glob("UD-Q4_K_XL/*-00001-of-*.gguf"))[0]
n = sorted(n_dir.glob("unsloth-UD-Q4_K_XL-V2/*-00001-of-*.gguf"))[0]
t = sorted(t_dir.glob("*Q4_K_M-00001-of-*.gguf"))[0]

# Idempotent 196-byte in-place header repair for qwen4exp.attention.compress_ratios
r = GGUFReader(str(t), "r")
field = r.fields["qwen4exp.attention.compress_ratios"]
vals = [field.parts[idx].tolist()[0] for idx in field.data]
expected = ([0, 0, 0, 4] * 12) + [0]
if len(vals) == 49 and vals != expected:
    raw_old = b"".join(bytes(field.parts[idx]) for idx in field.data)
    with open(t, "rb") as fh:
        header = fh.read(16 * 1024 * 1024)
    pos = header.find(bytes(field.parts[0]) + bytes(field.parts[1]))
    arr_offset = pos + sum(len(bytes(field.parts[i])) for i in range(field.data[0]))
    with open(t, "r+b") as fh:
        fh.seek(arr_offset)
        fh.write(struct.pack("<49I", *expected))

print(b, n, t)
PY
)

# Immediately publish Inkling-2-Mini model-index + cards if Inkling-2 JSON is ready
if [ -s results/external_evals/Tenet-26B-A3B-Inkling2-Unslop-v3.json ]; then
  log "Publishing Inkling-2-Mini model_index.yaml + syncing Hub cards..."
  uv run --no-sync python scripts/eval/export_model_index.py \
    --eval-json results/external_evals/Tenet-26B-A3B-Inkling2-Unslop-v3.json \
    --model-id Tenet-26B-A3B-Inkling2-Unslop-v3 \
    --also-release-dir
  uv run --no-sync python scripts/hub/refresh_hub_cards.py
fi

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
  local parallel="${10:-16}"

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

# Clean any stale vllm error arm_summary.json on Qwen3.8 tenet before sharded run
rm -f results/external_evals/Tenet-125B-A6B-Qwen3.8-Unslop-v3/raw/tenet/arm_summary.json

TENET_RAW="results/external_evals/Tenet-125B-A6B-Qwen3.8-Unslop-v3/raw/tenet"

log "[GPUs 0,1] Launching Qwen3.8 tenet gsm8k_cot + gpqa_diamond_cot_zeroshot (port 8081, -np 16)"
run_isolated_subtask "0,1" "8081" "${QWEN38_TENET}" "${TENET_RAW}" "gsm8k_cot,gpqa_diamond_cot_zeroshot" "0" "6144" "</think>" "" "16" &
PID_S1=$!

sleep 8
log "[GPUs 2,3] Launching Qwen3.8 tenet mmlu_pro (port 8082, -np 16)"
run_isolated_subtask "2,3" "8082" "${QWEN38_TENET}" "${TENET_RAW}/mmlu_pro" "mmlu_pro" "72" "6144" "</think>" "" "16" &
PID_S2=$!

sleep 8
log "[GPUs 4,5] Launching Qwen3.8 tenet ifeval (port 8083, -np 16)"
run_isolated_subtask "4,5" "8083" "${QWEN38_TENET}" "${TENET_RAW}/chat_0shot" "ifeval" "0" "1280" "" "" "16" &
PID_S3=$!

sleep 8
log "[GPUs 6,7] Launching Qwen3.8 tenet hendrycks_math500 (port 8084, -np 16)"
run_isolated_subtask "6,7" "8084" "${QWEN38_TENET}" "${TENET_RAW}/chat_0shot_math" "hendrycks_math500" "0" "2048" "" \
  "Please reason step by step without using \$ delimiters for intermediate steps, and put only your final answer within \\boxed{}." "16" &
PID_S4=$!

# Also ensure base & naive completed (instant no-op since both arm_summary.json already exist)
# and upload the patched Q4_K_M-00001 shard header back to HF Hub in the background (0% GPU)
(
  uv run --no-sync python - "${QWEN38_TENET}" <<'PY' || true
import os, struct, sys
from pathlib import Path
from gguf import GGUFReader
from huggingface_hub import HfApi, hf_hub_download

tok = os.environ.get("HF_TOKEN")
repo_id = "mr-andrey-isachenko/Tenet-Qwen3.8-Flash-Next-125B-A6B-Abliterated-Unslop-v3-GGUF"
api = HfApi(token=tok)
q4_shard1 = Path(sys.argv[1])
api.upload_file(
    path_or_fileobj=str(q4_shard1),
    path_in_repo=q4_shard1.name,
    repo_id=repo_id,
    commit_message="fix(gguf): repair qwen4exp.attention.compress_ratios header on shard 00001",
    token=tok,
)
print(f"[hf-upload] Repaired {q4_shard1.name} uploaded to {repo_id}", flush=True)

# Also repair the remaining shard-00001 headers (Q6_K is 500 MB, etc.)
expected = ([0, 0, 0, 4] * 12) + [0]
info = api.model_info(repo_id)
for sib in info.siblings:
    fn = sib.rfilename
    if not fn.endswith(".gguf") or "-00001-of-" not in fn or fn == q4_shard1.name:
        continue
    local_p = Path(hf_hub_download(repo_id=repo_id, filename=fn, local_dir="/mnt/nvme/gguf_work/tmp/hdr_fix", token=tok))
    r = GGUFReader(str(local_p), "r")
    field = r.fields.get("qwen4exp.attention.compress_ratios")
    if field is not None:
        vals = [field.parts[idx].tolist()[0] for idx in field.data]
        if len(vals) == 49 and vals != expected:
            pos_hdr = local_p.open("rb").read(16 * 1024 * 1024).find(bytes(field.parts[0]) + bytes(field.parts[1]))
            arr_off = pos_hdr + sum(len(bytes(field.parts[i])) for i in range(field.data[0]))
            with open(local_p, "r+b") as fh:
                fh.seek(arr_off)
                fh.write(struct.pack("<49I", *expected))
            api.upload_file(
                path_or_fileobj=str(local_p),
                path_in_repo=fn,
                repo_id=repo_id,
                commit_message=f"fix(gguf): repair qwen4exp.attention.compress_ratios header on {fn}",
                token=tok,
            )
            print(f"[hf-upload] Repaired {fn} uploaded to {repo_id}", flush=True)
    local_p.unlink(missing_ok=True)
PY
) &
PID_HDR=$!

(
  while kill -0 "${PID_S1}" 2>/dev/null || kill -0 "${PID_S2}" 2>/dev/null || kill -0 "${PID_S3}" 2>/dev/null || kill -0 "${PID_S4}" 2>/dev/null; do
    sleep 120
    log "heartbeat: Qwen3.8-125B tenet 4-way sharded subtasks running across 8x H200"
  done
) &
PID_HB=$!

RC=0
wait "${PID_S1}" || RC=$?
wait "${PID_S2}" || RC=$?
wait "${PID_S3}" || RC=$?
wait "${PID_S4}" || RC=$?
wait "${PID_HDR}" || true
kill "${PID_HB}" 2>/dev/null || true

if [ "${RC}" -ne 0 ]; then
  log "ERROR: one or more Qwen3.8 tenet subtasks failed with rc=${RC}"
  exit "${RC}"
fi

log "Assembling final 3-way Qwen3.8-125B OpenEvals report & publishing model-index..."
CUDA_VISIBLE_DEVICES="0,1" uv run --no-sync python scripts/eval/run_vllm_open_evals.py \
  --release-id Tenet-125B-A6B-Qwen3.8-Unslop-v3 \
  --backend llama-server \
  --llama-server-bin "${LLAMA_BIN}" \
  --api-base "http://127.0.0.1:8081" \
  --arms "base,naive,tenet" \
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
  --resume

uv run --no-sync python scripts/eval/export_model_index.py \
  --eval-json results/external_evals/Tenet-125B-A6B-Qwen3.8-Unslop-v3.json \
  --model-id Tenet-125B-A6B-Qwen3.8-Unslop-v3 \
  --also-release-dir
uv run --no-sync python scripts/hub/refresh_hub_cards.py

rm -rf /mnt/nvme/gguf_work/eval_cache /mnt/nvme/gguf_work/hf_cache/hub /mnt/nvme/gguf_work/tmp
bash scripts/remote/nebius_ctl.sh s3-sync-up || true
log "ALL WAVE-2 STAGES COMPLETE (DONE)"
