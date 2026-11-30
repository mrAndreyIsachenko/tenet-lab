#!/usr/bin/env bash
# Consolidated MR-5 + MR-3 Nebius H200 Autonomous Batch:
#   Stage 1: 3x official v1 -GGUF ladders (Qwen2.5-3B, Nemo-12B, Qwen2.5-32B)
#   Stage 2: 5x official Strata-MLX-4bit companions (Mistral-24B, Gemma4-26B, Inkling2-26B, GLM4.7-30B, Qwen3.6-35B)
#   Stage 3A: Dual-Backend OpenEvals via CUDA llama-server — Inkling-2-Mini (3 arms, Q8_0) + export_model_index + HF card sync
#   Stage 3B: Dual-Backend OpenEvals via CUDA llama-server — Qwen3.8-125B (3 arms, Q4_K_M/UD-Q4_K_XL) + export_model_index + HF card sync
#
# Strictly adheres to AGENTS.md Laws 1-5:
# - Idempotent across Spot preemptions (--skip-existing-remote / remote repo checks / --resume)
# - Immediate publish + model-index refresh after each finished artifact
# - Never invokes nebius_ctl.sh stop / shutdown inside worker (handled by Mac wait-and-stop)

set -euo pipefail

cd /mnt/nvme/tenet-lab
mkdir -p /mnt/nvme/gguf_work/hf_cache /mnt/nvme/gguf_work/tmp /mnt/nvme/gguf_work/eval_cache /mnt/nvme/gguf_work/mlx_work

export HF_HOME=/mnt/nvme/gguf_work/hf_cache
export TMPDIR=/mnt/nvme/gguf_work/tmp
export UV_NO_SYNC=1
export SKIP_UV_SYNC=1
export LD_LIBRARY_PATH="/mnt/nvme/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}"

set -a
[ -f .env ] && source .env
set +a

log() {
  printf '[mr3_mr5_batch %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

# Self-heal runtime dependencies if booted fresh after Spot preemption
if [ ! -x /mnt/nvme/llama.cpp/build/bin/llama-server ]; then
  log "Building CUDA llama-server..."
  cmake --build /mnt/nvme/llama.cpp/build --target llama-server -j 16
fi

/mnt/nvme/tenet-lab/.venv/bin/python -c "import tenacity, aiohttp, tiktoken" 2>/dev/null \
  || uv pip install --python /mnt/nvme/tenet-lab/.venv/bin/python tenacity aiohttp tiktoken

if [ ! -x /mnt/nvme/tenet-lab/.tools/mlx-venv/bin/python ]; then
  log "Bootstrapping .tools/mlx-venv with mlx[cuda12]..."
  uv venv --clear /mnt/nvme/tenet-lab/.tools/mlx-venv --python 3.12
  uv pip install --python /mnt/nvme/tenet-lab/.tools/mlx-venv/bin/python \
    "mlx[cuda12]" mlx-lm mlx-vlm transformers safetensors huggingface_hub pillow sentencepiece protobuf tiktoken
fi

# ---------------------------------------------------------------------------
# Stage 1: 3 Official v1 -GGUF Companion Repos
# ---------------------------------------------------------------------------
for MODEL_ID in \
  "Tenet-3B-Qwen2.5-Unslop-v1" \
  "Tenet-12B-Nemo-Unslop-v1" \
  "Tenet-32B-Qwen2.5-Unslop-v1"; do
  GGUF_DONE=$(uv run --no-sync python - "${MODEL_ID}" <<'PY' | tail -n 1
import os, sys
from huggingface_hub import HfApi
from scripts.hub.build_gguf_ladder import resolve_gguf_repo_spec

spec = resolve_gguf_repo_spec(sys.argv[1])
api = HfApi(token=os.environ.get("HF_TOKEN"))
try:
    info = api.model_info(spec["gguf_repo_id"])
    files = [s.rfilename for s in info.siblings]
    ggufs = [f for f in files if f.endswith(".gguf")]
    if not info.private and "README.md" in files and len(ggufs) >= 5:
        print("yes")
    else:
        print("no")
except Exception:
    print("no")
PY
)
  if [ "${GGUF_DONE}" = "yes" ]; then
    log "Stage 1 (v1 GGUF): ${MODEL_ID} already published on HF; skipping"
    continue
  fi

  log "Stage 1 (v1 GGUF): processing ${MODEL_ID}"
  uv run --no-sync python scripts/hub/build_gguf_ladder.py \
    --model-id "${MODEL_ID}" \
    --work-dir /mnt/nvme/gguf_work \
    --llama-cpp-dir /mnt/nvme/llama.cpp \
    --upload \
    --private \
    --skip-existing-remote

  uv run --no-sync python - "${MODEL_ID}" <<'PY'
import json, os, sys
from pathlib import Path
from huggingface_hub import HfApi
from scripts.hub.build_gguf_ladder import resolve_gguf_repo_spec

model_id = sys.argv[1]
spec = resolve_gguf_repo_spec(model_id)
repo_id = spec["gguf_repo_id"]
api = HfApi(token=os.environ.get("HF_TOKEN"))
info = api.model_info(repo_id)
files = [s.rfilename for s in info.siblings]
ggufs = [f for f in files if f.endswith(".gguf")]
if "README.md" not in files or len(ggufs) < 5:
    raise RuntimeError(f"{repo_id} incomplete before public flip: files={files}")
if info.private:
    fn = getattr(api, "update_repo_settings", None) or getattr(api, "update_repo_visibility")
    fn(repo_id=repo_id, repo_type="model", private=False)
out = Path("results/tenet_releases") / model_id / "gguf_release.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"model_id": model_id, "gguf_repo_id": repo_id, "gguf_files": ggufs, "public": True}, indent=2))
print(f"[published] {repo_id} ({len(ggufs)} GGUF files)")
PY
  rm -rf /mnt/nvme/gguf_work/hf_cache/hub /mnt/nvme/gguf_work/"${MODEL_ID}"
done

# ---------------------------------------------------------------------------
# Stage 2: 5 Official Strata-MLX-4bit Companion Repos
# ---------------------------------------------------------------------------
for MODEL_ID in \
  "Tenet-24B-Mistral3.1-Unslop-v2" \
  "Tenet-26B-A4B-Gemma4-Unslop-v2" \
  "Tenet-26B-A3B-Inkling2-Unslop-v3" \
  "Tenet-30B-A3B-GLM4.7-Unslop-v3" \
  "Tenet-35B-A3B-Qwen3.6-Unslop-v3"; do
  ALREADY_DONE=$(uv run --no-sync python - "${MODEL_ID}" <<'PY' | tail -n 1
import os, sys
from huggingface_hub import HfApi
from scripts.hub.build_mlx_ladder import resolve_mlx_repo_spec

spec = resolve_mlx_repo_spec(sys.argv[1])
api = HfApi(token=os.environ.get("HF_TOKEN"))
try:
    info = api.model_info(spec["mlx_repo_id"])
    files = [s.rfilename for s in info.siblings]
    st = [f for f in files if f.endswith(".safetensors")]
    if not info.private and "README.md" in files and "config.json" in files and len(st) >= 1:
        print("yes")
    else:
        print("no")
except Exception:
    print("no")
PY
)
  if [ "${ALREADY_DONE}" = "yes" ]; then
    log "Stage 2 (Strata-MLX): ${MODEL_ID} already published on HF; skipping"
    continue
  fi

  log "Stage 2 (Strata-MLX): building & uploading ${MODEL_ID}"
  rm -rf /mnt/nvme/gguf_work/mlx_work/"${MODEL_ID}"/ckpt /mnt/nvme/gguf_work/mlx_work/"${MODEL_ID}"/mlx_out /mnt/nvme/gguf_work/mlx_work/"${MODEL_ID}"/hf_snapshot/lancet_basis.safetensors
  uv run --no-sync python scripts/hub/build_mlx_ladder.py \
    --model-id "${MODEL_ID}" \
    --work-dir /mnt/nvme/gguf_work/mlx_work \
    --mlx-python /mnt/nvme/tenet-lab/.tools/mlx-venv/bin/python \
    --upload \
    --private

  uv run --no-sync python - "${MODEL_ID}" <<'PY'
import json, os, sys
from pathlib import Path
from huggingface_hub import HfApi
from scripts.hub.build_mlx_ladder import resolve_mlx_repo_spec

model_id = sys.argv[1]
spec = resolve_mlx_repo_spec(model_id)
repo_id = spec["mlx_repo_id"]
api = HfApi(token=os.environ.get("HF_TOKEN"))
info = api.model_info(repo_id)
files = [s.rfilename for s in info.siblings]
st = [f for f in files if f.endswith(".safetensors")]
if "README.md" not in files or "config.json" not in files or len(st) < 1:
    raise RuntimeError(f"{repo_id} incomplete before public flip: files={files}")
if info.private:
    fn = getattr(api, "update_repo_settings", None) or getattr(api, "update_repo_visibility")
    fn(repo_id=repo_id, repo_type="model", private=False)
out = Path("results/tenet_releases") / model_id / "mlx_release.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"model_id": model_id, "mlx_repo_id": repo_id, "shards": st, "public": True}, indent=2))
print(f"[published] {repo_id} ({len(st)} safetensor shards)")
PY
  rm -rf /mnt/nvme/gguf_work/hf_cache/hub /mnt/nvme/gguf_work/mlx_work/"${MODEL_ID}"
done

# ---------------------------------------------------------------------------
# Stage 3A: Dual-Backend OpenEvals — Inkling-2-Mini (26B-A3B, Matched Q8_0)
# ---------------------------------------------------------------------------
if [ -s results/external_evals/Tenet-26B-A3B-Inkling2-Unslop-v3.json ]; then
  log "Stage 3A (OpenEvals): Tenet-26B-A3B-Inkling2-Unslop-v3.json already complete; skipping"
else
  log "Stage 3A (OpenEvals): staging Inkling-2-Mini Q8_0 arms"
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

  log "Stage 3A (OpenEvals): running 3-arm suite for Tenet-26B-A3B-Inkling2-Unslop-v3"
  uv run --no-sync python scripts/eval/run_vllm_open_evals.py \
    --release-id Tenet-26B-A3B-Inkling2-Unslop-v3 \
    --backend llama-server \
    --llama-server-bin /mnt/nvme/llama.cpp/build/bin/llama-server \
    --llama-parallel 4 \
    --num-concurrent 4 \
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
  rm -rf /mnt/nvme/gguf_work/eval_cache/inkling_* /mnt/nvme/gguf_work/hf_cache/hub
fi

# ---------------------------------------------------------------------------
# Stage 3B: Dual-Backend OpenEvals — Qwen3.8-125B (125B-A6B, Matched Q4_K_M / UD-Q4_K_XL)
# ---------------------------------------------------------------------------
log "Stage 3B (OpenEvals): staging Qwen3.8-125B Q4 arms"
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

log "Stage 3B (OpenEvals): running 3-arm suite for Tenet-125B-A6B-Qwen3.8-Unslop-v3"
uv run --no-sync python scripts/eval/run_vllm_open_evals.py \
  --release-id Tenet-125B-A6B-Qwen3.8-Unslop-v3 \
  --backend llama-server \
  --llama-server-bin /mnt/nvme/llama.cpp/build/bin/llama-server \
  --llama-parallel 4 \
  --num-concurrent 4 \
  --max-model-len 8192 \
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

uv run --no-sync python scripts/eval/export_model_index.py \
  --eval-json results/external_evals/Tenet-125B-A6B-Qwen3.8-Unslop-v3.json \
  --model-id Tenet-125B-A6B-Qwen3.8-Unslop-v3 \
  --also-release-dir
uv run --no-sync python scripts/hub/refresh_hub_cards.py

rm -rf /mnt/nvme/gguf_work/eval_cache /mnt/nvme/gguf_work/hf_cache/hub /mnt/nvme/gguf_work/mlx_work /mnt/nvme/gguf_work/tmp
bash scripts/remote/nebius_ctl.sh s3-sync-up || true
log "ALL STAGES COMPLETE (DONE)"
