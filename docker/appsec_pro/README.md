# Tenet AppSec Pro (`tenet audit`) — Offline White-Box Patcher

Air-gapped self-hosted DevSecOps runner combining deterministic Python AST sink triage (`CWE-89`, `CWE-22`, `CWE-918`, `CWE-639`, `CWE-78/502`) with isolated closed-loop verification:

1. **Read-Only Source Mount (`:ro`):** Target repository is never modified in place and runs inside an `internal: true` Docker bridge network with zero external internet egress.
2. **Red -> Green Sandbox Proof:** Every generated `<reproducer_test>` must fail with `AssertionError` on the unpatched repository copy and pass 100% after applying the minimal `SEARCH/REPLACE` patch, with **zero regressions** across existing repository unit tests.
3. **Actionable Outputs (`.tenet-audit/`):**
   - `patches/<finding_id>.patch` — standard `git apply` unified diff;
   - `reproducers/test_repro_<finding_id>.py` — standalone offline regression test;
   - `advisories/<finding_id>_ghsa.md` — pre-formatted GitHub Security Advisory / CVE draft;
   - `audit_report.sarif.json` — GitHub Code Scanning `SARIF 2.1.0` report;
   - `audit_report.json` — `tenet.appsec.v1` JSON manifest.

## Quickstart

### 1. Instant Zero-LLM AST Sink Triage (Local CLI)
```bash
pip install tenet-lab
tenet audit /path/to/repo --scan-only --sarif-out audit.sarif.json
```

### 2. Full Offline Auto-Patching with `Tenet-AppSec-Pro` (Docker Compose)
Place the Stage-1 community base GGUF (e.g. `Tenet-Qwen3.5-4B-Terse-Unslop-v4-Q4_K_M.gguf` from `huggingface.co/tenet-lab`) and the extracted `adapters/` folder (`adapters/Tenet-Edge-4B-AppSec-Pro-v4-f16.gguf`) in `./models/` and run:

```bash
TENET_BASE_GGUF_FILE=Tenet-Qwen3.5-4B-Terse-Unslop-v4-Q4_K_M.gguf \
TENET_LORA_GGUF_FILE=adapters/Tenet-Edge-4B-AppSec-Pro-v4-f16.gguf \
TARGET_REPO_PATH=/path/to/private-repo \
AUDIT_OUT_DIR=/path/to/private-repo/.tenet-audit \
docker compose -f docker/appsec_pro/docker-compose.yml up --build --abort-on-container-exit tenet-auditor
```

### 3. Using an Existing Local `llama-server` / `vLLM` / `Ollama` Endpoint
```bash
tenet audit /path/to/private-repo \
  --api-base http://127.0.0.1:8080/v1 \
  --model tenet-appsec-pro \
  --out-dir ./.tenet-audit \
  --sarif-out ./.tenet-audit/audit.sarif.json
```
