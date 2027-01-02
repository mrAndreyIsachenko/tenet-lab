# Small Model Lab — Workspace Rules

1. **On-Demand Domain Protocols (Load Before Acting):**
   - **Cloud GPU Pods (RunPod / Nebius, vLLM, OpenEvals, Foundry runs):** Read `/Users/mr_a_i/.gemini/config/skills/gpu-pod-ops/SKILL.md` first and run all pod commands via `Makefile` / `harness pod`.
   - **Model Releases, GGUF/Hub Uploads, Papers, Grants & Travel Budgets:** Read `/Users/mr_a_i/.gemini/config/skills/tenet-release-publishing/SKILL.md` first.
2. **Single Source of Truth (SSOT) & 90-Day PVR:**
   - `configs/project_facts.toml` + `pyproject.toml` + local GHSA receipts (`results/cve_hunt_*/verified_advisories/*/submitted_ghsa_receipt.json`) are the only canonical inputs. Never hand-edit `CITATION.cff`, `.zenodo.json`, or `src/sml/hub/citations.toml` — run `make sync-facts` and verify with `uv run pytest -q tests/test_ssot_consistency.py`.
   - Never expose unpatched (non-`published`) advisory repo slugs in code, docs, `site/`, papers, or grants — cite `GHSA-*` IDs and "withheld under 90d PVR" only.
3. **Delegation & Verification:**
   - Delegate `>150`-LOC code/test batches via `/opt/homebrew/bin/harness run` (`openrouter/deepseek/deepseek-v4.1-flash-1214` → `openrouter/z-ai/glm-5.3`), then review `git diff` and run `uv run ruff check`, `uv run pytest -q`, and a real zero-mock CLI/browser E2E check.
