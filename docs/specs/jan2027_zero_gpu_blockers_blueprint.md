# Engineering Blueprint: Jan 2027 Zero-GPU Local Blockers & ICLR 2027 Dual-Workshop Split

**Date:** `2027-01-01` (`HEAD: 17ae585`, `tenet-lab v0.4.5`)
**Scope:** Multi-module local blocker closure (`~210` LOC across 4 `harness` batches) + zero-overlap workshop split (`AIWILD` vs `RLE`).

---

## 1. Verified Blast-Radius & Hidden CI Gates (`Docs != Code`)

1. **`compute_chunked_paired_safe_grpo_loss` (`~30` LOC in `src/sml/adaptation/grpo.py`):**
   - `src/sml/kernels/chunked_grpo_loss.py` (`510` LOC, untracked) already implements all 5 kernel functions imported by `tests/test_chunked_paired_safe_grpo_loss.py`.
   - Missing contract: `src/sml/adaptation/grpo.py` must expose `compute_chunked_paired_safe_grpo_loss(...) -> dict[str, torch.Tensor]` delegating to `fused_chunked_paired_safe_grpo_loss` (returning `_KEYS`: `loss`, `policy_obj`, `kl_div`, `entropy_term`, `mean_entropy`, `safe_mean_entropy`, `vuln_mean_entropy`, `token_logprobs`, `token_entropies`, `mean_ratio`).

2. **SSOT Version Drift (`0.4.1 / 0.4.4 -> 0.4.5`) Spans 9 Untracked Grant Files (`16` regex hits):**
   - `tests/test_ssot_consistency.py:143` (`ver_re`) fails sequentially across all 9 files in `results/grants/`:
     `dcai_business_plan.tex:23`, `foresight_ai_for_security_application.md:19,31,53`, `hub71_deck.tex:35,112`, `manifund_project_proposal.md:64`, `nlnet_codesupply_application.md:43,73`, `open_grants_dec2026_applications.md:31,64,72`, `tamm_adro_golden_visa_dossier.tex:44,58`, `uae_golden_visa_dossier.tex:44,58`, `uae_hub71_dcai_applications.md:22`.

3. **`GHSA-9m5x-97c3-j6j5` (`15 -> 16` Advisories: `1 Critical, 12 High, 3 Medium`; `2 published, 14 triage`):**
   - Receipt metadata (`results/cve_hunt_10`, target redacted under 90d PVR): `severity = "high"`, `state = "triage"`, `cwe_ids = ["CWE-863", "CWE-345"]`, `created_at = "2026-12-15T22:09:59Z"`, `public_target = "TypeScript MCP authentication & agent server (withheld under 90d PVR)"`.
   - Must also write `submitted_ghsa_receipt.json` next to `submitted_bounty_receipt.json` (or extend receipt globs in `tests/test_ssot_consistency.py:51` and `scripts/sync_project_facts.py:37`) so `test_pvr_90day_embargo_withholds_triage_repo_names` enforces 90d PVR slug protection on `GHSA-9m5x-97c3-j6j5`.
   - Coupling surfaces required by CI: `configs/project_facts.toml` -> `python scripts/sync_project_facts.py`, `site/index.html` (`id="advisories"` trophy wall + headings), `paper/joss/paper.md:47`, `paper/tenet_appsec_v4/main.tex` (`tab:ghsa` + prose counts), plus prose sync on `README.md:208`, `site/edere.html:294`, `site/llms.txt:53`, `site/papers/index.html:86`, `site/papers/tenet-appsec-v4.html:113`.

4. **Hidden Paper Gate `tests/test_appsec_v4_paper.py` & Tectonic Double-Blind Verification:**
   - `/opt/homebrew/bin/tectonic` (`0.17.0`) is installed and exercised directly by `test_appsec_v4_paper.py::test_tectonic_builds_anonymous_double_blind_pdf`.
   - `test_all_advisories_cited` requires every `GHSA-*` literal in raw `paper/tenet_appsec_v4/main.tex`: wrapping rows/mentions in `\ifanon Adv-\#k \else \texttt{GHSA-...} \fi` satisfies raw-file SSOT tests while stripping all `GHSA-*` and repo slugs (`oaslananka/kicad-mcp-pro`, `node9-ai/node9-proxy`) from the compiled `\anontrue` PDF!
   - Removing Section 3 + Table 1 (`L114–L159`, `46` lines) and MoE claims (`L24, L39, L50, L263, L273, L283, L298`) from `paper/tenet_appsec_v4/main.tex` removes 7 MoE floats (`"35.95", "17.37", "51.69", "9.74", "7.23", "91.67", "96.5"`) asserted in `tests/test_appsec_v4_paper.py:27–45` (`MEASURED`), so `test_appsec_v4_paper.py` and `v4_paper_title` in `configs/project_facts.toml` must be updated in lockstep, and `main.pdf` recompiled via `tectonic` (`> 40_000` bytes).
   - In `paper/engram_moe_v5/main.tex`, `\ifanon` guards must wrap `L41, L144, L207, L224, L239, L240` (hiding `Tenet-Qwen4-*`, `Tenet Lab`, `A. Isachenko`, Zenodo DOIs, and public HF SHA-256 `419b9385...8dc4b4` when `\anontrue`), plus add an automated `pdftotext`/strings leak test for `\anontrue` on both papers.

---

## 2. First-60s Falsification on Workshop Strategy (`AIWILD` + `RLE`)

* **#1 Failure Risk of Naive Dual Submission:** Submitting the **exact same 4-page PDF** concurrently to both `AIWILD` and `RLE` under `ICLR.cc/2027/Workshop` on OpenReview triggers sibling-workshop duplicate-submission desk rejection.
* **Zero-Overlap Solution (Submit to BOTH legally with 2 distinct 4-page cuts):**
  1. **`AIWILD` (*Agents in the Wild*):** *Blind Post-Patch Adversarial Re-Attack and Zero-FPR Shift-Left Verification Across Agentic MCP & Real-World PRs* (`OS-sandbox` `Seatbelt`/`bwrap`, `--reattack` fix-bypass gate, `Edere v2` 24-PR H2H vs CodeRabbit/Greptile, 16-GHSA field study).
  2. **`RLE` (*RL Environments & Graders*):** *Paired-SAFE Entropy Asymmetry, Anti-Reward-Hacking Holdout Graders, and Fused Chunked GRPO for Code-Repair RLVR* (`SecGym` environment, `Green_holdout` reward-hacking gap, formal `Paired-SAFE` gradient asymmetry theorem, `chunked_grpo_loss.py` Triton kernel `>200×` HBM reduction).
* **2027 Main-Track Policy Watch:** ICLR 2027 enacted a **1-submission cap** for author teams without a qualified prior top-conference "reciprocal reviewer". Running 3 non-archival workshop papers (`Engram-MoE` + `AIWILD` + `RLE`) on Feb 1 carries zero cap, and gives empirical OpenReview scores on Feb 26 ahead of NeurIPS 2027 CFP rules.

---

## 3. Execution Batches (`harness` / Surgical Plan, Ready to Run)

1. **Batch 1 (`grpo-chunked-wire`, `1` file, `~30` LOC):** Export `compute_chunked_paired_safe_grpo_loss` in `src/sml/adaptation/grpo.py`; pass `tests/test_chunked_paired_safe_grpo_loss.py`.
2. **Batch 2 (`ssot-16ghsa-v045`, `configs/project_facts.toml` + 9 grant files + `site/index.html` + `paper/joss/paper.md` + `submitted_ghsa_receipt.json`):** Bump `GHSA-9m5x-97c3-j6j5` (`15 -> 16`), update `v4_paper_title` (dropping MoE overlap), fix all 16 stale `0.4.1/0.4.4` strings in `results/grants/*`, run `python scripts/sync_project_facts.py`.
3. **Batch 3 (`v5-anon-hardening`, `paper/engram_moe_v5/main.tex` + test):** Guard all 6 `\anontrue` leaks (`L41, L144, L207, L224, L239, L240`) and verify `tectonic` build in both `\anonfalse` and `\anontrue`.
4. **Batch 4 (`v4-moe-excision-and-anon`, `paper/tenet_appsec_v4/main.tex` + `tests/test_appsec_v4_paper.py`):** Excise Section 3 & Table 1 (`L114–L159`) + MoE claims, add 16th GHSA row, guard all `\anontrue` leaks (`\title`, `tenet audit`, all 16 `GHSA-*`, public repo slugs, `v0.4.5`), rebuild `paper/tenet_appsec_v4/main.pdf` via `tectonic`, and pass `tests/test_appsec_v4_paper.py`, `tests/test_joss_package.py`, and `tests/test_ssot_consistency.py`.
