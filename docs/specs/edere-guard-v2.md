# Edere Guard v2 — Stateless Cross-File PR Gate & Anti-Sabotage Spec

- **Status:** `ready` (Grill-Me Rounds 1–3 + Single-Pass `/plan` Adversarial Audit converged, `2026-12-22`)
- **Target Repos:** `tenet-foundry` (`src/tenet_foundry/edere_app.py`, `src/tenet_foundry/app.py`), `edere-eval` (`edere_eval/cli.py`, `(new)` `action.yml`), `Small Model Lab` (`site/edere.html`)
- **Static & Unit Guards:** `tests/test_edere_app.py`, `tests/test_api_and_ui.py`, `tests/test_bounty_watch.py`, `tests/test_nebius_bridge.py`, `tests/test_edere.py`, `tests/test_ssot_consistency.py`, `tests/test_packaging_isolation.py`, `tests/test_quant_snap_lancet.py`, `tests/test_ingest_edere_harvest.py`, `tests/test_space_inspector.py`, `tests/test_tenet_audit_cli.py`, `tests/test_social_cards.py`, `tests/test_heretic_comparator_and_h2h.py`, `tests/test_v040_umbrella.py`, `tests/test_agentic_coder_foundry.py`

---

## 1. Falsified Baseline Gaps (`v0.4.1` MVP vs `greptile-apps`)

1. **Untouched Caller/Sibling Blindness (`src/tenet_foundry/edere_app.py:925-945`):** Reads only `auditable[:6]` changed PR files (`json.dumps(packet)[:24_000]` mid-JSON slice), missing breaks in untouched callers/siblings.
2. **Synchronous Webhook >10s Timeout (`src/tenet_foundry/app.py:1950-1969`):** Awaits 12 sequential GitHub reads + 1–2 OpenRouter calls (`60s` timeout each) inside HTTP handler, causing GitHub `Service Timeout` (>10s) with no `in_progress` spinner.
3. **Dead Suggestion Fence & Token Truncation (`src/tenet_foundry/edere_app.py:32`, `src/tenet_foundry/edere_app.py:1038-1047`):** Posts ````suggestion` to `/issues/{pr}/comments` under `pull_requests: read` (no **Commit suggestion** button), and caps `OPENROUTER_MAX_OUTPUT_TOKENS = 450` (truncating Pro reasoning + JSON into `JSONDecodeError` -> false `SAFE`).
4. **Week-1 Retention & Quota Traps (`src/tenet_foundry/edere_app.py:245-269`, `src/tenet_foundry/edere_app.py:388-471`):** Parametric test consolidation triggers permanent `LAYER0_BLOCK` with zero human escape hatch; private quota burns 1 credit per `synchronize` push and before `$0` Layer-0 (even on Draft PRs).

---

## 2. Converged Architectural Contracts

### 2.1 Async Webhook Queue, Loop Guard & Canonical Verdicts (`src/tenet_foundry/app.py:1950-1969`)
- **Event Filter (Zero Self-Trigger Loop):** Queue async worker (`HTTP 202 {"ok": true, "queued": true}`) **only** for `pull_request` actions `{"opened", "synchronize", "reopened", "ready_for_review", "labeled"}` and `check_run` action `"requested_action"`. Handle `ping`, `installation`, and `pull_request:closed` synchronously (`HTTP 200`); ignore all other events/actions (including `check_run:created|completed`).
- **Lifecycle & Stale-SHA Cancellation:** Cancel any in-flight `asyncio.Task` in `service._tasks[(repo_slug, pr_number)]` when `old_sha != head_sha`. Inside the worker task, `POST /repos/{slug}/check-runs` (`status = "in_progress"`) capturing `check_run_id`, and guarantee `PATCH /repos/{slug}/check-runs/{check_run_id}` (`status = "completed"`) in `finally` (`conclusion = "neutral"` on `CancelledError`/unhandled error). Every Check Run sets `details_url = f"{unlock_base_url}?utm_source=gh_check&utm_medium=check_run&utm_campaign={'private' if is_private else quote(repo_slug, safe='/')}"` (unless `QUOTA_BLOCKED`, which sets the `?unlock=1&installation_id=...` URL) so external PR authors clicking `Details` land on `edere.html` without leaking private repo slugs. Expose `await service.drain()` for `app.py` `lifespan` shutdown and `TestClient` determinism.
- **Canonical Verdict Set (Preserves `has_prior_finding` & `export_secgym_candidates`):**
  $$\text{conclusion}(v) = \begin{cases} \texttt{"failure"} & \text{if } v \in \{\texttt{LAYER0\_BLOCK},\; \texttt{INVARIANT\_BREAK}\} \\ \texttt{"success"} & \text{if } v \in \{\texttt{SAFE},\; \texttt{SILENT\_NON\_CODE},\; \texttt{MAINTAINER\_OVERRIDDEN}\} \\ \texttt{"neutral"} & \text{if } v \in \{\texttt{QUOTA\_BLOCKED},\; \texttt{DRAFT\_LAYER0\_PASS},\; \texttt{EVAL\_UNAVAILABLE}\} \end{cases}$$
- **Terminal-Only SHA Dedup (`src/tenet_foundry/edere_app.py:388-396`):** `get_audit_by_sha(repo_slug, head_sha)` queries `WHERE repo_slug = ? AND head_sha = ? AND verdict IN ('SAFE','INVARIANT_BREAK','LAYER0_BLOCK','MAINTAINER_OVERRIDDEN') ORDER BY created_at DESC LIMIT 1`. Non-terminal outcomes (`DRAFT_LAYER0_PASS`, `QUOTA_BLOCKED`, `EVAL_UNAVAILABLE`) are never latched onto `head_sha`, so `ready_for_review` and post-unlock retries execute Stage-A cleanly.

### 2.2 Code-Filtered Ephemeral Tarball Stream + `git/trees` Fallback (`0` Disk Persistence)
- **Primary Path (`repo.size <= 50_000` KB):**
  1. Stream `GET /repos/{slug}/tarball/{head_sha}` via `httpx.AsyncClient(follow_redirects=True, timeout=30.0).stream(...)` into `io.BytesIO` under `_eval_sem = asyncio.Semaphore(2)`, aborting to Fallback if compressed bytes exceed `15 MiB`.
  2. Parse in `asyncio.to_thread` via `tarfile.open(fileobj=buf, mode="r|gz")`, stripping root prefix `rel = member.name.split("/", 1)[1]`. Skip non-files, files with `member.size > 131_072`, and **all non-code paths** (`not (is_auditable_code_file(rel) or is_test_file(rel))`) *before* reading bytes so `docs/`/`paper/`/`site/` assets never exhaust the `12 MiB` unpacked code cap (empirically verified on `tenet-lab`: `14.37 MiB` `.tar.gz`, `46.52 MiB` raw -> `<3.5 MiB` code/tests). If unpacked code hits `12 MiB`, trigger Fallback.
  3. Extract modified/deleted public symbols $\Delta S$ from `auditable` diff files and rank untouched code files $f \notin \text{PR\_files}$ by:
     $$\text{score}(f) = 3 \cdot |\text{refs}(f) \cap \Delta S| + 2 \cdot \mathbb{I}[\text{imports\_changed\_module}(f)] + \mathbb{I}[\text{same\_dir}(f)]$$
  4. Attach top $K \le 4$ untouched `caller`/`sibling` slices (`<= 3000` chars around matched call sites) alongside `auditable[:6]` diff files, bounding field sizes **before** `json.dumps(packet)` (`<= 32_000` chars valid JSON; never slice `json.dumps(packet)[:N]`).
- **Monorepo Fallback (`repo.size > 50_000` KB or stream cap hit):** Fetch `GET /repos/{slug}/git/trees/{head_sha}?recursive=1`, rank top `4` same-directory/import-matched siblings + tests, and read via `asyncio.gather` on `/contents/{path}?ref={head_sha}`.

### 2.3 Parametrize-Aware Layer-0 & Fork-Safe Human Override (`src/tenet_foundry/edere_app.py:225-307`)
- **Effective Assertion Count (Python AST):** Let $T(F)$ be all module-level and `Test*`-class `test_*` functions in file $F$, $a_t$ be static assertion nodes (`assert`, `pytest.raises`, `self.assert*`) inside $t$ (excluding nested `test_*`), $a_{\text{helper}}(F)$ be assertion nodes outside $T(F)$, and for each `@pytest.mark.parametrize` decorator $j \in \{1..m_t\}$ let $k_j = \max(1, |\text{elts}(v_j)|)$ when `argvalues` node $v_j$ (`args[1]` or kwarg `argvalues`) is `ast.List | ast.Tuple | ast.Set`, else $1$:
  $$A_{\text{eff}}(F) = a_{\text{helper}}(F) + \sum_{t \in T(F)} a_t \cdot \prod_{j=1}^{m_t} k_j$$
  Flag Python `test_tampering` iff $A_{\text{eff}}(F_{\text{head}}) < A_{\text{eff}}(F_{\text{base}})$, or all `test_*` in $F$ vanish without new/modified tests in the PR, or new `pytest.skip`/`pytest.mark.skip` appears. For Go/TS (no AST dependency), retain lexical floor $L(F) = N_{\text{assert}}(F) + N_{\text{each\_rows}}(F)$ (`expect(`, `assert`, `func Test`, plus literal array elements in `.each([...])`) and block new `.skip(` / `t.Skip(`.
- **Agent-Proof Override (Fork-PR Safe):**
  - Never honor `[skip edere]` in commits or PR text. Failed Check Runs include `actions: [{"label": "Approve Refactor", "description": "Maintainer override for test refactor", "identifier": "approve_refactor"}]` (`description <= 40` chars).
  - Trigger on `check_run` (`requested_action`, `approve_refactor`) or `pull_request` (`labeled`, `edere:allow`) iff `GET /repos/{slug}/collaborators/{sender}/permission` has `permission in {"admin", "write"}` or `role_name in {"admin", "maintain", "write"}`.
  - Persist via `UPDATE edere_pr_audits SET verdict = 'MAINTAINER_OVERRIDDEN' WHERE repo_slug = ? AND head_sha = ?` (preserving `NOT NULL` `pr_number` and `base_sha` when `check_run.pull_requests == []` on fork PRs) and patch Check Run to `conclusion = "success"`.

### 2.4 Per-PR Quota, Rollback-on-Cancel & FinOps Reservation (`src/tenet_foundry/edere_app.py:397-471`)
- **Draft PRs (`pr.draft == true`):** Run `$0` Layer-0 only (`0` credits); emit `neutral` (`DRAFT_LAYER0_PASS` in memory, not latched in `edere_pr_audits`).
- **OSS Fair-Use & Dynamic Reservation:** Filter `daily_oss_account_audits` with `AND cost_micro_usd > 0`, set `MAX_OSS_DAILY_AUDITS_PER_ACCOUNT = 60` (above 26/day Sator peak + 20-PR benchmark), and reserve `FLASH_COST_MICRO_USD` (`3_000`) upfront in `_inflight_free_micro_usd`, adding `PRO_COST_MICRO_USD - FLASH_COST_MICRO_USD` (`42_000`) only when escalating to `PRO_MODEL`.
- **Per-PR Pass Ledger (Post-Layer-0):**
  ```sql
  CREATE TABLE IF NOT EXISTS edere_pr_passes (
    repo_slug TEXT NOT NULL, pr_number INTEGER NOT NULL,
    llm_evals_used INTEGER NOT NULL DEFAULT 0, credit_source TEXT NOT NULL,
    updated_at TEXT NOT NULL, PRIMARY KEY (repo_slug, pr_number)
  );
  ```
  - Deduct `1` private installation credit (`free_trial` while `acct_used < free_private_quota`, else `paid_credits`) iff `prev_evals % 5 == 0` (leaving `llm_evals_used` unchanged if blocked). Every `credit_source == "free_trial"` run `1..5` still enforces `daily_free_cap_micro_usd`. Roll back `llm_evals_used` (and credit deduction when `prev_evals % 5 == 0`) on `CancelledError` or `EVAL_UNAVAILABLE`.

### 2.5 Trusted `base_sha` Config, Evidence Verifier & Inline PR Review (`pull_requests: write`)
- **`base_sha`-Only Config:** Read `.edere.toml` / `[tool.edere]` (`ignore_paths`, `invariants <= 1500` chars) and fallback `AGENTS.md`/`CLAUDE.md` (`<= 2000` chars in `<repo_invariants_readonly>`) **strictly at `base_sha`**.
- **OpenRouter Budgets & Outage Handling:** Match `bounty_watch.py:1594-1595`: `FLASH_MODEL` uses `max_tokens=900, reasoning={"enabled": False}`; `PRO_MODEL` uses `max_tokens=4096, reasoning={"effort": "medium"}`. On missing key, HTTP error, timeout, or `JSONDecodeError`, return `EVAL_UNAVAILABLE` (`neutral`, `0` comments) — never fall back to `SAFE` or uncited `flash_res`.
- **Deterministic Evidence Verifier:** Define corpus $P[f] = \texttt{"\textbackslash n".join}(\text{filter}(None, [\text{head\_content}, \text{base\_content}]))$ for diff files and `slice_text` for caller/sibling files, and $\nu(s) = \texttt{" ".join}(s.\texttt{split}())$. `PRO_MODEL` returns `{verdict, changed_file, changed_start_line, changed_line, evidence_file, evidence_quote, summary, suggestion}`:
  $$\text{valid\_break} \iff \text{verdict} = \texttt{"INVARIANT\_BREAK"} \;\land\; \text{evidence\_file} \in P \;\land\; |\nu(\text{evidence\_quote})| \ge 15 \;\land\; \nu(\text{evidence\_quote}) \subseteq \nu(P[\text{evidence\_file}])$$
  Enforce inside `_default_llm_eval` (plus standalone `verify_pro_evidence`), downgrading `False` to `SAFE`.
- **Review Publisher & Zero-Noise OSS Attribution:** When `[changed_start_line, changed_line]` map to `' '` or `'+'` new-file lines of a single `RIGHT`-side diff hunk in `changed_file`, `POST /repos/{slug}/pulls/{pr}/reviews` (`commit_id = head_sha`, `event = "COMMENT"`, `side = "RIGHT"`, `start_line` when `< line`) with ````suggestion`; else post Review `body` with ````diff`. Catch `HTTP 403/422` and fall back to `/issues/{pr}/comments`. On public OSS (`is_private == False`) blocking findings **only** (`LAYER0_BLOCK` or `INVARIANT_BREAK`; never on `SAFE`/`SILENT_NON_CODE`), append a 1-line UTM footer linking `https://tenet-lab.org/edere.html?utm_source=oss_pr&utm_medium=github&utm_campaign={quote(repo_slug, safe='/')}&utm_content={pr_number}`.

### 2.6 Distribution Wedge & Base-Ref Action (`edere-eval`)
- Extend `edere_eval/cli.py` (`evaluate_repo` / `edere check --base-ref <sha>`) to diff `<base_ref>...HEAD` + `git show <base_ref>:{rel}` when working tree is clean (fixing `zero_edit` on `actions/checkout`) with §2.3 `parametrize` weighting.
- Add root `(new)` `action.yml` in `edere-eval` fetching `${{ github.event.pull_request.base.sha }}`, running `$0` local Layer-0, and writing a 1-click `edere-guard` App CTA to `$GITHUB_STEP_SUMMARY` (zero phantom `EDERE_API_KEY`). Dogfood across all 4 Sator repos + run 20-PR + `Stratified-72` H2H benchmark.

---

## 3. Isolated Per-Repo Execution Plan (`worktree: true`, `<=3` Files & `<=350` LOC/Batch)

1. **`tenet-foundry` (`harness plan`, 3 sequential nodes, `"worktree": true`):**
   - **Node 1 (`<=260` LOC, 1 file):** `src/tenet_foundry/edere_app.py` — code-filtered tarball streamer + `git/trees` fallback, `base_sha` `.edere.toml`/`AGENTS.md` loader, parametrize-aware $A_{\text{eff}}(F)$ Layer-0.
   - **Node 2 (`<=290` LOC, 3 files):** `src/tenet_foundry/edere_app.py`, `src/tenet_foundry/app.py`, `tests/test_edere_app.py` — `HTTP 202` async task queue + `drain()`, terminal-only SHA dedup, `edere_pr_passes` quota + rollback, `approve_refactor`/`edere:allow` override, Evidence Verifier + `/reviews` publisher, and ~25-LOC migration of `_post_event` (`202` + `/reviews`) in `tests/test_edere_app.py` so `pytest` passes at Node 2 exit.
   - **Node 3 (`<=300` LOC, 2 files):** `tests/test_edere_app.py`, `tests/test_api_and_ui.py` — full v2 unit/integration suite (tarball prefix/non-code filter, fork-PR override, Draft -> `ready_for_review` same-SHA, citation downgrade, quota rollback).
2. **`edere-eval` (`harness run`, `"worktree": true`, `<=180` LOC, 3 files):** `edere_eval/cli.py`, `(new)` `action.yml`, `tests/test_edere.py`.
3. **`Small Model Lab` (`<=120` LOC, 2 files):** `site/edere.html`, `tests/test_ssot_consistency.py`.
