---
name: tenet
description: Zero-download GGUF quantization & chat-template X-ray (tenet inspect), multi-slot VRAM/KV-cache sizing (tenet fit), zero-torch Python/SQL/MCP CWE AST sink auditing (tenet audit), and SFT/DPO dataset linting (tenet lint).
---

# Tenet — Zero-Torch Local LLM & Security Agent Skill

Installable skill for Claude Code, OpenCode, Codex, and Antigravity. Every command below runs
without PyTorch (`zero-torch`): `inspect` and `fit` fetch only small repository metadata/GGUF
headers, while `audit` and `lint` run locally in under a second on CPU.

## Quick Zero-Install Invocation (`uvx`, no PyTorch download)

Prefer `uvx --from tenet-lab tenet ...` (startup `<2s`, no global install) or substitute a local
`tenet ...` when `tenet-lab` is already installed.

### 1. Zero-Download GGUF Quantization & Chat-Template X-Ray

```bash
uvx --from tenet-lab tenet inspect <hf-repo-or-file.gguf> --require-tools --fail-on warn --json
```

Checks MoE router / `shared_expert` / MTP quantization bpw AND audits `tokenizer.chat_template`
for tool-call support, unbalanced `<think>` tags, and SSTI/poisoning without downloading model
weights (`0 GB` weights for Hugging Face repos).

Patch known Qwen3.6 / Gemma-4 chat-template bugs without touching tensor weights:

```bash
uvx --from tenet-lab tenet inspect <model.gguf> --fix-template -o fixed.gguf
uvx --from tenet-lab tenet inspect hf.co/<owner>/<repo>:<quant> --fix-ollama --in-place
```

### 2. Multi-Slot VRAM & KV-Cache Sizing (plus MoE Compaction Advice)

```bash
uvx --from tenet-lab tenet fit <hf-repo> --vram 24 --concurrency 4 --ctx-size 16384 --json
```

Calculates weights + multi-slot KV-cache for `llama-server -np 4` / `vLLM` and recommends the
exact MoE expert compaction if the model does not fit unpruned. For agent servers:
`uvx --from tenet-lab tenet llama-args <model> --agent opencode --concurrency 4`.

### 3. Zero-Torch CWE AST Sink Audit

```bash
uvx --from tenet-lab tenet audit ./src --scan-only --json
```

Deterministic `<1s` AST sink triage for Python, SQL, and MCP repositories covering
`CWE-89`, `CWE-22`, `CWE-918`, `CWE-639`, `CWE-78`, and `CWE-502`.

### 4. SFT/DPO Dataset Leakage & Slop Linter

```bash
uvx --from tenet-lab tenet lint ./dataset.jsonl --json
```

Flags prompt/completion leakage, benchmark contamination, and low-signal slop in SFT/DPO JSONL.

## JSON Decision Rules

Always parse stdout as JSON (add `--json`) and branch on structured fields instead of prose:

- **`tenet inspect`**
  - `verdict`: `"PASS"`, `"WARN"`, or `"CRITICAL"` from quantization + chat-template checks.
  - `findings`: list of `{severity, code, message}` items (`CRITICAL` for `router_overquantized` or `chat_template_poisoned`; `WARN` for `chat_template_no_tools`, `chat_template_unbalanced_think`, `chat_template_persona_or_bloat`, `shared_expert_low_bpw`, or `mtp_head_low_bpw`).
  - Exit `0`: clean for the requested gates. Exit `1`: failing findings (or warnings when
    `--fail-on warn` / `--require-tools` is set).
- **`tenet fit`**
  - `fits_unpruned`: `true` -> serve as-is with the requested VRAM, concurrency, and context.
  - `fits_after_compact`: `true` -> apply the recommended MoE expert compaction, then re-run `fit`.
  - Both `false` -> reduce `--ctx-size` / `--concurrency`, lower quantization, or use a larger GPU.
- **`tenet audit --scan-only`**
  - `findings`: AST sink hits with CWE ID, file, line, and severity; treat high/critical sinks as
    release blockers and patch or route them to human review.
  - Exit `0`: no findings at the configured threshold. Exit `1`: findings present.
- **`tenet lint`**
  - `findings`: dataset rows and rule IDs; fix or drop flagged rows before SFT/DPO training.
  - Exit `0`: clean dataset. Exit `1`: lint findings present.
- **Exit `78`**: configuration / environment error (bad arguments, unreadable input, or missing
  optional dependency). Do not treat `78` as a clean pass; surface the stderr message.

## Install into Coding Agents

- **Claude Code:** copy this file to `~/.claude/skills/tenet/SKILL.md`.
- **OpenCode:** copy to `~/.config/opencode/skills/tenet/SKILL.md` (or project `.opencode/skills/`).
- **Codex / Antigravity:** copy to the agent's skills directory, or reference this path directly.

Keep `tenet inspect` (with `--require-tools --fail-on warn`) and `tenet audit --scan-only` in the
agent's preflight loop before loading large weights or merging code.
