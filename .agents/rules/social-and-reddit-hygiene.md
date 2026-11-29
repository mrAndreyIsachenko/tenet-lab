---
trigger: always_on
description: Anti-bot, anti-stylometry, and brand-safety rules for Reddit (r/LocalLLaMA, r/LocalLLM), X, and LinkedIn drafts under the real-name mr_andrey_isachenko identity.
---

# Small Model Lab — Reddit & Social Anti-Bot Hygiene

Always enforce these constraints whenever drafting comments or posts for Reddit (`r/LocalLLaMA`, `r/LocalLLM`), X, or LinkedIn (full spec: `docs/specs/content-and-distribution-engine.md`):

1. **Real-Name Identity Protection (`u/mr_andrey_isachenko` == `@mr-andrey-isachenko`):**
   - Never treat the account as an anonymous burner. Never refer to `Tenet` models in fake third person; either own them transparently in first person (`I calibrated...`) when directly relevant or omit self-mentions entirely. Avoid outbound URLs in karma-building comments (prevents AutoMod shadow-filtering).
2. **Zero Backtick Spam & Zero Em-Dashes in Reddit Comments:**
   - **NEVER** wrap model names (`Qwen3 8B`, `GLM-5.3`), layer IDs (`L0`, `L12`), filenames (`procrustes.py`), or quant names (`Q4_K_M`) in Markdown backticks (`` ` ``) inside casual Reddit comments. Dense inline code spans and em-dashes (`—`) are the #1 visual trigger for `r/LocalLLaMA` bot accusations (`ban ts bot`) and `u/stylome-ai-detection`.
3. **Ban the 3-Beat "Hook + README Summary + Curious Question" Template:**
   - Never parrot 5–10 metrics/class names from OP's README into a 3–4 paragraph essay ending with *"Curious about..."* / *"Have you tested..."*.
   - Keep **80% of Reddit comments to 1–4 plain sentences (`20–75` words)** focused on **one** specific observation, trade-off, or fix, without an interview question tacked onto the end. Vary structure, sentence length, and casual casing across drafts.
4. **Profile Velocity Cap & Slop-Post Vet:**
   - Warn the user to cap substantive technical comments at **2–3 per hour** (never 5 uniform multi-paragraph comments back-to-back in profile history).
   - Vet target repos/posts for LLM-slop/LARP signals before praising them: writing detailed praise under a suspicious/AI-written post makes regulars mistake you for OP's sockpuppet bot.
5. **LinkedIn & X Formatting Guards:**
   - LinkedIn: pure plain text (`0` asterisks `*`, `0` backticks `` ` ``, `0` `#hashtags`). X: `0` outbound URLs and `0` `#hashtags` in the main post (links go in Reply #1).
