---
trigger: always_on
description: Mandatory activation pointer to the social-distribution skill and deterministic draft linter for Reddit, X, LinkedIn, and Hugging Face posts.
---

# Small Model Lab — Social & Reddit Anti-Bot Guard (`social-distribution`)

Whenever drafting, editing, or reviewing comments or posts for **Reddit (`r/LocalLLaMA`, `r/LocalLLM`), X, LinkedIn, or Hugging Face** under `mr_andrey_isachenko` / `@mr-andrey-isachenko`:

1. **Read the `social-distribution` skill first:** `/Users/mr_a_i/Developer/personal/Small Model Lab/.agents/skills/social-distribution/SKILL.md`.
2. **Run the deterministic draft linter (`exit 0` required) BEFORE presenting any draft to the user:**
   `python3 .agents/skills/social-distribution/scripts/lint_social_draft.py --channel <reddit-comment|reddit-post|x|linkedin|hf-post> --file <draft>`
3. **Core invariants:** Zero inline backticks (`` ` ``) or em-dashes (`—`) in Reddit prose; zero `Title: explanation` (*"Thanks Claude"*) lists or `"Curious if..."` endings; 80% of Reddit comments <= 4 plain sentences (`20–85` words, max 2–3/hr); prefer `Images & Video` + Comment #1 on `r/LocalLLaMA` launches to avoid `stylome-1.2-large` `selftext` false positives; never fake third-person endorsements of `Tenet`.
