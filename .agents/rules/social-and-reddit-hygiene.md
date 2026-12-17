---
trigger: always_on
description: Mandatory activation pointer to the social-distribution skill and deterministic draft linter for Reddit, X, LinkedIn, and Hugging Face posts.
---

# Small Model Lab — Social & Reddit Anti-Bot Guard (`social-distribution`)

Whenever drafting, editing, or reviewing comments or posts for **Reddit (`r/LocalLLaMA`, `r/LocalLLM`), X, LinkedIn, or Hugging Face** under `mr_andrey_isachenko` / `@mr-andrey-isachenko`:

1. **Read the `social-distribution` skill first:** `/Users/mr_a_i/Developer/personal/Small Model Lab/.agents/skills/social-distribution/SKILL.md`.
2. **Run the deterministic draft linter (`exit 0` required) BEFORE presenting any draft to the user:**
   `python3 .agents/skills/social-distribution/scripts/lint_social_draft.py --channel <reddit-comment|reddit-title|reddit-post|repo-card|x|linkedin|hf-post|show-hn> --file <draft>`
3. **No GitHub Link Posts on `r/LocalLLaMA` for repos `<500` stars:** direct `github.com` link posts are banned there (use `Images & Video` with `raw-terminal` >=21px font and zero 5x5 Sator ecosystem matrix, or `paper-chart` + Comment #1), and every GitHub-linking launch must pass `--channel reddit-title` + `--channel repo-card` first.
4. **Core invariants:** Zero inline backticks (`` ` ``) or em-dashes (`—`) in Reddit prose; zero `Title: explanation` (*"Thanks Claude"*) lists or `"Curious if..."` endings; **max 2–3 Reddit comments per evening** (spread out, **always** varying length, casing, apostrophes, and punctuation — never uniform `160–174`-char lowercase comma-spliced snippets); **always** state target placement (`в корень поста` vs `ответом на u/<nick>`); delete immediately if `u/stylome-ai-detection` flags a comment; prefer `Images & Video` + Comment #1 on `r/LocalLLaMA` launches to avoid `stylome-1.2-large` `selftext` false positives; never fake third-person endorsements of `Tenet`.
