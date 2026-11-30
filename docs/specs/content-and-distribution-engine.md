# Content & Distribution Engine Specification

- **Status:** `ready`
- **Source:** `eca66719-8d8a-4107-b8b0-1f85502c6af3`
- **Scope:** Social distribution (`X`, `LinkedIn`, `r/LocalLLaMA`), visual social cards (`1600x900`), and Hugging Face Hub above-the-fold conversion (`model_card.py`, `refresh_hub_cards.py`).

---

## 1. Empirical Baseline & Root-Cause Diagnosis

Live telemetry from `mr-andrey-isachenko` after the first 13 days on Hugging Face (`2026-11-16` → `2026-11-29`):

| Metric | Observed Value | Root-Cause Signal |
| :--- | :---: | :--- |
| **Total 30d Downloads (`28` repos)** | **`32,684`** | Strong organic demand for CKA-protected uncensored/unslop GGUFs. |
| **`Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF`** | **`11,774` dl** | Exact upstream model name + `Abliterated` + `GGUF` launched on a hot MoE wave. |
| **`Tenet-32B-Qwen3-Unslop-v2`** | **`475` dl** | Lab brand placed ahead of upstream search query; older saturated base model. |
| **Total Hub Likes (`28` models + `2` Spaces)** | **`12` likes / `5` followers** | `0.036%` like-per-download rate: model cards bury quickstarts/benchmarks under prose & safety boilerplate and have zero solo-lab support CTA. |
| **HF Short Post (`posts/.../429888060235794`)** | **`58` views / `0` reactions** | `huggingface.co/posts` has near-zero organic reach (`20–115` views globally). |
| **HF Community Blog (`tenet-v2-...`)** | **`1` upvote** | Academic 3,500-word wall of LaTeX without synchronized `r/LocalLLaMA` launch velocity. |

### Five Anti-Patterns Eliminated by This Spec

1. **Internal lab jargon in the first 2 lines:** Never open a social post with `Tenet v2/v3`, `H18/H21`, `Lancet`, `Strata`, `Modified Gram-Schmidt`, or `Row Crest < 25`. Always open with the **upstream model name readers already care about** (`Qwen3.6-35B-A3B`, `GLM-4.7-Flash`) or a **concrete engineering paradox / cost number** (`-9 pts MMLU-Pro drop`, `$1.75` calibration on `H200`).
2. **Multi-model changelog dumps:** Never cram 5–6 models, 20 `± SE` benchmark cells, quantization internals, and cloud Terraform details into a single post. Decompose every wave into **1 Post = 1 Story = 1 Visual Proof**.
3. **Raw Markdown syntax on LinkedIn:** LinkedIn does **not** parse `**bold**`, `` `inline code` ``, or Markdown tables. Emitting asterisks and backticks on LinkedIn signals unedited LLM output and kills dwell time.
4. **External links & 6-tweet threads on X:** X penalizes outbound URLs in the main tweet body and throttles multi-tweet threads from small accounts. Publish **standalone high-dwell single posts (`600–1,100` chars) + 1 mobile-readable `1600x900` image**, placing links in **Reply #1** after publishing.
5. **Corporate "We" voice & emoji-numbered lists (`1️⃣ 2️⃣ 3️⃣`):** Write in direct first-person (`I`) as an independent solo researcher running reproducible `n=3,566` evaluations and publishing honest negative results.

---

## 2. End-to-End Distribution Pipeline

```mermaid
flowchart LR
    Wave["Model Wave / Experiment (e.g. Tenet v3 MoE)"] --> Split["Story Splitter (3 Atomic Angles)"]
    Split --> P1["Angle A: Hot Model IQ Recovery (X + r/LocalLLaMA)"]
    Split --> P2["Angle B: Solo-Lab GPU Economics (LinkedIn + X)"]
    Split --> P3["Angle C: Counter-Intuitive Failure Lesson (X + HF Article)"]
    P1 --> Card1["1600x900 Mobile Visual Card (<= 25 words, >= 42px title)"]
    P2 --> Card2["1600x900 Infra Pipeline Card ($1.75 / $0 Idle)"]
    P3 --> Card3["1600x900 Before/After Failure Card"]
    Card1 & Card2 & Card3 --> Hub["HF Above-the-Fold Funnel (10s Ollama + 3-Way Delta + Like/Follow CTA)"]
```

---

## 3. Channel Contracts & Hard Constraints

### 3.1 X / Twitter (Cold-Start Growth + Bookmark Optimization)
- **Format:** Standalone single post (`600–1,100` characters) + 1 `1600x900` PNG attachment.
- **First 2 lines (`<= 160` chars):** Name the hot upstream model + state the painful failure mode (`-9.0 pts` reasoning drop on popular abliterated weights). Zero internal codenames.
- **Body:** 3 short paragraphs explaining *why* naive abliteration breaks + *what* changed (`90.1%` cold experts untouched, `FP16` router gates) + 3 clean bullet metrics + 1-line `ollama run` command (triggers **Bookmarks**, the highest-weighted positive signal in X's ranker).
- **Links & Hashtags:** **0 outbound URLs** and **0 `#hashtags`** in the main post. Post HF Collection / GitHub links in **Reply #1**.
- **70/30 Distribution Rule:** Spend 70% of X effort posting concise benchmark reply-cards under high-traffic launch threads (`@Alibaba_Qwen`, `@vllm_project`, `@ggerganov`, `@MistralAI`, `@UnslothAI`, `@nebiusai`) within 24 hours of upstream drops.

### 3.2 LinkedIn (English Audience — `7,800` Followers)
- **Format:** Pure plain text (`900–1,600` characters). **Zero** `*`, `**`, `` ` ``, Markdown links `[text](url)`, `#hashtag` blocks, or `1️⃣` emojis. Use simple Unicode bullets (`•` or `—`) and blank lines for scannability.
- **Above-the-"…see more" Hook (`<= 180` chars, first 2 lines):** Frame an engineering/production trade-off or solo-lab economics hook relevant to CTOs, AI leads, and senior engineers.
- **Voice:** First-person (`I`), candid engineering narrative (including what broke first and how much GPU compute actually cost).
- **Attachment & Link:** Attach 1 high-contrast `1600x900` PNG card (or 4-slide PDF carousel). Put the Hugging Face / GitHub URL in the **first comment** (or a single bare URL on the very last line).

### 3.3 Reddit (`r/LocalLLaMA` / `r/LocalLLM`) Anti-Bot & Brand-Safety Contract
- **Identity (`u/mr_andrey_isachenko`):** Tied 1:1 to Hugging Face `@mr-andrey-isachenko`. Never astroturf `Tenet` in third person; either disclose first-person authorship when relevant or omit self-mentions completely. Omit raw `https://` links in regular comments to avoid AutoMod filters.
- **Zero Markdown Backtick Spam:** Never wrap model names, layer numbers (`L0`), quant tags (`Q4_K_M`), or filenames (`procrustes.py`) in inline backticks (`` ` ``) in casual comments; zero em-dashes (`—`). Heavy backtick density triggers `r/LocalLLaMA` bot callouts and `u/stylome-ai-detection`.
- **Anti-Template & Length Rule:** Ban `Title: explanation` colon-headed lists (*"Thanks Claude"* tell) and the 3-part *"Praise hook → dense README metric dump → 'Curious if you tried X?' question"* formula. Keep **80% of comments to 1–4 plain sentences (`20–75` words)** making **one** sharp point, with varied rhythm/casing and no mandatory trailing question.
- **Profile Velocity & Slop Vet:** Cap substantive comments at **2–3/hour** so profile history never resembles an automated repo-summarizer. Vet target posts/repos for LLM-LARP/slop before praising them (enthusiastic summaries under slop posts look like sockpuppets).

### 3.4 Visual Social Cards (`1600x900` PNG — `scripts/hub/generate_social_cards.py`)
- **Canvas:** `1600x900` (`16:9`), rendered deterministically via headless Chromium HTML/CSS (`deviceScaleFactor=2` or native `1600x900`).
- **Mobile Readability Gate:**
  - Headline font size `>= 52px` bold; bar labels `>= 28px`; numeric callouts `>= 44px`; footer `>= 22px`.
  - Maximum **30–35 words** across the entire card (no tiny pills, no `H15/H16/H18` tags, no dense paragraphs).
  - High-contrast dark slate palette (`#0B0F17` background, `#F8FAFC` primary text, `#EF4444` naive failure accent, `#10B981` Tenet recovery accent, `#38BDF8` technical highlight).

### 3.5 Hugging Face Hub Above-the-Fold Conversion (`src/sml/hub/model_card.py`)
- **Repository Naming (`-GGUF`):** Always keep exact upstream search tokens (`Tenet-<ExactUpstreamModelName>-Abliterated-Unslop-v<N>-GGUF`).
- **First Screen (Above the Fold — before scrolling on desktop):**
  1. **1-sentence reader-centric summary** naming `{base_model}` and the exact guarantee (de-refusal & de-slop *without* the 6–10 pt reasoning tax, `<think>` corruption, or MoE router drift).
  2. **Solo-Lab ❤️ Like & Follow Callout:** Direct, human note explaining that an independent 1-person lab calibrates and runs full `3,566`-prompt `vLLM` OpenEvals on these checkpoints, inviting users to click **❤️ Like** and **Follow `@mr-andrey-isachenko`** to prioritize upcoming models.
  3. **10-Second Copy-Paste Run Block** (`ollama run hf.co/...:Q4_K_M` / `vllm serve`) + Official CKA-GGUF warning against generic uniform bot quants.
  4. **Headline Benchmark Delta (`Base vs Naive vs Tenet`)** promoted ahead of long linear-algebra theory and legalistic scope boilerplate (`## Intended Use & Safety Alignment Scope` moves below deployment/quickstart).
