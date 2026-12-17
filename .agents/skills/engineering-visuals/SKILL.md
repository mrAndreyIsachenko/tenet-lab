---
name: engineering-visuals
description: >-
  Anti-slop visual generator and linter for GitHub README hero animations, r/LocalLLaMA,
  Show HN, X, and LinkedIn across the Weights, Agents & Metal Sator Square ecosystem
  (retem-wire, edere-eval, tenet-lab, ereme-box, meter-scan). Activate whenever creating
  or updating social cards, benchmark charts, CLI terminal GIFs, or animated README SVGs.
---

# Engineering Visuals & Sator Square Renderer (`engineering-visuals`)

This skill replaces dark SaaS/Bento marketing slides (which trigger severe ad-blindness on `r/LocalLLaMA` and `Show HN` — empirically measured at `92` clicks / `8` upvotes) with **authentic terminal captures**, **animated `G = Gᵀ` Sator Square intros**, and **Tufte/paper-grade benchmark plots**.

## Core Anti-Bento Rules (Mandatory)

1. **Zero Dark Bento Marketing Banners:**
   - **NEVER** render multi-panel dark cards (`#0B0F17` / `#131B2E`) with uppercase promotional eyebrows (`BUILT FOR 2026 ARCHITECTURES`, `STANDALONE APACHE-2.0 CLI`, `REVOLUTIONARY ENGINE`) or KPI stat boxes. Engineers scrolling mobile feeds classify Bento grids as Reddit Sponsored Ads or AI-vibe-coded vaporware in `<0.3s`.
2. **Only 3 Approved Visual Archetypes:**
   - **`sator-terminal` (Animated vector `.svg` — STRICTLY in-repo GitHub `README.md` hero SVGs ONLY):**
     Authentic Ghostty/macOS terminal chrome playing the `5×5` symmetric Sator Square (`RETEM · EDERE · TENET · EREME · METER`, $G = G^\top$) transposing across the `[R·D·N·M·R]` diagonal, locking onto row $k$ + column $k$ of the active tool (`retem`, `edere`, `tenet`, `ereme`, `meter`), and transitioning directly into real CLI output. **NEVER** use `sator-terminal` on external social cards (Reddit `Images & Video`, X, LinkedIn) or GitHub `Social preview` (`1280×640`).
   - **`raw-terminal` (`1600×900` Retina `.png` for Reddit/X/LinkedIn, or `1280×640` GitHub `og:image` Social Preview):**
     Full-frame authentic terminal output showing an actual command, progress/Pareto table, or side-by-side `Base vs Trial` response diff. Zero external marketing headlines outside the terminal window, **zero 5×5 Sator ecosystem matrix** (`WEIGHTS, AGENTS & METAL`, `retem-wire`, `edere-eval`, `ereme-box`, `meter-scan` banned), `21–24px` monospace text (`line-height: 1.55`), and `<= 12` total rendered lines for mobile legibility.
   - **`paper-chart` (`1600×900` Retina `.png` / `.svg`):**
     Clean warm-ivory (`#FCFCFA`, matching `tenet-lab.org`) Tufte/ICML horizontal bar or Pareto figure with direct numeric deltas (`+10.71 pp vs uniform`), explicit sample counts (`n = 1,008`), monospace model identifiers, and zero decorative card borders.
3. **Mobile Feed Legibility Gate:**
   - At `1600×900` (rendered down to `~375px` wide on mobile Reddit/X), minimum font size is **`19px`** for terminal code/tables and **`22px`** for chart labels. Never cram >14 terminal lines into a social `1600×900` frame.

---

## Ecosystem Matrix (`G = Gᵀ`)

Every tool in *Weights, Agents & Metal* occupies index $k \in \{0..4\}$ where row $k$ equals column $k$:

| $k$ | Word | Package | CLI | Palette (`Row × Col`) | Layer |
| :-: | :--- | :--- | :--- | :--- | :--- |
| `0` | `RETEM` | `retem-wire` | `retem` | `#DF7C59` × `#88C0DD` | L7 agent guard proxy, worktree & FinOps |
| `1` | `EDERE` | `edere-eval` | `edere` | `#DF7C59` × `#88C0DD` | AST patch verifier & DPO/SFT outcome grader |
| `2` | `TENET` | `tenet-lab` | `tenet` | `#DF7C59` × `#88C0DD` | Subspace weight surgery, LoRA & GGUF/FP8 |
| `3` | `EREME` | `ereme-box` | `ereme` | `#DF7C59` × `#88C0DD` | Ephemeral git worktree & Seatbelt sandbox |
| `4` | `METER` | `meter-scan` | `meter` | `#DF7C59` × `#88C0DD` | Agent web readiness & DOM protocol scanner |

---

## Deterministic Workflow

### 1. Render Sator Square + Live CLI Terminal Animation (in-repo `README.md` hero `.svg` ONLY)

Use this **only** for in-repo GitHub `README.md` hero SVGs:

```bash
python3 ~/.gemini/config/skills/engineering-visuals/scripts/render_visual.py sator-terminal \
  --tool tenet \
  --svg-out assets/tenet-square.svg
```

Pass `--spec custom_session.json` to customize the terminal command + output block shown right after the `0.8s` Sator cross lock-in. Never publish `sator-terminal` output as a Reddit/X/LinkedIn card or GitHub Social Preview (`1280×640`); use `raw-terminal` or `paper-chart` there.

### 2. Render Raw Terminal Social Card (`raw-terminal`, zero Sator 5×5 matrix)

Mandatory for Reddit `Images & Video`, X, LinkedIn (`1600×900`), and GitHub `Social preview` (`1280×640` safe zone, `21px` font, `64px 96px` padding):

```bash
python3 ~/.gemini/config/skills/engineering-visuals/scripts/render_visual.py raw-terminal \
  --spec path/to/terminal_spec.json \
  --png-out assets/social_card.png \
  --width 1600 --height 900
```

Spec supports `title`, either `blocks` (`[{'cmd': ..., 'lines': [...]}]`) or `cmd` / `cmd_bin` + `cmd_args` + `lines`, and tone aliases (`gold`/`warn`, `frost`/`info`/`ok`, `muted`/`dim`, `ink`, or `#RRGGBB`). Total commands + output lines must be `<= 12` (`24px` at `1600×900`, `21px` at `1280×640`).

### 3. Render Paper-Grade Benchmark Figure (`1600×900` `.png` / `.svg`)

```bash
python3 ~/.gemini/config/skills/engineering-visuals/scripts/render_visual.py paper-chart \
  --spec path/to/chart_spec.json \
  --png-out assets/benchmark_chart.png
```

### 4. Run the Anti-Bento Visual Linter Before Publishing (`exit 0` required)

```bash
# In-repo README hero assets
python3 ~/.gemini/config/skills/engineering-visuals/scripts/lint_visual_spec.py \
  assets/tenet-square.svg assets/tenet-square.gif

# External social cards / GitHub Social preview (og:image 1280x640)
python3 ~/.gemini/config/skills/engineering-visuals/scripts/lint_visual_spec.py --social-card \
  assets/social_card.png assets/social_card_spec.json
```

Checks file byte budgets (`SVG <= 80 KB`, `GIF <= 3.5 MB`), verifies `1600×900` or crisp terminal aspect dimensions, and rejects banned SaaS/Bento CSS classes or uppercase promotional slogans. With `--social-card`, additionally rejects the Sator 5-repo matrix (`WEIGHTS, AGENTS & METAL`, `Symmetric 5x5`, `retem-wire`, `edere-eval`, `ereme-box`, `meter-scan`) in `.svg`/`.html`/`.json` and rejects any declared `font-size < 18px` in `.svg`/`.html`.
