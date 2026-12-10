"""Deterministic, self-linting social launch kit generator.

Builds GitHub-star-optimized launch text for Show HN, r/LocalLLaMA, X
(post plus Reply #1), LinkedIn (post plus first comment) and Hugging Face
short posts. Every generated draft is linted with the
``social-distribution`` skill before anything is written to disk, so a
kit either passes the anti-stylometry gate or the process fails loudly.

Usage:
    python3 scripts/hub/generate_launch_kit.py --preset tool-cli --out-dir /tmp/kit
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FACTS_PATH = REPO_ROOT / "configs" / "project_facts.toml"
LINT_PATH = (
    REPO_ROOT / ".agents" / "skills" / "social-distribution" / "scripts" / "lint_social_draft.py"
)

PRESETS = ("tool-cli", "compact-v4", "qwen4-v4")

FORBIDDEN_SUBSTRINGS = (
    "abliterat",
    "uncensored",
    "?buy=",
    "#pricing",
    "polar.sh",
    "utm_source=",
)
FORBIDDEN_URL = "https://github.com/mr-andrey-isachenko/tenet-lab"

# filename -> linter channel
DRAFT_CHANNELS = {
    "show_hn.txt": "show-hn",
    "reddit_post_comment1.txt": "reddit-post",
    "x_post.txt": "x",
    "x_reply1.txt": "x-links",
    "linkedin_post.txt": "linkedin",
    "hf_short_post.txt": "hf-post",
}


def load_facts(path: Path = FACTS_PATH) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_lint_draft(path: Path = LINT_PATH):
    spec = importlib.util.spec_from_file_location("lint_social_draft", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load linter from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module.lint_draft


def _ctx(facts: dict, preset: dict) -> dict:
    identity = facts["identity"]
    citations = facts["citations"]
    return {
        "pypi": identity["pypi_version"],
        "github": identity["github_url"],
        "hf": identity["hf_org_url"],
        "doi": "https://doi.org/" + citations["v4_zenodo_doi"],
        "model": identity["hf_org_url"] + "/" + preset["hf_model"],
    }


TOOL_CLI = {
    "hf_model": "",
    "x_post": """Most local LLM guides start with a download. I start with a VRAM number.
A 35B MoE rarely needs a new GPU. It needs fewer resident experts.

tenet fit takes your card, your context window and your quant target, then prints the
llama-server flags before a single weight touches disk. You learn whether the model fits
in under a second, not after a 40 GB download.

tenet compact streams a 35B MoE shard by shard in constant RAM, ranks experts on real
activation traces instead of static norms, and writes a smaller GGUF that keeps the math
and code behaviour of the base model.

tenet llama-args goes the other way and keeps the full model, splitting layers across GPU
and CPU so a 12 GB card with 32 GB of system memory can hold something that normally asks
for 20 GB of VRAM.

Every step is plain Python, Apache-2.0, and the output is a copy-paste command line. The
repo also carries tenet inspect and tenet audit for GGUF headers and offline dependency
checks.""",
    "x_reply": (
        "tenet fit and tenet compact are one pip install: {github} and the model org is {hf}"
    ),
    "hn_title": "Show HN: Size and shrink local LLMs before downloading weights",
    "hn_body": """tenet fit answers the question every local setup starts with: does this
model fit on the card I already own? It reads VRAM, context length and quant target, then
prints the llama-server flags. Install it with pip install -U tenet-lab=={pypi} and run
tenet fit before you download forty gigabytes you cannot load.

For models that are close but not close enough, tenet compact streams a 35B MoE shard by
shard in constant RAM and writes a smaller GGUF without dropping the math and code
behaviour. tenet llama-args handles the other case, splitting layers between GPU and CPU
so a laptop with 12 GB of VRAM can still hold the full model. tenet inspect and tenet
audit cover GGUF headers and offline dependency checks.

The CLI is Apache-2.0, written in plain Python, and every flag it prints is a copy-paste
line for llama-server or ollama. Repo and docs are at {github}""",
    "reddit_body": """tenet fit is the piece I use most. It reads your card, your context window and
your quant target, prints the llama-server flags, and tells you whether a model fits
before you download it. pip install -U tenet-lab=={pypi}, then tenet fit with your VRAM.

tenet compact streams a MoE shard by shard in constant RAM, ranks routed experts on real
activation traces, and writes a smaller GGUF that keeps most of the math and code scores.
tenet llama-args handles the full model case and splits layers across GPU and CPU, so 12
GB of VRAM plus system memory can carry something that wants 20 GB.

Apache-2.0, plain Python, no service account. tenet inspect prints GGUF headers and tenet
audit checks offline dependencies. Repo is {github} and the org page is {hf}""",
    "linkedin_post": """I shipped a CLI because I was tired of downloading 40 GB models that never
fit on my own GPU.

Every local LLM guide opens with a download command. That order is backwards. The first
question is a memory budget question: given this card, this context length and this quant,
will the model fit, and what flags does the runtime need?

tenet fit answers that in one call. It reads VRAM, prints llama-server flags, and stops me
before I spend an hour pulling weights that cannot load.

For models that almost fit, tenet compact streams a 35B MoE shard by shard in constant RAM
and writes a smaller GGUF while keeping math and code behaviour close to base. tenet
llama-args keeps the full model and splits layers across GPU and CPU instead.

The whole thing is Apache-2.0 Python, no hosted service, no account, and the flags it
prints are copy-paste lines for llama-server or ollama. That is the trade I wanted: fewer
downloads, more answers before the first byte moves.

It runs on macOS and Linux, and the repo also carries tenet inspect for GGUF headers and
tenet audit for offline dependency checks.""",
    "linkedin_comment": (
        "Repo: {github} (pip install -U tenet-lab=={pypi}, then tenet fit). Model org: {hf}"
    ),
    "hf_post": """tenet-lab {pypi} is a small CLI for local LLM sizing. tenet fit reads your VRAM,
context length and quant target and prints the llama-server flags before a download.
tenet compact streams a 35B MoE shard by shard in constant RAM and writes a smaller GGUF.
tenet llama-args splits layers between GPU and CPU for models that need both. tenet
inspect and tenet audit cover GGUF headers and offline dependency checks. Apache-2.0,
plain Python. pip install -U tenet-lab. Repo: {github} and models: {hf}""",
}

COMPACT_V4 = {
    "hf_model": "Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "x_post": """A 35B MoE at Q4 usually wants 19 GiB of VRAM. I got the same model to 9.74 GiB
without a benchmark collapse.

Naive static norm pruning looked fine on loss and then destroyed GSM8K, from 93.3 percent
down to 8.3. The experts with the smallest weight norm were not the ones doing the work.

The fix was activation calibrated REAP. I captured router traces on math, code and chat
prompts, ranked experts on what actually fired, and cut 256 routed experts down to 112
while keeping the shared experts and the blk.40 NextN drafter.

A Top-64 teacher KL term holds the student distribution in place during the merge, so the
compact model keeps 96.5 percent of the base scores on the macro average at 9.74 GiB
Q4_K_M and 7.23 GiB IQ3_M.

Gemma-4-26B-A4B compacted to 9.66 GiB at 95.8 percent macro average with the same recipe.
GGUF, Apache-2.0, one pip install and a tenet compact line to reproduce it.""",
    "x_reply": ("one pip install, tenet fit then tenet compact: {github} GGUFs at {model}"),
    "hn_title": "Show HN: Compacting a 35B MoE from 19 GiB to 9.74 GiB",
    "hn_body": """Static norm pruning cut the routed experts, looked fine on loss, then dropped
GSM8K from 93.3 to 8.3 percent. The smallest norm experts were not the idle ones.

The shipped recipe ranks experts on activation traces from math, code and chat prompts,
keeps 112 of the original 256 routed experts, keeps the blk.40 NextN drafter, and adds a
Top-64 teacher KL term to hold the output distribution during the merge.

Qwen3.6-35B-A3B lands at 9.74 GiB in Q4_K_M and 7.23 GiB in IQ3_M with 96.5 percent macro
retention. Gemma-4-26B-A4B lands at 9.66 GiB and 95.8 percent macro average.

pip install -U tenet-lab=={pypi}, run tenet fit to check the card, then tenet compact to
rebuild the GGUFs, and finally ollama run on the output. Weights and eval JSONs:
{github}""",
    "reddit_body": """Static norm pruning is a trap. I cut routed experts by weight norm, loss
looked fine, and GSM8K fell from 93.3 to 8.3 percent. The experts with small norms were not the
idle ones.

Activation calibrated REAP fixed it. I logged router traces on math, code and chat prompts,
ranked experts on what actually fired, and dropped 256 routed experts to 112 while keeping
the shared experts and the blk.40 NextN drafter. A Top-64 teacher KL term holds the student
distribution in place during the merge.

Qwen3.6-35B-A3B ends at 9.74 GiB Q4_K_M and 7.23 GiB IQ3_M with 96.5 percent macro
retention. Gemma-4-26B-A4B ends at 9.66 GiB and 95.8 percent macro average.

pip install -U tenet-lab=={pypi}, tenet fit to size the card, tenet compact to rebuild the
GGUF, then ollama run. Repo {github} model {model} DOI {doi}""",
    "linkedin_post": """I broke a 35B model by pruning the experts with the smallest weight norm.
Loss looked fine. GSM8K went from 93.3 to 8.3 percent.

That was the lesson that shaped this release. Weight magnitude says almost nothing about
which experts actually carry the model, so static pruning removes quiet math and code
experts while leaving the busy ones alone.

The recipe I ship now ranks experts on activation traces captured on math, code and chat
prompts, then cuts 256 routed experts to 112 and keeps the blk.40 NextN drafter. A Top-64
teacher KL term holds the output distribution in place during the merge.

Qwen3.6-35B-A3B comes out at 9.74 GiB in Q4_K_M and 7.23 GiB in IQ3_M with 96.5 percent of
the macro score. Gemma-4-26B-A4B comes out at 9.66 GiB and 95.8 percent macro average.

Everything is Apache-2.0: the GGUFs, the eval JSONs and the tenet compact code path that
rebuilds them from the base checkpoint on one 24 GB card.

The paper covers the routing traces, the KL term and the per layer survival table, and the
CLI prints the same numbers before you spend an hour on a rebuild.""",
    "linkedin_comment": (
        "Repo: {github} (pip install -U tenet-lab=={pypi}, tenet compact). "
        "GGUFs: {model} and the DOI is {doi}"
    ),
    "hf_post": """tenet-lab {pypi} compacts 35B MoEs with activation calibrated REAP. The recipe
ranks routed experts on traces from math, code and chat prompts, cuts 256 experts down to
112, keeps the blk.40 NextN drafter and adds a Top-64 teacher KL term during the merge.
Qwen3.6-35B-A3B goes from 19.13 GiB to 9.74 GiB in Q4_K_M and 7.23 GiB in IQ3_M with 96.5
percent macro retention. Gemma-4-26B-A4B goes to 9.66 GiB at 95.8 percent macro average.
Static norm pruning on the same model dropped GSM8K from 93.3 to 8.3 percent, which is why
the activation step is not optional. pip install -U tenet-lab, then tenet compact.
Apache-2.0. Repo: {github} GGUFs: {model}""",
}

QWEN4_V4 = {
    "hf_model": "Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "x_post": """A 56.8B MoE with 20.5B of embeddings does not fit any laptop GPU. Mine runs it
from 10.10 GiB of VRAM.

The trick is where the parameters live. Token embeddings sit in a memory mapped host file
at 10.73 GiB in IQ4_NL, so the GPU never holds them and still reads them on demand.

The router is the other half. Activation traces across 40 layers cut 256 routed experts to
112 and keep the blk.40 drafter, which takes GPU residency from 20.60 GiB down to 10.10 GiB
at Q4_K_M or 7.65 GiB at IQ3_M.

WikiText-2 perplexity is 2.69 against 2.44 for the base model, so the compaction costs a
small amount of fluency rather than the benchmark floor.

pip install, tenet fit for the memory split, tenet llama-args for the layer flags, then
llama-server. Apache-2.0 GGUFs.""",
    "x_reply": ("one pip install, tenet fit then tenet llama-args: {github} GGUFs at {model}"),
    "hn_title": "Show HN: Running a 56.8B MoE from 10.10 GiB of GPU memory",
    "hn_body": """This model has 56.8B parameters, but only 35B are routed per token, and 20.5B
of the total is a per layer token embedding table. Keeping that table on the GPU is what
makes it unloadable on a normal card.

The build moves the embedding table into a memory mapped host file at 10.73 GiB IQ4_NL, so
the GPU reads it on demand and only keeps the routed experts resident.

Activation calibrated pruning then cuts 256 routed experts to 112 across 40 layers, keeps
the blk.40 drafter, and takes GPU residency from 20.60 GiB to 10.10 GiB at Q4_K_M or 7.65
GiB at IQ3_M. WikiText-2 perplexity lands at 2.69 against 2.44 for base.

pip install -U tenet-lab=={pypi}, tenet fit to check the split, tenet llama-args to print
the layer flags, then llama-server. Code, GGUFs and eval JSONs: {github}""",
    "reddit_body": """A 56.8B model with a 20.5B embedding table is not supposed to run on one
consumer GPU. The version I run needs 10.10 GiB of VRAM.

Placement does most of the work. The token embedding table goes into a memory mapped host
file at 10.73 GiB in IQ4_NL, so the GPU reads rows on demand instead of holding the table
in VRAM.

Then the router. Activation traces across 40 layers cut 256 routed experts to 112, keep the
blk.40 drafter, and take residency from 20.60 GiB to 10.10 GiB at Q4_K_M or 7.65 GiB at
IQ3_M.

WikiText-2 perplexity is 2.69 against 2.44 for the base checkpoint, so the honest cost is a
little fluency, not a broken model.

pip install -U tenet-lab=={pypi}, tenet fit for the GPU and host split, tenet llama-args for
the layer flags, then llama-server. Repo {github} GGUFs {model} DOI {doi}""",
    "linkedin_post": """A 56.8B model with a 20.5B embedding table is not supposed to run on one
consumer GPU. Mine runs it from 10.10 GiB of VRAM.

The first fix is placement, not compression. The token embedding table goes into a memory
mapped host file at 10.73 GiB in IQ4_NL, and the GPU reads rows on demand instead of
holding the whole table in VRAM.

The second fix is the router. Activation traces across 40 layers cut 256 routed experts to
112, keep the blk.40 drafter and take residency from 20.60 GiB to 10.10 GiB in Q4_K_M or
7.65 GiB in IQ3_M.

WikiText-2 perplexity is 2.69 against 2.44 for the base checkpoint, which is the honest
cost of the compaction: a little fluency, not a broken model.

The CLI is Apache-2.0 Python. tenet fit prints the GPU and host memory split, tenet
llama-args prints the layer flags, and llama-server does the rest on hardware you already
own.

No account, no hosted endpoint, no per token bill, and the same commands rebuild the GGUFs
from the base checkpoint on a single machine.""",
    "linkedin_comment": (
        "Repo: {github} (pip install -U tenet-lab=={pypi}, tenet llama-args). "
        "GGUFs: {model} and the DOI is {doi}"
    ),
    "hf_post": """tenet-lab {pypi} runs a 56.8B MoE from 10.10 GiB of VRAM by moving the 20.5B
token embedding table out of GPU memory. The table lives in a memory mapped host file at
10.73 GiB IQ4_NL and is read on demand. Activation traces across 40 layers cut 256 routed
experts to 112, keep the blk.40 drafter, and take residency from 20.60 GiB to 10.10 GiB at
Q4_K_M or 7.65 GiB at IQ3_M. WikiText-2 perplexity is 2.69 against 2.44 for base. pip
install -U tenet-lab, tenet fit, tenet llama-args, then llama-server. Apache-2.0. Repo:
{github} GGUFs: {model}""",
}

PRESET_TEXTS = {
    "tool-cli": TOOL_CLI,
    "compact-v4": COMPACT_V4,
    "qwen4-v4": QWEN4_V4,
}

_URL_RE = re.compile(r"https?://\S+")


def build_texts(facts: dict, preset: str, overrides: dict | None = None) -> dict:
    if preset not in PRESET_TEXTS:
        raise ValueError(f"unknown preset: {preset}")
    fields = dict(PRESET_TEXTS[preset])
    if overrides:
        unknown = sorted(set(overrides) - set(fields))
        if unknown:
            raise ValueError(f"unsupported spec keys: {', '.join(unknown)}")
        fields.update(overrides)
    ctx = _ctx(facts, fields)
    texts = {
        "reddit_post_comment1.txt": fields["reddit_body"].format(**ctx),
        "x_post.txt": fields["x_post"].format(**ctx),
        "x_reply1.txt": fields["x_reply"].format(**ctx),
        "linkedin_post.txt": fields["linkedin_post"].format(**ctx),
        "linkedin_comment1.txt": fields["linkedin_comment"].format(**ctx),
        "hf_short_post.txt": fields["hf_post"].format(**ctx),
    }
    title = fields["hn_title"].format(**ctx).strip()
    body = fields["hn_body"].format(**ctx).strip()
    texts["show_hn.txt"] = title + "\n\n" + body
    return {name: text.strip() + "\n" for name, text in texts.items()}


def first_url(text: str) -> str:
    match = _URL_RE.search(text)
    return match.group(0).rstrip(".,)") if match else ""


def validate(texts: dict, facts: dict, lint_draft) -> None:
    github = facts["identity"]["github_url"]
    for filename, channel in DRAFT_CHANNELS.items():
        violations = lint_draft(texts[filename], channel)
        if violations:
            raise ValueError(f"{channel} draft {filename} failed lint: {violations}")

    linked_files = (
        "show_hn.txt",
        "reddit_post_comment1.txt",
        "x_reply1.txt",
        "linkedin_comment1.txt",
        "hf_short_post.txt",
    )
    limits = {"show_hn.txt": 2}
    for filename in linked_files:
        found = [url.rstrip(".,)") for url in _URL_RE.findall(texts[filename])]
        if first_url(texts[filename]) != github:
            raise ValueError(f"{filename} must open with {github}, got {found[:1]}")
        if len(found) > limits.get(filename, 3):
            raise ValueError(f"{filename} has {len(found)} urls, over the star CTR cap")

    for filename, text in texts.items():
        lowered = text.lower()
        for needle in FORBIDDEN_SUBSTRINGS:
            if needle in lowered:
                raise ValueError(f"{filename} contains forbidden substring {needle!r}")
        if FORBIDDEN_URL in text:
            raise ValueError(f"{filename} contains forbidden github casing")


def playbook(preset: str, facts: dict) -> str:
    identity = facts["identity"]
    return f"""# Launch playbook ({preset})

Facts snapshot: tenet-lab {identity["pypi_version"]}, repo {identity["github_url"]}.

## Option 1: Direct GitHub link post

Use this for Show HN and the r/LocalLLaMA Resources link post. The title carries the
concrete outcome, the link opens directly on the repo README, and the CLI block in the
first screen tells readers why a star is worth their time. Link posts convert
tool-seeking readers, so keep the URL at position one and never add tracking params.

## Option 2: Chart plus Comment #1

Use this for r/LocalLLaMA Images and Video posts. Upload the 1600x900 benchmark card,
publish, then paste reddit_post_comment1.txt as the first comment. The chart carries the
mobile scroll, the comment carries the CLI commands and the GitHub link.

## Ordering rules

1. GitHub URL is always the first link in every file.
2. At most two links on Show HN, three everywhere else.
3. CLI before runtime: pip install, tenet fit, tenet compact or tenet llama-args, then
   ollama run or llama-server.
4. Hand-edit three or four phrases in your own words before publishing.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a self-linting launch kit.")
    parser.add_argument("--preset", choices=PRESETS, default="tool-cli")
    parser.add_argument("--spec", help="JSON file overriding preset fields")
    parser.add_argument("--out-dir", required=True, help="directory for the generated kit")
    args = parser.parse_args(argv)

    overrides = None
    if args.spec:
        overrides = json.loads(Path(args.spec).read_text(encoding="utf-8"))

    facts = load_facts()
    texts = build_texts(facts, args.preset, overrides)
    validate(texts, facts, load_lint_draft())
    texts["launch_playbook.md"] = playbook(args.preset, facts)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, text in texts.items():
        (out_dir / filename).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
