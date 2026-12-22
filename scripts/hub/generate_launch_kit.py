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
    "reddit_title.txt": "reddit-title",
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
    "reddit_title": "Declarative TOML compiler and 5 ms GGUF header repair for local MoE models",
    "x_post": """Most local LLM tools make you download 40 GB before you learn the model breaks
your VRAM budget or ships a broken chat template.

tenet build takes one tenet.toml recipe and plans MoE expert compaction, subspace LoRA
surgery and verification in under two seconds before a single weight touches disk.

tenet inspect reads remote Hugging Face GGUF headers over HTTP Range with zero PyTorch
and repairs broken Qwen3.6 or Gemma 4 tool templates in place on a 20 GB file in 5 ms.

tenet compact streams a 35B MoE shard by shard in constant RAM, cuts 256 routed experts
down to 112 on real activation traces, and keeps math and code behaviour intact inside
10 GiB of VRAM.

Plain Python, Apache-2.0, copy-paste flags for llama-server and ollama.""",
    "x_reply": ("uvx --from tenet-lab tenet build --init compact-moe: {github} and models at {hf}"),
    "hn_title": "Show HN: Declarative TOML compiler and GGUF X-ray for local MoE models",
    "hn_body": """Local MoE workflows are usually glued together out of ad hoc pruning scripts,
broken GGUF chat templates and guesswork around GPU versus host RAM.

tenet build compiles a single tenet.toml recipe through three stages: streaming MoE
expert compaction in constant RAM, low-rank subspace surgery that exports a small native
GGUF or PEFT LoRA, and a verification gate checking router drift and Paired-SAFE
abstention. Running uvx --from tenet-lab tenet build tenet.toml --dry-run plans expert
counts and VRAM fit in under two seconds without installing PyTorch or pulling weights.

The same package ships tenet inspect for HTTP-Range GGUF X-rays and sub-5 ms in-place
Jinja template repair on 20 GB local files, plus tenet fit and tenet llama-args for
hybrid GPU and host PLE memory splits.

Everything is Apache-2.0 Python (pip install -U tenet-lab=={pypi}), with pre-built CUDA
and Apple Metal kernels and 16 open checkpoints: {github}""",
    "reddit_body": """I got tired of downloading 20 to 40 GB GGUFs just to hit a broken Qwen3.6 or
Gemma 4 tool template or miss my VRAM ceiling by 2 GiB, so I put the whole pipeline behind
one declarative recipe.

uvx --from tenet-lab tenet build --init compact-moe writes a starter tenet.toml, and
tenet build tenet.toml --dry-run sizes the routed expert target and VRAM split in two
seconds with zero PyTorch installed. Full execution runs streaming MoE compaction in
constant RAM, exports a small native GGUF or PEFT LoRA, and embeds the recipe in the card.

tenet inspect also reads remote Hugging Face GGUF headers over HTTP Range with 0 GB
downloaded and patches broken local GGUF chat templates or Ollama stop params in place in
under 5 ms without re-quantizing weights.

Apache-2.0 Python (pip install -U tenet-lab=={pypi}). Repo {github} and open checkpoints
at {hf}""",
    "linkedin_post": """I shipped a declarative TOML compiler for local LLMs because ad hoc shell
scripts kept wasting hours on 40 GB downloads that either missed VRAM by 2 GiB or broke
tool calling.

Every local MoE deployment asks three coupled questions: how many routed experts actually
fit on this card, how do we keep speculative heads and Host-PLE tables out of GPU HBM, and
did quantization break the reasoning contract?

tenet build puts all three stages into one tenet.toml recipe. A dry run executes via uvx
in under two seconds without installing PyTorch or downloading weights. Full execution
streams a 35B MoE shard by shard in constant RAM, exports a native GGUF or PEFT LoRA, and
runs an automated verification gate before writing a reproducible manifest.

Alongside the compiler, tenet inspect performs HTTP-Range X-rays on remote Hugging Face
GGUF shards and repairs broken local chat templates in place on 20 GB files in under 5 ms.

The entire stack is Apache-2.0 Python with pre-built CUDA and Apple Metal kernels and 16
open checkpoints ready for llama-server or ollama.""",
    "linkedin_comment": (
        "Repo: {github} (pip install -U tenet-lab=={pypi}, then tenet build). Model org: {hf}"
    ),
    "hf_post": """tenet-lab {pypi} adds tenet build, a declarative TOML and YAML compiler for
local MoE compaction, subspace LoRA surgery and verification. Run uvx --from tenet-lab
tenet build --init compact-moe and tenet build tenet.toml --dry-run to size routed experts
and VRAM fit in two seconds with zero PyTorch. Also includes tenet inspect for HTTP-Range
GGUF X-rays and 5 ms in-place chat template repair, plus tenet fit and tenet llama-args.
Apache-2.0 Python. pip install -U tenet-lab. Repo: {github} and open models: {hf}""",
}

COMPACT_V4 = {
    "hf_model": "Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
    "reddit_title": "Compacting Qwen3.6 35B A3B from 19 GiB to 9.74 GiB without GSM8K collapse",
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
    "reddit_title": "Running Qwen4 35B A3B from 10.10 GiB VRAM via Host-PLE memory offload",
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
        "reddit_title.txt": fields["reddit_title"].format(**ctx),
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

## Option 1: Show HN Link Post (ONLY after HN account is un-flagged + 15-20 organic karma)

Email hn@ycombinator.com from a direct residential IP (no VPN/proxy) to clear any new-account
auto-dead flag first. Submit the direct GitHub URL on Show HN only; never post direct
github.com Link Posts on r/LocalLLaMA while the repo has under 500 stars.

## Option 2: r/LocalLLaMA Images & Video + Comment #1

Submit on the Images & Video tab using reddit_title.txt and a high-contrast raw-terminal
(>=21px font) or paper-chart PNG card, then immediately post reddit_post_comment1.txt as
Comment #1. The visual carries mobile feed CTR without triggering selftext stylometry bots,
and Comment #1 puts the tenet build / tenet inspect CLI commands and GitHub URL first.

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
