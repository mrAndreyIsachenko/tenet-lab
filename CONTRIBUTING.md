# Contributing to Tenet Lab (`tenet-lab`)

Thank you for your interest in improving Tenet Lab. This document explains how to
report issues, propose changes, run the local quality gates, and disclose security
problems responsibly, following the Journal of Open Source Software (JOSS) review
criteria for community guidelines and support channels.

- **Canonical repository:** <https://github.com/mrAndreyIsachenko/tenet-lab>
- **Issue tracker:** <https://github.com/mrAndreyIsachenko/tenet-lab/issues>
- **Hugging Face organization:** <https://huggingface.co/tenet-lab>
- **Website:** <https://tenet-lab.org>
- **Security policy:** [`SECURITY.md`](SECURITY.md)

## 1. Scope & Open-Source License

Tenet Lab is released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
Contributions are accepted under the same license: **inbound = outbound**. By opening a
pull request you confirm that you authored the change, or that it is compatible with
Apache-2.0, and that you agree to license it under Apache-2.0.

The project is deliberately scoped. Contributions are welcome for:

- The core `sml` library and the `tenet` command-line interface, including the
  subcommands `fit`, `compact`, `quant`, `llama-args`, `audit`, `inspect`, `doctor`,
  and `lint`.
- Reproducibility tooling, documentation, tests, and benchmark harnesses.
- Offline, air-gapped security research workflows built on `tenet audit`.

Out of scope: redistribution of model weights, hosting services, and any workflow that
requires sending private code or credentials to third-party infrastructure.

## 2. Local Development Setup

Tenet Lab requires **Python `>=3.11,<3.15`**. We recommend [`uv`](https://docs.astral.sh/uv/)
for environment management:

```bash
git clone https://github.com/mrAndreyIsachenko/tenet-lab.git
cd tenet-lab
uv sync                 # or: make sync
```

Optional dependency groups may be installed when working on the corresponding areas:

| Extra   | Purpose                                              |
| ------- | ---------------------------------------------------- |
| `gpu`   | CUDA / GPU-bound kernels and quantization paths      |
| `eval`  | Evaluation harness integration (`lm-evaluation-harness`) |
| `envs`  | Sandboxed environment tooling for audit workflows    |

```bash
uv sync --extra gpu --extra eval --extra envs
uv run tenet doctor       # verify the local toolchain and hardware
```

Apple Silicon users get Metal/MLX acceleration automatically where available; CUDA
wheels are resolved from the `gpu` extra.

## 3. Quality, Testing & SSOT Gates

Every pull request must pass the following gates before review. They are identical to
what CI runs.

```bash
make test          # uv run pytest
make lint          # uv run ruff check src tests && uv run ruff format --check src tests
make check-facts   # uv run python scripts/sync_project_facts.py --check
```

- **Unit tests:** add or extend tests under `tests/`. New behavior without a test is
  treated as an incomplete change.
- **Lint and formatting:** `make format` applies `ruff check --fix` and `ruff format`.
- **Single source of truth (SSOT):** `configs/project_facts.toml` is canonical for
  version, citation, and identity metadata. `make check-facts` verifies that
  `CITATION.cff`, `pyproject.toml`, and the paper metadata agree with it. Update the
  TOML first, then run `make sync-facts`, and never edit generated metadata by hand.

If a gate fails for environmental reasons (for example, no GPU present), say so
explicitly in the pull request rather than skipping the check silently.

## 4. Reporting Issues & Seeking Support

Please use the GitHub issue tracker:
<https://github.com/mrAndreyIsachenko/tenet-lab/issues>.

A useful bug report includes:

- The output of `tenet --version` (package `tenet-lab` v0.3.11 or newer).
- Operating system, Python version, and hardware (GPU model or Apple Silicon chip,
  unified memory size).
- The exact, minimal CLI command or Python snippet that reproduces the problem.
- Full traceback or logs, with secrets and local paths redacted.

Support is provided on a best-effort basis through GitHub issues; there is no paid
support tier. Questions about usage are welcome, but please search existing issues
first.

## 5. Pull Request Guidelines

- **Keep pull requests atomic.** One logical change per PR, with a clear title and a
  description of the problem and the chosen fix.
- **Include tests.** Add unit tests under `tests/` and update documentation when
  behavior or flags change.
- **Never commit** model weights, checkpoints, datasets, credentials, API tokens, or
  large binary artifacts. Use `.gitignore` and small synthetic fixtures.
- **Disclose generative AI assistance.** If AI tools helped produce code, tests, or
  documentation, state this transparently in the PR description, along with the scope
  of the assistance and the human review performed.
- **Keep the SSOT green.** Run `make check-facts` whenever metadata is touched.
- Be respectful and constructive in review; assume good intent.

## 6. Coordinated Security Disclosure

**Do not open public issues for security vulnerabilities.** Follow
[`SECURITY.md`](SECURITY.md) and use GitHub Private Vulnerability Reporting at
<https://github.com/mrAndreyIsachenko/tenet-lab/security/advisories/new>, or email
<andrey.isachenko@tenet-lab.org>.

All research and reproducers must run locally against cloned open-source trees in
isolated sandboxes, never against live third-party services. Reports follow the
**90-day coordinated disclosure** window and are accompanied by a self-contained
offline test and a minimal remediation patch. We credit maintainers and upstream
remediation releases in downstream reports.
