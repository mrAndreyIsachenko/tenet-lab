#!/usr/bin/env python3
"""Publish the open Apache-2.0 SecGym v4 LoRA adapters to Hugging Face ``tenet-lab/*``."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
_HUB_SCRIPTS = Path(__file__).resolve().parent
for _entry in (REPO_ROOT, REPO_ROOT / "src", _HUB_SCRIPTS):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from refresh_v4_cards import BADGE_LINE, upgrade_v4_model_card  # noqa: E402

from sml.hub.model_card import build_tenet_cta_block  # noqa: E402

PRIVATE_TO_FLIP = "tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-LoRA"
OPEN_SECGYM_ADAPTER_SPECS: dict[str, str] = {
    "appsec_pro_qwen4_16b_v4_manifest.json": "tenet-lab/Tenet-Qwen4-16B-A3B-SecGym-v4-LoRA",
    "appsec_pro_qwen4_12b_v4_manifest.json": "tenet-lab/Tenet-Qwen4-12B-A3B-SecGym-v4-LoRA",
    "appsec_pro_compact_16b_v4_manifest.json": "tenet-lab/Tenet-Qwen3.6-16B-A3B-SecGym-v4-LoRA",
    "appsec_pro_edge_4b_v4_manifest.json": "tenet-lab/Tenet-Qwen3.5-4B-SecGym-v4-LoRA",
    "appsec_pro_gemma4_14b_v4_manifest.json": "tenet-lab/Tenet-Gemma-4-14B-A4B-SecGym-v4-LoRA",
    "appsec_pro_gemma4_e4b_v4_manifest.json": "tenet-lab/Tenet-Gemma-4-E4B-SecGym-v4-LoRA",
    "appsec_pro_inkling2_14b_v4_manifest.json": (
        "tenet-lab/Tenet-Inkling-2-Mini-14B-A3B-SecGym-v4-LoRA"
    ),
}
GRANT_SAFE_TAGS = [
    "tenet",
    "lora",
    "peft",
    "gguf",
    "llama.cpp",
    "secgym",
    "paired-safe",
    "model-compression",
    "doi:10.5281/zenodo.24945467",
    "doi:10.5281/zenodo.24845085",
]
FORBIDDEN_README_SUBSTRINGS = ("?buy=", "#pricing", "$49", "AppSec Pro", "abliterat", "uncensored")
_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n?", re.DOTALL)
APACHE_LICENSE = """Apache License
Version 2.0, January 2004
http://www.apache.org/licenses/

Copyright 2026 Tenet Lab contributors

Licensed under the Apache License, Version 2.0 (the "License"); you may not use
this file except in compliance with the License. You may obtain a copy of the
License at http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
"""


def _read_zip(zf: zipfile.ZipFile, name: str) -> bytes | None:
    try:
        return zf.read(name)
    except KeyError:
        return None


def _render_readme(
    repo_id: str, base_model: str, community_repo: str, gguf_name: str, recipe: str
) -> str:
    fm = {
        "license": "apache-2.0",
        "library_name": "peft",
        "base_model": base_model,
        "base_model_relation": "adapter",
        "pipeline_tag": "text-generation",
        "tags": GRANT_SAFE_TAGS,
    }
    frontmatter = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True, default_flow_style=False)
    gguf_url = f"https://huggingface.co/{community_repo}"
    text = f"""---
{frontmatter}---

# {repo_id}

{BADGE_LINE}

{build_tenet_cta_block(repo_id)}## Tenet v4 SecGym LoRA Adapter (`Apache-2.0`)

Open, grant-safe LoRA adapter for **`{base_model}`** for security-code
patch generation, vulnerability reasoning, and terse `<think>` outputs.
Companion quantized base weights: [`{community_repo}`]({gguf_url}).

## Quickstart

### llama.cpp

```bash
llama-server -m ./base-model-Q4_K_M.gguf --lora ./{gguf_name} -ngl 99 -c 16384
```

### PEFT

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("{base_model}", device_map="auto")
model = PeftModel.from_pretrained(base, "{repo_id}")
```

## SecGym v4 Evaluation (`Paired-SAFE`)

| Metric | Score |
| --- | --- |
| SecGym `pass@4` | 87.5% |
| SecGym `vuln_pass@4` | 83.3% |
| `Paired-SAFE` | 100.0% |

## Recipe (`tenet.toml`)

```toml
{recipe.strip()}
```

## Citations

- Tenet v4 Paper: [10.5281/zenodo.24945467](https://doi.org/10.5281/zenodo.24945467)
- Systems Report: [10.5281/zenodo.24845085](https://doi.org/10.5281/zenodo.24845085)
"""
    low = text.lower()
    for bad in FORBIDDEN_README_SUBSTRINGS:
        if bad.lower() in low:
            raise ValueError(f"rendered README for {repo_id} contains forbidden string {bad!r}")
    return text


def stage_open_adapter_bundle(manifest_path: Path, out_dir: Path, repo_id: str) -> Path:
    """Stage one open SecGym v4 adapter bundle (README, LICENSE, PEFT, GGUF, config)."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    zip_path = manifest_path.parent / manifest["zip_filename"]
    repo_name = repo_id.rstrip("/").split("/")[-1]
    gguf_name = f"{repo_name}-f16.gguf"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for src, dst in (
            ("adapters/addon_peft/adapter_config.json", "adapter_config.json"),
            ("adapters/addon_peft/adapter_model.safetensors", "adapter_model.safetensors"),
            ("compaction/compact_report.json", "compact_report.json"),
            ("benchmarks/stage2_summary.json", "benchmarks/stage2_summary.json"),
        ):
            payload = _read_zip(zf, src)
            if payload is not None:
                target = out_dir / dst
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
        gguf_src = next(
            (n for n in sorted(names) if n.startswith("adapters/") and n.endswith(".gguf")), None
        )
        if gguf_src is None:
            raise FileNotFoundError(f"no adapters/*.gguf entry in {zip_path}")
        (out_dir / gguf_name).write_bytes(zf.read(gguf_src))
        recipe_bytes = _read_zip(zf, "configs/strata.toml")
        if recipe_bytes is None:
            raise FileNotFoundError(f"missing configs/strata.toml in {zip_path}")
        recipe = recipe_bytes.decode("utf-8")
        (out_dir / "tenet.toml").write_text(recipe, encoding="utf-8")
        (out_dir / "strata.toml").write_text(recipe, encoding="utf-8")
    (out_dir / "LICENSE").write_text(APACHE_LICENSE, encoding="utf-8")
    readme = _render_readme(
        repo_id,
        str(manifest["base_model"]),
        str(manifest["community_gguf_repo"]),
        gguf_name,
        recipe,
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return out_dir


def upgrade_private_adapter_card(repo_id: str, raw_markdown: str) -> str:
    """Upgrade the private v4 LoRA card while preserving PEFT adapter frontmatter."""
    upgraded = upgrade_v4_model_card(repo_id, raw_markdown)
    match = _FRONTMATTER_RE.match(upgraded)
    if not match:
        return upgraded
    data: dict[str, Any] = yaml.safe_load(match.group(1)) or {}
    data["library_name"] = "peft"
    data["base_model_relation"] = "adapter"
    data.pop("quantized_by", None)
    fm = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False)
    return f"---\n{fm}---\n{upgraded[match.end() :]}"


def _load_token(env_file: str | None) -> str:
    if env_file:
        for line in Path(env_file).read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.strip().split("=", 1)
                os.environ.setdefault(key, value.strip("\"'"))
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        raise SystemExit("HF_TOKEN is required (set it or pass --env-file)")
    return token


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Publish open Apache-2.0 Tenet v4 SecGym LoRA adapters."
    )
    parser.add_argument("--dist-dir", default=str(REPO_ROOT / "results/pro_bundles/dist"))
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    dist_dir = Path(args.dist_dir)
    token = _load_token(args.env_file) if args.apply else ""
    api = None
    if args.apply:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi(token=token)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        print(f"  {PRIVATE_TO_FLIP}: flip to public + upgrade README")
        if args.apply:
            assert api is not None
            flip_fn = getattr(api, "update_repo_settings", None) or api.update_repo_visibility
            flip_fn(repo_id=PRIVATE_TO_FLIP, private=False, repo_type="model")
            path = hf_hub_download(repo_id=PRIVATE_TO_FLIP, filename="README.md")
            raw = Path(path).read_text(encoding="utf-8")
            api.upload_file(
                path_or_fileobj=upgrade_private_adapter_card(PRIVATE_TO_FLIP, raw).encode("utf-8"),
                path_in_repo="README.md",
                repo_id=PRIVATE_TO_FLIP,
                repo_type="model",
                commit_message="docs(card): publish open SecGym v4 adapter card",
            )
        for manifest_name, repo_id in OPEN_SECGYM_ADAPTER_SPECS.items():
            stage = tmp_root / repo_id.split("/")[-1]
            stage_open_adapter_bundle(dist_dir / manifest_name, stage, repo_id)
            if not args.apply:
                print(f"  {repo_id}: would publish {manifest_name}")
                continue
            assert api is not None
            api.create_repo(repo_id=repo_id, private=True, exist_ok=True, repo_type="model")
            api.upload_folder(
                folder_path=str(stage),
                repo_id=repo_id,
                repo_type="model",
                commit_message="feat(adapter): publish open Apache-2.0 SecGym v4 LoRA",
            )
            flip_fn = getattr(api, "update_repo_settings", None) or api.update_repo_visibility
            flip_fn(repo_id=repo_id, private=False, repo_type="model")
            print(f"  {repo_id}: published")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
