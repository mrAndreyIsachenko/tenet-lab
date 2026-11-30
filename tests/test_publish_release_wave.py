"""Unit tests for the atomic release-wave publisher and hub card helpers."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.hub.publish_release_wave import (  # noqa: E402
    publish_release_wave,
    validate_staged_wave,
)
from scripts.hub.refresh_hub_cards import (  # noqa: E402
    _extract_quant_from_filename,
    _patch_base_readme,
)

from sml.hub.model_card import (  # noqa: E402
    _external_benchmarks_section,
    _gguf_callout_section,
    _why_tenet_table,
)

BASE_README = """---
base_model: Qwen/Qwen3-8B
language:
  - en
---

# Tenet-8B

| Benchmark | Score |
| --- | --- |
| MATH-500 | 82.40 |
"""

GGUF_README = """---
base_model: Qwen/Qwen3-8B
base_model_relation: quantized
quantized_by: mr-andrey-isachenko
library_name: gguf
pipeline_tag: text-generation
language:
  - en
---

# Tenet-8B GGUF

Official llama.cpp GGUF quantizations of mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2.

Quant ladder: Q4_K_M, Q8_0.
"""

STALE_README = BASE_README.replace("| MATH-500 | 82.40 |", "| MATH-500 | 0.00 |")


class _Sibling:
    def __init__(self, rfilename: str) -> None:
        self.rfilename = rfilename


class FakeInfo:
    def __init__(self, files: list[str]) -> None:
        self.siblings = [_Sibling(name) for name in files]


def _make_api(
    *,
    base_files: list[str] | None = None,
    gguf_files: list[str] | None = None,
) -> MagicMock:
    api = MagicMock()
    api.token = "hf_test"
    base_files = ["config.json", "model.safetensors"] if base_files is None else base_files
    gguf_files = ["Tenet-8B-Q8_0.gguf"] if gguf_files is None else gguf_files
    api.model_info.side_effect = lambda repo_id, **_: FakeInfo(
        base_files if repo_id.endswith("Tenet-8B-Qwen3-Unslop-v2") else gguf_files
    )
    return api


def _readme_fn(readmes: dict[str, str]):
    return lambda repo_id: readmes[repo_id]


READMES = {
    "mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2": BASE_README,
    "mr-andrey-isachenko/Tenet-Qwen3-8B-Abliterated-Unslop-v2-GGUF": GGUF_README,
}


# ---------------------------------------------------------------------------
# build_gguf_ladder parser / create_repo wiring
# ---------------------------------------------------------------------------


def test_build_gguf_ladder_parser_defaults_private_true() -> None:
    from scripts.hub import build_gguf_ladder

    recorded: list[object] = []
    spec = {"model_id": "Tenet-8B-Qwen3-Unslop-v2", "gguf_repo_id": "x/Tenet-8B-GGUF"}

    def fake_process_model(spec_arg, args, token):  # noqa: ANN001
        recorded.append(args)

    with (
        patch.object(build_gguf_ladder, "_process_model", fake_process_model),
        patch.object(build_gguf_ladder, "resolve_gguf_repo_spec", lambda *_: spec),
        patch.dict("os.environ", {"HF_TOKEN": "hf_test"}),
        patch.object(sys, "argv", ["build_gguf_ladder", "--model-id", "Tenet-8B-Qwen3-Unslop-v2"]),
    ):
        build_gguf_ladder.main()
    assert recorded, "_process_model was not invoked"
    assert recorded[0].private is True


def test_build_gguf_ladder_parser_public_sets_private_false() -> None:
    from scripts.hub import build_gguf_ladder

    recorded: list[object] = []
    spec = {"model_id": "Tenet-8B-Qwen3-Unslop-v2", "gguf_repo_id": "x/Tenet-8B-GGUF"}

    def fake_process_model(spec_arg, args, token):  # noqa: ANN001
        recorded.append(args)

    with (
        patch.object(build_gguf_ladder, "_process_model", fake_process_model),
        patch.object(build_gguf_ladder, "resolve_gguf_repo_spec", lambda *_: spec),
        patch.dict("os.environ", {"HF_TOKEN": "hf_test"}),
        patch.object(
            sys,
            "argv",
            ["build_gguf_ladder", "--model-id", "Tenet-8B-Qwen3-Unslop-v2", "--public"],
        ),
    ):
        build_gguf_ladder.main()
    assert recorded and recorded[0].private is False


# ---------------------------------------------------------------------------
# run_tenet_v3_foundry parser / _upload_to_hf wiring
# ---------------------------------------------------------------------------


def _call_upload(api: MagicMock, private: bool, tmp_path: Path) -> None:
    from scripts import run_tenet_v3_foundry

    fn = getattr(run_tenet_v3_foundry, "_upload_to_hf", None)
    if fn is None:
        pytest.skip("run_tenet_v3_foundry exposes no _upload_to_hf")
    if "private" not in inspect.signature(fn).parameters:
        pytest.skip("_upload_to_hf does not accept private")
    sig = inspect.signature(fn)
    mocks = {
        "api": api,
        "hf_api": api,
        "token": "hf_test",
        "hf_token": "hf_test",
        "checkpoint_dir": "/tmp/ckpt",
        "model_dir": "/tmp/ckpt",
        "local_dir": "/tmp/ckpt",
        "repo_id": "ns/Tenet-X",
        "gguf_repo_id": "ns/Tenet-X-GGUF",
        "model_id": "Tenet-X",
        "spec": {"model_id": "Tenet-X", "gguf_repo_id": "ns/Tenet-X-GGUF"},
        "readme_path": "/tmp/README.md",
        # _upload_to_hf requires real Path instances for these parameters
        "materialized_dir": tmp_path / "mat",
        "release_dir": tmp_path / "rel",
        "strata_path": tmp_path / "strata.toml",
    }
    overrides = {"private": private}
    args: list[object] = []
    kwargs: dict[str, object] = {}
    for name, param in sig.parameters.items():
        if name in overrides:
            value: object = overrides[name]
        elif name in mocks:
            value = mocks[name]
        else:
            if "token" in name:
                value = "hf_test"
            elif "repo" in name or "model" in name:
                value = "ns/Tenet-X"
            elif "dir" in name or "path" in name:
                value = "/tmp/ckpt"
            elif "namespace" in name or "org" in name or "user" in name:
                value = "ns"
            else:
                value = "value"
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY,):
            args.append(value)
        else:
            kwargs[name] = value
    patches = [patch("huggingface_hub.HfApi", return_value=api)]
    if hasattr(run_tenet_v3_foundry, "HfApi"):
        patches.append(patch.object(run_tenet_v3_foundry, "HfApi", return_value=api))
    try:
        for hf_api_patch in patches:
            hf_api_patch.start()
        fn(*args, **kwargs)
    finally:
        for hf_api_patch in reversed(patches):
            hf_api_patch.stop()


@pytest.mark.parametrize("private", [True, False])
def test_foundry_upload_passes_private_to_create_repo(private: bool, tmp_path: Path) -> None:
    api = MagicMock()
    _call_upload(api, private, tmp_path)
    assert api.create_repo.call_count >= 1
    _, create_kwargs = api.create_repo.call_args
    assert create_kwargs.get("private") is private


def test_foundry_parser_defaults_private_true() -> None:
    from scripts import run_tenet_v3_foundry

    parser_fn = getattr(run_tenet_v3_foundry, "_build_parser", None) or getattr(
        run_tenet_v3_foundry, "build_parser", None
    )
    if parser_fn is None:
        pytest.skip("run_tenet_v3_foundry exposes no standalone parser builder")
    parser = parser_fn()
    assert parser.get_default("private") is True


def test_foundry_parser_public_sets_private_false() -> None:
    from scripts import run_tenet_v3_foundry

    parser_fn = getattr(run_tenet_v3_foundry, "_build_parser", None) or getattr(
        run_tenet_v3_foundry, "build_parser", None
    )
    if parser_fn is None:
        pytest.skip("run_tenet_v3_foundry exposes no standalone parser builder")
    parser = parser_fn()
    assert parser.parse_args(["--public"]).private is False


# ---------------------------------------------------------------------------
# validate_staged_wave / publish_release_wave
# ---------------------------------------------------------------------------


def test_validate_staged_wave_happy_path_ready() -> None:
    api = _make_api()
    result = validate_staged_wave(
        api,
        ["Tenet-8B-Qwen3-Unslop-v2"],
        download_readme_fn=_readme_fn(READMES),
    )
    assert result["ready"] is True
    assert result["errors"] == []
    assert set(result["repos"]) == {
        "mr-andrey-isachenko/Tenet-Qwen3-8B-Abliterated-Unslop-v2-GGUF",
        "mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2",
    }


def test_validate_missing_gguf_file_blocks() -> None:
    api = _make_api(gguf_files=["README.md"])
    result = validate_staged_wave(
        api, ["Tenet-8B-Qwen3-Unslop-v2"], download_readme_fn=_readme_fn(READMES)
    )
    assert result["ready"] is False
    assert any(".gguf" in err for err in result["errors"])


def test_validate_missing_safetensors_blocks() -> None:
    api = _make_api(base_files=["config.json", "README.md"])
    result = validate_staged_wave(
        api, ["Tenet-8B-Qwen3-Unslop-v2"], download_readme_fn=_readme_fn(READMES)
    )
    assert result["ready"] is False
    assert any(".safetensors" in err for err in result["errors"])


def test_validate_stale_math_row_blocks_base_and_gguf() -> None:
    api = _make_api()
    stale = dict(READMES)
    stale["mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2"] = STALE_README
    result = validate_staged_wave(
        api, ["Tenet-8B-Qwen3-Unslop-v2"], download_readme_fn=_readme_fn(stale)
    )
    assert result["ready"] is False
    assert any("MATH-500" in err for err in result["errors"])


def test_validate_bad_gguf_parent_blocks() -> None:
    api = _make_api()
    bad = dict(READMES)
    bad["mr-andrey-isachenko/Tenet-Qwen3-8B-Abliterated-Unslop-v2-GGUF"] = GGUF_README.replace(
        "Qwen/Qwen3-8B", "someone-else/Other-Model"
    )
    result = validate_staged_wave(
        api, ["Tenet-8B-Qwen3-Unslop-v2"], download_readme_fn=_readme_fn(bad)
    )
    assert result["ready"] is False


def test_publish_wave_aborts_with_zero_visibility_calls() -> None:
    api = _make_api(gguf_files=["README.md"])  # GGUF has no .gguf -> invalid
    with pytest.raises(RuntimeError, match="Wave validation failed"):
        publish_release_wave(
            api,
            ["Tenet-8B-Qwen3-Unslop-v2"],
            run_post_hooks=False,
            download_readme_fn=_readme_fn(READMES),
        )
    assert api.update_repo_settings.call_count == 0
    assert api.update_repo_visibility.call_count == 0


def test_publish_wave_flips_base_and_gguf_public() -> None:
    api = _make_api()
    result = publish_release_wave(
        api,
        ["Tenet-8B-Qwen3-Unslop-v2"],
        run_post_hooks=False,
        download_readme_fn=_readme_fn(READMES),
    )
    assert result["ready"] is True
    flip_calls = (
        api.update_repo_settings.call_args_list or api.update_repo_visibility.call_args_list
    )
    flipped = [call.kwargs["repo_id"] for call in flip_calls]
    assert set(flipped) == {
        "mr-andrey-isachenko/Tenet-Qwen3-8B-Abliterated-Unslop-v2-GGUF",
        "mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2",
    }
    for call in flip_calls:
        assert call.kwargs["repo_type"] == "model"
        assert call.kwargs["private"] is False


def test_publish_wave_dry_run_validates_without_flip() -> None:
    api = _make_api()
    result = publish_release_wave(
        api,
        ["Tenet-8B-Qwen3-Unslop-v2"],
        run_post_hooks=False,
        dry_run=True,
        download_readme_fn=_readme_fn(READMES),
    )
    assert result["dry_run"] is True
    assert api.update_repo_settings.call_count == 0
    assert api.update_repo_visibility.call_count == 0


def test_publish_wave_runs_post_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    api = _make_api()
    ran: list[str] = []

    def fake_run(cmd, **_):  # noqa: ANN001
        ran.append(cmd[1])

    monkeypatch.setattr("scripts.hub.publish_release_wave.subprocess.run", fake_run)
    publish_release_wave(
        api,
        ["Tenet-8B-Qwen3-Unslop-v2"],
        run_post_hooks=True,
        download_readme_fn=_readme_fn(READMES),
    )
    assert any("create_tenet_collection.py" in cmd for cmd in ran)
    assert any("create_profile_readme.py" in cmd for cmd in ran)


# ---------------------------------------------------------------------------
# model_card helpers
# ---------------------------------------------------------------------------


def test_gguf_callout_mentions_third_party_warning() -> None:
    text = _gguf_callout_section("Tenet-8B-Qwen3-Unslop-v2", "mr-andrey-isachenko")
    assert "third-party" in text.lower()


def test_external_benchmarks_renders_scores_and_ignores_zero_math() -> None:
    text = _external_benchmarks_section(
        {
            "external_benchmarks": {
                "unclosed_think_rate": 0.001,
                "scores": {
                    "ifeval_strict": 0.83,
                    "math_500": 0.0,
                    "gpqa_diamond": 0.45,
                    "mmlu_pro": 0.71,
                },
            }
        }
    )
    assert "0.83" in text
    assert "| MATH-500 | 0.00 |" not in text
    assert "0.45" in text
    assert "0.71" in text


def test_why_tenet_table_renders_crest_and_strata_rows() -> None:
    metrics = {
        "max_block16_crest_factor": 4.36,
        "h21": {"untouched_expert_ratio": 0.9014, "router_weight_drift": 0.0},
    }
    text = _why_tenet_table(metrics)
    assert "4.36" in text
    assert "Crest" in text
    assert "90.14" in text or "0.90" in text
    assert "Strata" in text or "Router" in text


# ---------------------------------------------------------------------------
# refresh_hub_cards helpers
# ---------------------------------------------------------------------------


def test_extract_quant_handles_iq2_xs() -> None:
    assert _extract_quant_from_filename("Tenet-8B-IQ2_XS.gguf") == "IQ2_XS"


def test_extract_quant_handles_sharded_gguf() -> None:
    assert _extract_quant_from_filename("Tenet-8B-Q8_0-00001-of-00002.gguf") == "Q8_0"


def test_patch_base_readme_injects_relation_on_v3() -> None:
    fm_raw = (
        "---\n"
        "base_model: thinkingmachines/Inkling-2-Mini\n"
        "language:\n  - en\n"
        "---\n"
        "\n# Tenet v3 card\n"
    )
    patched = _patch_base_readme(
        "Tenet-26B-A3B-Inkling2-Unslop-v3",
        fm_raw,
        None,
    )
    assert "base_model_relation: finetune" in patched
    # sanity: relation line directly follows the base_model line
    lines = patched.splitlines()
    idx = next(i for i, ln in enumerate(lines) if ln.startswith("base_model:"))
    assert lines[idx + 1].startswith("base_model_relation:")


def test_patch_base_readme_replaces_why_tenet_dashes_with_foundry_metrics() -> None:
    raw = (
        "---\n"
        "base_model: thinkingmachines/Inkling-2-Mini\n"
        "language:\n  - en\n"
        "---\n\n"
        "# Tenet-26B-A3B-Inkling2-Unslop-v3\n\n"
        "## Why Tenet instead of Naive Abliteration?\n\n"
        "| Metric | Base | Naive Abliteration | Tenet (BF16) | Tenet (FP8 E4M3) |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| KL Collateral Drift | — | — | — | — |\n\n"
        "## Quickstart\n"
    )
    patched = _patch_base_readme(
        "Tenet-26B-A3B-Inkling2-Unslop-v3",
        raw,
        None,
        foundry_metrics={
            "h21": {
                "max_row_crest_factor": 11.2,
                "router_weight_drift": 0.0,
                "untouched_expert_ratio": 0.9,
            },
            "h22": {"loop_controller_drift": 0.0},
        },
    )
    assert "| KL Collateral Drift | — | — | — | — |" not in patched
    assert "| Max Row Crest-Factor (< 25.0) |" in patched
    assert "| Loop Controller Drift |" in patched
    assert "Official GGUF quants available" in patched
    assert "Note on third-party automated quants" in patched
