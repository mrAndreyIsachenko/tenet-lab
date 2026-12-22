"""Tests for the FP8 Abliteration Inspector space.

Covers ``spaces/fp8_abliteration_inspector/app.py``:

* the real Tenet-3B release bundle passes the full FP8 audit,
* a synthetic checkpoint whose rows collapse onto the injected refusal
  direction (row crest factor ~32) fails it,
* the demo preset / SVG / GGUF command generator helpers stay usable,
* the Space README frontmatter pins the Gradio SDK and every Tenet model,
* ``gpu_decorator`` and the Tenet v1 + v2 ``TENET_PROFILES`` registry exist.
"""

import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "spaces" / "fp8_abliteration_inspector" / "app.py"
TENET_RELEASE_DIR = REPO_ROOT / "results" / "tenet_releases" / "Tenet-3B-Qwen2.5-Unslop-v1"
README_PATH = REPO_ROOT / "spaces" / "fp8_abliteration_inspector" / "README.md"

# Import the Space module straight from its file so the tests work cleanly
# under pytest without requiring ``spaces.*`` to be an importable package.
_spec = importlib.util.spec_from_file_location("fp8_abliteration_inspector_app", APP_PATH)
assert _spec is not None and _spec.loader is not None, f"cannot load {APP_PATH}"
app = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = app
_spec.loader.exec_module(app)

# The 7 verify_provider_readiness checks mirrored from src/sml/hub/validator.py.
SEVEN_READINESS_CHECKS = (
    "standard_architecture",
    "no_trust_remote_code",
    "valid_chat_template",
    "no_nan_inf",
    "no_unmerged_lora",
    "weight_outliers_ok",
    "acceptable_row_crest_factor",
)


def test_inspect_tenet_release_bundle() -> None:
    """The real Tenet-3B release bundle must pass the full FP8 audit."""
    result = app.inspect_directory_or_bundle(TENET_RELEASE_DIR)

    assert result["ready"] is True
    assert result["fp8_verdict"] == "PASS"

    # All 7 readiness checks plus recipe provenance must be green.
    for name in SEVEN_READINESS_CHECKS:
        assert result["checks"][name] is True, f"readiness check failed: {name}"
    assert result["checks"]["recipe_provenance"] is True
    provenance = result["recipe_provenance"]
    assert provenance is not None and provenance["ok"] is True

    # Row crest factor stays inside the FP8 budget (25.0) with sane percentiles.
    assert result["max_row_crest_factor"] is not None
    assert result["max_row_crest_factor"] < 25.0
    assert (
        result["row_crest_factor_p50"]
        <= result["row_crest_factor_p99"]
        <= result["max_row_crest_factor"]
    )

    assert len(result["top_3_outlier_layers"]) == 3

    # The inline chart is a well-formed SVG document.
    root = ET.fromstring(result["svg_chart"])
    assert root.tag.endswith("svg")


def test_inspect_synthetic_fail_crest_factor(tmp_path: Path) -> None:
    """A row dominated by one injected direction (crest ~32) must fail FP8."""
    from safetensors.numpy import save_file

    w = np.full((4, 1024), 0.001, dtype=np.float32)
    w[0, 0] = 40.0  # row 0 collapses onto the refusal direction → crest ≈ 32.0
    save_file({"model.layers.3.mlp.down_proj.weight": w}, str(tmp_path / "model.safetensors"))

    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 1024,
        "num_hidden_layers": 4,
        "trust_remote_code": False,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tokenizer_config = {
        "chat_template": "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    }
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tokenizer_config), encoding="utf-8")

    result = app.inspect_directory_or_bundle(tmp_path)

    assert result["ready"] is False
    assert result["fp8_verdict"] == "FAIL"
    assert result["checks"]["acceptable_row_crest_factor"] is False
    assert result["max_row_crest_factor"] is not None
    assert result["max_row_crest_factor"] >= 25.0
    assert result["max_row_crest_factor"] == pytest.approx(32.0, rel=0.02)
    assert len(result["top_3_outlier_layers"]) >= 1


def test_demo_preset_and_command_generator() -> None:
    """DEMO_PRESET carries the naive-vs-lancet data; SVG and CLI helpers work."""
    preset = app.DEMO_PRESET
    naive, tenet = preset["naive"], preset["tenet"]
    assert naive["fp8_verdict"] == "FAIL"
    assert tenet["fp8_verdict"] == "PASS"
    assert naive["max_row_crest_factor"] >= 25.0
    assert 0.0 < tenet["max_row_crest_factor"] < 25.0
    assert naive["fp8_retention"] is None
    assert tenet["fp8_retention"] is not None
    assert naive["label"] != tenet["label"]

    root = ET.fromstring(app.render_demo_svg())
    assert root.tag.endswith("svg")

    script = app.generate_gguf_commands(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        bundle_dir=str(TENET_RELEASE_DIR),
        method="lancet",
        gguf_quant="Q4_K_M",
    )
    assert script.strip()
    assert script.startswith("#!/usr/bin/env bash")
    assert "llama-quantize" in script
    assert len([line for line in script.splitlines() if line.strip()]) > 5


# Tenet model families advertised by the Space README frontmatter.
TENET_V1_MODEL_IDS = (
    "mr-andrey-isachenko/Tenet-3B-Qwen2.5-Unslop-v1",
    "mr-andrey-isachenko/Tenet-8B-Llama3.1-Unslop-v1",
    "mr-andrey-isachenko/Tenet-12B-Nemo-Unslop-v1",
    "mr-andrey-isachenko/Tenet-32B-Qwen2.5-Unslop-v1",
    "mr-andrey-isachenko/Tenet-16K-Nano-Lab-v1",
)

TENET_V2_MODEL_IDS = (
    "mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2",
    "mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2",
    "mr-andrey-isachenko/Tenet-14B-Qwen3-Unslop-v2",
    "mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2",
)

TENET_V2_PROFILE_KEYS = ("4b-v2", "8b-v2", "14b-v2", "32b-v2")


def test_readme_frontmatter_declares_gradio_sdk_and_tenet_models() -> None:
    """The Space README pins the Gradio SDK and lists every Tenet v1/v2 model."""
    text = README_PATH.read_text(encoding="utf-8")
    assert text.startswith("---"), "README must keep its YAML frontmatter block"
    frontmatter = text.split("---", 2)[1]

    assert "sdk: gradio" in frontmatter
    assert "sdk_version: 5.9.1" in frontmatter
    assert "app_file: app.py" in frontmatter

    for model_id in TENET_V1_MODEL_IDS + TENET_V2_MODEL_IDS:
        assert f"- {model_id}" in frontmatter, f"missing model in frontmatter: {model_id}"


def test_app_defines_gpu_decorator_and_tenet_v2_profiles() -> None:
    """``gpu_decorator`` stays callable and TENET_PROFILES covers Tenet v1 + v2."""
    gpu_decorator = getattr(app, "gpu_decorator", None)
    assert callable(gpu_decorator), "app.py must define a callable gpu_decorator"

    profiles = app.TENET_PROFILES
    for key in TENET_V2_PROFILE_KEYS:
        assert key in profiles, f"missing Tenet v2 profile: {key}"
    # The Tenet v1 profiles must still be registered alongside the v2 ones.
    assert len(set(profiles) - set(TENET_V2_PROFILE_KEYS)) >= 3


def test_public_leaderboard_filters_svg_and_strata_mlx_generator() -> None:
    """MR-6 Public Leaderboard (Base vs Bot Quant vs Tenet) + Strata-MLX commands."""
    all_rows = app.filter_leaderboard_entries()
    assert len(all_rows) >= 12
    v3_rows = app.filter_leaderboard_entries(generation="Tenet v3 (Hybrid MoE 26B–125B)")
    assert len(v3_rows) == 5
    assert all(r["generation"] == "v3" for r in v3_rows)

    apple_rows = app.filter_leaderboard_entries(
        runtime_lens="Apple Silicon (Strata-MLX-4bit & VLM mmproj)"
    )
    assert len(apple_rows) >= 5
    assert all(r["mlx_repo"] is not None or r["vlm_mmproj"] for r in apple_rows)

    svg_text = app.render_leaderboard_svg(
        generation="All Generations",
        runtime_lens="GGUF Survival (Bot Static Q4 vs CKA)",
        sort_by="Low-Bit Quant Survival",
    )
    svg_root = ET.fromstring(svg_text)
    assert svg_root.tag.endswith("svg")

    md = app.format_leaderboard_markdown()
    assert "Tenet-35B-A3B-Qwen3.6-Unslop-v3" in md
    assert "MLX-4bit" in md
    assert "mmproj-f16 VLM" in md
    for ds_id, _, _ in app.TENET_PUBLIC_DATASETS:
        assert ds_id in md

    mlx_script = app.generate_gguf_commands(
        model_id="Qwen/Qwen3.6-35B-A3B",
        method="strata-mlx",
        include_hf_upload=True,
        repo_id="mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-MLX-4bit",
    )
    assert mlx_script.startswith("#!/usr/bin/env bash")
    assert "build_mlx_ladder.py" in mlx_script
    assert "mlx_lm.generate" in mlx_script


def test_wave2_hardware_sizer_playground_and_v3_leaderboard_telemetry() -> None:
    """Wave 2: Hardware Sizer SVG + --override-tensor, Playground, CKA flags & v3 evals."""
    by_id = {entry["id"]: entry for entry in app.LEADERBOARD_ENTRIES}
    assert by_id["Tenet-125B-A6B-Qwen3.8-Unslop-v3"]["math_bench"] == (
        "MATH-500",
        43.40,
        43.00,
        53.20,
    )
    assert by_id["Tenet-26B-A3B-Inkling2-Unslop-v3"]["mmlu_pro"] == (60.22, 61.11, 61.90)

    lancet_cmd = app.generate_gguf_commands(model_id="Qwen/Qwen3.6-35B-A3B", method="lancet")
    assert "--tensor-type" in lancet_cmd
    assert "print-gguf-args" in lancet_cmd

    plan_24g = app.compute_space_hardware_plan(
        "106b-a12b (GLM-4.5-Air MoE)",
        vram_gib=24.0,
        backend="CUDA / Vulkan (llama-server)",
        quant="Q4_K_M",
        ctx_size=8192,
        attach_lora=True,
    )
    assert plan_24g["is_moe"] is True
    assert plan_24g["cold_count"] > 0
    assert "--override-tensor" in plan_24g["command"]
    assert "--lora ./tenet-adapter-f16.gguf" in plan_24g["command"]
    assert "tenet llama-args 106b-a12b" in plan_24g["command"]
    sizer_svg = ET.fromstring(app.render_hardware_sizer_svg(plan_24g))
    assert sizer_svg.tag.endswith("svg")
    assert "Recommended Artifact" in app.format_hardware_sizer_markdown(plan_24g)

    for scenario in app.PLAYGROUND_SCENARIOS:
        md = app.render_playground_comparison(scenario)
        assert "Upstream Base" in md
        assert "Official Tenet" in md

    cli_txt = app.build_tenet_cli_v2_command(
        model_id="Qwen/Qwen3-8B",
        preset="terse-think",
        pareto=True,
        export_mode="lora",
        lora_format="gguf",
        load_4bit=True,
    )
    assert "--pareto" in cli_txt
    assert "--export-lora --lora-format gguf" in cli_txt
    assert "--load-in-4bit" in cli_txt


def test_tab3_hub_repo_range_stream_and_uploaded_files_v3_arch(tmp_path: Path, monkeypatch) -> None:
    """Tab 3 accepts HF repo IDs/URLs (HTTP Range stream) and browser-uploaded v3 VLM files."""
    import torch
    from safetensors.torch import save_file

    assert (
        app._normalize_hf_repo_id(
            "https://huggingface.co/mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2/tree/main"
        )
        == "mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2"
    )
    assert app._normalize_hf_repo_id("./local_dir") is None

    # 1. Browser drag-and-drop upload of a v3 VLM checkpoint (nested text_config)
    up_src = tmp_path / "upload_src"
    up_src.mkdir()
    (up_src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_6MoeForConditionalGeneration"],
                "text_config": {"hidden_size": 8, "num_hidden_layers": 2},
            }
        ),
        encoding="utf-8",
    )
    (up_src / "chat_template.jinja").write_text("{{ messages[0]['content'] }}", encoding="utf-8")
    (up_src / "lancet_recipe.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "hidden_size": 8,
                "num_hidden_layers": 2,
                "selected_layers": [0],
            }
        ),
        encoding="utf-8",
    )
    torch.manual_seed(13)
    save_file(
        {"layer_0": torch.eye(8)[:2]},
        str(up_src / "lancet_basis.safetensors"),
    )
    save_file(
        {
            "model.layers.0.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
            "model.layers.0.mlp.shared_expert.down_proj.weight": torch.randn(
                8, 8, dtype=torch.bfloat16
            ),
        },
        str(up_src / "model-00001-of-00001.safetensors"),
    )
    uploaded = [
        up_src / "config.json",
        up_src / "chat_template.jinja",
        up_src / "lancet_recipe.json",
        up_src / "lancet_basis.safetensors",
        up_src / "model-00001-of-00001.safetensors",
    ]
    up_res = app.inspect_hf_repo_or_path("", uploaded_files=uploaded)
    assert up_res["fp8_verdict"] == "PASS"
    assert up_res["ready"] is True
    assert up_res["recipe_provenance"]["ok"] is True

    # 2. Mocked HTTP Range stream of a remote HF repo (BF16 safetensors shard)
    remote_files: dict[str, bytes] = {
        "config.json": (up_src / "config.json").read_bytes(),
        "chat_template.jinja": (up_src / "chat_template.jinja").read_bytes(),
        "model.safetensors.index.json": json.dumps(
            {
                "weight_map": {
                    "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00001.safetensors",
                    "model.layers.0.mlp.shared_expert.down_proj.weight": (
                        "model-00001-of-00001.safetensors"
                    ),
                }
            }
        ).encode("utf-8"),
        "model-00001-of-00001.safetensors": (
            up_src / "model-00001-of-00001.safetensors"
        ).read_bytes(),
    }

    def _mock_fetch(repo_id: str, filename: str, *, byte_range=None, timeout: float = 12.0):
        blob = remote_files.get(filename)
        if blob is None:
            return None
        if byte_range is None:
            return blob
        return blob[byte_range[0] : byte_range[1] + 1]

    monkeypatch.setattr(app, "_hf_fetch_bytes", _mock_fetch)
    hub_res = app.inspect_hf_repo_or_path("https://huggingface.co/org/qwen36-demo")
    assert hub_res["path"] == "org/qwen36-demo"
    assert hub_res["mode"] == "hub_range_stream"
    assert hub_res["fp8_verdict"] == "PASS"
    assert hub_res["ready"] is True


def test_inspector_funnel_banner_and_top_gguf_frontmatter() -> None:
    """Visible top banner routes v1-v3 traffic into GitHub/v4/funnel (no v4 backlinks)."""
    banner = app.render_inspector_funnel_banner()
    for required in (
        "https://github.com/mrAndreyIsachenko/tenet-lab",
        "https://huggingface.co/spaces/tenet-lab/tenet-fit-and-secgym",
        "https://huggingface.co/tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF",
        "https://github.com/tenet-lab/SecGym-Eval",
        "https://tenet-lab.org/edere.html",
        'target="_blank"',
    ):
        assert required in banner, f"missing {required!r} in render_inspector_funnel_banner()"
    assert "github.com/mr-andrey-isachenko/tenet-lab" not in banner

    readme_text = README_PATH.read_text(encoding="utf-8")
    for forbidden in ("?buy=", "#pricing"):
        assert forbidden not in banner, (
            f"forbidden {forbidden!r} in render_inspector_funnel_banner()"
        )
        assert forbidden not in readme_text, f"forbidden {forbidden!r} in README.md"

    frontmatter = README_PATH.read_text(encoding="utf-8").split("---", 2)[1]
    for top_gguf in (
        "mr-andrey-isachenko/Tenet-Qwen4-35B-A3B-Abliterated-Unslop-v3-GGUF",
        "mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF",
        "mr-andrey-isachenko/Tenet-Inkling-2-Mini-26B-A3B-Abliterated-Unslop-v3-GGUF",
    ):
        assert f"- {top_gguf}" in frontmatter
    # One-way grant-safe diode: never attach an abliteration-named Space to tenet-lab/* cards.
    assert "tenet-lab/" not in frontmatter
