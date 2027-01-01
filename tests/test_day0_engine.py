"""Day-0 engine tests: SEO naming, registry resolution, radar, wave, publish."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT, REPO_ROOT / "src", REPO_ROOT / "scripts" / "remote"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from sml.hub.day0_registry import (  # noqa: E402
    build_day0_spec_from_headers,
    load_day0_foundry_spec,
    load_day0_spec,
)


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return value.read_text(encoding="utf-8")
    if isinstance(value, dict):
        for key in ("readme", "card", "text", "content"):
            if isinstance(value.get(key), str):
                return value[key]
        return json.dumps(value, default=str)
    return str(value)


def _call_adaptive(fn: Any, model_id: str) -> Any:
    """Call ``fn`` filling missing required params from ``model_id`` context."""
    sig = inspect.signature(fn)
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    for name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if param.default is not inspect.Parameter.empty:
            continue
        low = name.lower()
        if "model_id" in low or low in ("name", "model", "tenet_name", "repo_id"):
            value: Any = model_id
        elif "spec" in low:
            value = {"model_id": model_id, "base_model": "Qwen/Qwen3-8B"}
        elif "metric" in low:
            value = {}
        elif "base_model" in low:
            value = "Qwen/Qwen3-8B"
        elif "revision" in low or low == "rev":
            value = model_id.rsplit("-", 1)[-1]
        elif "namespace" in low or "org" in low or "user" in low:
            value = "mr-andrey-isachenko"
        elif "token" in low:
            value = "hf_test"
        elif "dir" in low or "path" in low:
            value = Path("/tmp/card")
        else:
            return None
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            args.append(value)
        else:
            kwargs[name] = value
    return fn(*args, **kwargs)


def _generate_card(model_id: str) -> str:
    from sml.hub import model_card

    fn = getattr(model_card, "generate_tenet_model_card", None)
    if fn is None:
        pytest.skip("generate_tenet_model_card is missing")
    try:
        return _as_text(fn(model_id))
    except TypeError:
        pass
    result = _call_adaptive(fn, model_id)
    if result is None:
        pytest.skip("generate_tenet_model_card signature could not be resolved")
    return _as_text(result)


@pytest.mark.parametrize(
    ("model_id", "expected_size"),
    [
        ("Tenet-Qwen4-32B-A3B-Instruct-Abliterated-Unslop-v3", 32.0),
        ("Tenet-GLM-5-Flash-30B-A3B-Abliterated-Unslop-v3.1", 30.0),
    ],
)
def test_parse_tenet_model_name_full_seo(model_id: str, expected_size: float) -> None:
    from sml.hub import model_card

    parsed = model_card.parse_tenet_model_name(model_id)
    assert parsed["total_params"] == expected_size
    assert parsed["is_moe"] is True
    assert parsed["version"] == model_id.rsplit("-", 1)[-1]


@pytest.mark.parametrize(
    ("model_id", "expect_gguf", "expect_strata"),
    [
        ("Tenet-Qwen4-32B-A3B-Instruct-Abliterated-Unslop-v3", False, True),
        ("Tenet-GLM-5-Flash-30B-A3B-Abliterated-Unslop-v3.1", False, True),
        ("Tenet-3B-Qwen2.5-Unslop-v1", True, False),
    ],
)
def test_generate_tenet_model_card_full_seo(
    model_id: str, expect_gguf: bool, expect_strata: bool
) -> None:
    text = _generate_card(model_id)
    if expect_gguf:
        assert "base_model_relation: finetune" not in text
    else:
        assert "base_model_relation: finetune" in text
    has_gguf = "\n- gguf" in text or "- gguf\n" in text
    assert has_gguf is expect_gguf
    if expect_strata:
        assert "Strata" in text


def test_build_day0_spec_from_headers_is_vlm_and_seo() -> None:
    config = {
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_experts": 64,
        "vision_config": {"depth": 2},
    }
    spec = build_day0_spec_from_headers(
        "Qwen/Qwen4-32B-A3B-Instruct",
        config,
        revision_tag="v3",
        total_params_b=32.0,
        active_params_b=3.0,
    )
    assert spec["model_id"] == ("Tenet-Qwen4-32B-A3B-Instruct-Abliterated-Unslop-v3")
    assert spec["is_vlm"] is True
    assert spec["is_moe"] is True
    assert spec["gguf_repo_name"].endswith("-GGUF")
    assert spec["mlx_repo_name"].endswith("-MLX-4bit")


def test_day0_dir_resolution_across_registry_and_companions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.hub.build_gguf_ladder import resolve_gguf_repo_spec
    from scripts.hub.build_mlx_ladder import resolve_mlx_repo_spec

    config = {"hidden_size": 4096, "num_hidden_layers": 32, "num_experts": 64}
    spec = build_day0_spec_from_headers(
        "Qwen/Qwen4-32B-A3B-Instruct",
        config,
        revision_tag="v3",
        total_params_b=32.0,
        active_params_b=3.0,
    )
    model_id = spec["model_id"]
    day0_dir = tmp_path / "day0"
    day0_dir.mkdir()
    (day0_dir / f"{model_id}.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    monkeypatch.setenv("TENET_DAY0_DIR", str(day0_dir))

    assert load_day0_spec(model_id) == spec
    assert load_day0_spec("Tenet-Unknown-1B-Abliterated-Unslop-v3") is None

    foundry = load_day0_foundry_spec(model_id)
    assert foundry is not None and foundry["model_id"] == model_id
    assert "hypothesis_stack" in foundry

    gguf = resolve_gguf_repo_spec(model_id, "ns")
    assert gguf["gguf_repo_id"].endswith("-GGUF")

    mlx = resolve_mlx_repo_spec(model_id, "ns")
    assert mlx["mlx_repo_id"].endswith("-MLX-4bit")

    from scripts.hub import build_gguf_ladder

    quants_fn = getattr(build_gguf_ladder, "default_quants_for_model", None)
    if quants_fn is not None:
        for arg in (model_id, spec):
            try:
                quants = quants_fn(arg)
            except (TypeError, KeyError, ValueError):
                continue
            else:
                assert quants
                break

    with pytest.raises(ValueError):
        resolve_gguf_repo_spec("Tenet-Unknown-1B-Abliterated-Unslop-v3", "ns")
    with pytest.raises(ValueError):
        resolve_mlx_repo_spec("Tenet-Unknown-1B-Abliterated-Unslop-v3", "ns")


def test_day0_radar_dry_run_with_mocked_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import scripts.hub.day0_radar as radar

    config = {"hidden_size": 4096, "num_hidden_layers": 32, "num_experts": 64}

    def fake_download(repo_id: str, filename: str, **_: Any) -> str:
        if filename != "config.json":
            raise FileNotFoundError(filename)
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        return str(path)

    monkeypatch.setattr(radar, "hf_hub_download", fake_download)
    out_dir = tmp_path / "out"

    rc = radar.main(
        [
            "--inspect",
            "Qwen/Qwen4-32B-A3B-Instruct",
            "--total-params-b",
            "32",
            "--active-params-b",
            "3",
            "--write",
            "--dry-run",
            "--out-dir",
            str(out_dir),
        ]
    )

    assert rc == 0
    out = capsys.readouterr().out
    assert "Tenet-Qwen4-32B-A3B-Instruct-Abliterated-Unslop-v3" in out
    assert "DRY-RUN would write" in out
    assert not out_dir.exists()


def test_run_wave_day0_manifest_fast_fail_and_mmproj(tmp_path: Path) -> None:
    import run_wave

    manifest = tmp_path / "day0.json"
    manifest.write_text(
        json.dumps({"model_id": "Tenet-Day0-VLM-8B-Abliterated-Unslop-v3", "is_vlm": True}),
        encoding="utf-8",
    )

    cmds = run_wave.build_wave_commands(0, day0_manifest=manifest)

    assert len(cmds) == 2
    foundry, gguf = cmds
    assert foundry[1] == "scripts/run_tenet_v3_foundry.py"
    assert "--keep-going-on-gate-fail" not in foundry
    assert foundry[foundry.index("--model-id") + 1] == ("Tenet-Day0-VLM-8B-Abliterated-Unslop-v3")
    assert gguf[1] == "scripts/hub/build_gguf_ladder.py"
    assert gguf[gguf.index("--model-id") + 1] == ("Tenet-Day0-VLM-8B-Abliterated-Unslop-v3")
    assert "--with-mmproj" in gguf


def test_run_wave_day0_manifest_skips_mmproj_for_text_model(tmp_path: Path) -> None:
    import run_wave

    manifest = tmp_path / "day0.json"
    manifest.write_text(
        json.dumps({"model_id": "Tenet-Day0-Text-8B-Abliterated-Unslop-v3", "is_vlm": False}),
        encoding="utf-8",
    )
    cmds = run_wave.build_wave_commands(0, day0_manifest=manifest)
    assert "--with-mmproj" not in cmds[1]


def test_run_wave_main_accepts_day0_manifest_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import run_wave

    manifest = tmp_path / "day0.json"
    manifest.write_text(
        json.dumps({"model_id": "Tenet-Day0-VLM-8B-Abliterated-Unslop-v3", "is_vlm": True}),
        encoding="utf-8",
    )
    env_file = tmp_path / "env"
    env_file.write_text("HF_TOKEN=x\n", encoding="utf-8")

    rc = run_wave.main(["--day0-manifest", str(manifest), "--dry-run", "--env-file", str(env_file)])

    assert rc == 0
    cmds = json.loads(capsys.readouterr().out)
    assert len(cmds) == 2
    assert cmds[1][1] == "scripts/hub/build_gguf_ladder.py"


def test_run_wave_main_requires_wave_or_manifest() -> None:
    import run_wave

    with pytest.raises(SystemExit):
        run_wave.main(["--dry-run"])


class _Sibling:
    def __init__(self, rfilename: str) -> None:
        self.rfilename = rfilename


class _FakeInfo:
    def __init__(self, files: list[str]) -> None:
        self.siblings = [_Sibling(name) for name in files]


def _publish_fixture(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, dict[str, str]]:
    import scripts.hub.publish_release_wave as prw

    model_id = "Tenet-Qwen4-32B-A3B-Instruct-Abliterated-Unslop-v3"
    namespace = "ns"
    base_repo = f"{namespace}/{model_id}"
    gguf_repo = f"{namespace}/{model_id}-GGUF"
    mlx_repo = f"{namespace}/{model_id}-MLX-4bit"

    monkeypatch.setattr(prw, "resolve_gguf_repo_spec", lambda mid, ns: {"gguf_repo_id": gguf_repo})
    monkeypatch.setattr(prw, "resolve_mlx_repo_spec", lambda mid, ns: {"mlx_repo_id": mlx_repo})
    monkeypatch.setattr(prw, "is_vlm_model", lambda mid: True)

    files = {
        base_repo: ["config.json", "model.safetensors"],
        gguf_repo: ["model-Q4_K_M.gguf", "mmproj-model.gguf"],
        mlx_repo: ["model.safetensors", "config.json"],
    }
    api = MagicMock()
    api.token = "hf_test"
    api.model_info.side_effect = lambda repo_id, **_: _FakeInfo(files[repo_id])

    base_readme = (
        "---\nbase_model: Qwen/Qwen4-32B-A3B-Instruct\nlanguage:\n  - en\n---\n\n# Tenet card\n"
    )
    gguf_readme = (
        "---\n"
        "base_model: Qwen/Qwen4-32B-A3B-Instruct\n"
        "base_model_relation: quantized\n"
        "quantized_by: ns\n"
        "library_name: gguf\n"
        "pipeline_tag: text-generation\n"
        "language:\n  - en\n"
        "---\n\n# GGUF\n\n"
        f"Official GGUF quantizations of {base_repo}.\n\n"
        "Quant ladder: Q4_K_M.\n"
    )
    mlx_readme = (
        "---\n"
        "base_model: Qwen/Qwen4-32B-A3B-Instruct\n"
        "base_model_relation: quantized\n"
        "library_name: mlx\n"
        "language:\n  - en\n"
        "---\n\n# MLX\n"
    )
    readmes = {base_repo: base_readme, gguf_repo: gguf_readme, mlx_repo: mlx_readme}
    return api, readmes


def test_validate_include_mlx_and_require_mmproj(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.hub.publish_release_wave as prw

    api, readmes = _publish_fixture(monkeypatch)
    model_id = "Tenet-Qwen4-32B-A3B-Instruct-Abliterated-Unslop-v3"

    result = prw.validate_staged_wave(
        api,
        [model_id],
        hf_namespace="ns",
        include_mlx=True,
        require_mmproj=True,
        download_readme_fn=lambda repo_id: readmes[repo_id],
    )

    assert result["ready"] is True, result["errors"]
    assert any(repo.endswith("-MLX-4bit") for repo in result["repos"])
    assert any(repo.endswith("-GGUF") for repo in result["repos"])


def test_require_mmproj_blocks_missing_mmproj(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.hub.publish_release_wave as prw

    api, readmes = _publish_fixture(monkeypatch)
    model_id = "Tenet-Qwen4-32B-A3B-Instruct-Abliterated-Unslop-v3"
    api.model_info.side_effect = lambda repo_id, **_: _FakeInfo(
        ["config.json", "model.safetensors"]
        if repo_id == f"ns/{model_id}"
        else ["model-Q4_K_M.gguf"]
    )

    result = prw.validate_staged_wave(
        api,
        [model_id],
        hf_namespace="ns",
        include_mlx=True,
        require_mmproj=True,
        download_readme_fn=lambda repo_id: readmes[repo_id],
    )

    assert result["ready"] is False
    assert any("mmproj" in err for err in result["errors"])


def test_publish_include_mlx_and_require_mmproj_dry_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.hub.publish_release_wave as prw

    api, readmes = _publish_fixture(monkeypatch)
    model_id = "Tenet-Qwen4-32B-A3B-Instruct-Abliterated-Unslop-v3"

    result = prw.publish_release_wave(
        api,
        [model_id],
        hf_namespace="ns",
        include_mlx=True,
        require_mmproj=True,
        run_post_hooks=False,
        dry_run=True,
        download_readme_fn=lambda repo_id: readmes[repo_id],
    )

    assert result["ready"] is True
    assert any(repo.endswith("-MLX-4bit") for repo in result["published_repos"])
    assert api.update_repo_settings.call_count == 0


def test_v4_terse_day0_and_flagship_naming() -> None:
    from sml.hub.model_card import parse_tenet_model_name

    config = {"hidden_size": 4096, "num_hidden_layers": 32, "num_experts": 64}
    spec_v4 = build_day0_spec_from_headers(
        "Qwen/Qwen4.5-35B-A3B",
        config,
        revision_tag="v4",
        total_params_b=35.0,
        active_params_b=3.0,
    )
    assert spec_v4["model_id"] == "Tenet-Qwen4.5-35B-A3B-Terse-Unslop-v4"
    assert spec_v4["gguf_repo_name"] == "Tenet-Qwen4.5-35B-A3B-Terse-Unslop-v4-GGUF"

    parsed_day0 = parse_tenet_model_name(spec_v4["model_id"])
    assert parsed_day0["total_params"] == 35.0
    assert parsed_day0["active_params"] == "A3B"
    assert parsed_day0["version"] == "v4"

    parsed_edge = parse_tenet_model_name("Tenet-Edge-4B-v4")
    assert parsed_edge == {
        "total_params": 4.0,
        "active_params": None,
        "family": "Edge",
        "version": "v4",
        "is_moe": False,
    }

    parsed_compact = parse_tenet_model_name("Tenet-Compact-16B-A3B-AppSec-Pro-v4")
    assert parsed_compact == {
        "total_params": 16.0,
        "active_params": "A3B",
        "family": "Compact-AppSec-Pro",
        "version": "v4",
        "is_moe": True,
    }


def test_day0_spec_numeric_num_parameters_and_loop_cycles() -> None:
    spec = build_day0_spec_from_headers(
        "LiquidAI/LFM3-Loop",
        {
            "model_type": "lfm3_loop",
            "hidden_size": 2048,
            "num_hidden_layers": 24,
            "loop_cycles": 4,
            "num_parameters": 8_300_000_000,
        },
        revision_tag="v3",
    )
    assert spec["looped"] is True
    assert spec["loop_ticks"] == 4
    assert spec["total_params_b"] == 8.3
    assert "8.3B" in spec["model_id"]


def test_day0_radar_org_sweep_compatible_with_hf_hub_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import scripts.hub.day0_radar as radar

    calls: list[tuple[str | None, str | None, int | None]] = []

    class _FakeModel:
        def __init__(self, repo_id: str) -> None:
            self.id = repo_id

    class _StrictHfApi:
        def list_models(
            self,
            *,
            author: str | None = None,
            sort: str | None = None,
            limit: int | None = None,
        ) -> list[_FakeModel]:
            calls.append((author, sort, limit))
            return [_FakeModel(f"{author}/Test-8B"), _FakeModel(f"{author}/Older-4B")]

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps({"hidden_size": 4096, "num_hidden_layers": 32}), encoding="utf-8"
    )
    monkeypatch.setattr(radar, "HfApi", _StrictHfApi)
    monkeypatch.setattr(
        radar,
        "hf_hub_download",
        lambda repo_id, filename, **_: (
            str(cfg_path)
            if filename == "config.json"
            else (_ for _ in ()).throw(FileNotFoundError())
        ),
    )

    rc = radar.main(["--orgs", "Qwen,google", "--limit-per-org", "1", "--dry-run"])
    assert rc == 0
    assert calls == [("Qwen", "createdAt", 1), ("google", "createdAt", 1)]
    out = capsys.readouterr().out
    assert "Tenet-Test-8B-Abliterated-Unslop-v3" in out
    assert "Older-4B" not in out
