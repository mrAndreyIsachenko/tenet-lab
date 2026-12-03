"""Build and publish the official Tenet ``-MLX-4bit`` companion repos."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

try:
    from sml.hub.model_card import (  # noqa: E402
        TENET_MLX_REPOS,
        generate_tenet_mlx_model_card,
        is_vlm_model,
        parse_tenet_model_name,
    )
except ModuleNotFoundError:  # pragma: no cover - lightweight mlx-venv without torch
    import importlib.util as _importlib_util

    _mc_spec = _importlib_util.spec_from_file_location(
        "_sml_hub_model_card", REPO_ROOT / "src" / "sml" / "hub" / "model_card.py"
    )
    assert _mc_spec is not None and _mc_spec.loader is not None
    _mc_mod = _importlib_util.module_from_spec(_mc_spec)
    sys.modules[_mc_spec.name] = _mc_mod
    _mc_spec.loader.exec_module(_mc_mod)
    TENET_MLX_REPOS = _mc_mod.TENET_MLX_REPOS
    generate_tenet_mlx_model_card = _mc_mod.generate_tenet_mlx_model_card
    is_vlm_model = _mc_mod.is_vlm_model
    parse_tenet_model_name = _mc_mod.parse_tenet_model_name

try:
    from sml.hub.day0_registry import load_day0_spec
except Exception:  # pragma: no cover - lightweight mlx-venv without torch
    import importlib.util as _importlib_util_day0

    _d0_spec = _importlib_util_day0.spec_from_file_location(
        "_day0_reg", REPO_ROOT / "src" / "sml" / "hub" / "day0_registry.py"
    )
    assert _d0_spec is not None and _d0_spec.loader is not None
    _d0_mod = _importlib_util_day0.module_from_spec(_d0_spec)
    sys.modules[_d0_spec.name] = _d0_mod
    _d0_spec.loader.exec_module(_d0_mod)
    load_day0_spec = _d0_mod.load_day0_spec


try:  # pragma: no cover - shared helpers live in the GGUF ladder module
    from scripts.hub import build_gguf_ladder as _gguf_ladder
except Exception:  # pragma: no cover
    try:
        import build_gguf_ladder as _gguf_ladder  # type: ignore[no-redef]
    except Exception:
        _gguf_ladder = None  # type: ignore[assignment]


def _gguf_attr(name: str, default: Any) -> Any:
    return getattr(_gguf_ladder, name, default)


BASE_MODELS: dict[str, str] = _gguf_attr("BASE_MODELS", {})
DEFAULT_HF_NAMESPACE: str = _gguf_attr("DEFAULT_HF_NAMESPACE", "mr-andrey-isachenko")
_read_json_if_present: Any = _gguf_attr("_read_json_if_present", None)
_load_hf_token: Any = _gguf_attr("_load_hf_token", None)
_load_card_metrics: Any = _gguf_attr("_load_card_metrics", None)
prepare_checkpoint_for_gguf: Any = _gguf_attr("prepare_checkpoint_for_gguf", None)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MLX_PYTHON = REPO_ROOT / ".tools" / "mlx-venv" / "bin" / "python"

_FROZEN_PATH_TOKENS = (
    "vision_tower",
    "vision_model",
    "visual",
    "embed_vision",
    "multi_modal_projector",
    "mm_projector",
    "img_projector",
    "vl_connector",
    "patch_merge_mlp",
    "audio_tower",
    "audio_model",
    "embed_audio",
    "aligner",
    "loop_gate",
    "a_log",
    "dt_bias",
    "conv1d",
    "engram",
    ".hc.",
    ".ple.",
    "ple_embedding",
    "ngram_embedding",
    "ple_conv1d",
    "ple_norm",
    "ple_key",
    "ple_value",
)

_ROUTER_PATH_SUFFIXES = (".gate", ".router", ".shared_expert_gate")

_HIGH_PRECISION_TOKENS = ("shared_expert", "shared_experts", "lm_head", "embed_tokens", "mtp")

_COLD_EXPERT_TOKENS = ("switch_mlp", "switch_glu", "experts")

_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def _as_int_set(value: Any) -> set[int]:
    result: set[int] = set()
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            try:
                result.add(int(item))
            except (TypeError, ValueError):
                continue
    return result


def _weight_tail_dim(module: Any) -> int | None:
    weight = getattr(module, "weight", None)
    shape = getattr(weight, "shape", None)
    if shape is None:
        return None
    try:
        return int(shape[-1])
    except (IndexError, TypeError, ValueError):
        return None


def _layer_index(path: str) -> int | None:
    match = _LAYER_RE.search(path)
    return int(match.group(1)) if match else None


def resolve_mlx_repo_spec(
    model_id: str,
    hf_namespace: str = DEFAULT_HF_NAMESPACE,
) -> dict[str, Any]:
    """Resolve the parent/companion repository identity for ``model_id``."""
    if model_id in TENET_MLX_REPOS:
        mlx_repo_name = TENET_MLX_REPOS[model_id]
        parsed = parse_tenet_model_name(model_id)
        base_model = BASE_MODELS.get(model_id, "") if isinstance(BASE_MODELS, dict) else ""
        if isinstance(base_model, dict):
            base_model = base_model.get("base_model") or base_model.get("model") or ""

        return {
            "model_id": model_id,
            "parent_repo_id": f"{hf_namespace}/{model_id}",
            "mlx_repo_name": mlx_repo_name,
            "mlx_repo_id": f"{hf_namespace}/{mlx_repo_name}",
            "base_model": str(base_model or ""),
            "is_moe": bool(parsed["is_moe"]),
            "is_vlm": is_vlm_model(model_id),
        }

    day0 = load_day0_spec(model_id)
    if day0 is not None and day0.get("mlx_repo_name"):
        mlx_repo_name = day0["mlx_repo_name"]
        return {
            "model_id": model_id,
            "parent_repo_id": f"{hf_namespace}/{model_id}",
            "mlx_repo_name": mlx_repo_name,
            "mlx_repo_id": f"{hf_namespace}/{mlx_repo_name}",
            "base_model": str(day0.get("base_model") or ""),
            "is_moe": bool(day0.get("is_moe", False)),
            "is_vlm": bool(day0.get("is_vlm", is_vlm_model(model_id))),
        }

    raise ValueError(f"No official MLX companion repo is registered for '{model_id}'")


def build_strata_quant_predicate(
    cka_recipe: dict[str, Any] | None = None,
    strata_config: dict[str, Any] | None = None,
    *,
    default_bits: int = 4,
    group_size: int = 64,
    is_moe: bool = False,
):
    """Build the Strata tier-aware ``mlx_lm``/``mlx_vlm`` quant predicate."""
    cka = cka_recipe if isinstance(cka_recipe, dict) else {}
    strata = strata_config if isinstance(strata_config, dict) else {}

    q8_layers = _as_int_set(cka.get("q8_0_layers"))
    q6_layers = (
        _as_int_set(cka.get("q6_k_layers"))
        | _as_int_set(cka.get("selected_layers"))
        | _as_int_set(strata.get("edited_layers"))
    )
    router_bits = strata.get("router_bits")

    def predicate(
        path: str,
        module: Any,
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> bool | dict[str, Any]:
        if not hasattr(module, "to_quantized"):
            return False

        lowered = str(path).lower()
        tail = _weight_tail_dim(module)

        def quant_config(bits: int) -> bool | dict[str, Any]:
            if tail is not None and group_size > 0 and tail % group_size != 0:
                return False
            return {"group_size": group_size, "bits": bits, "mode": "affine"}

        if any(token in lowered for token in _FROZEN_PATH_TOKENS):
            return False

        is_router = lowered.endswith(_ROUTER_PATH_SUFFIXES) or "ffn_gate_inp" in lowered
        if is_router:
            return quant_config(8) if router_bits == 8 else False

        layer = _layer_index(lowered)

        if layer is not None and layer in q8_layers:
            is_cold_expert = any(token in lowered for token in _COLD_EXPERT_TOKENS)
            is_surgical = (
                "o_proj" in lowered
                or "out_proj" in lowered
                or "shared_expert" in lowered
                or "mtp" in lowered
                or ("down_proj" in lowered and not is_moe)
            )
            if is_surgical and not is_cold_expert:
                return quant_config(8)

        if (layer is not None and layer in q6_layers) or any(
            token in lowered for token in _HIGH_PRECISION_TOKENS
        ):
            return quant_config(6)

        return quant_config(default_bits)

    return predicate


_INLINE_PREDICATE_RUNNER = r"""
import importlib.util
import json
import sys


def _load_module(path):
    spec = importlib.util.spec_from_file_location("build_mlx_ladder", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_mlx_ladder"] = module
    spec.loader.exec_module(module)
    return module


def _read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main(argv):
    (ckpt, out, module_path, cka_path, strata_path, vlm, nvfp4, moe, bits, group) = argv
    module = _load_module(module_path)
    predicate = module.build_strata_quant_predicate(
        _read_json(cka_path),
        _read_json(strata_path),
        default_bits=int(bits),
        group_size=int(group),
        is_moe=(moe == "1"),
    )
    if nvfp4 == "1":
        from mlx_vlm.convert import convert as convert_vlm
        convert_vlm(ckpt, out, quantize=False)
    elif vlm == "1":
        from mlx_vlm.convert import convert as convert_vlm
        convert_vlm(ckpt, out, quantize=True, q_bits=int(bits),
                    q_group_size=int(group), quant_predicate=predicate)
    else:
        from mlx_lm import convert as convert_lm
        convert_lm(ckpt, out, quantize=True, q_bits=int(bits),
                   q_group_size=int(group), quant_predicate=predicate)


if __name__ == "__main__":
    main(sys.argv[1:])
"""


def _resolve_mlx_python(mlx_python: Path | None) -> Path:
    if mlx_python is not None:
        return Path(mlx_python)
    if DEFAULT_MLX_PYTHON.exists():
        return DEFAULT_MLX_PYTHON
    return Path(sys.executable)


def _checkpoint_is_nvfp4(ckpt_dir: Path) -> bool:
    quant_config = ckpt_dir / "hf_quant_config.json"
    if quant_config.exists():
        try:
            data = json.loads(quant_config.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if "nvfp4" in json.dumps(data).lower():
            return True

    config_path = ckpt_dir / "config.json"
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config = {}
        if str(config.get("quant_algo", "")).upper() == "NVFP4":
            return True
        if "nvfp4" in str(config.get("quantization_config", "")).lower():
            return True
    return False


def convert_checkpoint_to_mlx(
    ckpt_dir: Path,
    out_dir: Path,
    *,
    is_vlm: bool,
    cka_recipe: dict[str, Any],
    strata_config: dict[str, Any] | None = None,
    mlx_python: Path | None = None,
    q_bits: int = 4,
    q_group_size: int = 64,
) -> dict[str, Any]:
    """Convert a HF checkpoint into an MLX repo with Strata quantization."""
    ckpt_dir = Path(ckpt_dir)
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    cka_recipe = cka_recipe if isinstance(cka_recipe, dict) else {}
    strata_config = strata_config if isinstance(strata_config, dict) else {}
    is_nvfp4 = _checkpoint_is_nvfp4(ckpt_dir)

    scratch = out_dir.parent / "_mlx_convert_meta"
    scratch.mkdir(parents=True, exist_ok=True)
    cka_path = scratch / "cka_quant_recipe.json"
    strata_path = scratch / "strata.json"
    cka_path.write_text(json.dumps(cka_recipe), encoding="utf-8")
    strata_path.write_text(json.dumps(strata_config), encoding="utf-8")

    argv = [
        str(_resolve_mlx_python(mlx_python)),
        "-c",
        _INLINE_PREDICATE_RUNNER,
        str(ckpt_dir),
        str(out_dir),
        str(Path(__file__).resolve()),
        str(cka_path),
        str(strata_path),
        "1" if is_vlm else "0",
        "1" if is_nvfp4 else "0",
        "1" if strata_config.get("is_moe") else "0",
        str(q_bits),
        str(q_group_size),
    ]
    subprocess.run(argv, check=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_size_bytes = 0
    shard_count = 0
    for shard in sorted(out_dir.glob("*.safetensors")):
        shard_count += 1
        try:
            total_size_bytes += int(shard.stat().st_size)
        except OSError:
            continue

    return {
        "total_size_bytes": total_size_bytes,
        "total_size_gb": round(total_size_bytes / (1000**3), 3),
        "shard_count": shard_count,
        "mode": "nvfp4" if is_nvfp4 else f"{q_bits}bit",
    }


def _hf_snapshot_download(repo_id: str, local_dir: Path, token: str | None) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            ignore_patterns=["*.gguf", "lancet_basis.safetensors"],
            token=token,
        )
    )


def _hf_create_repo(repo_id: str, token: str | None, private: bool) -> Any:
    from huggingface_hub import create_repo

    return create_repo(repo_id, repo_type="model", private=private, exist_ok=True, token=token)


def _hf_upload_folder(folder: Path, repo_id: str, token: str | None) -> Any:
    from huggingface_hub import HfApi

    return HfApi().upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        token=token,
    )


def _read_json(path: Path) -> dict[str, Any]:
    if _read_json_if_present is not None:
        try:
            data = _read_json_if_present(path)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _dequantize_checkpoint(snapshot: Path, dst_dir: Path | None = None) -> Path:
    snapshot = Path(snapshot)
    if prepare_checkpoint_for_gguf is None or _checkpoint_is_nvfp4(snapshot):
        return snapshot

    config = _read_json(snapshot / "config.json")
    has_quant_config = bool(config.get("quantization_config"))
    shard_is_fp8 = _gguf_attr("_shard_is_fp8", None)
    shards = [
        p for p in sorted(snapshot.glob("*.safetensors")) if p.name != "lancet_basis.safetensors"
    ]
    has_fp8_shard = bool(callable(shard_is_fp8) and any(shard_is_fp8(s) for s in shards))
    if not has_quant_config and not has_fp8_shard:
        # Pure BF16/FP16 checkpoint: pass directly so mlx_lm/mlx_vlm keeps
        # tokenizer.json even on Mistral checkpoints that also carry tekken.json.
        return snapshot

    resolved_dst = dst_dir if dst_dir is not None else (snapshot.parent / "ckpt")
    try:
        result = prepare_checkpoint_for_gguf(snapshot)
    except TypeError:
        result = prepare_checkpoint_for_gguf(snapshot, resolved_dst)
    out_path = Path(result) if result else snapshot
    if (
        out_path != snapshot
        and (snapshot / "tokenizer.json").is_file()
        and not (out_path / "tokenizer.json").exists()
    ):
        shutil.copy2(snapshot / "tokenizer.json", out_path / "tokenizer.json")
    return out_path


def _load_strata_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    import tomllib

    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    edited: list[int] = []
    for section in data.values():
        if isinstance(section, dict) and isinstance(section.get("edited_layers"), list):
            edited.extend(section["edited_layers"])
    if isinstance(data.get("edited_layers"), list):
        edited.extend(data["edited_layers"])
    return {"edited_layers": sorted(set(edited))} if edited else {}


def _copy_sidecars(snapshot: Path, release_dir: Path, out_dir: Path) -> None:
    for candidate_dir in (snapshot, release_dir):
        for name in ("strata.toml", "cka_quant_recipe.json"):
            src = candidate_dir / name
            dst = out_dir / name
            if src.is_file() and not dst.is_file():
                shutil.copy2(src, dst)


def _write_readme(
    spec: dict[str, Any],
    release_dir: Path,
    out_dir: Path,
    summary: dict[str, Any],
    cka: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    metrics: dict[str, Any] = {}
    if _load_card_metrics is not None:
        external = _read_json(release_dir / "external_benchmarks.json")
        try:
            loaded = _load_card_metrics(release_dir, external)
            metrics = loaded if isinstance(loaded, dict) else {}
        except TypeError:
            loaded = _load_card_metrics(release_dir)
            metrics = loaded if isinstance(loaded, dict) else {}
        except Exception:
            metrics = {}
    card = generate_tenet_mlx_model_card(
        spec["model_id"],
        spec["base_model"],
        mlx_repo_name=spec["mlx_repo_name"],
        hf_namespace=args.hf_namespace,
        quant_summary=summary,
        cka_recipe=cka,
        metrics=metrics,
        is_moe=spec["is_moe"],
        is_vlm=spec["is_vlm"],
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8")


def _process_mlx_model(
    spec: dict[str, Any], args: argparse.Namespace, token: str | None
) -> dict[str, Any]:
    """Convert one Tenet checkpoint into its MLX companion repository."""
    if args.dry_run:
        print(f"[dry-run] {spec['model_id']} -> {spec['mlx_repo_id']} (vlm={spec['is_vlm']})")
        return {"model_id": spec["model_id"], "dry_run": True}

    work_dir = Path(args.work_dir) / spec["model_id"]
    snapshot = work_dir / "hf_snapshot"
    out_dir = work_dir / "mlx_out"
    release_dir = REPO_ROOT / "results" / "tenet_releases" / spec["model_id"]
    work_dir.mkdir(parents=True, exist_ok=True)

    _hf_snapshot_download(spec["parent_repo_id"], snapshot, token)
    ckpt_dir = _dequantize_checkpoint(snapshot)
    if (
        ckpt_dir != snapshot
        and snapshot.exists()
        and not any(p.is_symlink() for p in ckpt_dir.iterdir())
    ):
        shutil.rmtree(snapshot, ignore_errors=True)

    cka = _read_json(release_dir / "cka_quant_recipe.json") or _read_json(
        ckpt_dir / "cka_quant_recipe.json"
    )
    strata: dict[str, Any] = {"is_moe": spec["is_moe"]}
    strata_toml = ckpt_dir / "strata.toml"
    if not strata_toml.is_file():
        strata_toml = release_dir / "strata.toml"
    if strata_toml.is_file():
        strata["path"] = str(strata_toml)
        strata.update(_load_strata_toml(strata_toml))

    summary = convert_checkpoint_to_mlx(
        ckpt_dir,
        out_dir,
        is_vlm=spec["is_vlm"],
        cka_recipe=cka,
        strata_config=strata,
        mlx_python=Path(args.mlx_python) if args.mlx_python else None,
        q_bits=args.bits,
        q_group_size=args.group_size,
    )
    _copy_sidecars(ckpt_dir, release_dir, out_dir)
    _write_readme(spec, release_dir, out_dir, summary, cka, args)

    if args.upload:
        _hf_create_repo(spec["mlx_repo_id"], token, args.private)
        _hf_upload_folder(out_dir, spec["mlx_repo_id"], token)

    if not args.keep_intermediate:
        for path in {snapshot, ckpt_dir}:
            if path != out_dir and path.exists():
                shutil.rmtree(path, ignore_errors=True)
        if args.upload and out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)

    return {"model_id": spec["model_id"], **summary}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", action="append", default=[], help="Tenet model id(s)")
    parser.add_argument("--work-dir", default="/tmp/tenet_mlx_work")
    parser.add_argument("--mlx-python", default=str(DEFAULT_MLX_PYTHON))
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--hf-namespace", default=DEFAULT_HF_NAMESPACE)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--private", dest="private", action="store_true", default=True)
    parser.add_argument("--public", dest="private", action="store_false")
    parser.add_argument("--keep-intermediate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _parse_model_ids(raw: list[str]) -> list[str]:
    model_ids: list[str] = []
    for item in raw:
        model_ids.extend(part.strip() for part in item.split(",") if part.strip())
    return model_ids


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    model_ids = _parse_model_ids(args.model_id)
    if not model_ids:
        raise SystemExit("At least one --model-id is required")

    token = None
    if args.upload and _load_hf_token is not None:
        try:
            token = _load_hf_token()
        except Exception:
            token = None

    for model_id in model_ids:
        spec = resolve_mlx_repo_spec(model_id, args.hf_namespace)
        result = _process_mlx_model(spec, args, token)
        print(f"{spec['mlx_repo_id']}: {result}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
