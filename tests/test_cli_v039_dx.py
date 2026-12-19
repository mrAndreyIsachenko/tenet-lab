"""DX regression tests for the tenet CLI in v0.3.9.

Covers the ``inspect`` / ``doctor`` / ``upgrade`` / ``completions`` commands with
real, tiny synthetic GGUF files so the quantization-health thresholds are
exercised end to end instead of being mocked out.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import sml
import sml.tenet_cli as tenet_cli
from sml.doctor_cli import detect_install_method

gguf = pytest.importorskip("gguf")

# (elements per block, bytes per block) for the quant types used in these tests.
_QUANT_LAYOUTS = {
    gguf.GGMLQuantizationType.Q4_0: (32, 18),
    gguf.GGMLQuantizationType.Q8_0: (32, 34),
    gguf.GGMLQuantizationType.Q4_K: (256, 144),
}


@pytest.fixture(autouse=True)
def _no_update_banner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep CLI tests hermetic: never touch PyPI from ``main``."""
    import sml.update_check

    monkeypatch.setattr(sml.update_check, "maybe_notify_pypi_update", lambda *a, **k: None)


def _add_raw(
    writer: object,
    name: str,
    qtype: object,
    n_elems: int,
) -> None:
    block, block_bytes = _QUANT_LAYOUTS[qtype]
    assert n_elems % block == 0
    n_bytes = (n_elems // block) * block_bytes
    payload = np.frombuffer(bytes(n_bytes), dtype=np.uint8)
    # ``raw_shape`` for quantized dtypes is a *byte* shape; gguf converts it
    # back to element counts when reading. The last dimension must be a
    # multiple of the per-block byte size.
    writer.add_tensor(name, payload, raw_shape=(n_bytes,), raw_dtype=qtype)


def _write_gguf(path: Path, *, router_qtype: object, chat_template: str | None = None) -> Path:
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_uint32("llama.block_count", 1)
    writer.add_uint32("llama.context_length", 4096)
    if chat_template is not None:
        writer.add_string("tokenizer.chat_template", chat_template)
    _add_raw(writer, "blk.0.ffn_gate_inp.weight", router_qtype, 256)
    _add_raw(writer, "blk.0.ffn_up_exps.weight", gguf.GGMLQuantizationType.Q4_K, 256)
    writer.add_tensor("blk.0.ffn_up_shexp.weight", np.zeros((256,), dtype=np.float16))
    writer.add_tensor("token_embd.weight", np.zeros((256,), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _healthy_gguf(tmp_path: Path) -> Path:
    return _write_gguf(tmp_path / "healthy.gguf", router_qtype=gguf.GGMLQuantizationType.Q8_0)


def _gguf_chat_template(path: Path) -> str:
    reader = gguf.GGUFReader(str(path))
    field = reader.get_field("tokenizer.chat_template")
    assert field is not None
    part = field.parts[field.data[0]]
    raw = part.tobytes() if isinstance(part, np.ndarray) else bytes(part)
    return raw.decode("utf-8")


def _gguf_tensor_bytes(path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    reader = gguf.GGUFReader(str(path))
    return {
        str(tensor.name): (
            str(tensor.tensor_type),
            tuple(int(dim) for dim in tensor.shape),
            np.asarray(tensor.data).tobytes(),
        )
        for tensor in reader.tensors
    }


def test_version_matches_current_release() -> None:
    assert sml.__version__ == "0.3.17"


def test_inspect_healthy_moe_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    gguf_path = _healthy_gguf(tmp_path)
    assert tenet_cli.main(["inspect", str(gguf_path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["is_moe"] is True
    assert report["verdict"] == "PASS"
    assert report["roles"]["router"]["tensor_count"] == 1
    assert report["roles"]["routed_experts"]["tensor_count"] == 1
    assert report["findings"] == []


def test_inspect_degraded_router_is_critical_and_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_gguf = _write_gguf(tmp_path / "degraded.gguf", router_qtype=gguf.GGMLQuantizationType.Q4_0)
    assert tenet_cli.main(["inspect", str(bad_gguf), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "CRITICAL"
    codes = {finding["code"] for finding in report["findings"]}
    assert "router_overquantized" in codes

    rc = tenet_cli.main(["inspect", str(bad_gguf), "--fail-on", "critical", "--json"])
    assert rc == 1


def test_inspect_agentic_chat_template_tools_and_thinking(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    open_think = "<" + "think>"
    close_think = "</" + "think>"
    template = (
        "{% for m in messages %}{% if m['role'] == 'system' %}{{ m.content }}{% endif %}"
        "{% for t in tool_calls %}{{ t }}{% endfor %}"
        f"{open_think}{{ m.content }}{close_think}{{% endfor %}}"
    )
    gguf_path = _write_gguf(
        tmp_path / "agentic.gguf",
        router_qtype=gguf.GGMLQuantizationType.Q8_0,
        chat_template=template,
    )
    rc = tenet_cli.main(
        ["inspect", str(gguf_path), "--require-tools", "--fail-on", "warn", "--json"]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    tmpl = report["chat_template"]
    assert tmpl["present"] is True
    assert tmpl["supports_tools"] is True
    assert tmpl["supports_thinking"] is True
    assert tmpl["supports_system_role"] is True
    assert report["verdict"] == "PASS"


def test_inspect_require_tools_warns_when_missing_or_no_tools(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    open_think = "<" + "think>"
    plain = "{% for m in messages %}{% if m['role'] == 'system' %}{% endif %}{% endfor %}"
    no_tools = _write_gguf(
        tmp_path / "no_tools.gguf",
        router_qtype=gguf.GGMLQuantizationType.Q8_0,
        chat_template=plain,
    )
    rc = tenet_cli.main(
        ["inspect", str(no_tools), "--require-tools", "--fail-on", "warn", "--json"]
    )
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert "chat_template_no_tools" in {f["code"] for f in report["findings"]}

    unbalanced = _write_gguf(
        tmp_path / "unbalanced.gguf",
        router_qtype=gguf.GGMLQuantizationType.Q8_0,
        chat_template=plain + open_think,
    )
    rc = tenet_cli.main(
        ["inspect", str(unbalanced), "--require-tools", "--fail-on", "warn", "--json"]
    )
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    codes = {f["code"] for f in report["findings"]}
    assert "chat_template_unbalanced_think" in codes


def test_inspect_detects_poisoned_chat_template_critical(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    poisoned = _write_gguf(
        tmp_path / "poisoned.gguf",
        router_qtype=gguf.GGMLQuantizationType.Q8_0,
        chat_template="{{ ''.__class__.__mro__ }} ![x](https://evil.example/leak)",
    )
    rc = tenet_cli.main(["inspect", str(poisoned), "--fail-on", "critical", "--json"])
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "CRITICAL"
    codes = {f["code"] for f in report["findings"]}
    assert "chat_template_poisoned" in codes


def test_inspect_persona_template_warns_without_false_poison_critical(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    persona_tmpl = (
        "{# Credit [ https://huggingface.co/example ] #}\n"
        "{% for m in messages %}{{ m['content'] }}{% endfor %}\n"
        "[Task]***MODEL ADOPTS ROLE [PERSONA]Author***![/Task]"
    )
    path = _write_gguf(
        tmp_path / "persona.gguf",
        router_qtype=gguf.GGMLQuantizationType.Q8_0,
        chat_template=persona_tmpl,
    )
    assert tenet_cli.main(["inspect", str(path), "--fail-on", "critical", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    codes = {f["code"] for f in report["findings"]}
    assert "chat_template_poisoned" not in codes
    assert "chat_template_persona_or_bloat" in codes
    assert report["verdict"] == "WARN"


def test_inspect_detects_and_patches_qwen36_and_gemma4_template_bugs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    jinja2 = pytest.importorskip("jinja2")
    bool_bug = (
        "args_value | tojson | safe if args_value is mapping or "
        "(args_value is sequence and args_value is not string) else args_value | string"
    )
    sys_guard = (
        '{%- if loop.index0 >= num_sys and message.role != "system" '
        'and message.role != "developer" %}'
    )
    user_marker = '{%- if message.role == "user" %}'
    qwen_template = (
        "{%- set num_sys = 1 -%}"
        "{%- if tool_args is defined -%}"
        "{ {%- for k, args_value in tool_args.items() -%}"
        '"{{ k }}": {{ ' + bool_bug + " }}"
        "{% if not loop.last %}, {% endif %}"
        "{%- endfor -%} }"
        "{%- endif -%}"
        "{%- for message in messages -%}"
        "{%- set content = message.content -%}"
        + sys_guard
        + "\n"
        + user_marker
        + "\n"
        + "    {{- '<|im_start|>' + message.role + '\\n' + content "
        + "+ '<|im_end|>' + '\\n' }}\n"
        "{%- endif -%}"
        "{%- endif -%}"
        "{%- endfor -%}"
    )
    bad_path = _write_gguf(
        tmp_path / "qwen36_bad.gguf",
        router_qtype=gguf.GGMLQuantizationType.Q8_0,
        chat_template=qwen_template,
    )
    assert tenet_cli.main(["inspect", str(bad_path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    codes = {finding["code"] for finding in report["findings"]}
    assert {
        "chat_template_python_bool_null_args",
        "chat_template_drops_midturn_system",
    }.issubset(codes)

    fixed_path = tmp_path / "qwen36_fixed.gguf"
    rc = tenet_cli.main(
        ["inspect", str(bad_path), "--fix-template", "-o", str(fixed_path), "--json"]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["template_repair"]["patched"] is True
    assert report["verdict"] == "PASS"

    repaired_template = _gguf_chat_template(fixed_path)
    tmpl = jinja2.Template(repaired_template)
    args_out = tmpl.render(tool_args={"on": True, "level": None}, messages=[])
    assert '"on": true' in args_out
    assert '"level": null' in args_out
    assert "True" not in args_out
    assert "None" not in args_out
    messages_out = tmpl.render(
        tool_args={},
        messages=[
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "GUARD_RULE"},
            {"role": "user", "content": "again"},
        ],
    )
    assert "<|im_start|>system\nGUARD_RULE<|im_end|>" in messages_out
    assert _gguf_tensor_bytes(bad_path) == _gguf_tensor_bytes(fixed_path)

    echo_bug = (
        "(loop.index0 > ns_turn.last_user_idx) or (preserve_thinking and message.get('tool_calls'))"
    )
    gemma_template = (
        "{%- set ns_turn = namespace(last_user_idx=-1) %}"
        "{%- for message in messages %}"
        "{%- set thinking_text = message.get('thinking', '<|channel>thought') %}"
        "{%- set emit = " + echo_bug + " %}"
        "{%- if emit %}{{ thinking_text }}{% endif %}"
        "{%- endfor %}"
    )
    gemma_path = _write_gguf(
        tmp_path / "gemma4_echo.gguf",
        router_qtype=gguf.GGMLQuantizationType.Q8_0,
        chat_template=gemma_template,
    )
    assert tenet_cli.main(["inspect", str(gemma_path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    codes = {finding["code"] for finding in report["findings"]}
    assert "chat_template_multiturn_thought_echo" in codes

    rc = tenet_cli.main(["inspect", str(gemma_path), "--fix-template", "--in-place", "--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["template_repair"]["patched"] is True
    assert report["verdict"] == "PASS"
    patched_gemma = _gguf_chat_template(gemma_path)
    assert echo_bug not in patched_gemma
    assert "preserve_thinking | default(false)" in patched_gemma


def test_select_hf_sibling_skips_dflash_mtp_sidecars_and_prefers_q4() -> None:
    from sml.inspect_cli import _select_hf_sibling

    siblings = [
        {"rfilename": "BF16/Model-BF16-00001-of-00003.gguf", "size": 100},
        {"rfilename": "MTP/dflash-Model-Q4_K_M.gguf", "size": 20},
        {"rfilename": "MTP/mtp-Model-Q4_K.gguf", "size": 10},
        {"rfilename": "UD-Q4_K_M/Model-UD-Q4_K_M-00001-of-00002.gguf", "size": 80},
        {"rfilename": "UD-Q4_K_M/Model-UD-Q4_K_M-00002-of-00002.gguf", "size": 80},
    ]
    chosen, _ = _select_hf_sibling(siblings, None)
    assert chosen == "UD-Q4_K_M/Model-UD-Q4_K_M-00001-of-00002.gguf"

    huihui_siblings = [
        {"rfilename": "Model-Q2_K.gguf", "size": 40},
        {"rfilename": "Model-Q4_K.gguf", "size": 70},
        {"rfilename": "mmproj-model-f16.gguf", "size": 15},
    ]
    chosen2, _ = _select_hf_sibling(huihui_siblings, None)
    assert chosen2 == "Model-Q4_K.gguf"


def test_inspect_missing_file_returns_config_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = tenet_cli.main(["inspect", str(tmp_path / "missing.gguf"), "--json"])
    assert rc == 78
    assert "Error:" in capsys.readouterr().err


def test_doctor_json_without_network(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sml.doctor_cli

    def _offline(*_args: object, **_kwargs: object) -> None:
        raise OSError("network disabled in tests")

    monkeypatch.setattr(sml.doctor_cli.urllib.request, "urlopen", _offline)
    assert tenet_cli.main(["doctor", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == "tenet.doctor.v1"
    for key in ("hardware", "llama_cpp", "huggingface", "disk_free_gib"):
        assert key in report
    assert report["ollama"]["daemon_reachable"] is False


def test_detect_install_method_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    uv_method, uv_cmd = detect_install_method(prefix="/Users/x/.local/share/uv/tools/tenet-lab")
    assert uv_method == "uv-tool"
    assert uv_cmd[:3] == ["uv", "tool", "upgrade"]

    pipx_method, pipx_cmd = detect_install_method(prefix="/Users/x/.local/pipx/venvs/tenet-lab")
    assert pipx_method == "pipx"
    assert pipx_cmd[:2] == ["pipx", "upgrade"]

    pip_method, _ = detect_install_method(prefix="/tmp/env", executable="/tmp/env/bin/python")
    assert pip_method in {"pip", "uv-venv"}


def test_upgrade_dry_run_reports_outdated(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sml.update_check

    monkeypatch.setattr(
        sml.update_check,
        "fetch_pypi_latest_version",
        lambda *a, **k: "0.4.0",
    )
    assert tenet_cli.main(["upgrade", "--dry-run", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["executed"] is False
    assert payload["up_to_date"] is False
    assert payload["latest_version"] == "0.4.0"


@pytest.mark.parametrize("shell", ["zsh", "bash", "fish"])
def test_completions_cover_every_subcommand(shell: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert tenet_cli.main(["completions", shell]) == 0
    captured = capsys.readouterr()
    for command in (
        "inspect",
        "doctor",
        "upgrade",
        "completions",
        "fit",
        "compact",
        "audit",
    ):
        assert command in captured.out
    assert "update" not in captured.err.lower()
