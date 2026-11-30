"""Unit tests for the llama-server / OpenAI-compatible OpenEvals path.

No real llama-server, lm-eval or network calls: the module under test is
loaded via importlib and every subprocess/urlopen interaction is faked.
"""

from __future__ import annotations

import importlib.util
import signal
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


@pytest.fixture(scope="module")
def runner() -> Any:
    return _load_module(
        "test_llama_server_run_vllm_open_evals",
        REPO_ROOT / "scripts" / "eval" / "run_vllm_open_evals.py",
    )


class _FakeResp:
    status = 200

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None


class TestBuildLmEvalCommandLlamaServer:
    def test_remaps_gpqa_and_uses_chat_completions_url(self, runner, tmp_path):
        cmd = runner.build_lm_eval_command(
            "org/model",
            tasks=["ifeval", "gpqa_diamond_zeroshot"],
            output_path=tmp_path,
            backend="llama-server",
            precision="gguf",
            api_base="http://localhost:8080/",
            enable_thinking=False,
        )
        assert cmd[cmd.index("--model") + 1] == "local-chat-completions"
        assert cmd[cmd.index("--tasks") + 1] == "ifeval,gpqa_diamond_cot_zeroshot"
        model_args = cmd[cmd.index("--model_args") + 1]
        assert "base_url=http://localhost:8080/v1/chat/completions" in model_args
        assert "tokenizer_backend=none" in model_args
        assert "num_concurrent=16" in model_args
        # Thinking disabled: the think-end token must be omitted.
        assert "think_end_token" not in model_args
        assert "--apply_chat_template" in cmd

    def test_accepts_v1_suffixed_base_url(self, runner, tmp_path):
        cmd = runner.build_lm_eval_command(
            "org/model",
            tasks=["ifeval"],
            output_path=tmp_path,
            backend="openai-compatible",
            api_base="http://localhost:9000/v1",
        )
        model_args = cmd[cmd.index("--model_args") + 1]
        assert "base_url=http://localhost:9000/v1/chat/completions" in model_args


class TestFlattenGpqaCotZeroshot:
    def test_maps_flexible_extract_into_both_aliases(self, runner):
        scores = runner._flatten_lm_eval_scores(
            {
                "results": {
                    "gpqa_diamond_cot_zeroshot": {
                        "exact_match,flexible-extract": 0.42,
                        "exact_match,strict-match": 0.31,
                    }
                }
            }
        )
        assert scores["gpqa_diamond"] == 0.42
        assert scores["gpqa_diamond_zeroshot"] == 0.42


class TestManagedLlamaServer:
    def _fake_popen(
        self,
        recorded: list[list[str]],
        waited: list[int] | None = None,
        pid: int = 4242,
    ):
        class _Proc:
            returncode = 0

            def __init__(self) -> None:
                self.pid = pid

            def poll(self) -> int | None:
                return None

            def wait(self, timeout: float | None = None) -> int:
                if waited is not None:
                    waited.append(self.pid)
                return 0

        def factory(cmd, **kwargs):
            recorded.append(list(cmd))
            return _Proc()

        return factory

    def test_local_gguf_uses_m_and_tears_down(self, runner, tmp_path, monkeypatch):
        gguf = tmp_path / "model.gguf"
        gguf.write_bytes(b"GGUF")
        recorded: list[list[str]] = []
        killed: list[tuple[int, int]] = []
        waited: list[int] = []

        monkeypatch.setattr(
            runner,
            "_ORIG_SUBPROCESS_POPEN",
            self._fake_popen(recorded, waited),
        )
        monkeypatch.setattr(runner.urllib.request, "urlopen", lambda *a, **k: _FakeResp())
        monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: killed.append((pid, sig)))

        with runner.managed_llama_server(
            Path("/opt/llama-server"), str(gguf), port=1234, parallel=8
        ) as proc:
            assert proc.pid == 4242

        cmd = recorded[0]
        assert cmd[0] == "/opt/llama-server"
        assert cmd[1] == "-m"
        assert cmd[2] == str(gguf)
        assert "-hf" not in cmd
        assert cmd[cmd.index("--port") + 1] == "1234"
        assert cmd[cmd.index("-np") + 1] == "8"
        # ctx_size * min(parallel, 4) == 16384 * 4
        assert cmd[cmd.index("-c") + 1] == str(16384 * 4)
        assert killed == [(4242, signal.SIGKILL)]
        assert waited == [4242]

    def test_hf_repo_spec_uses_hf_flag_and_polls_health(self, runner, monkeypatch):
        recorded: list[list[str]] = []
        attempts: list[str] = []

        monkeypatch.setattr(runner, "_ORIG_SUBPROCESS_POPEN", self._fake_popen(recorded))
        monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: None)
        monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)

        def flaky_urlopen(url, *a, **k):
            attempts.append(url)
            if len(attempts) == 1:
                raise OSError("not ready yet")
            return _FakeResp()

        monkeypatch.setattr(runner.urllib.request, "urlopen", flaky_urlopen)

        with runner.managed_llama_server(Path("/opt/llama-server"), "org/repo:Q8_0", port=8080):
            pass

        cmd = recorded[0]
        assert cmd[1] == "-hf"
        assert cmd[2] == "org/repo:Q8_0"
        assert "-m" not in cmd
        assert attempts[0] == "http://127.0.0.1:8080/health"
        assert len(attempts) == 2

    def test_early_exit_raises_runtime_error(self, runner, monkeypatch):
        class _DeadProc:
            pid = 1
            returncode = 3

            def poll(self) -> int:
                return 3

            def wait(self, timeout: float | None = None) -> int:
                return 3

        monkeypatch.setattr(
            runner,
            "_ORIG_SUBPROCESS_POPEN",
            lambda cmd, **kwargs: _DeadProc(),
        )
        monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: None)

        with (
            pytest.raises(RuntimeError, match="exited early"),
            runner.managed_llama_server(Path("/opt/llama-server"), "org/repo:Q8_0"),
        ):
            pass  # pragma: no cover - startup must fail first

    def test_keepalive_respawns_crashed_server_mid_run(self, runner, monkeypatch):
        import time as _real_time

        spawned: list[int] = []
        killed: list[tuple[int, int]] = []

        class _CrashThenLiveProc:
            def __init__(self, pid: int, crash: bool) -> None:
                self.pid = pid
                self._crash = crash
                self.crashed = False
                self.returncode: int | None = None

            def poll(self) -> int | None:
                if self._crash and self.crashed:
                    self.returncode = -11
                    return -11
                return None

            def wait(self, timeout: float | None = None) -> int:
                return self.returncode or 0

        procs = [_CrashThenLiveProc(1001, True), _CrashThenLiveProc(1002, False)]

        def factory(cmd, **kwargs):
            p = procs[len(spawned)]
            spawned.append(p.pid)
            return p

        monkeypatch.setattr(runner, "_ORIG_SUBPROCESS_POPEN", factory)
        monkeypatch.setattr(runner.urllib.request, "urlopen", lambda *a, **k: _FakeResp())
        monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: killed.append((pid, sig)))

        with runner.managed_llama_server(
            Path("/opt/llama-server"), "org/repo:Q8_0", keepalive_interval_sec=0.05
        ) as first_proc:
            assert first_proc.pid == 1001
            first_proc.crashed = True
            deadline = _real_time.monotonic() + 2.0
            while len(spawned) < 2 and _real_time.monotonic() < deadline:
                _real_time.sleep(0.02)
            assert spawned == [1001, 1002]

        assert killed == [(1002, signal.SIGKILL)]
