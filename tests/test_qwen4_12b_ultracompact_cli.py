"""Zero-mock CLI sizing tests for Qwen4-12B-A3B UltraCompact (80 routed experts)."""

from __future__ import annotations

import json

from sml import tenet_cli


def test_qwen4_12b_ultracompact_llama_args_and_fit_match_split_gguf(capsys) -> None:
    repo = "hf://tenet-lab/Tenet-Qwen4-12B-A3B-UltraCompact-Terse-Unslop-v4-GGUF"

    rc_iq3 = tenet_cli.main(
        ["llama-args", repo, "--quant", "IQ3_M", "--ctx-size", "8192", "--json"]
    )
    assert rc_iq3 == 0
    iq3_8k = json.loads(capsys.readouterr().out)
    assert "Tenet-Qwen4-12B-A3B-UltraCompact" in iq3_8k["gguf_target"]
    assert "per_layer_token_embd=CPU" in iq3_8k["override_tensor_patterns"]
    assert 5.8 <= iq3_8k["estimated_vram_gib"] <= 6.6
    assert 10.4 <= iq3_8k["ple_ram_gib"] <= 11.1

    rc_q4 = tenet_cli.main(
        ["llama-args", repo, "--quant", "Q4_K_M", "--ctx-size", "16384", "--json"]
    )
    assert rc_q4 == 0
    q4_16k = json.loads(capsys.readouterr().out)
    assert 7.5 <= q4_16k["estimated_vram_gib"] <= 8.4
    assert 10.4 <= q4_16k["ple_ram_gib"] <= 11.1

    assert tenet_cli.main(["fit", repo, "--vram", "8", "--json"]) == 0
    fit_8g = json.loads(capsys.readouterr().out)
    assert fit_8g["num_experts"] == 80
    assert fit_8g["has_ple_engram"] is True
