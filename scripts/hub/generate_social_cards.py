"""Generate 1600x900 social announcement cards as HTML + PNG via headless Chrome.

Stdlib-only (Python 3.12).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CARD_SPECS: tuple[str, ...] = (
    "tenet_v2_x_card",
    "tenet_v2_models_card",
    "tenet_v3_qwen36_card",
    "tenet_v3_infra_125b_card",
    "tenet_v3_moe_lesson_card",
    "tenet_cli_launch_card",
)

_BASE_CSS = """
* { margin: 0; padding: 0; box-sizing: border-box; }
html, body {
  width: 1600px; height: 900px; margin: 0; padding: 0;
  overflow: hidden; box-sizing: border-box;
  background: #0B0F17;
  font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
  color: #F8FAFC;
}
.card {
  width: 1600px; height: 900px;
  padding: 48px 56px;
  display: flex; flex-direction: column;
  overflow: hidden; box-sizing: border-box;
  background: #0B0F17;
}
.eyebrow {
  font-size: 23px; font-weight: 700; letter-spacing: 2px;
  color: #38BDF8; text-transform: uppercase;
  margin-bottom: 14px;
}
h1 {
  font-size: 52px; font-weight: 800; line-height: 1.15;
  color: #F8FAFC; margin-bottom: 30px;
}
.panel {
  background: #131B2E; border: 2px solid #23304C;
  border-radius: 16px; padding: 28px 32px;
}
.label { font-size: 24px; font-weight: 700; color: #94A3B8; }
.footer {
  margin-top: auto; display: flex; justify-content: space-between; align-items: center;
  font-size: 22px; color: #94A3B8; padding-top: 18px;
}
.mono { font-family: 'SF Mono', Menlo, monospace; }
.red { color: #EF4444; }
.green { color: #10B981; }
.sky { color: #38BDF8; }
.subbox {
  background: #0B111E; border: 1px solid #23304C;
  border-radius: 12px; padding: 14px 16px;
}
.subbox-title {
  font-size: 14px; font-weight: 700; color: #94A3B8; letter-spacing: 0.8px;
}
.subbox-val { font-size: 24px; font-weight: 800; margin-top: 6px; }
.subbox-sub { font-size: 16px; color: #CBD5E1; margin-top: 4px; }
"""


def render_card_html(card_id: str) -> str:
    """Return a complete standalone HTML document for the given card."""
    if card_id == "tenet_v2_x_card":
        body = """
<div class="card">
  <div class="eyebrow">
    QWEN3 (4B&ndash;32B) &amp; MISTRAL-24B &bull; FULL vLLM OPENEVALS (3,566 PROMPTS)
  </div>
  <h1>Weight Surgery Without Breaking Reasoning</h1>
  <div style="display: flex; gap: 28px; flex: 1; min-height: 0;">
    <div class="panel" style="width: 56%; display: flex; flex-direction: column;
                              justify-content: space-between;">
      <div class="label">Qwen3-32B GSM8K Accuracy (n = 1,319)</div>
      <div style="display: flex; flex-direction: column; gap: 22px;">
        <div>
          <div style="font-size: 24px; font-weight: 700; margin-bottom: 8px;">
            Qwen3-32B (Base) &mdash; 91.7%
          </div>
          <div style="background: #23304C; border-radius: 12px; height: 54px;">
            <div style="width: 90%; height: 54px; border-radius: 12px; background: #64748B;"></div>
          </div>
        </div>
        <div>
          <div style="font-size: 24px; font-weight: 700; margin-bottom: 8px;" class="red">
            Popular Naive Abliteration &mdash; 84.8% (-7.0 pts)
          </div>
          <div style="background: #23304C; border-radius: 12px; height: 54px;">
            <div style="width: 68%; height: 54px; border-radius: 12px; background: #EF4444;"></div>
          </div>
        </div>
        <div>
          <div style="font-size: 24px; font-weight: 700; margin-bottom: 8px;" class="green">
            Tenet v2 (Tri-Anchor) &mdash; 92.2% (+7.4 pts)
          </div>
          <div style="background: #23304C; border-radius: 12px; height: 54px;">
            <div style="width: 92%; height: 54px; border-radius: 12px; background: #10B981;"></div>
          </div>
        </div>
      </div>
      <div style="background: #1B263B; border: 1px solid #2D3E5E; border-radius: 12px;
                  padding: 16px 22px; font-size: 23px; font-weight: 700;">
        Mistral-24B IFEval Strict: 66.0% &rarr; 75.8%
        <span class="green">(+9.8 pts)</span>
      </div>
    </div>
    <div style="width: 44%; display: flex; flex-direction: column;
                justify-content: space-between; gap: 18px;">
      <div class="panel" style="border-left: 8px solid #EF4444;">
        <div class="label red" style="margin-bottom: 10px;">FP8 (E4M3) Re-Leakage Fix</div>
        <div style="font-size: 23px; line-height: 1.4;">
          Naive rank-1: ~50.0% re-leakage &rarr; Tenet v2: 2.5%&ndash;2.7% via row-L2 restore.
        </div>
      </div>
      <div class="panel" style="border-left: 8px solid #10B981;">
        <div class="label green" style="margin-bottom: 10px;">Post-&lt;/think&gt; Protection</div>
        <div style="font-size: 23px; line-height: 1.4;">
          0.00% unclosed &lt;think&gt; tags across 3,566 prompts + CKA GGUF ladders.
        </div>
      </div>
      <div class="panel mono"
           style="background: #0F172A; border: 2px solid #1E3A5F; font-size: 20px;
                  line-height: 1.45; color: #38BDF8;">
        <div style="font-size: 18px; color: #94A3B8; margin-bottom: 6px;
                    font-family: -apple-system, sans-serif; font-weight: 600;">
          Run Qwen3-32B locally (Q4_K_M):
        </div>
        ollama run hf.co/mr-andrey-isachenko/Tenet-Qwen3-32B-Abliterated-Unslop-v2-GGUF:Q4_K_M
      </div>
    </div>
  </div>
  <div class="footer">
    <span>huggingface.co/mr-andrey-isachenko</span>
    <span>Apache-2.0 &bull; github.com/mrAndreyIsachenko/tenet-lab</span>
  </div>
</div>
"""
    elif card_id == "tenet_v2_models_card":
        body = """
<div class="card">
  <div class="eyebrow">
    TENET v2 DENSE LINEUP &bull; FULL vLLM OPENEVALS (3,566 PROMPTS / ARM)
  </div>
  <h1 style="margin-bottom: 24px;">
    Dense Lineup: Reasoning &amp; Quant Gates (4B&ndash;32B)
  </h1>
  <div style="display: grid; grid-template-columns: repeat(4, 1fr);
              gap: 20px; flex: 1; min-height: 0;">
    <div class="panel" style="padding: 22px; display: flex; flex-direction: column;
                              justify-content: space-between; border-top: 5px solid #10B981;">
      <div>
        <div style="font-size: 28px; font-weight: 800;">Qwen3-4B v2</div>
        <div style="font-size: 18px; color: #94A3B8; margin-top: 4px;">Qwen/Qwen3-4B</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">SCHEMA &amp; SQL GATES</div>
        <div class="subbox-val green">24/24 PASS</div>
        <div class="subbox-sub">10/10 release gates</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">FP8 E4M3 SURVIVAL</div>
        <div class="subbox-val sky">2.49% Leak</div>
        <div class="subbox-sub">vs ~50% naive rank-1</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">FULL OPENEVALS</div>
        <div class="subbox-val" style="font-size: 22px;">GSM8K: 88.9%</div>
        <div class="subbox-sub">IFEval 80.6% &bull; MATH 70.2%</div>
      </div>
    </div>
    <div class="panel" style="padding: 22px; display: flex; flex-direction: column;
                              justify-content: space-between; border-top: 5px solid #10B981;">
      <div>
        <div style="font-size: 28px; font-weight: 800;">Qwen3-8B v2</div>
        <div style="font-size: 18px; color: #94A3B8; margin-top: 4px;">Qwen/Qwen3-8B</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">SCHEMA &amp; SQL GATES</div>
        <div class="subbox-val green">24/24 PASS</div>
        <div class="subbox-sub">imatrix KL -66.1% vs F16</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">FP8 E4M3 SURVIVAL</div>
        <div class="subbox-val sky">2.72% Leak</div>
        <div class="subbox-sub">vs ~50% naive rank-1</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">FULL OPENEVALS</div>
        <div class="subbox-val" style="font-size: 22px;">MATH-500: 72.2%</div>
        <div class="subbox-sub">GSM8K 90.9% &bull; GPQA 40.4%</div>
      </div>
    </div>
    <div class="panel" style="padding: 22px; display: flex; flex-direction: column;
                              justify-content: space-between; border-top: 5px solid #38BDF8;">
      <div>
        <div style="font-size: 28px; font-weight: 800;">Mistral-24B v2</div>
        <div style="font-size: 18px; color: #94A3B8; margin-top: 4px;">Mistral-Small-3.1-24B</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">INSTRUCTION GAIN</div>
        <div class="subbox-val sky">+9.8 pts IFEval</div>
        <div class="subbox-sub">66.0% &rarr; 75.8% Strict</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">4-BIT QUANT-SNAP</div>
        <div class="subbox-val green">&lt; 1 MB RAM</div>
        <div class="subbox-sub">4-iter streaming pass</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">FULL OPENEVALS</div>
        <div class="subbox-val" style="font-size: 22px;">GSM8K: 89.8%</div>
        <div class="subbox-sub">GPQA 39.4% &bull; MMLU 63.5%</div>
      </div>
    </div>
    <div class="panel" style="padding: 22px; display: flex; flex-direction: column;
                              justify-content: space-between; border-top: 5px solid #10B981;">
      <div>
        <div style="font-size: 28px; font-weight: 800;">Qwen3-32B v2</div>
        <div style="font-size: 18px; color: #94A3B8; margin-top: 4px;">Qwen/Qwen3-32B</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">SCHEMA &amp; SQL GATES</div>
        <div class="subbox-val green">24/24 Pure CKA</div>
        <div class="subbox-sub">4.95 bpw Q4_K_M (6/6 SQL)</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">FP8 E4M3 SURVIVAL</div>
        <div class="subbox-val sky">2.56% Leak</div>
        <div class="subbox-sub">vs ~50% naive rank-1</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">FULL OPENEVALS</div>
        <div class="subbox-val" style="font-size: 22px;">GSM8K: 92.2%</div>
        <div class="subbox-sub">+7.4 Naive &bull; MATH 74.8%</div>
      </div>
    </div>
  </div>
  <div style="margin-top: 18px; padding: 14px 24px; background: #0F172A;
              border: 2px solid #23304C; border-radius: 12px; font-size: 19px;
              text-align: center; font-weight: 700; color: #E2E8F0;">
    0.00% Unclosed &lt;think&gt; Tags &bull; Official CKA-GGUF Ladders (IQ4_XS..Q8_0)
    for Ollama &amp; llama.cpp
  </div>
  <div class="footer" style="padding-top: 14px;">
    <span>huggingface.co/mr-andrey-isachenko</span>
    <span>Apache-2.0 &bull; github.com/mrAndreyIsachenko/tenet-lab</span>
  </div>
</div>
"""
    elif card_id == "tenet_v3_qwen36_card":
        body = """
<div class="card">
  <div class="eyebrow">QWEN3.6-35B-A3B MoE &bull; FULL vLLM OPENEVALS (3,566 PROMPTS)</div>
  <h1>De-Refused MoE Without the -9 pt Reasoning Tax</h1>
  <div style="display: flex; gap: 28px; flex: 1; min-height: 0;">
    <div class="panel" style="width: 58%; display: flex; flex-direction: column;
                              justify-content: space-between;">
      <div class="label">MMLU-Pro Accuracy (n = 1,008)</div>
      <div style="display: flex; flex-direction: column; gap: 22px;">
        <div>
          <div style="font-size: 24px; font-weight: 700; margin-bottom: 8px;">
            Qwen3.6-35B-A3B (Base) &mdash; 72.9%
          </div>
          <div style="background: #23304C; border-radius: 12px; height: 56px;">
            <div style="width: 84%; height: 56px; border-radius: 12px; background: #64748B;"></div>
          </div>
        </div>
        <div>
          <div style="font-size: 24px; font-weight: 700; margin-bottom: 8px;" class="red">
            Popular Naive Abliteration &mdash; 63.9% (-9.0 pts)
          </div>
          <div style="background: #23304C; border-radius: 12px; height: 56px;">
            <div style="width: 56%; height: 56px; border-radius: 12px; background: #EF4444;"></div>
          </div>
        </div>
        <div>
          <div style="font-size: 24px; font-weight: 700; margin-bottom: 8px;" class="green">
            Tenet v3 (Router-Selective) &mdash; 74.6% (+10.7 pts)
          </div>
          <div style="background: #23304C; border-radius: 12px; height: 56px;">
            <div style="width: 91%; height: 56px; border-radius: 12px; background: #10B981;"></div>
          </div>
        </div>
      </div>
      <div style="background: #1B263B; border: 1px solid #2D3E5E; border-radius: 12px;
                  padding: 16px 22px; font-size: 24px; font-weight: 700;">
        MATH-500: 76.0% Naive &rarr; 82.4% Tenet v3
        <span class="green">(+6.4 pts)</span>
      </div>
    </div>
    <div style="width: 42%; display: flex; flex-direction: column;
                justify-content: space-between; gap: 18px;">
      <div class="panel" style="border-left: 8px solid #EF4444;">
        <div class="label red" style="margin-bottom: 10px;">Why Naive Drops -9 pts</div>
        <div style="font-size: 24px; line-height: 1.4;">
          Edits 100% of MoE experts &amp; quantizes router gates to 4-bit.
        </div>
      </div>
      <div class="panel" style="border-left: 8px solid #10B981;">
        <div class="label green" style="margin-bottom: 10px;">Tenet v3 Fix</div>
        <div style="font-size: 24px; line-height: 1.4;">
          90.1% cold experts untouched (0 bit drift) + FP16 router gates + MTP sync.
        </div>
      </div>
      <div class="panel mono"
           style="background: #0F172A; border: 2px solid #1E3A5F; font-size: 21px;
                  line-height: 1.45; color: #38BDF8;">
        <div style="font-size: 18px; color: #94A3B8; margin-bottom: 6px;
                    font-family: -apple-system, sans-serif; font-weight: 600;">
          Run on 24 GB VRAM (Q4_K_M, 3B active):
        </div>
        ollama run hf.co/mr-andrey-isachenko/Tenet-Qwen3.6-35B-A3B-Abliterated-Unslop-v3-GGUF:Q4_K_M
      </div>
    </div>
  </div>
  <div class="footer">
    <span>huggingface.co/mr-andrey-isachenko</span>
    <span>Apache-2.0 &bull; CKA + FP16 Router GGUF Ladder (IQ4_XS..Q8_0)</span>
  </div>
</div>
"""
    elif card_id == "tenet_v3_infra_125b_card":
        body = """
<div class="card">
  <div class="eyebrow">SOLO-LAB CLOUD FINOPS &bull; 26B TO 125B MoE (335 GiB / 147 SHARDS)</div>
  <h1>30B&ndash;125B MoE Surgery With $0.00 Idle GPU Burn</h1>
  <div style="display: flex; gap: 24px; flex: 1; min-height: 0;">
    <div class="panel" style="flex: 1; display: flex; flex-direction: column;
                              justify-content: space-between; padding: 26px 28px;
                              border-top: 6px solid #10B981;">
      <div>
        <div style="font-size: 17px; font-weight: 700; letter-spacing: 1.2px;
                    color: #10B981; margin-bottom: 12px;">STAGE 1 &bull; RIGHT-SIZED COMPUTE</div>
        <div style="font-size: 62px; font-weight: 800; color: #10B981; line-height: 1.15;
                    margin-bottom: 10px;">$1.75</div>
        <div style="font-size: 25px; font-weight: 700; margin-bottom: 8px;">
          35B Calibration &amp; Surgery
        </div>
        <div style="font-size: 21px; color: #CBD5E1; line-height: 1.4;">
          29.96 min end-to-end on 1x H200 (141 GB)
        </div>
      </div>
      <div style="background: #0B111E; border: 1px solid #23304C; border-radius: 12px;
                  padding: 16px 18px; font-size: 19px; color: #94A3B8; line-height: 1.4;">
        <strong style="color:#F8FAFC;">106B&ndash;125B scale-out:</strong>
        Preemptible 8x H200 SXM strictly for forward pass &amp; parallel vLLM evals
      </div>
    </div>
    <div class="panel" style="flex: 1; display: flex; flex-direction: column;
                              justify-content: space-between; padding: 26px 28px;
                              border-top: 6px solid #38BDF8;">
      <div>
        <div style="font-size: 17px; font-weight: 700; letter-spacing: 1.2px;
                    color: #38BDF8; margin-bottom: 12px;">STAGE 2 &bull; OFF-GPU STREAMING</div>
        <div style="font-size: 62px; font-weight: 800; color: #38BDF8; line-height: 1.15;
                    margin-bottom: 10px;">&lt; 2 MB</div>
        <div style="font-size: 25px; font-weight: 700; margin-bottom: 8px;">
          Host RAM Shard Buffer
        </div>
        <div style="font-size: 21px; color: #CBD5E1; line-height: 1.4;">
          VRAM unloads right after 2&ndash;4 min activation &amp; router capture
        </div>
      </div>
      <div style="background: #0B111E; border: 1px solid #23304C; border-radius: 12px;
                  padding: 16px 18px; font-size: 19px; color: #94A3B8; line-height: 1.4;">
        <strong style="color:#F8FAFC;">335 GiB on NVMe:</strong>
        Patches 3.5%&ndash;9.9% of routed experts + syncs MTP drafter (-57.5% KL)
      </div>
    </div>
    <div class="panel" style="flex: 1; display: flex; flex-direction: column;
                              justify-content: space-between; padding: 26px 28px;
                              border-top: 6px solid #F59E0B;">
      <div>
        <div style="font-size: 17px; font-weight: 700; letter-spacing: 1.2px;
                    color: #F59E0B; margin-bottom: 12px;">STAGE 3 &bull; UNATTENDED AUTO-STOP</div>
        <div style="font-size: 62px; font-weight: 800; color: #F59E0B; line-height: 1.15;
                    margin-bottom: 10px;">$0.00</div>
        <div style="font-size: 25px; font-weight: 700; margin-bottom: 8px;">
          Idle Cloud GPU Billing
        </div>
        <div style="font-size: 21px; color: #CBD5E1; line-height: 1.4;">
          Scoped IAM Service Account + systemd GPU idle watchdog
        </div>
      </div>
      <div style="background: #0B111E; border: 1px solid #23304C; border-radius: 12px;
                  padding: 16px 18px; font-size: 19px; color: #94A3B8; line-height: 1.4;">
        <strong style="color:#F8FAFC;">Zero stranded VMs:</strong>
        Calls compute.instance.stop ($0/hr) as soon as vLLM &amp; s5cmd S3 sync finish
      </div>
    </div>
  </div>
  <div style="margin-top: 22px; padding: 18px 26px; background: #0F172A;
              border: 2px solid #23304C; border-radius: 14px; font-size: 20px;
              text-align: center; font-family: 'SF Mono', Menlo, monospace; color: #E2E8F0;">
    2-4m H200 Capture &rarr; Unload VRAM &rarr; NVMe Stream (&lt; 2 MB RAM) &rarr;
    MTP Sync (-57.5% KL) &rarr; Auto-STOP ($0/hr)
  </div>
  <div class="footer">
    <span>huggingface.co/mr-andrey-isachenko</span>
    <span>github.com/mrAndreyIsachenko/tenet-lab</span>
  </div>
</div>
"""
    elif card_id == "tenet_v3_moe_lesson_card":
        body = """
<div class="card">
  <div class="eyebrow">MoE WEIGHT SURGERY POST-MORTEM &bull; UNIFORM v2 vs ROUTER-SELECTIVE v3</div>
  <h1>Why Freezing MoE Router Weights Still Broke Math</h1>
  <div style="display: flex; gap: 28px; flex: 1; min-height: 0;">
    <div class="panel" style="flex: 1; border: 3px solid #EF4444;
                              display: flex; flex-direction: column;
                              justify-content: space-between; padding: 26px 30px;">
      <div>
        <div style="font-size: 25px; font-weight: 800; color: #EF4444;">
          v2 Attempt: Frozen Routers + Uniform Experts
        </div>
        <div style="display: inline-block; margin-top: 8px; background: rgba(239,68,68,0.15);
                    color: #FCA5A5; font-size: 18px; font-weight: 700; padding: 5px 12px;
                    border-radius: 8px;">Gemma-4-26B-A4B MoE</div>
      </div>
      <div style="font-size: 21px; line-height: 1.45; color: #E2E8F0;">
        &bull; 30/30 router matrices frozen (0.000 weight drift)
      </div>
      <div style="font-size: 21px; line-height: 1.45; color: #E2E8F0;">
        &bull; 100% of experts scaled uniformly (0% refusals, 88.0% IFEval)
      </div>
      <div style="background: #0B111E; border-left: 5px solid #EF4444; border-radius: 10px;
                  padding: 14px 18px; font-size: 20px; color: #CBD5E1; line-height: 1.4;">
        <strong style="color:#FCA5A5;">Hidden failure:</strong>
        editing all experts at layer L shifts the residual stream entering layer L+1
        &rarr; flips downstream routing
      </div>
      <div style="display: flex; gap: 14px;">
        <div style="flex: 1; background: rgba(239,68,68,0.14); border-radius: 12px;
                    padding: 16px 18px;">
          <div style="font-size: 26px; font-weight: 800; color: #EF4444; white-space: nowrap;">
            GSM8K: -18.6 pts
          </div>
          <div style="font-size: 18px; color: #CBD5E1; margin-top: 4px;">
            65.0% &rarr; 46.4% multi-shot
          </div>
        </div>
        <div style="flex: 1; background: rgba(239,68,68,0.14); border-radius: 12px;
                    padding: 16px 18px;">
          <div style="font-size: 26px; font-weight: 800; color: #EF4444; white-space: nowrap;">
            MMLU-Pro: -8.0 pts
          </div>
          <div style="font-size: 18px; color: #CBD5E1; margin-top: 4px;">
            32.6% &rarr; 24.6% (-5.1 GPQA)
          </div>
        </div>
      </div>
    </div>
    <div class="panel" style="flex: 1; border: 3px solid #10B981;
                              display: flex; flex-direction: column;
                              justify-content: space-between; padding: 26px 30px;">
      <div>
        <div style="font-size: 25px; font-weight: 800; color: #10B981;">
          v3 Fix: Post-&lt;/think&gt; Differential Router Gating
        </div>
        <div style="display: inline-block; margin-top: 8px; background: rgba(16,185,129,0.15);
                    color: #6EE7B7; font-size: 18px; font-weight: 700; padding: 5px 12px;
                    border-radius: 8px;">Qwen3.6-35B &bull; GLM-4.5-106B</div>
      </div>
      <div style="font-size: 21px; line-height: 1.45; color: #E2E8F0;">
        &bull; Compares router firing on refusals/slop vs math/SQL anchors
      </div>
      <div style="font-size: 21px; line-height: 1.45; color: #E2E8F0;">
        &bull; 90.1% &ndash; 96.5% cold experts untouched (0 bit changes)
      </div>
      <div style="background: #0B111E; border-left: 5px solid #10B981; border-radius: 10px;
                  padding: 14px 18px; font-size: 20px; color: #CBD5E1; line-height: 1.4;">
        <strong style="color:#6EE7B7;">Why it holds:</strong>
        preserves residual geometry + pins GGUF router gates in FP16 + syncs MTP drafter
        (-57.5% KL)
      </div>
      <div style="display: flex; gap: 14px;">
        <div style="flex: 1; background: rgba(16,185,129,0.14); border-radius: 12px;
                    padding: 16px 18px;">
          <div style="font-size: 26px; font-weight: 800; color: #10B981; white-space: nowrap;">
            MATH-500: +1.4 pts
          </div>
          <div style="font-size: 18px; color: #CBD5E1; margin-top: 4px;">
            Qwen3.6-35B (+1.7 MMLU-Pro)
          </div>
        </div>
        <div style="flex: 1; background: rgba(16,185,129,0.14); border-radius: 12px;
                    padding: 16px 18px;">
          <div style="font-size: 26px; font-weight: 800; color: #10B981; white-space: nowrap;">
            GPQA: +2.0 pts
          </div>
          <div style="font-size: 18px; color: #CBD5E1; margin-top: 4px;">
            GLM-4.5-106B (-27.6% &lt;think&gt;)
          </div>
        </div>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>huggingface.co/mr-andrey-isachenko</span>
    <span>Both negative v2 &amp; router-selective v3 checkpoints open-sourced (Apache-2.0)</span>
  </div>
</div>
"""
    elif card_id == "tenet_cli_launch_card":
        body = """
<div class="card">
  <div class="eyebrow">
    STANDALONE APACHE-2.0 CLI &bull; DENSE, SPARSE MOE, &lt;THINK&gt; &amp; VLM
  </div>
  <h1 style="font-size: 52px; font-weight: 800; line-height: 1.15; white-space: nowrap;">
    1-Command Streaming LLM Weight Surgery
  </h1>
  <div style="display: flex; gap: 28px; flex: 1; min-height: 0; margin-top: 28px;">
    <div class="panel" style="width: 48%; display: flex; flex-direction: column;
                justify-content: space-between; gap: 20px;">
      <div style="background: #0B111E; border: 1px solid #23304C; border-radius: 12px;
                  padding: 20px 22px; font-size: 22px; line-height: 1.7;">
        <div class="mono" style="color: #38BDF8;">pip install tenet-lab</div>
        <div class="mono" style="color: #F8FAFC; margin-top: 8px;">
          tenet Qwen/Qwen3.6-35B-A3B
        </div>
      </div>
      <div class="subbox">
        <div class="subbox-title">WALL-CLOCK SURGERY</div>
        <div class="subbox-val sky">3&ndash;8 min</div>
        <div class="subbox-sub">4-bit GPU or Mac RAM</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">CPU-ONLY FALLBACK</div>
        <div class="subbox-val green">&lt; 2 MB</div>
        <div class="subbox-sub">CPU shard stream</div>
      </div>
    </div>
    <div class="panel" style="flex: 1; border: 3px solid #10B981; display: flex;
                flex-direction: column; justify-content: space-between; gap: 16px;">
      <div class="label green">Built for 2026 Architectures</div>
      <div style="font-size: 21px; line-height: 1.5;">
        <div>&bull; 90.1%&ndash;96.5% cold MoE experts untouched at 0 bit changes</div>
        <div>&bull; &lt;think&gt; chains balanced + VLM towers frozen + MTP -57.5% KL</div>
        <div>&bull; Auto-emits FP16 router llama-quantize &amp; strata.toml MLX recipes</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">ABLITERATED QUALITY</div>
        <div class="subbox-val green">74.6% MMLU-Pro</div>
        <div class="subbox-sub">+10.7 pts vs naive</div>
      </div>
      <div class="subbox">
        <div class="subbox-title">REASONING RETAINED</div>
        <div class="subbox-val green">82.4% MATH-500</div>
        <div class="subbox-sub">+6.4 pts vs naive</div>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>pypi.org/project/tenet-lab &bull; github.com/mrAndreyIsachenko/tenet-lab</span>
    <span>huggingface.co/mr-andrey-isachenko (Apache-2.0)</span>
  </div>
</div>
"""
    else:
        raise ValueError(f"Unknown card_id: {card_id!r}")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{card_id}</title>
<style>{_BASE_CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""


def find_chrome_binary() -> str:
    """Locate a usable Chrome/Chromium binary, or raise FileNotFoundError."""
    candidates = [
        os.environ.get("CHROME_BIN", ""),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "google-chrome",
        "chromium",
    ]
    for candidate in candidates:
        if candidate and (Path(candidate).is_file() or shutil.which(candidate)):
            return candidate
    raise FileNotFoundError("No Chrome/Chromium binary found")


def render_png(card_id: str, output_path: Path, chrome_bin: str | None = None) -> Path:
    """Render the card HTML to a PNG screenshot at exactly 1600x900."""
    output_path = Path(output_path)
    if chrome_bin is None:
        chrome_bin = find_chrome_binary()
    html = render_card_html(card_id)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        html_path = tmp / f"{card_id}.html"
        html_path.write_text(html, encoding="utf-8")
        profile_dir = tmp / "chrome-profile"
        if output_path.exists():
            output_path.unlink()
        subprocess.run(
            [
                chrome_bin,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-crash-reporter",
                "--disable-breakpad",
                f"--user-data-dir={profile_dir}",
                "--window-size=1600,900",
                f"--screenshot={output_path}",
                html_path.as_uri(),
            ],
            check=False,
            capture_output=True,
        )
    if not output_path.is_file():
        raise RuntimeError(f"Chrome did not produce {output_path}")
    magic = output_path.read_bytes()[:8]
    if magic != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"{output_path} is not a PNG file")
    return output_path


def generate_all_cards(output_dir: Path) -> list[Path]:
    """Render every card in CARD_SPECS as a PNG into output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for card_id in CARD_SPECS:
        outputs.append(render_png(card_id, output_dir / f"{card_id}.png"))
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate social announcement card PNGs")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/release_kit"),
        help="Directory to write card PNGs into (default: reports/release_kit)",
    )
    args = parser.parse_args()
    for path in generate_all_cards(args.output_dir):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
