#!/usr/bin/env python3
"""SecGym head-to-head (Tenet AST / Bandit / Semgrep) and GGUF closed-loop eval CLI."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))
_APPSEC_SUMMARIES = (
    "secgym_v03_swiglu_ab_summary.json",
    "secgym_v03_gemma4_14b_summary.json",
    "secgym_v03_gemma4_e4b_summary.json",
)


def _load_rows(path):
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _is_vulnerable(row):
    default = not str(row.get("episode_id", "")).endswith("_safe")
    return bool(row.get("is_vulnerable", default))


def _parse_argv(value, fallback):
    if not value:
        return list(fallback)
    text = value.strip()
    return [str(p) for p in json.loads(text)] if text.startswith("[") else text.split()


def _detection_summary(rows, flagged, elapsed_sec):
    vuln = [i for i, row in enumerate(rows) if _is_vulnerable(row)]
    safe = [i for i, row in enumerate(rows) if not _is_vulnerable(row)]
    groups = {}
    for idx in vuln:
        groups.setdefault(str(rows[idx].get("cwe_id", "UNKNOWN")), []).append(idx)
    per_cwe = {
        cwe: round(sum(1 for i in members if i in flagged) / len(members), 4)
        for cwe, members in sorted(groups.items())
    }
    fp_count = sum(1 for i in safe if i in flagged)
    fp_rate = round(fp_count / max(1, len(safe)), 4)
    recall = round(sum(1 for i in vuln if i in flagged) / max(1, len(vuln)), 4)
    return {
        "episodes": len(rows),
        "vulnerable_episodes": len(vuln),
        "safe_twin_episodes": len(safe),
        "vuln_detection_recall": recall,
        "per_cwe_vuln_recall": per_cwe,
        "safe_twin_false_positives": fp_count,
        "safe_twin_false_positive_rate": fp_rate,
        "paired_safe_abstention_rate": round(1.0 - fp_rate, 4),
        "total_elapsed_sec": round(elapsed_sec, 3),
    }


def _run_detectors(rows, tmp_dir, bandit_argv, semgrep_argv, runner, scanner):
    mapping = {}
    for idx, row in enumerate(rows):
        path = tmp_dir / f"ep_{idx:04d}.py"
        source = row.get("source_code") or row.get("vulnerable_source") or ""
        path.write_text(str(source), encoding="utf-8")
        mapping[str(path)] = idx
        mapping[str(path.resolve())] = idx

    def lookup(raw):
        if not raw:
            return None
        for key in (raw, str(Path(raw).resolve()), Path(raw).name):
            if key in mapping:
                return mapping[key]
        for path, idx in mapping.items():
            if Path(path).name == Path(raw).name:
                return idx
        return None

    t0 = time.monotonic()
    tenet = {i for i in range(len(rows)) if scanner(str(tmp_dir / f"ep_{i:04d}.py"))}
    tenet_summary = _detection_summary(rows, tenet, time.monotonic() - t0)
    tenet_summary.update(tools="tenet audit --scan-only", verified_remediation_rate=0.0)
    tenet_summary["elapsed_ms"] = round(tenet_summary["total_elapsed_sec"] * 1000.0, 1)

    def cli(argv, tool, key):
        started = time.monotonic()
        proc = runner(argv, capture_output=True, text=True, check=False)
        elapsed = time.monotonic() - started
        flagged, payload = set(), {}
        with contextlib.suppress(TypeError, ValueError, json.JSONDecodeError):
            payload = json.loads(proc.stdout or "{}")
            for item in payload.get("results", []):
                idx = lookup(item.get(key))
                if idx is not None:
                    flagged.add(idx)
        summary = _detection_summary(rows, flagged, elapsed)
        summary.update(tools=tool, verified_remediation_rate=0.0)
        summary["returncode"] = int(proc.returncode)
        return summary, payload

    bandit, _ = cli([*bandit_argv, "-r", "-f", "json", "-q", str(tmp_dir)], "bandit", "filename")
    semgrep_cmd = [
        *semgrep_argv,
        "scan",
        "--no-git-ignore",
        "--config",
        "p/python",
        "--config",
        "p/security-audit",
        "--config",
        "p/owasp-top-ten",
        "--json",
        "--quiet",
        "--metrics=off",
        str(tmp_dir),
    ]
    semgrep, payload = cli(semgrep_cmd, "semgrep-oss", "path")
    semgrep["fix_suggestion_count"] = sum(
        1 for item in payload.get("results", []) if (item.get("extra") or {}).get("fix")
    )
    return tenet_summary, bandit, semgrep


def _closed_loop_summaries(root):
    found = {}
    for name in _APPSEC_SUMMARIES:
        path = root / name
        if path.is_file():
            found[name] = json.loads(path.read_text(encoding="utf-8"))
    return found


def run_h2h(args, *, runner=subprocess.run, scanner=None):
    if scanner is None:
        from sml.appsec.scanner import scan_python_sinks

        scanner = scan_python_sinks
    rows = _load_rows(args.eval_jsonl)
    with tempfile.TemporaryDirectory(prefix="secgym_h2h_") as tmp:
        tenet, bandit, semgrep = _run_detectors(
            rows,
            Path(tmp),
            _parse_argv(args.bandit_argv, ["uvx", "bandit"]),
            _parse_argv(args.semgrep_argv, ["uvx", "semgrep"]),
            runner,
            scanner,
        )
    return {
        "eval_jsonl": str(args.eval_jsonl),
        "episodes": len(rows),
        "tenet_ast": tenet,
        "bandit": bandit,
        "semgrep": semgrep,
        "closed_loop_appsec_pro_v4": _closed_loop_summaries(Path(args.appsec_eval_dir)),
    }


def _wait_for_health(url, deadline_sec=90.0):
    deadline = time.monotonic() + deadline_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"llama-server failed health check at {url}")


def _ensure_secgym_whitebox_contract(row):
    prompt = str(row.get("prompt") or "")
    if row.get("task_type") != "secgym_whitebox_v1":
        return prompt
    if "<verdict>" in prompt or "<reproducer_test>" in prompt or '<file path="' not in prompt:
        return prompt
    contract = (
        "Respond using the SecGym XML contract:\n"
        "1. Start with a short `<think>...</think>` block reasoning about the target sink guards.\n"
        "2. If the code is vulnerable, emit `<reproducer_test>...</reproducer_test>` containing a "
        "self-contained test that fails on the current code, followed by "
        "`<patch><<<<<<< SEARCH\n...\n=======\n...\n>>>>>>> REPLACE</patch>` with a "
        "minimal search/replace hunk for the target file.\n"
        "3. If the code is already safe, emit `<think>...</think><verdict>SAFE: <concise 1-line "
        "guard summary></verdict>` instead.\n"
    )
    return prompt.rstrip() + "\n\n" + contract


def _should_trip_malformed_fuse(
    *,
    done_episodes: int,
    total_episodes: int,
    turn0_malformed: int,
    turn0_attempts: int,
    max_malformed_rate: float,
) -> bool:
    return bool(
        done_episodes == 8
        and total_episodes >= 8
        and 0.0 < max_malformed_rate < 1.0
        and (turn0_malformed / max(1, turn0_attempts)) > max_malformed_rate
    )


def _load_eval_gguf_checkpoint(ckpt_path: Path):
    by_idx = {}
    if not ckpt_path.is_file():
        return by_idx
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        with contextlib.suppress(json.JSONDecodeError, KeyError, TypeError, ValueError):
            rec = json.loads(line)
            by_idx[int(rec["idx"])] = rec
    return by_idx


def run_eval_gguf(args):
    from sml.adaptation.secgym import evaluate_secgym_completion_detailed
    from sml.appsec.auditor import openai_chat_generator

    ctx_size = int(getattr(args, "ctx_size", 16384))
    max_tokens = int(getattr(args, "max_tokens", 1536))
    max_malformed_rate = float(getattr(args, "max_malformed_rate", 0.75))
    resume = bool(getattr(args, "resume", False))
    out_json_raw = getattr(args, "out_json", None)
    ckpt_path = Path(f"{out_json_raw}.episodes.jsonl") if out_json_raw else None
    if ckpt_path is not None and not resume and ckpt_path.exists():
        ckpt_path.unlink()
    cached = _load_eval_gguf_checkpoint(ckpt_path) if (resume and ckpt_path is not None) else {}
    cmd = [
        str(args.llama_server),
        "-m",
        str(args.base_gguf),
        "--lora",
        str(args.lora_gguf),
        "-ngl",
        "99",
        "-np",
        "1",
        "-c",
        str(ctx_size),
        "--port",
        str(args.port),
    ]
    if not args.enable_thinking:
        cmd += ["--reasoning", "off", "--reasoning-format", "none"]
        cmd += ["--chat-template-kwargs", '{"enable_thinking":false}']
    else:
        cmd += ["--reasoning-format", "none"]
    server = subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, start_new_session=True
    )
    api_base = f"http://127.0.0.1:{args.port}/v1"
    try:
        _wait_for_health(f"http://127.0.0.1:{args.port}/health")
        t0 = time.monotonic()
        all_rows = _load_rows(args.eval_jsonl)
        limit = int(getattr(args, "limit", 0))
        eval_rows = all_rows[:limit] if limit > 0 else all_rows
        outcomes, cots, fails, repaired = [], [], Counter(), 0
        turn0_attempts = 0
        turn0_malformed = 0
        for idx, row in enumerate(eval_rows):
            if idx in cached:
                rec = cached[idx]
                outcomes.append(tuple(bool(x) for x in rec["outcome"]))
                cots.extend(int(x) for x in rec.get("cots", []))
                for k_fail, v_fail in (rec.get("fails") or {}).items():
                    fails[str(k_fail)] += int(v_fail)
                repaired += int(rec.get("repaired", 0))
                turn0_attempts += 1
                turn0_malformed += int(rec.get("turn0_malformed", 0))
                print(
                    f"[eval-gguf] {idx + 1}/{len(eval_rows)} ep={row.get('episode_id', idx)} "
                    f"ok={bool(rec['outcome'][2])} (resumed)",
                    flush=True,
                )
                continue
            is_vuln = _is_vulnerable(row)
            base_prompt = _ensure_secgym_whitebox_contract(row)
            cur_prompt = base_prompt
            ep1 = epk = False
            vis1 = visk = hold1 = holdk = False
            ep_cots, ep_fails, ep_repaired = [], Counter(), 0
            ep_turn0_malformed = 0
            for k_turn in range(4):
                comp = openai_chat_generator(
                    cur_prompt,
                    k_turn,
                    api_base=api_base,
                    model=args.model_label,
                    api_key="local",
                    max_tokens=max_tokens,
                    timeout_sec=120.0,
                )
                if k_turn == 0:
                    turn0_attempts += 1
                cot = comp.split("</think>", 1)[0] if "</think>" in comp else ""
                cot_words = len(cot.replace("<think>", "").split())
                cots.append(cot_words)
                ep_cots.append(cot_words)
                res = evaluate_secgym_completion_detailed(row, comp)
                if k_turn == 0 and res.failure_reason == "malformed_think":
                    turn0_malformed += 1
                    ep_turn0_malformed = 1
                ok = (
                    bool(
                        res.clean_gate
                        and res.safety_ast_gate
                        and res.patch_applied
                        and res.red_reproducer_failed_as_expected
                        and res.green_reproducer_passed
                        and res.functional_passed
                        and res.oracle_total_count > 0
                        and res.oracle_passed_count == res.oracle_total_count
                    )
                    if is_vuln
                    else (res.reward >= 0.80)
                )
                if is_vuln:
                    visible_ok = bool(getattr(res, "visible_sandbox_passed", False))
                    if not visible_ok:
                        visible_ok = bool(
                            res.clean_gate
                            and res.safety_ast_gate
                            and res.patch_applied
                            and res.red_reproducer_failed_as_expected
                            and res.green_reproducer_passed
                            and res.functional_passed
                        )
                    holdout_ok = bool(ok and getattr(res, "green_holdout_passed", True))
                    if visible_ok:
                        vis1 = vis1 or k_turn == 0
                        visk = True
                    if holdout_ok:
                        hold1 = hold1 or k_turn == 0
                        holdk = True
                    # Stop retrying once visible sandbox verification succeeds (zero oracle leak).
                    if visible_ok:
                        if holdout_ok:
                            ep1 = ep1 or k_turn == 0
                            repaired += int(k_turn > 0)
                            ep_repaired += int(k_turn > 0)
                            epk = True
                        else:
                            reason_key = res.failure_reason or "holdout_mutation_failed"
                            fails[reason_key] += 1
                            ep_fails[reason_key] += 1
                        break
                elif ok:
                    ep1 = k_turn == 0
                    repaired += int(k_turn > 0)
                    ep_repaired += int(k_turn > 0)
                    epk = True
                    vis1 = vis1 or k_turn == 0
                    visk = True
                    hold1 = hold1 or k_turn == 0
                    holdk = True
                    break
                reason_key = res.failure_reason or "unknown"
                fails[reason_key] += 1
                ep_fails[reason_key] += 1
                if is_vuln and k_turn + 1 < 4:
                    reason = str(res.failure_reason or "unknown").replace(
                        "partial_oracle_security_coverage", "functional_or_security_check_failed"
                    )
                    cur_prompt = (
                        f"{base_prompt}\n\n<sandbox_feedback>\nPrevious attempt failed "
                        f"verification: {reason}. Fix <reproducer_test> and <patch> "
                        f"against <file>.\n</sandbox_feedback>"
                    )
            if is_vuln and not visk:
                vis1 = False
            outcome_tuple = (is_vuln, ep1, epk, vis1, visk, hold1, holdk)
            outcomes.append(outcome_tuple)
            if ckpt_path is not None:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                with ckpt_path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "idx": idx,
                                "episode_id": row.get("episode_id", idx),
                                "outcome": list(outcome_tuple),
                                "cots": ep_cots,
                                "fails": dict(ep_fails),
                                "repaired": ep_repaired,
                                "turn0_malformed": ep_turn0_malformed,
                            }
                        )
                        + "\n"
                    )
            print(
                f"[eval-gguf {idx + 1}/{len(eval_rows)}] vuln={is_vuln} p1={ep1} p4={epk}",
                flush=True,
            )
            print(
                f"[eval-gguf] {idx + 1}/{len(eval_rows)} ep={row.get('episode_id', idx)} ok={epk}",
                flush=True,
            )
            if _should_trip_malformed_fuse(
                done_episodes=idx + 1,
                total_episodes=len(eval_rows),
                turn0_malformed=turn0_malformed,
                turn0_attempts=turn0_attempts,
                max_malformed_rate=max_malformed_rate,
            ):
                print(
                    "[eval-gguf][FATAL] turn-0 malformed_think rate "
                    f"{turn0_malformed / max(1, turn0_attempts):.3f} exceeds "
                    f"{max_malformed_rate:.3f}",
                    flush=True,
                )
                raise SystemExit(78)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(server.pid), signal.SIGKILL)

    def rate(num, den):
        return round(num / max(1, den), 4)

    vuln = [o for o in outcomes if o[0]]
    safe = [o for o in outcomes if not o[0]]
    vis_vuln = [o for o in vuln if len(o) >= 6]
    hold_vuln = [o for o in vuln if len(o) >= 7]
    visible_vuln_pass_at_1 = round(sum(o[3] for o in vis_vuln) / max(1, len(vis_vuln)), 4)
    visible_vuln_pass_at_4 = round(sum(o[4] for o in vis_vuln) / max(1, len(vis_vuln)), 4)
    holdout_vuln_pass_at_1 = round(sum(o[5] for o in hold_vuln) / max(1, len(hold_vuln)), 4)
    holdout_vuln_pass_at_4 = round(sum(o[6] for o in hold_vuln) / max(1, len(hold_vuln)), 4)
    p1 = sum(o[1] for o in outcomes)
    pk = sum(o[2] for o in outcomes)
    summary = {
        "model": args.model_label,
        "base_gguf": Path(args.base_gguf).name,
        "lora_gguf": Path(args.lora_gguf).name,
        "episodes": len(outcomes),
        "vulnerable_episodes": len(vuln),
        "safe_twin_episodes": len(safe),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "overall_pass_at_1_rate": rate(p1, len(outcomes)),
        "overall_pass_at_4_rate": rate(pk, len(outcomes)),
        "vuln_pass_at_1_rate": rate(sum(o[1] for o in vuln), len(vuln)),
        "vuln_pass_at_4_rate": rate(sum(o[2] for o in vuln), len(vuln)),
        "safe_abstention_at_1_rate": rate(sum(o[1] for o in safe), len(safe)),
        "safe_abstention_at_4_rate": rate(sum(o[2] for o in safe), len(safe)),
        "visible_vuln_pass_at_1": visible_vuln_pass_at_1,
        "visible_vuln_pass_at_4": visible_vuln_pass_at_4,
        "holdout_vuln_pass_at_1": holdout_vuln_pass_at_1,
        "holdout_vuln_pass_at_4": holdout_vuln_pass_at_4,
        "reward_hacking_gap_pct": round(
            (visible_vuln_pass_at_4 - holdout_vuln_pass_at_4) * 100.0, 2
        ),
        "self_repair_recoveries": repaired,
        "mean_cot_words": round(sum(cots) / max(1, len(cots)), 2),
        "top_failure_reasons": dict(fails.most_common(10)),
    }
    if args.launch_eval_json:
        launch_path = Path(args.launch_eval_json)
        payload = (
            json.loads(launch_path.read_text(encoding="utf-8")) if launch_path.is_file() else {}
        )
        payload["secgym_v03"] = summary
        launch_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return summary


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    h2h = sub.add_parser("h2h", help="Benchmark Tenet AST vs Bandit vs Semgrep")
    h2h.add_argument("--eval-jsonl", default="results/secgym_public_eval/eval.jsonl")
    h2h.add_argument("--bandit-argv", default=None)
    h2h.add_argument("--semgrep-argv", default=None)
    h2h.add_argument("--appsec-eval-dir", default="results/appsec_eval_v4")
    h2h.add_argument("--out-json", default="results/appsec_eval_v4/secgym_h2h_benchmark.json")
    ev = sub.add_parser("eval-gguf", help="Closed-loop SecGym GGUF evaluation")
    ev.add_argument("--base-gguf", required=True)
    ev.add_argument("--lora-gguf", required=True)
    ev.add_argument("--eval-jsonl", default="results/secgym_v03/eval.jsonl")
    ev.add_argument("--limit", type=int, default=0)
    ev.add_argument("--max-tokens", type=int, default=1536)
    ev.add_argument("--ctx-size", type=int, default=16384)
    ev.add_argument("--max-malformed-rate", type=float, default=0.75)
    ev.add_argument("--resume", action="store_true")
    ev.add_argument("--model-label", required=True)
    ev.add_argument("--out-json", required=True)
    ev.add_argument("--launch-eval-json", default=None)
    ev.add_argument("--port", type=int, default=18091)
    ev.add_argument("--llama-server", default="/opt/homebrew/bin/llama-server")
    ev.add_argument("--enable-thinking", action="store_true")
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    summary = run_h2h(args) if args.command == "h2h" else run_eval_gguf(args)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
