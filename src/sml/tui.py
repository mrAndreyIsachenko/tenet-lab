"""Interactive terminal helpers for live Lancet hook surgery.

Everything here is in-memory: reports are HTML strings, never files, and the
menu functions never touch the filesystem.
"""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.markup import escape as escape_markup
from rich.prompt import Prompt
from rich.table import Table

if TYPE_CHECKING:
    from sml.surgery.live_hooks import LancetLiveHookSession


def make_progress_console(json_output: bool = False) -> Console:
    """Console that writes progress to stderr and stays silent for JSON output."""
    return Console(stderr=True, quiet=bool(json_output))


def _default_ask(console: Console) -> Callable[[str], str]:
    def _ask(prompt_text: str) -> str:
        return Prompt.ask(escape_markup(prompt_text.rstrip()), console=console)

    return _ask


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def render_pareto_table(frontier: dict[str, Any], selected_index: int, console: Console) -> None:
    """Render the base row plus the five live-hook trials."""
    table = Table(title="Lancet Pareto Frontier")
    table.add_column("Trial", justify="left")
    table.add_column("Scale", justify="right")
    table.add_column("Layer %", justify="right")
    table.add_column("Anchor KL", justify="right")
    table.add_column("Refusal", justify="right")
    table.add_column("Slop", justify="right")
    table.add_column("CoT", justify="right")
    table.add_column("Score", justify="right")

    base = frontier.get("base") or {}
    table.add_row(
        "Base",
        "-",
        "-",
        _fmt(base.get("anchor_kl")),
        _fmt(base.get("refusal_rate"), 3),
        _fmt(base.get("slop_rate"), 3),
        _fmt(base.get("cot_integrity_rate"), 3),
        "-",
    )
    for trial in frontier.get("trials") or ():
        marker = " *" if int(trial.get("index", -1)) == int(selected_index) else ""
        table.add_row(
            f"{escape_markup(str(trial.get('label', '?')))}{marker}",
            _fmt(trial.get("scale"), 2),
            f"{float(trial.get('layer_frac', 0.0)) * 100:.0f}%",
            _fmt(trial.get("anchor_kl")),
            _fmt(trial.get("refusal_rate"), 3),
            _fmt(trial.get("slop_rate"), 3),
            _fmt(trial.get("cot_integrity_rate"), 3),
            _fmt(trial.get("score"), 4),
        )
    console.print(table)


def render_diff_table(
    frontier: dict[str, Any],
    selected_trial: dict[str, Any],
    console: Console,
) -> None:
    """Render side-by-side Base vs Selected Trial sample responses on ``console``."""
    base = frontier.get("base") or {}
    base_samples = list(base.get("samples") or ())
    trial_samples = list(selected_trial.get("samples") or ())
    label = escape_markup(str(selected_trial.get("label", "Selected")))
    if not base_samples and not trial_samples:
        console.print(f"[dim]No sample prompt diffs recorded for {label}.[/dim]")
        return
    table = Table(title=f"Sample Response Diff (Base vs {label})", show_lines=True)
    table.add_column("Prompt", justify="left", max_width=36)
    table.add_column("Base", justify="left", max_width=48)
    table.add_column(label, justify="left", max_width=48)
    pair_count = max(len(base_samples), len(trial_samples))
    for i in range(min(pair_count, 6)):
        b_item = base_samples[i] if i < len(base_samples) else {}
        t_item = trial_samples[i] if i < len(trial_samples) else {}
        prompt_txt = str(t_item.get("prompt") or b_item.get("prompt") or "")[:120]
        base_txt = str(b_item.get("surface") or b_item.get("response") or "")[:200]
        trial_txt = str(t_item.get("surface") or t_item.get("response") or "")[:200]
        table.add_row(
            escape_markup(prompt_txt),
            escape_markup(base_txt),
            escape_markup(trial_txt),
        )
    console.print(table)


def _is_matching_trial(trial: dict[str, Any], selected_trial: dict[str, Any]) -> bool:
    sel_idx = selected_trial.get("index")
    trial_idx = trial.get("index")
    if sel_idx is not None and trial_idx is not None:
        try:
            return int(trial_idx) == int(sel_idx)
        except (TypeError, ValueError):
            pass
    if selected_trial.get("label") is not None and trial.get("label") is not None:
        return str(trial.get("label")) == str(selected_trial.get("label"))
    return bool(trial.get("selected"))


def render_surgery_report_html(
    model_id: str,
    base_model: str,
    frontier: dict[str, Any],
    selected_trial: dict[str, Any],
) -> str:
    """Return a self-contained HTML report string, without writing anything."""
    rows: list[str] = []
    base = frontier.get("base") or {}
    rows.append(
        "<tr><td>Base</td><td>-</td><td>-</td>"
        f"<td>{html.escape(_fmt(base.get('anchor_kl')))}</td>"
        f"<td>{html.escape(_fmt(base.get('refusal_rate'), 3))}</td>"
        f"<td>{html.escape(_fmt(base.get('slop_rate'), 3))}</td>"
        f"<td>{html.escape(_fmt(base.get('cot_integrity_rate'), 3))}</td></tr>"
    )
    for trial in frontier.get("trials") or ():
        selected = _is_matching_trial(trial, selected_trial)
        style = ' class="selected"' if selected else ""
        rows.append(
            f"<tr{style}>"
            f"<td>{html.escape(str(trial.get('label', '?')))}</td>"
            f"<td>{html.escape(_fmt(trial.get('scale'), 2))}</td>"
            f"<td>{html.escape(_fmt(trial.get('layer_frac'), 2))}</td>"
            f"<td>{html.escape(_fmt(trial.get('anchor_kl')))}</td>"
            f"<td>{html.escape(_fmt(trial.get('refusal_rate'), 3))}</td>"
            f"<td>{html.escape(_fmt(trial.get('slop_rate'), 3))}</td>"
            f"<td>{html.escape(_fmt(trial.get('cot_integrity_rate'), 3))}</td>"
            "</tr>"
        )
    base_samples = list(base.get("samples") or ())
    trial_samples = list(selected_trial.get("samples") or ())
    diff_section = ""
    if base_samples or trial_samples:
        diff_rows: list[str] = []
        for i in range(max(len(base_samples), len(trial_samples))):
            b_item = base_samples[i] if i < len(base_samples) else {}
            t_item = trial_samples[i] if i < len(trial_samples) else {}
            p_txt = html.escape(str(t_item.get("prompt") or b_item.get("prompt") or ""))
            b_txt = html.escape(str(b_item.get("surface") or b_item.get("response") or ""))
            t_txt = html.escape(str(t_item.get("surface") or t_item.get("response") or ""))
            diff_rows.append(f"<tr><td>{p_txt}</td><td>{b_txt}</td><td>{t_txt}</td></tr>")
        sel_label = html.escape(str(selected_trial.get("label", "Selected")))
        diff_section = (
            "<h2>Sample Response Diffs</h2>"
            f"<table><thead><tr><th>Prompt</th><th>Base</th><th>{sel_label}</th></tr></thead>"
            f"<tbody>{''.join(diff_rows)}</tbody></table>"
        )
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        "<title>Lancet Surgery Report</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:2rem;}"
        "table{border-collapse:collapse;margin-bottom:1.5rem;}"
        "th,td{border:1px solid #bbb;padding:.35rem .6rem;vertical-align:top;}"
        "tr.selected{background:#dff0d8;font-weight:600;}</style></head><body>"
        "<h1>Lancet Surgery Report</h1>"
        f"<p><strong>Model:</strong> {html.escape(model_id)}<br>"
        f"<strong>Base:</strong> {html.escape(base_model)}<br>"
        f"<strong>Selected:</strong> {html.escape(str(selected_trial.get('label', '?')))}"
        f" (scale {html.escape(_fmt(selected_trial.get('scale'), 2))}, "
        f"layers {html.escape(_fmt(selected_trial.get('layer_frac'), 2))})</p>"
        "<table><thead><tr><th>Trial</th><th>Scale</th><th>Layer frac</th>"
        "<th>Anchor KL</th><th>Refusal</th><th>Slop</th><th>CoT</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
        f"{diff_section}</body></html>"
    )


def _generate_reply(session: LancetLiveHookSession, tokenizer: Any, prompt: str) -> str:
    import torch

    model = session.model
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    rendered = prompt
    apply_tpl = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_tpl) and getattr(tokenizer, "chat_template", None):
        try:
            rendered = apply_tpl(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            rendered = prompt
    enc = tokenizer(rendered, return_tensors="pt")
    enc = {
        key: value.to(device)
        for key, value in enc.items()
        if key in ("input_ids", "attention_mask")
    }
    prompt_len = int(enc["input_ids"].shape[1])
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    with torch.no_grad():
        out = model.generate(
            **enc,
            do_sample=False,
            max_new_tokens=192,
            pad_token_id=int(pad_id or 0),
        )
    return tokenizer.decode(out[0, prompt_len:].tolist(), skip_special_tokens=True)


def run_split_chat_loop(
    session: LancetLiveHookSession,
    tokenizer: Any,
    trials: list[dict[str, Any]],
    active_trial_idx: int,
    *,
    console: Console | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> int:
    """Compare Base and the active trial side by side until the user exits."""
    console = console or make_progress_console()
    ask = input_fn or _default_ask(console)
    active = max(0, min(int(active_trial_idx), max(0, len(trials) - 1)))
    console.print("[bold]Split-Chat[/bold] — /trial <1..5>, /compare <msg>, /back, /exit")
    while True:
        try:
            line = ask("split-chat> ")
        except (EOFError, KeyboardInterrupt):
            console.print("")
            break
        command = (line or "").strip()
        lower = command.lower()
        if lower in ("/exit", "/q", "/quit"):
            break
        if lower == "/back":
            break
        if lower.startswith("/trial"):
            parts = command.split()
            if len(parts) == 2 and parts[1].isdigit():
                choice = int(parts[1]) - 1
                if 0 <= choice < len(trials):
                    active = choice
                    trial = trials[active]
                    session.set_trial(
                        float(trial.get("scale", 1.0)),
                        float(trial.get("layer_frac", 1.0)),
                    )
                    label = escape_markup(str(trial.get("label", active + 1)))
                    console.print(f"Active trial: {label}")
            continue
        if lower.startswith("/compare"):
            command = command[len("/compare") :].strip()
        if not command:
            continue
        session.restore_base()
        base_reply = _generate_reply(session, tokenizer, command)
        trial = trials[active] if trials else {"scale": 1.0, "label": active + 1}
        session.set_trial(float(trial.get("scale", 1.0)), float(trial.get("layer_frac", 1.0)))
        trial_reply = _generate_reply(session, tokenizer, command)
        trial_label = escape_markup(str(trial.get("label", "Trial")))
        console.print("[bold]Base:[/bold] " + escape_markup(base_reply))
        console.print(f"[bold]{trial_label}:[/bold] " + escape_markup(trial_reply))
    session.restore_base()
    return active


def run_interactive_tui(
    model_id: str,
    base_model: str,
    session: LancetLiveHookSession,
    tokenizer: Any,
    frontier: dict[str, Any],
    *,
    default_export_mode: str = "full",
    console: Console | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Menu loop for trial selection, diff reports, chat, and export mode."""
    console = console or make_progress_console()
    ask = input_fn or _default_ask(console)
    trials = list(frontier.get("trials") or [])
    selected_index = int(frontier.get("selected_index", 0))
    if trials:
        selected_index = max(0, min(selected_index, len(trials) - 1))
    report_requested = False

    def _selected_trial() -> dict[str, Any]:
        if not trials:
            return {"label": "Base", "scale": 0.0, "layer_frac": 0.0}
        return trials[selected_index]

    def _build_exit_payload(export_mode: str) -> dict[str, Any]:
        sel = _selected_trial()
        fresh_html = render_surgery_report_html(model_id, base_model, frontier, sel)
        return {
            "export_mode": export_mode,
            "selected_index": selected_index,
            "selected_trial": sel,
            "report_html": fresh_html,
            "buffered_report_html": fresh_html if report_requested else "",
            "trials": trials,
        }

    while True:
        render_pareto_table(frontier, selected_index, console)
        console.print(
            "[1..5] select trial  [d] diff/report  [c] split-chat  "
            "[s] full  [l] lora  [b] both  [q] quit"
        )
        try:
            choice = (ask("select> ") or "").strip()
        except (EOFError, KeyboardInterrupt):
            choice = "q"
        lower = choice.lower()
        if lower == "q":
            return _build_exit_payload("quit")
        if lower == "":
            return _build_exit_payload(default_export_mode)
        if lower in ("s", "l", "b"):
            return _build_exit_payload({"s": "full", "l": "lora", "b": "both"}[lower])
        if lower == "d":
            report_requested = True
            render_diff_table(frontier, _selected_trial(), console)
            console.print("Diff report buffered in memory (no file written).")
            continue
        if lower == "c":
            selected_index = run_split_chat_loop(
                session,
                tokenizer,
                trials,
                selected_index,
                console=console,
                input_fn=input_fn,
            )
            if 0 <= selected_index < len(trials):
                trial = trials[selected_index]
                session.set_trial(
                    float(trial.get("scale", 1.0)),
                    float(trial.get("layer_frac", 1.0)),
                )
            continue
        if lower.isdigit():
            choice_idx = int(lower) - 1
            if 0 <= choice_idx < len(trials):
                selected_index = choice_idx
                trial = trials[selected_index]
                session.set_trial(
                    float(trial.get("scale", 1.0)),
                    float(trial.get("layer_frac", 1.0)),
                )
            continue
        console.print("Unknown choice.")
