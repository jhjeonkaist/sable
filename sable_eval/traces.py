"""Summarize Step 4 run traces (JSONL) per configuration, to see where time goes.

    python -m sable_eval traces runs/row1 runs/row2 runs/row3 [--out summary.md]

Each argument is a directory of traces (``trace_dir`` / ``BIOMNI_TRACE_DIR``) for one
configuration, searched recursively. For every run: wall time, model calls and their time,
code execution time, load_skill / read_note calls, and the largest input. Runs are matched
across configurations by prompt (shown as a short hash, not the text), so the same question
lines up in each column. Use --show-prompts to print the first words of each prompt.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from statistics import mean


def _time(rec) -> datetime | None:
    try:
        return datetime.fromisoformat(rec["time"])
    except Exception:
        return None


def summarize_trace(path: Path) -> dict | None:
    recs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            recs.append(json.loads(line))
        except Exception:
            continue
    start = next((r for r in recs if r.get("event") == "run_start"), None)
    if start is None:
        return None
    end = next((r for r in reversed(recs) if r.get("event") == "run_end"), None)
    t0, t1 = _time(start), _time(end) if end else _time(recs[-1])
    calls = [r for r in recs if r.get("event") == "llm_call"]
    execs = [r for r in recs if r.get("event") == "execution"]
    tools = [r for r in recs if r.get("event") == "tool_result"]

    def code_count(fn: str) -> int:
        return sum(1 for r in execs if f"{fn}(" in str(r.get("code") or "")) + sum(
            1 for r in tools if r.get("name") == fn
        )

    prompt = str(start.get("prompt") or "")
    return {
        "file": str(path),
        "prompt_key": hashlib.sha1(prompt.encode()).hexdigest()[:8],
        "prompt_head": " ".join(prompt.split())[:60],
        "seconds": round((t1 - t0).total_seconds(), 1) if t0 and t1 else None,
        "llm_calls": len(calls),
        "llm_seconds": round(sum(float(r.get("seconds") or 0) for r in calls), 1),
        "exec_seconds": round(sum(float(r.get("seconds") or 0) for r in execs), 1),
        "executions": len(execs) + sum(1 for r in tools if r.get("name") == "execute_code"),
        "load_skill": code_count("load_skill"),
        "read_note": code_count("read_note"),
        "max_input_chars": max((int(r.get("input_chars") or 0) for r in calls), default=0),
        "output_tokens": sum(int(r.get("output_tokens") or 0) for r in calls),
        "error": (end or {}).get("error"),
        "finished": end is not None,
        "action_protocol": start.get("action_protocol"),
        "tool_selection": start.get("tool_selection"),
    }


def summarize_dirs(dirs: list[str]) -> dict[str, list[dict]]:
    out = {}
    for d in dirs:
        runs = [s for p in sorted(Path(d).rglob("*.jsonl")) if (s := summarize_trace(p))]
        out[Path(d).name or d] = runs
    return out


COLUMNS = [
    ("seconds", "s"),
    ("llm_calls", "calls"),
    ("llm_seconds", "LLM s"),
    ("exec_seconds", "exec s"),
    ("load_skill", "load_skill"),
    ("read_note", "read_note"),
    ("max_input_chars", "max input"),
]


def render(summary: dict[str, list[dict]], show_prompts: bool = False) -> str:
    labels = list(summary)
    lines = ["# Trace summary", "", "## Means per configuration", ""]
    lines += ["| configuration | runs | " + " | ".join(c[1] for c in COLUMNS) + " | errors |",
              "|---|---|" + "---|" * len(COLUMNS) + "---|"]
    for label in labels:
        runs = summary[label]
        cells = []
        for key, _ in COLUMNS:
            vals = [r[key] for r in runs if isinstance(r.get(key), int | float)]
            cells.append(str(round(mean(vals), 1)) if vals else "-")
        errors = sum(1 for r in runs if r.get("error") or not r.get("finished"))
        lines.append(f"| {label} | {len(runs)} | " + " | ".join(cells) + f" | {errors} |")

    keys: list[str] = []
    heads: dict[str, str] = {}
    for label in labels:
        for r in summary[label]:
            if r["prompt_key"] not in keys:
                keys.append(r["prompt_key"])
                heads[r["prompt_key"]] = r["prompt_head"]
    lines += ["", "## Per question (seconds / model calls / load_skill)", "",
              "| question | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for k in keys:
        name = f"{k} {heads[k]}" if show_prompts else k
        cells = []
        for label in labels:
            rs = [r for r in summary[label] if r["prompt_key"] == k]
            if not rs:
                cells.append("-")
            else:
                r = rs[-1]
                flag = " ERR" if (r.get("error") or not r.get("finished")) else ""
                cells.append(f"{r['seconds']} / {r['llm_calls']} / {r['load_skill']}{flag}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "Questions are identified by a hash of the prompt. The same question in several runs of one "
              "configuration shows its last run."]
    return "\n".join(lines) + "\n"


def run_traces(args) -> str:
    summary = summarize_dirs(args.dirs)
    text = render(summary, show_prompts=args.show_prompts)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        if args.json:
            Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=2, default=str))
    return text
