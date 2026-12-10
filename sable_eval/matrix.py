"""Run several agent configurations over the same tasks in one command, then summarize.

    python -m sable_eval matrix --llm MODEL --base-url URL --api-key-env VAR \\
        --configs legacy,skills,legacy-tools,skills-tools --out-dir results/matrix

Each configuration is a normal `run` (one report per configuration in --out-dir). Reports that
already exist are skipped with --resume, so an interrupted session can continue. summary.md
holds pass counts and mean metrics per configuration and a task-by-configuration table. It names
no endpoint, model or key.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

# name -> run options (on top of the common options given to matrix)
PRESETS: dict[str, dict] = {
    "legacy": {"tool_selection": "legacy"},
    "skills": {"tool_selection": "skills"},
    "legacy-tools": {"tool_selection": "legacy", "action_protocol": "tools"},
    "skills-tools": {"tool_selection": "skills", "action_protocol": "tools"},
    "skills-tools-required": {"tool_selection": "skills", "action_protocol": "tools", "tool_choice": "required"},
    "skills-tools-notes": {"tool_selection": "skills", "action_protocol": "tools", "knowhow_mode": "reference"},
    "skills-tools-khskills": {"tool_selection": "skills", "action_protocol": "tools", "knowhow_mode": "skills"},
    "skills-notes": {"tool_selection": "skills", "knowhow_mode": "reference"},
    "skills-khskills": {"tool_selection": "skills", "knowhow_mode": "skills"},
    "skills-tools-full": {
        "tool_selection": "skills",
        "action_protocol": "tools",
        "observation_max_chars": 8000,
        "compact_after_chars": 60000,
        "delegate": True,
    },
    "skills-kernel": {"tool_selection": "skills", "executor": "kernel"},
    "skills-tools-kernel": {"tool_selection": "skills", "action_protocol": "tools", "executor": "kernel"},
}
DEFAULT_CONFIGS = "legacy,skills,legacy-tools,skills-tools"

SUMMARY_METRICS = [
    ("mean_seconds", "s/task"),
    ("mean_llm_calls", "calls"),
    ("mean_input_tokens", "in tok"),
    ("mean_output_tokens", "out tok"),
    ("mean_malformed_turns", "malformed"),
    ("mean_rejected_replies", "rejected"),
]


def configs_from(spec: str) -> list[str]:
    names = [c.strip() for c in spec.split(",") if c.strip()]
    unknown = [n for n in names if n not in PRESETS]
    if unknown:
        raise SystemExit(f"unknown config(s): {', '.join(unknown)}. Known: {', '.join(PRESETS)}")
    return names


def run_matrix(args, cmd_run) -> Path:
    names = configs_from(args.configs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for i, name in enumerate(names, 1):
        out = out_dir / f"{name}.json"
        if args.resume and out.exists():
            print(f"[{i}/{len(names)}] {name}: report exists, skipped")
            continue
        print(f"\n[{i}/{len(names)}] {name} ({time.strftime('%H:%M:%S')})", flush=True)
        run_args = argparse.Namespace(**vars(args))
        for key, value in PRESETS[name].items():
            setattr(run_args, key, value)
        run_args.out = str(out)
        run_args.label = name
        run_args.workdir = str(Path(args.workdir_root or (out_dir / "work")) / name)
        try:
            cmd_run(run_args)
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001 - keep going with the next configuration
            print(f"{name}: run failed: {type(e).__name__}: {e}")
    path = write_summary(out_dir, names)
    print(f"\nAll configurations done in {(time.time() - t_start) / 60:.1f} min. Summary: {path}")
    return path


def write_summary(out_dir: Path, names: list[str]) -> Path:
    reports = {}
    for n in names:
        p = out_dir / f"{n}.json"
        if p.exists():
            reports[n] = json.loads(p.read_text())
    lines = ["# sable_eval matrix", ""]
    if not reports:
        lines.append("No reports.")
    else:
        cols = list(reports)
        lines += ["| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        overall = {n: r["summary"]["overall"] for n, r in reports.items()}
        lines.append("| passed | " + " | ".join(f"{o['passed']}/{o['n']}" for o in overall.values()) + " |")
        cats = sorted({c for r in reports.values() for c in r["summary"]["by_category"]})
        for c in cats:
            cells = []
            for r in reports.values():
                d = r["summary"]["by_category"].get(c)
                cells.append(f"{d['passed']}/{d['n']}" if d else "-")
            lines.append(f"| {c} | " + " | ".join(cells) + " |")
        for key, label in SUMMARY_METRICS:
            lines.append(f"| {label} | " + " | ".join(str(o.get(key)) for o in overall.values()) + " |")
        tool_calls = []
        for r in reports.values():
            vals = [x.get("tool_calls") for x in r["results"] if isinstance(x.get("tool_calls"), int)]
            tool_calls.append(str(round(sum(vals) / len(vals), 2)) if vals else "-")
        lines.append("| tool calls | " + " | ".join(tool_calls) + " |")

        lines += ["", "## Per task", "", "| task | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        tasks = sorted({x["task"] for r in reports.values() for x in r["results"]})
        for t in tasks:
            cells = []
            for r in reports.values():
                x = next((y for y in r["results"] if y["task"] == t), None)
                if x is None:
                    cells.append("-")
                elif x["passed"]:
                    cells.append(f"pass ({x.get('llm_calls', '?')})")
                else:
                    why = (x.get("error") or "wrong").split(":")[0][:20]
                    cells.append(f"FAIL {why} ({x.get('llm_calls', '?')})")
            lines.append(f"| {t} | " + " | ".join(cells) + " |")
        lines += ["", "Cells: pass/FAIL with the reason class and LLM calls in brackets. Numbers are means per task."]
    path = out_dir / "summary.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return path
