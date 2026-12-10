"""sable_eval command line.

    python -m sable_eval list
    python -m sable_eval run --llm MODEL --base-url URL --api-key-env VAR --out results/run.json
    python -m sable_eval compare results/a.json results/b.json
    python -m sable_eval probe --llm MODEL --base-url URL --api-key-env VAR
    python -m sable_eval traces runs/row1 runs/row2
    python -m sable_eval matrix --llm MODEL --base-url URL --api-key-env VAR --out-dir results/matrix
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path



def _tasks(args):
    from sable_eval.worker import _load

    return _load(getattr(args, "tasks_module", None) or "sable_eval.tasks:TASKS")

METRICS = ["llm_calls", "input_tokens", "output_tokens", "peak_input_chars", "execute_turns", "malformed_turns", "rejected_replies", "capped_calls", "tool_calls", "compactions", "seconds"]


def _select(args):
    tasks = _tasks(args)
    if args.tasks:
        wanted = set(args.tasks.split(","))
        tasks = [t for t in tasks if t.id in wanted]
    if args.category:
        cats = set(args.category.split(","))
        tasks = [t for t in tasks if t.category in cats]
    return tasks


def _run_one(task, cfg_path, tmp, timeout):
    out = Path(tmp) / f"{task.id}.json"
    log = Path(tmp) / f"{task.id}.log"
    cmd = [sys.executable, "-m", "sable_eval.worker", "--task", task.id, "--config", str(cfg_path), "--out", str(out)]
    t0 = time.time()
    try:
        with open(log, "w") as lf:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return {"task": task.id, "category": task.category, "passed": False, "error": f"timeout after {timeout}s",
                "seconds": round(time.time() - t0, 2), "log": str(log)}
    if not out.exists():
        tail = log.read_text()[-2000:] if log.exists() else ""
        return {"task": task.id, "category": task.category, "passed": False, "error": "worker crashed",
                "log_tail": tail, "log": str(log)}
    res = json.loads(out.read_text())
    res["log"] = str(log)
    return res


def summarize(results: list[dict]) -> dict:
    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
    def agg(rs):
        d = {"n": len(rs), "passed": sum(r["passed"] for r in rs)}
        d["pass_rate"] = round(d["passed"] / d["n"], 3) if rs else 0.0
        for m in METRICS:
            vals = [r.get(m) for r in rs if isinstance(r.get(m), (int, float))]
            d[f"mean_{m}"] = round(sum(vals) / len(vals), 2) if vals else None
        return d
    return {"overall": agg(results), "by_category": {c: agg(rs) for c, rs in sorted(by_cat.items())}}


def cmd_list(args):
    for t in _tasks(args):
        extra = []
        if t.tools:
            extra.append("tools=" + ",".join(t.tools))
        if t.know_how:
            extra.append("know_how")
        print(f"{t.id:22} {t.category:10} {' '.join(extra)}")


def cmd_run(args):
    tasks = _select(args)
    if not tasks:
        sys.exit("no tasks selected")
    cfg = {
        "agent": args.agent,
        "agent_kwargs": {**({"tool_selection": args.tool_selection} if args.tool_selection else {}),
                         **({"executor": args.executor} if args.executor else {}),
                         **({"chat_compat": True} if args.chat_compat else {}),
                         **({"loop_guard": True} if args.loop_guard else {}),
                         **({"max_output_tokens": args.max_output_tokens} if args.max_output_tokens else {}),
                         **({"knowhow_mode": args.knowhow_mode} if getattr(args, "knowhow_mode", None) else {}),
                         **({"action_protocol": args.action_protocol} if args.action_protocol else {}),
                         **({"tool_choice": args.tool_choice} if args.tool_choice else {}),
                         **({"observation_max_chars": args.observation_max_chars} if args.observation_max_chars else {}),
                         **({"compact_after_chars": args.compact_after_chars} if args.compact_after_chars else {}),
                         **({"delegate": True} if args.delegate else {}),
                         **({"echo_reasoning": True} if getattr(args, "echo_reasoning", False) else {}),
                         **(json.loads(args.agent_kwargs) if args.agent_kwargs else {})},
        "llm": args.llm,
        "source": args.source or ("Custom" if args.base_url else None),
        "base_url": args.base_url,
        "api_key_env": args.api_key_env,
        "use_tool_retriever": not args.no_tool_retriever,
        "max_llm_calls": args.max_llm_calls,
        "tasks_module": args.tasks_module,
        "logprobs": args.logprobs,
        "traces": args.traces,
    }
    tmp = Path(args.workdir or tempfile.mkdtemp(prefix="sable_eval_"))
    tmp.mkdir(parents=True, exist_ok=True)
    cfg["workdir_root"] = str(tmp / "work")
    cfg_path = tmp / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))

    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(_run_one, t, cfg_path, tmp, args.timeout): t for t in tasks}
        for f in futs:
            r = f.result()
            results.append(r)
            mark = "PASS" if r["passed"] else "FAIL"
            why = r.get("error") or ("" if r["passed"] else r.get("detail", ""))
            print(f"{mark} {r['task']:22} calls={r.get('llm_calls', '-')!s:>3} t={r.get('seconds', '-')}s {why}", flush=True)

    results.sort(key=lambda r: r["task"])
    report = {
        "meta": {**{k: v for k, v in cfg.items() if k != "workdir_root"}, "tasks": [t.id for t in tasks],
                 "started": time.strftime("%Y-%m-%d %H:%M:%S"), "label": args.label},
        "summary": summarize(results),
        "results": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    s = report["summary"]["overall"]
    print(f"\n{s['passed']}/{s['n']} passed ({s['pass_rate']:.0%}). Report: {args.out}")


def cmd_compare(args):
    a, b = (json.loads(Path(p).read_text()) for p in (args.a, args.b))
    la, lb = a["meta"].get("label") or Path(args.a).stem, b["meta"].get("label") or Path(args.b).stem
    print(f"{'':16}{la:>18}{lb:>18}")
    rows = [("overall", a["summary"]["overall"], b["summary"]["overall"])]
    cats = sorted(set(a["summary"]["by_category"]) | set(b["summary"]["by_category"]))
    rows += [(c, a["summary"]["by_category"].get(c, {}), b["summary"]["by_category"].get(c, {})) for c in cats]
    for name, sa, sb in rows:
        print(f"{name:16}{str(sa.get('passed'))+'/'+str(sa.get('n')):>18}{str(sb.get('passed'))+'/'+str(sb.get('n')):>18}")
    print()
    for m in METRICS:
        k = f"mean_{m}"
        print(f"{k:24}{str(a['summary']['overall'].get(k)):>10}{str(b['summary']['overall'].get(k)):>18}")
    ra = {r["task"]: r for r in a["results"]}
    rb = {r["task"]: r for r in b["results"]}
    changed = [t for t in sorted(set(ra) & set(rb)) if ra[t]["passed"] != rb[t]["passed"]]
    if changed:
        print("\nchanged:")
        for t in changed:
            print(f"  {t:22} {'PASS' if ra[t]['passed'] else 'FAIL'} -> {'PASS' if rb[t]['passed'] else 'FAIL'}")
    if args.fail_on_regression and any(ra[t]["passed"] and not rb[t]["passed"] for t in changed):
        sys.exit(1)


def _add_run_args(r):
    """Options shared by run and matrix."""
    r.add_argument("--agent", default="biomni.agent:A1", help="module:Class or module:factory (e.g. mypkg.agent:MyAgent)")
    r.add_argument("--agent-kwargs", help="extra constructor kwargs as JSON")
    r.add_argument("--llm", help="model name")
    r.add_argument("--base-url", help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    r.add_argument("--api-key-env", help="name of the environment variable that holds the API key")
    r.add_argument("--source", help="Biomni source (Custom, OpenAI, Anthropic, ...); Custom if --base-url is given")
    r.add_argument("--tool-selection", choices=["legacy", "skills"], help="A1 tool selection mode (default: agent default)")
    r.add_argument("--executor", choices=["inprocess", "kernel"], help="A1 code executor (default: agent default)")
    r.add_argument("--chat-compat", action="store_true", help="strict chat-API mode for llama-server and similar (observations as user messages, client-side stops)")
    r.add_argument("--loop-guard", action="store_true", help="shorten and record replies without a valid tag; stop after consecutive ones")
    r.add_argument("--max-output-tokens", type=int, help="per-call output cap (default: provider default, usually 8192)")
    r.add_argument("--logprobs", action="store_true",
                   help="ask an OpenAI-compatible server for per-token logprobs; rejected replies then record the raw "
                        "generated tokens, including any the server leaves out of content and reasoning")
    r.add_argument("--knowhow-mode", choices=["prompt", "reference", "skills"],
                   help="skills mode: know-how in the prompt (default), as reference notes (read_note), or as skills")
    r.add_argument("--action-protocol", choices=["xml", "tools"], help="Step 3: XML tags (default) or native function calls")
    r.add_argument("--tool-choice", choices=["auto", "required"], help="with --action-protocol tools: force a function call each turn")
    r.add_argument("--observation-max-chars", type=int, help="Step 3: save outputs longer than this to a file, show a preview")
    r.add_argument("--compact-after-chars", type=int, help="Step 3: summarize older turns past this history size")
    r.add_argument("--delegate", action="store_true", help="Step 3: offer delegate(task) (tools protocol only)")
    r.add_argument("--echo-reasoning", action="store_true", help="send reasoning text back with earlier function-call turns (some reasoning-model servers need it)")
    r.add_argument("--traces", action="store_true", help="Step 4: write a JSONL trace per task under the work dir")
    r.add_argument("--no-tool-retriever", action="store_true", help="disable A1's LLM-based resource retrieval")
    r.add_argument("--tasks-module", help="module:LIST of Task objects (default sable_eval.tasks:TASKS)")
    r.add_argument("--tasks", help="comma-separated task ids")
    r.add_argument("--category", help="comma-separated categories")
    r.add_argument("--timeout", type=int, default=900, help="seconds per task")
    r.add_argument("--max-llm-calls", type=int, default=40, help="per-task LLM call budget (0 = unlimited)")
    r.add_argument("--jobs", type=int, default=1)


def cmd_matrix(args):
    from sable_eval.matrix import DEFAULT_CONFIGS, run_matrix

    args.configs = args.configs or DEFAULT_CONFIGS
    run_matrix(args, cmd_run)


def cmd_probe(args):
    from sable_eval.probe import run_probe

    run_probe(args)


def cmd_traces(args):
    from sable_eval.traces import run_traces

    run_traces(args)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sable_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--tasks-module", help="module:LIST of Task objects (default sable_eval.tasks:TASKS)")
    ls.set_defaults(fn=cmd_list)

    r = sub.add_parser("run")
    _add_run_args(r)
    r.add_argument("--workdir", help="where to keep per-task work dirs and logs")
    r.add_argument("--label", help="short name for this run in compare output")
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_run)

    m = sub.add_parser("matrix", help="run several configurations (presets) over the same tasks, then summarize")
    _add_run_args(m)
    m.add_argument("--configs", default=None, help="comma-separated presets (default: %s); see sable_eval/matrix.py" % "legacy,skills,legacy-tools,skills-tools")
    m.add_argument("--out-dir", required=True, help="one report per configuration plus summary.md")
    m.add_argument("--workdir-root", help="work dirs and logs (default: <out-dir>/work)")
    m.add_argument("--resume", action="store_true", help="skip configurations whose report already exists")
    m.set_defaults(fn=cmd_matrix)

    tr = sub.add_parser("traces", help="summarize run traces (trace_dir) per configuration: time, calls, load_skill")
    tr.add_argument("dirs", nargs="+", help="one trace directory per configuration (searched recursively)")
    tr.add_argument("--out", help="write the summary as markdown")
    tr.add_argument("--json", action="store_true", help="with --out: also write per-run numbers as JSON")
    tr.add_argument("--show-prompts", action="store_true", help="show the first words of each prompt (keep the output private)")
    tr.set_defaults(fn=cmd_traces)

    pr = sub.add_parser("probe", help="check what an OpenAI-compatible endpoint supports")
    pr.add_argument("--llm", required=True, help="model name as the endpoint serves it")
    pr.add_argument("--base-url", required=True)
    pr.add_argument("--api-key-env", help="name of the environment variable that holds the API key")
    pr.add_argument("--max-tokens", type=int, default=2048, help="per request; reasoning models need room to think")
    pr.add_argument("--timeout", type=int, default=180, help="seconds per request")
    pr.add_argument("--out", help="write the findings as JSON")
    pr.set_defaults(fn=cmd_probe)

    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--fail-on-regression", action="store_true")
    c.set_defaults(fn=cmd_compare)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
