"""Tests for the sable_eval harness itself.

They use a scripted fake LLM, so they need no API key or network. The
end-to-end test drives the real A1 loop, REPL and add_tool path.
"""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from sable_eval import fixtures as F
from sable_eval.checks import Contains, Number, Sequence, extract_solution
from sable_eval.tasks import TASKS, TASKS_BY_ID

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    paths = F.build(tmp_path_factory.mktemp("fx"))
    con = sqlite3.connect(paths["db"])
    yield con, paths
    con.close()


def test_fixtures_are_deterministic(tmp_path):
    a = F.build(tmp_path / "a")
    b = F.build(tmp_path / "b")
    assert Path(a["runs_csv"]).read_text() == Path(b["runs_csv"]).read_text()
    assert Path(a["measurements_csv"]).read_text() == Path(b["measurements_csv"]).read_text()


def test_every_task_has_a_ground_truth(db):
    con, paths = db
    for t in TASKS:
        assert callable(t.truth(con, paths)), t.id
        assert "{" not in t.render(paths), t.id


def test_checks():
    assert extract_solution("x <solution> 42 </solution>") == "42"
    assert Number(42)("The answer is 42.", Path("."))[0]
    assert not Number(42)("R-0042", Path("."))[0]
    assert Number(0.5, tol=0.01)("about 0.505", Path("."))[0]
    assert Contains(["I-3"])("instrument I-3", Path("."))[0]
    assert not Contains(["I-3"])("instrument I-30", Path("."))[0]
    assert Sequence(["I-1", "I-2"])("I-1, I-2, I-5", Path("."))[0]


def _value(task_id, db):
    con, paths = db
    check = TASKS_BY_ID[task_id].truth(con, paths)
    return check.value if hasattr(check, "value") else check.tokens[0]


def test_end_to_end_with_fake_llm(tmp_path, db):
    script = {
        # Correct, computed inside the agent's REPL.
        "t04_sql_count": [
            "<execute>import sqlite3\ncon = sqlite3.connect('lab.db')\n"
            "print(con.execute(\"select count(*) from runs where protocol='P-B'\").fetchone()[0])</execute>",
            f"<solution>{_value('t04_sql_count', db)}</solution>",
        ],
        # Uses the custom tool injected by add_tool.
        "t11_alias_tool": [
            "<execute>print(resolve_alias('K9'))</execute>",
            f"<solution>{_value('t11_alias_tool', db)}</solution>",
        ],
        # Knowledge task answered correctly without code.
        "t12_knowhow_clean": [f"<solution>{_value('t12_knowhow_clean', db)}</solution>"],
        # Deliberately wrong.
        "t01_primes": ["<solution>1</solution>"],
    }
    script_path = tmp_path / "script.json"
    script_path.write_text(json.dumps(script))
    out = tmp_path / "report.json"
    cmd = [
        sys.executable, "-m", "sable_eval", "run",
        "--llm", "fake", "--source", "Custom", "--base-url", "http://127.0.0.1:9/v1",
        "--no-tool-retriever", "--tasks", ",".join(script), "--jobs", "2",
        "--workdir", str(tmp_path / "w"), "--out", str(out),
    ]
    env = {**__import__("os").environ, "SABLE_EVAL_FAKE": str(script_path), "BIOMNI_CUSTOM_API_KEY": "x"}
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(out.read_text())
    by_id = {r["task"]: r for r in report["results"]}
    assert by_id["t04_sql_count"]["passed"], by_id["t04_sql_count"]
    assert by_id["t11_alias_tool"]["passed"], by_id["t11_alias_tool"]
    assert by_id["t12_knowhow_clean"]["passed"], by_id["t12_knowhow_clean"]
    assert not by_id["t01_primes"]["passed"]
    assert by_id["t04_sql_count"]["execute_turns"] == 1
    assert by_id["t04_sql_count"]["llm_calls"] == 2
    assert report["summary"]["overall"]["passed"] == 3


def test_custom_know_how_reaches_system_prompt(tmp_path):
    from biomni.agent import A1

    from sable_eval.tasks import KH_QUALITY

    agent = A1(path=str(tmp_path), llm="fake", source="Custom", base_url="http://127.0.0.1:9/v1",
               api_key="x", use_tool_retriever=False, expected_data_lake_files=[])
    agent.know_how_loader.add_custom_document(**KH_QUALITY)
    agent.configure()
    assert "sensor dropouts" in agent.system_prompt


def _oracle_script(db):
    """Correct responses for every task, built from the ground truth."""
    from sable_eval.checks import AllOf, CsvFile, Regex

    con, paths = db
    script = {}
    for t in TASKS:
        check = t.truth(con, paths)
        steps, parts = [], []
        for c in (check.checks if isinstance(check, AllOf) else [check]):
            if isinstance(c, CsvFile):
                rows = "\n".join(f"{k},{v['n_steps']},{v['fail_rate']}" for k, v in sorted(c.expected.items()))
                steps.append(f"<execute>open('{c.name}','w').write('instrument,n_steps,fail_rate\\n{rows}\\n')</execute>"
                             .replace("\n", "\\n").replace("<execute>open", "<execute>open"))
            elif isinstance(c, Number):
                parts.append(repr(c.value))
            elif isinstance(c, Contains):
                parts += c.tokens
            elif isinstance(c, Sequence):
                parts.append(", ".join(c.items))
            elif isinstance(c, Regex):
                parts.append("There is no 'ph' metric in the measurements table.")
        script[t.id] = steps + [f"<solution>{' ; '.join(parts)}</solution>"]
    return script


def _run_cli(tmp_path, script, *extra):
    script_path = tmp_path / "script.json"
    script_path.write_text(json.dumps(script))
    out = tmp_path / "report.json"
    cmd = [sys.executable, "-m", "sable_eval", "run", "--llm", "fake", "--source", "Custom",
           "--base-url", "http://127.0.0.1:9/v1", "--no-tool-retriever", "--tasks", ",".join(script),
           "--jobs", "4", "--workdir", str(tmp_path / "w"), "--out", str(out), *extra]
    env = {**__import__("os").environ, "SABLE_EVAL_FAKE": str(script_path), "BIOMNI_CUSTOM_API_KEY": "x"}
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(out.read_text())


def test_every_task_is_solvable(tmp_path, db):
    report = _run_cli(tmp_path, _oracle_script(db))
    failed = {r["task"]: r.get("error") or r.get("detail") for r in report["results"] if not r["passed"]}
    assert not failed, failed


def test_llm_call_budget_stops_runaway(tmp_path):
    script = {"t01_primes": ["<execute>print(1)</execute>"] * 10 + ["<solution>76127</solution>"]}
    report = _run_cli(tmp_path, script, "--max-llm-calls", "3")
    r = report["results"][0]
    assert not r["passed"] and r["error"].startswith("budget"), r


def test_budget_failure_keeps_rejected_reply_stats(tmp_path):
    script = {"t01_primes": ["", "", "", "", "<solution>76127</solution>"]}
    report = _run_cli(tmp_path, script, "--max-llm-calls", "3", "--loop-guard")
    r = report["results"][0]
    assert r["error"].startswith("budget"), r
    assert r["rejected_replies"] == 3 and r["rejected_empty"] == 3, r


def test_every_task_is_solvable_with_kernel_executor(tmp_path, db):
    report = _run_cli(tmp_path, _oracle_script(db), "--executor", "kernel")
    failed = {r["task"]: r.get("error") or r.get("detail") for r in report["results"] if not r["passed"]}
    assert not failed, failed


def test_kernel_executor_custom_tool(tmp_path, db):
    script = {"t11_alias_tool": ["<execute>print(resolve_alias('K9'))</execute>",
                                 f"<solution>{_value('t11_alias_tool', db)}</solution>"]}
    report = _run_cli(tmp_path, script, "--executor", "kernel")
    r = report["results"][0]
    assert r["passed"], r


def test_every_task_is_solvable_with_tools_protocol_fallback(tmp_path, db):
    # Scripted replies use tags; the tools protocol accepts them as a fallback.
    report = _run_cli(tmp_path, _oracle_script(db), "--action-protocol", "tools", "--traces")
    failed = {r["task"]: r.get("error") or r.get("detail") for r in report["results"] if not r["passed"]}
    assert not failed, failed
    assert all(r.get("trace") for r in report["results"])


def test_matrix_runs_presets_and_writes_summary(tmp_path, db):
    script = {k: v for k, v in _oracle_script(db).items() if k in ("t01_primes", "t04_sql_count", "t12_knowhow_clean")}
    script_path = tmp_path / "script.json"
    script_path.write_text(json.dumps(script))
    out_dir = tmp_path / "m"
    cmd = [sys.executable, "-m", "sable_eval", "matrix", "--llm", "fake", "--source", "Custom",
           "--base-url", "http://127.0.0.1:9/v1", "--no-tool-retriever", "--tasks", ",".join(script),
           "--jobs", "3", "--configs", "legacy,skills-tools-full", "--out-dir", str(out_dir)]
    env = {**__import__("os").environ, "SABLE_EVAL_FAKE": str(script_path), "BIOMNI_CUSTOM_API_KEY": "x"}
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = (out_dir / "summary.md").read_text()
    assert "| passed | 3/3 | 3/3 |" in summary, summary
    full = json.loads((out_dir / "skills-tools-full.json").read_text())
    assert full["meta"]["agent_kwargs"]["action_protocol"] == "tools" and full["meta"]["agent_kwargs"]["delegate"] is True
    # --resume skips existing reports
    proc = subprocess.run(cmd + ["--resume"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0 and proc.stdout.count("skipped") == 2, proc.stdout + proc.stderr


def test_judgment_tasks_with_each_knowhow_mode(tmp_path, db):
    script = {k: v for k, v in _oracle_script(db).items() if k.startswith("t2") and "judgment" in k}
    assert len(script) == 3
    for mode in ("prompt", "reference", "skills"):
        (tmp_path / mode).mkdir()
        report = _run_cli(tmp_path / mode, script, "--tool-selection", "skills", "--knowhow-mode", mode)
        assert report["meta"]["agent_kwargs"]["knowhow_mode"] == mode
        assert all(r["passed"] for r in report["results"]), report["results"]


def test_judgment_tasks_reject_blindly_followed_procedure(db):
    con, paths = db
    # what an agent that runs the review procedure for every yield question would answer
    blind = {"t21_judgment_protocol_mean": "0.837", "t23_judgment_instrument_mean": "0.800", "t22_judgment_review": "I-1 0.765"}
    for tid, answer in blind.items():
        ok, _ = TASKS_BY_ID[tid].truth(con, paths)(answer, Path("."))
        assert not ok, tid
