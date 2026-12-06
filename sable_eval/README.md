# sable_eval

An offline evaluation harness for Biomni `A1` and anything that keeps its interface. It is Step 0 of the sable migration: measure first, then change one thing at a time.

- **20 tasks** over a deterministic fixture (a SQLite database plus two CSVs, generated from a fixed seed). No data lake, no network beyond the LLM endpoint.
- **Six categories:** `basic`, `sql` (history questions), `tool` (custom tools registered through `add_tool`), `knowhow` (rules that exist only in a know-how document), `multistep`, `robust` (wrong premises, missing data).
- **Ground truth is computed** from the fixture, so answers can't drift from the data. A test drives every task with an oracle to prove each one is solvable.
- **One process per task.** A1's REPL namespace is module-global; separate processes stop it leaking between tasks and let a timeout actually kill a task.
- **Any OpenAI-compatible endpoint** (vLLM, SGLang, llama.cpp `llama-server`, a gateway in front of GLM or Kimi), or any provider Biomni supports.

## Install

```bash
pip install -e ".[kernel]" langgraph langchain-openai langchain-anthropic pandas tqdm pytest
```

The agent's REPL needs `pandas` (and `numpy`, which comes with it) to solve most tasks.

## Run

```bash
export MY_LLM_KEY=...            # never pass the key itself on the command line
python -m sable_eval run \
  --llm glm-x --base-url https://gateway.example/v1 --api-key-env MY_LLM_KEY \
  --label baseline --out results/baseline.json
```

Useful options:

| Option | Meaning |
|---|---|
| `--agent mypkg.agent:MyAgent` | Evaluate an `A1` subclass (or any factory with A1's constructor arguments) |
| `--agent-kwargs '{"timeout_seconds": 300}'` | Extra constructor arguments |
| `--tool-selection skills` | Run A1 in skills mode (Step 1); same as `--agent-kwargs '{"tool_selection": "skills"}'` |
| `--executor kernel` | Run code in an isolated kernel (Step 2) |
| `--chat-compat` | Strict chat servers (llama.cpp `llama-server`): observations as user messages, client-side stops |
| `--loop-guard` | Step 3a loop guards: shorten and record tag-less replies, stop after consecutive ones |
| `--max-output-tokens N` | Per-call output cap (provider default is usually 8,192) |
| `--no-tool-retriever` | Turn off A1's LLM-based resource retrieval. Match what you run in production. |
| `--category sql,tool` / `--tasks t04_sql_count,...` | Run a subset |
| `--max-llm-calls 40` | Per-task call budget; a task that exceeds it fails with `error: budget` |
| `--timeout 900` | Per-task wall-clock limit in seconds |
| `--jobs 4` | Tasks in parallel (each in its own process) |
| `--workdir DIR` | Keep per-task working directories and logs (`DIR/<task>.log`) |

Per-task results record: pass/fail and why, the answer, LLM calls, input/output tokens (when the provider reports usage), peak prompt size in characters, execute turns, malformed turns (responses A1 had to send back for missing tags), rejected replies with samples (with `--loop-guard`), calls that hit the output cap, and wall time.

## Compare

```bash
python -m sable_eval compare results/baseline.json results/step1-skills.json
python -m sable_eval compare results/baseline.json results/step1-skills.json --fail-on-regression
```

Prints pass counts per category, mean metrics, and every task whose outcome changed.

## Your own task set

The harness does not depend on its built-in tasks. Point it at any list of `Task` objects:

```bash
python -m sable_eval list --tasks-module mypkg.regression:TASKS
python -m sable_eval run  --tasks-module mypkg.regression:TASKS --agent mypkg.agent:MyAgent ... --out results/mine.json
```

```python
# mypkg/regression.py
from sable_eval.tasks import Task
from sable_eval.checks import Contains, Number

def setup(workdir):
    # Prepare inputs for the task in workdir; return values used in the prompt.
    return {"workdir": str(workdir)}

TASKS = [
    Task(
        id="r001",
        category="history",
        prompt="... a real past question ...",
        truth=lambda con, paths: Contains(["expected-id"]),  # con is unused when setup provides no db
        setup=setup,
        tools=[(my_tool_function, my_tool_schema)],          # optional: (function, Biomni tool schema)
        know_how=[{"doc_id": "...", "name": "...", "description": "...", "content": "..."}],
    ),
]
```

If `setup` returns a `db` path, `truth` receives an open connection to it; otherwise build the check from known answers. Good regression tasks come from real past questions whose correct answer someone has confirmed.

## Tests

```bash
pytest tests/test_sable_eval.py
```

They use a scripted fake LLM and need no API key.
