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
| `--loop-guard` | Step 3a loop guards: record tag-less replies (with the model's reasoning); shorten runaway ones and stop after consecutive runaway replies |
| `--logprobs` | Ask the server for per-token logprobs; rejected replies then record the raw generated tokens |
| `--max-output-tokens N` | Per-call output cap (provider default is usually 8,192) |
| `--no-tool-retriever` | Turn off A1's LLM-based resource retrieval. Match what you run in production. |
| `--category sql,tool` / `--tasks t04_sql_count,...` | Run a subset |
| `--max-llm-calls 40` | Per-task call budget; a task that exceeds it fails with `error: budget` |
| `--timeout 900` | Per-task wall-clock limit in seconds |
| `--jobs 4` | Tasks in parallel (each in its own process) |
| `--workdir DIR` | Keep per-task working directories and logs (`DIR/<task>.log`) |

Per-task results record: pass/fail and why, the answer, LLM calls, input/output tokens (when the provider reports usage), peak prompt size in characters, execute turns, malformed turns (responses A1 had to send back for missing tags), rejected replies with samples (with `--loop-guard`), calls that hit the output cap, and wall time.

## Running on your own endpoint, step by step

A checklist for the first run against a model you serve yourself (any OpenAI-compatible `/v1/chat/completions`). It needs no internet beyond the endpoint and the package index, and no data lake.

**1. Install** (Python 3.11 or newer; a few hundred MB):

```bash
git clone https://github.com/jhjeonkaist/sable && cd sable
python3 -m venv .venv && . .venv/bin/activate
pip install --no-cache-dir -e ".[kernel]" langgraph langchain-openai pandas tqdm pytest
# behind a package mirror: add --index-url <mirror> (and --trusted-host if needed)
pytest tests/test_sable_eval.py -q        # no key or network needed; checks the install
```

**2. Check the endpoint** and the exact model name it serves:

```bash
export MY_LLM_KEY=...                     # the key stays in the environment
curl -s -H "Authorization: Bearer $MY_LLM_KEY" https://gateway.example/v1/models
```

**3. One task first:**

```bash
python -m sable_eval run --llm <served-model-name> --base-url https://gateway.example/v1 --api-key-env MY_LLM_KEY \
  --tasks t01_primes --loop-guard --workdir runs/smoke --out results/smoke.json
```

If it fails with an HTTP 400 about message roles or alternation, or returns empty content, add `--chat-compat` to every run below. If the model is slow, raise `--timeout`.

**4. The core comparison** (9 tasks, both tool-selection modes, same settings):

```bash
CORE=t01_primes,t04_sql_count,t06_first_fail,t10_spec_tool,t11_alias_tool,t12_knowhow_clean,t13_knowhow_drift,t15_multihop,t17_wrong_table
COMMON="--llm <served-model-name> --base-url https://gateway.example/v1 --api-key-env MY_LLM_KEY --tasks $CORE --max-llm-calls 12 --timeout 1800 --loop-guard"
python -m sable_eval run $COMMON --tool-selection legacy --label legacy --workdir runs/legacy --out results/legacy.json
python -m sable_eval run $COMMON --tool-selection skills --label skills --workdir runs/skills --out results/skills.json
python -m sable_eval compare results/legacy.json results/skills.json
```

Add `--jobs 3` if the endpoint serves requests in parallel. Keep `--no-tool-retriever` off unless production runs without the retriever. With time to spare, run all 20 tasks (drop `--tasks`) and the kernel executor (`--executor kernel`).

**5. What to look at:**

- Pass count per mode and per category; for each failure, `error` (`budget`, timeout, exception) or the wrong `answer`.
- Malformed turns and `rejected_replies` per task. Most tasks should have none; one or more per task means the tag protocol is a problem for this model.
- Mean seconds, LLM calls and input tokens per task in each mode.
- Any HTTP errors in `runs/*/<task>.log`.

Fixtures and tasks are synthetic, so results and logs hold no real data; they do name the endpoint and the model.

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
