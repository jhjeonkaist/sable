# sable_eval

An offline evaluation harness for Biomni `A1` and anything that keeps its interface. It is Step 0 of the sable migration: measure first, then change one thing at a time.

- **23 tasks** over a deterministic fixture (a SQLite database plus two CSVs, generated from a fixed seed). No data lake, no network beyond the LLM endpoint.
- **Seven categories:** `basic`, `sql` (history questions), `tool` (custom tools registered through `add_tool`), `knowhow` (rules that exist only in a know-how document), `judgment` (know-how with a procedure that fits only one kind of question: running it blindly gives wrong answers), `multistep`, `robust` (wrong premises, missing data).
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
| `--action-protocol tools` | Step 3: native function calls (`execute_code`, `load_skill`, `finish`) instead of tags |
| `--knowhow-mode MODE` | Skills mode: know-how in the prompt (`prompt`, default), as reference notes (`reference`), or as skills (`skills`) |
| `--tool-choice required` | With the tools protocol: force a function call every turn |
| `--echo-reasoning` | Send the model's reasoning back with its earlier function-call turns (some reasoning-model servers need it) |
| `--observation-max-chars N` | Step 3: save outputs longer than N characters to a file and show a preview |
| `--compact-after-chars N` | Step 3: summarize older turns once the history passes N characters |
| `--delegate` | Step 3: offer `delegate(task)` (tools protocol) |
| `--traces` | Step 4: one JSONL trace per task in its work directory |
| `--max-output-tokens N` | Per-call output cap (provider default is usually 8,192) |
| `--no-tool-retriever` | Turn off A1's LLM-based resource retrieval. Match what you run in production. |
| `--category sql,tool` / `--tasks t04_sql_count,...` | Run a subset |
| `--max-llm-calls 40` | Per-task call budget; a task that exceeds it fails with `error: budget` |
| `--timeout 900` | Per-task wall-clock limit in seconds |
| `--jobs 4` | Tasks in parallel (each in its own process) |
| `--workdir DIR` | Keep per-task working directories and logs (`DIR/<task>.log`) |

Per-task results record: pass/fail and why, the answer, LLM calls, input/output tokens (when the provider reports usage), peak prompt size in characters, execute turns, malformed turns (responses A1 had to send back for missing tags), rejected replies with samples (with `--loop-guard`), calls that hit the output cap, function calls, compactions, and wall time.

## Running on your own endpoint, step by step

Short version with vLLM server flags and a checklist for your own agent: [docs/sable/QUICKSTART-VLLM.md](../docs/sable/QUICKSTART-VLLM.md).

A checklist for one session against a model you serve yourself (any OpenAI-compatible `/v1/chat/completions`). It needs no internet beyond the endpoint and the package index, and no data lake. The matrix below takes roughly two to four hours of unattended running, depending on the model's speed; everything after step 3 can run while you do other work.

**1. Install** (Python 3.11 or newer; a few hundred MB):

```bash
git clone https://github.com/jhjeonkaist/sable && cd sable
python3 -m venv .venv && . .venv/bin/activate
pip install --no-cache-dir -e ".[kernel]" langgraph langchain-openai pandas tqdm pytest
# behind a package mirror: add --index-url <mirror> (and --trusted-host if needed)
# behind a TLS-inspecting proxy: export SSL_CERT_FILE=<CA bundle> (and REQUESTS_CA_BUNDLE)
pytest tests/test_sable_eval.py -q        # no key or network needed; checks the install
```

**2. Probe the endpoint** (about a minute):

```bash
export MY_LLM_KEY=...                     # the key stays in the environment
python -m sable_eval probe --llm <served-model-name> --base-url https://gateway.example/v1 --api-key-env MY_LLM_KEY --out results/probe.json
```

It lists the served models (use the exact name), sends one plain request, and checks what the agent depends on: consecutive assistant messages, server-side stop sequences, function calls, a function-result round trip, reasoning text sent back, and `tool_choice=required`. The last lines say which flags to add to every run (`--chat-compat`, `--echo-reasoning`) and whether the tools protocol and `required` are usable.

**3. One task first** (a few minutes), with the flags from the probe:

```bash
COMMON="--llm <served-model-name> --base-url https://gateway.example/v1 --api-key-env MY_LLM_KEY --max-llm-calls 12 --timeout 1800 --loop-guard"
python -m sable_eval run $COMMON --tasks t01_primes --workdir runs/smoke --out results/smoke.json
python -m sable_eval run $COMMON --tasks t01_primes --action-protocol tools --workdir runs/smoke-tools --out results/smoke-tools.json
```

Both should pass. If a run fails with an HTTP error, read `runs/smoke*/t01_primes.log`.

**4. The matrix** (unattended; one report per configuration, then a summary):

```bash
CORE=t01_primes,t04_sql_count,t06_first_fail,t10_spec_tool,t11_alias_tool,t12_knowhow_clean,t13_knowhow_drift,t15_multihop,t17_wrong_table,t21_judgment_protocol_mean,t22_judgment_review,t23_judgment_instrument_mean
python -m sable_eval matrix $COMMON --tasks $CORE --jobs 3 --traces \
  --configs legacy,skills,skills-notes,legacy-tools,skills-tools,skills-tools-notes,skills-tools-full \
  --out-dir results/matrix --resume
```

- Drop `--tasks $CORE` to run all 23 tasks if time allows; add `skills-kernel` or `skills-tools-kernel` to check the kernel executor.
- Add `skills-tools-required` if the probe said `required` is supported, and `skills-khskills` to see the first Step 1 behaviour (know-how as skills).
- `--jobs 3` runs three tasks at a time; use 1 if the endpoint serves one request at a time.
- `--resume` skips configurations that already have a report, so you can stop and start again.

Presets (`sable_eval/matrix.py`):

| Preset | Configuration |
|---|---|
| `legacy` | upstream A1: all tools and know-how in the prompt, XML tags |
| `skills` | Step 1: tools as skills (`load_skill`), know-how in the prompt as upstream |
| `skills-notes`, `skills-tools-notes` | as above, know-how as reference notes read with `read_note` |
| `skills-khskills`, `skills-tools-khskills` | as above, know-how as skills (the first Step 1 behaviour) |
| `legacy-tools`, `skills-tools` | Step 3: native function calls instead of tags |
| `skills-tools-required` | as above, a function call forced every turn |
| `skills-tools-full` | as `skills-tools`, plus long outputs to files (8,000 chars), compaction (60,000 chars) and `delegate` |
| `skills-kernel`, `skills-tools-kernel` | Step 2: code runs in a separate kernel |

**5. What to look at** (`results/matrix/summary.md`):

- Pass count per configuration and per category; `judgment` shows whether know-how is applied with judgment or run as a script. Each failed cell gives the reason class (`budget`, `timeout`, an exception, or `wrong` for a wrong answer) and the LLM calls used.
- `malformed` and `rejected` per task: replies the agent had to send back. Near zero means the protocol suits the model.
- Mean seconds, calls and tokens per task.
- For a failure, `runs/.../<task>.log` and, with `--traces`, the JSONL trace under the task's work directory.

`summary.md` contains no endpoint, model or key, and the tasks are synthetic, so it can be shared as is. Reports and logs name the endpoint and model.

## Traces

`python -m sable_eval traces DIR1 DIR2 ...` summarizes Step 4 run traces, one directory per configuration: wall time, model calls and time, execution time, `load_skill` / `read_note` calls and the largest input, per configuration and per question (questions shown as hashes; `--show-prompts` to see their first words). Works on traces from `run --traces` and on traces from your own agent (`BIOMNI_TRACE_DIR`).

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
