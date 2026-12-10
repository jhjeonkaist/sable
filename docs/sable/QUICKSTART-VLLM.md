# Quickstart: trying sable on a vLLM endpoint

For one session with a model served by vLLM (or any OpenAI-compatible `/v1/chat/completions` endpoint) and, optionally, an existing `A1` subclass of your own. Two tracks run in parallel:

1. **The eval matrix** (sable's synthetic tasks): about 5 minutes of setup, then 2 to 4 hours unattended. It shows how the model behaves with each configuration, independent of your own agent.
2. **Your own agent**, while the matrix runs: the same few real questions under each option, turned on one at a time.

## 0. Server side (vLLM)

The agent works with plain chat completions. For the tools action protocol (Step 3) the server must also return function calls:

| Feature | vLLM flags |
|---|---|
| Function calls (`--action-protocol tools`) | `--enable-auto-tool-choice --tool-call-parser <parser for the model family>` |
| Reasoning text in `reasoning_content` | `--reasoning-parser <parser for the model family>` |
| Model name the agent uses | `--served-model-name <name>` (else the model path) |

`tool_choice="required"` works on recent vLLM versions. If you cannot change the server, the probe below tells you what it supports and the matrix can skip the rest.

## 1. Install

```bash
git clone https://github.com/jhjeonkaist/sable && cd sable
python3 -m venv .venv && . .venv/bin/activate
pip install --no-cache-dir -e ".[kernel]" langgraph langchain-openai pandas tqdm pytest
# package mirror: add --index-url <mirror> (and --trusted-host if needed)
# TLS-inspecting proxy: export SSL_CERT_FILE=<CA bundle> (and REQUESTS_CA_BUNDLE)
pytest tests/test_sable_eval.py -q        # no key or network needed
```

## 2. Probe the endpoint (1 minute)

```bash
export MY_LLM_KEY=...                     # keys stay in the environment, never on the command line
URL=http://vllm-host:8000/v1              # your endpoint
M=<served-model-name>
python -m sable_eval probe --llm $M --base-url $URL --api-key-env MY_LLM_KEY --out results/probe.json
```

The last lines say which flags every run needs (`--chat-compat`, `--echo-reasoning`), whether the tools protocol works, and whether `--tool-choice required` works.

## 3. One task, then the matrix in the background

```bash
FLAGS=""                                  # what the probe recommended, e.g. "--echo-reasoning"
COMMON="--llm $M --base-url $URL --api-key-env MY_LLM_KEY --max-llm-calls 12 --timeout 1800 --loop-guard $FLAGS"

# a few minutes; should pass
python -m sable_eval run $COMMON --tasks t01_primes --action-protocol tools --workdir runs/smoke --out results/smoke.json

CORE=t01_primes,t04_sql_count,t06_first_fail,t10_spec_tool,t11_alias_tool,t12_knowhow_clean,t13_knowhow_drift,t15_multihop,t17_wrong_table,t21_judgment_protocol_mean,t22_judgment_review,t23_judgment_instrument_mean
nohup python -m sable_eval matrix $COMMON --tasks $CORE --jobs 3 --traces \
  --configs legacy,skills,skills-notes,legacy-tools,skills-tools,skills-tools-notes,skills-tools-full \
  --out-dir results/matrix --resume > matrix.log 2>&1 &
tail -f matrix.log
```

- Add `skills-tools-required` if the probe said `required` is supported.
- `--jobs 3` sends three tasks at a time; use 1 if the server is shared or slow.
- If the session is interrupted, run the same command again: `--resume` skips finished configurations.
- For a second model, run again with another `--out-dir`.
- When it ends, `results/matrix/summary.md` has pass counts and per-task results. It names no endpoint, model or key, so it can be shared as is. Presets and what to look for: [sable_eval/README.md](../../sable_eval/README.md#running-on-your-own-endpoint-step-by-step).

## 4. Meanwhile: your own A1 subclass

Point your agent's Biomni dependency at sable (for example `pip install -e /path/to/sable` in its environment, on a separate branch of your codebase). Every sable option is off by default, so nothing should change until you set one. Pick two or three real questions with known good answers and ask the same questions in each row, turning on **one more option per row**:

| Row | Environment | Check |
|---|---|---|
| 1 | none | Behaves exactly as before: answers, logs, anything that parses `<solution>`. |
| 2 | `BIOMNI_TOOL_SELECTION=skills` | Finds and uses its tools without seeing them all up front; know-how stays in the prompt as before. Print `agent.skill_registry.catalog()` once and read the descriptions: vague ones are the usual cause of a worse result. |
| 2b | row 2 + `BIOMNI_KNOWHOW_MODE=reference` (only if your know-how is large) | Reads the notes it needs with `read_note`, and applies a procedure only to the questions it was written for. |
| 3 | row 2 + `BIOMNI_ACTION_PROTOCOL=tools` (+ `BIOMNI_ECHO_REASONING=1` if the probe said so) | No format errors; your UI still shows progress. Tool calls appear in logs as `[execute_code]` followed by the code. |
| 4 | row 3 + `BIOMNI_TRACE_DIR=/some/dir` | One JSONL per run; open one and check it holds what a self-improvement job would need. |

For each question and row, note: correct or not, time, anything odd. Include at least one question where a know-how procedure looks relevant but should not be applied. If row 1 already differs, stop there.

Things to know:

- If your subclass overrides `configure()`, row 3 may keep using tags: the tools branches live in sable's `configure()`. See the Step 3 note in [skills/port-to-sable/SKILL.md](../../skills/port-to-sable/SKILL.md).
- The kernel executor (`BIOMNI_EXECUTOR=kernel`) needs your tools' credentials passed through explicitly; leave it for a later session.
- The final answer still comes back as `<solution>...</solution>` in every mode, so code that parses it needs no change.

For a coding agent, the same checklist with a trace summary step is [MEASURE-YOUR-AGENT.md](MEASURE-YOUR-AGENT.md).

## 5. What to bring back

- `results/matrix/summary.md` (and `results/probe.json` if anything failed).
- For your own agent: per row, how many questions went right and anything that broke, without the questions themselves.
