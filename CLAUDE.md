# CLAUDE.md

Guidance for Claude Code working in this repository. Read this first, then `docs/sable/MIGRATION.md`, which is the source of truth for the plan, the decisions so far and the change log.

## What this repository is

**sable** modernizes the agent harness of Stanford's [Biomni](https://github.com/snap-stanford/Biomni) `A1` agent, step by step, while keeping `A1`'s public API so that downstream projects that subclass `A1` can adopt each step with little or no code change.

- Upstream snapshot: `snap-stanford/Biomni@7748868` (first commit, unmodified). Apache-2.0; see `NOTICE`.
- The value of Biomni is its environment (tools, know-how, data). The loop, tool selection and code execution are what we replace.
- A separate, private downstream codebase subclasses `A1` for another domain and will port these steps using `skills/port-to-sable/SKILL.md`. That codebase is never referenced here (see "Hard rules").

## Hard rules

1. **Public repository. Keep it neutral.** Never add anything about the maintainer's employer, industry, internal tools, internal data, or private projects: not in code, docs, commit messages, test fixtures, eval tasks, or file names. Fixtures stay generic (the "lab runs" domain in `sable_eval/fixtures.py`). If a task seems to need private context, stop and ask.
2. **Never commit secrets** (API keys, tokens, `.env` files). Pass keys to the eval through `--api-key-env VAR_NAME`, never on the command line.
3. **Invariants** (MIGRATION.md §2): import path `biomni.agent.A1`; constructor arguments and defaults; public methods; override hooks (`_generate_system_prompt`, `configure`, `update_system_prompt_with_selected_resources`); `go()` return shape. New behaviour is opt-in through new keyword arguments (and a `BIOMNI_*` environment variable), default off, until measured.
4. **Measure before and after.** A step is accepted only when `sable_eval` shows no regression against the baseline on a real model. Record results in MIGRATION.md §4 (Log).
5. **Ask before touching shared machine services.** This machine may already run a llama.cpp server (or other model servers) used by other services. Never stop, restart or reconfigure an existing server, and never start a second large model, without asking the user first.
6. **One step per change set.** Small commits; message names the step ("Step 3: ..."). Do not mix steps.

## Talking to the user

Reply in **Korean**. Code, comments, docs and commit messages in this repository are in **English**. Lead with results; keep progress narration short.

## Layout

| Path | What |
|---|---|
| `biomni/agent/a1.py` | The A1 agent. sable changes are marked with "sable Step N" comments. |
| `biomni/skills/` | Step 1: Agent Skills registry, SKILL.md parsing, converter (tool modules and know-how to skills). |
| `biomni/exec/` | Step 2: `Executor` interface, `InProcessExecutor`, `KernelExecutor` (IPython kernel per agent), `kernel_helpers` (runs inside the kernel). |
| `biomni/config.py` | `BiomniConfig`, including `tool_selection`, `skills_dirs`, `executor` and their `BIOMNI_*` env vars. |
| `sable_eval/` | Step 0: offline eval harness (20 tasks, deterministic fixtures, subprocess per task, compare). See its README. |
| `tests/test_sable_eval.py`, `tests/test_skills.py`, `tests/test_executor.py` | sable tests. No API key or network needed (scripted fake LLM). |
| `tests/test_fda_*.py` | Upstream tests; they need network. Not part of the sable suite. |
| `skills/port-to-sable/SKILL.md` | Instructions a downstream coding agent follows to port each step. Update it whenever a step changes what downstream code must do. |
| `docs/sable/MIGRATION.md` | Plan, prior art, invariants, per-step status and notes, change log. |
| `docs/sable/PERSONA.md` | The agent's persona (prompt-level only). |

## Setup and tests

```bash
python3 -m venv .venv && . .venv/bin/activate      # Python >= 3.11
pip install --no-cache-dir -e ".[kernel]" langgraph langchain-openai langchain-anthropic pandas tqdm pytest ruff
pytest tests/test_sable_eval.py tests/test_skills.py tests/test_executor.py -q
ruff check biomni/skills biomni/exec sable_eval tests/test_*.py --select E,F,W --ignore E501
```

Creating `A1` directly downloads an 11 GB data lake unless you pass `expected_data_lake_files=[]`. The eval harness and tests already do. **Never download the data lake** on this machine without asking the user.

Disk space may be limited. Install with `pip install --no-cache-dir ...` and don't install extras the task doesn't need (the `gradio` extra, Biomni's full `biomni_env` conda environment). The sable setup above needs about 450 MB for the venv plus a few MB for the repo; eval runs add tens of MB of work directories and logs under `--workdir`.

## Current status (2026-12-06)

| Step | State | Switch |
|---|---|---|
| 0 Eval harness | Done | `python -m sable_eval` |
| 1 Skills, progressive disclosure | Done, default off. System prompt 181,562 → 29,241 chars. | `tool_selection="skills"` / `BIOMNI_TOOL_SELECTION=skills` |
| 2 Executor isolation | Done, default off. Per-agent kernel, real timeouts, credential scrubbing. | `executor="kernel"` / `BIOMNI_EXECUTOR=kernel` |
| 3 Loop modernization | Not started. Waiting for real-model numbers. | — |
| 4 Traces for self-improvement | Not started. | — |

Also fixed: upstream bug in `KnowHowLoader.add_custom_document()` (missing `content_without_metadata`).

**Nothing has been measured on a real model yet.** All verification so far used a scripted fake LLM. That is the next job.

## Next job: real-model evaluation on the local model server

Goal: success rate and cost for three configurations on the same model, to decide what Step 3 should prioritize.

1. **Find the endpoint.** Check whether a llama.cpp server (`llama-server`) or another OpenAI-compatible server is running, which model it serves, its context size (`-c` / `n_ctx`, also visible at `GET /props`), and whether other services depend on it. Report this to the user.
2. **Context size.** Legacy mode sends a system prompt of about 45,000 tokens, so it needs a context of at least 65,536. Skills mode needs about 16,384 or more. If the server's context is too small, ask the user before changing anything (rule 5). If legacy can't fit, run it anyway and record the failures: that is a valid result.
3. **Ask the user** whether their downstream agent runs with A1's tool retriever on or off. Biomni's default is on. Use the same setting for the legacy run (`--no-tool-retriever` if off).
4. **Smoke test** with two tasks before the full runs:
   ```bash
   export LOCAL_KEY=none   # llama-server without --api-key accepts any key
   COMMON="--llm local --base-url http://localhost:8080/v1 --api-key-env LOCAL_KEY --timeout 1800 --max-llm-calls 30 --jobs 1"
   python -m sable_eval run $COMMON --tool-selection skills --tasks t01_primes,t04_sql_count --workdir ~/sable_runs/smoke --out results/smoke.json
   ```
   Use `--jobs 1` unless the server has several parallel slots.
5. **Full runs**, in this order (fastest first), in `tmux` or with `nohup` because each can take hours on a local model:
   ```bash
   python -m sable_eval run $COMMON --tool-selection skills --executor inprocess --label skills-inproc --workdir ~/sable_runs/skills-inproc --out results/skills-inproc.json
   python -m sable_eval run $COMMON --tool-selection skills --executor kernel    --label skills-kernel --workdir ~/sable_runs/skills-kernel --out results/skills-kernel.json
   python -m sable_eval run $COMMON --tool-selection legacy --executor inprocess --label legacy        --workdir ~/sable_runs/legacy        --out results/legacy.json
   ```
   If several tasks fail in a row, read `<workdir>/<task>.log` and decide whether it is the model or the environment. Fix environment problems and rerun those tasks.
6. **Analyze.**
   ```bash
   python -m sable_eval compare results/legacy.json results/skills-inproc.json
   python -m sable_eval compare results/skills-inproc.json results/skills-kernel.json
   ```
   For every failed task, classify the cause from its log: skill not loaded; wrong tool use; tag/format errors (malformed turns); reasoning or arithmetic error; context overflow; timeout or call budget. Report a table per category to the user in Korean.
7. **Record.** Copy the three reports to `docs/sable/evals/2026-MM-DD-<model>-<label>.json` (results/ is git-ignored), write `docs/sable/evals/2026-MM-DD-<model>.md` with the summary and failure analysis, add a line to MIGRATION.md §4, commit and push. Reports contain only synthetic fixture data, so they are safe to publish; check before committing anyway.

## What the numbers decide

- **Skills mode loses on `knowhow` or `tool` tasks** → the model answers without loading skills. Improve skill descriptions and `_skills_prompt_section()` wording, or make the catalog more directive, before Step 3.
- **Many malformed turns** → the XML protocol is a problem for this model. Step 3 starts with the native tool-calling protocol (`action_protocol="tools"`).
- **Context overflow or long runs** on `multistep` → Step 3 starts with context compaction.
- **Kernel worse than in-process** → investigate before anything else; it should be neutral. Look for tool binding warnings ("KernelExecutor: binding tools reported") and missing environment variables.

## Step 3 sketch (start only after the evaluation)

See MIGRATION.md §3, Step 3. Candidates: `action_protocol="xml" | "tools"` with tools `execute_code`, `load_skill`, `finish`; context compaction past a token threshold, with large outputs written to files; a `delegate` action that runs a sub-task in a fresh context; per-call `thread_id` instead of the fixed `42`. Decide between extending A1's hand-built LangGraph and building on LangChain Deep Agents once the numbers are in. Keep the XML protocol available: it works with models whose tool calling is weak.

## Prior art worth reading

- `Kaimen-Inc/Biomni-AD` (Apache-2.0): production hardening of A1 (per-session REPL state, secret scrubbing, LLM router with failover, prompt caching, observability). Keeps the original loop, retrieval and in-process exec. Useful for Step 4.
- `MCBRLab/BioCortex`: early-stage separate agent reusing Biomni tools with planner/executor/critic and hybrid retrieval.
