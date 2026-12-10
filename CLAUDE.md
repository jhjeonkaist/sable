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
| `biomni/agent/actions.py` | Step 3: function schemas and prompt text for the tools action protocol. |
| `biomni/skills/` | Step 1: Agent Skills registry, SKILL.md parsing, converter (tool modules and know-how to skills). |
| `biomni/exec/` | Step 2: `Executor` interface, `InProcessExecutor`, `KernelExecutor` (IPython kernel per agent), `kernel_helpers` (runs inside the kernel). |
| `biomni/config.py` | `BiomniConfig`, including `tool_selection`, `skills_dirs`, `executor` and their `BIOMNI_*` env vars. |
| `sable_eval/` | Step 0: offline eval harness (23 tasks, deterministic fixtures, subprocess per task, compare), `probe` (endpoint capabilities), `matrix` (several configurations, one summary) and `traces` (where time goes, from run traces). See its README. |
| `tests/test_sable_eval.py`, `tests/test_skills.py`, `tests/test_executor.py`, `tests/test_chat_compat.py`, `tests/test_loop_guard.py`, `tests/test_tools_protocol.py`, `tests/test_probe.py`, `tests/test_traces.py` | sable tests. No API key or network needed (scripted fake LLM). |
| `tests/test_fda_*.py` | Upstream tests; they need network. Not part of the sable suite. |
| `skills/port-to-sable/SKILL.md` | Instructions a downstream coding agent follows to port each step. Update it whenever a step changes what downstream code must do. |
| `docs/sable/MIGRATION.md` | Plan, prior art, invariants, per-step status and notes, change log. |
| `docs/sable/QUICKSTART-VLLM.md`, `docs/sable/MEASURE-YOUR-AGENT.md` | One-session guide for a vLLM endpoint; task file a downstream coding agent follows to measure options on its own subclass. |
| `docs/sable/PERSONA.md` | The agent's persona (prompt-level only). |

## Setup and tests

```bash
python3 -m venv .venv && . .venv/bin/activate      # Python >= 3.11
pip install --no-cache-dir -e ".[kernel]" langgraph langchain-openai langchain-anthropic pandas tqdm pytest ruff
pytest tests/test_sable_eval.py tests/test_skills.py tests/test_executor.py tests/test_chat_compat.py tests/test_loop_guard.py tests/test_tools_protocol.py tests/test_probe.py tests/test_traces.py -q
ruff check biomni/skills biomni/exec sable_eval tests/test_*.py --select E,F,W --ignore E501
```

Creating `A1` directly downloads an 11 GB data lake unless you pass `expected_data_lake_files=[]`. The eval harness and tests already do. **Never download the data lake** on this machine without asking the user.

Disk space may be limited. Install with `pip install --no-cache-dir ...` and don't install extras the task doesn't need (the `gradio` extra, Biomni's full `biomni_env` conda environment). The sable setup above needs about 450 MB for the venv plus a few MB for the repo; eval runs add tens of MB of work directories and logs under `--workdir`.

## Current status (2026-12-07)

| Step | State | Switch |
|---|---|---|
| 0 Eval harness | Done | `python -m sable_eval` |
| 1 Skills, progressive disclosure | Done, default off. Tools become skills; know-how stays background (`knowhow_mode`: `prompt` default, `reference`, `skills`). System prompt 181,562 → 50,791 chars (`prompt`) or about 29,500 (`reference`). | `tool_selection="skills"`, `knowhow_mode` / `BIOMNI_TOOL_SELECTION=skills`, `BIOMNI_KNOWHOW_MODE` / `--tool-selection`, `--knowhow-mode` |
| 2 Executor isolation | Done, default off. Per-agent kernel, real timeouts, credential scrubbing. | `executor="kernel"` / `BIOMNI_EXECUTOR=kernel` |
| 3a Loop guards | Measured, default off. Output cap, runaway-only stubs, rejected-reply records (reasoning, tool calls, raw tokens with `--logprobs`), stop only after consecutive runaway replies. On Inkling 2 Mini: no gain and no loss vs unguarded (8/9 vs 8–9/9); the cap fired 3 times, on degenerate repetition loops. | `loop_guard=True`, `max_output_tokens=N` / `BIOMNI_LOOP_GUARD`, `BIOMNI_MAX_OUTPUT_TOKENS` / `--loop-guard`, `--max-output-tokens` |
| 3 Loop modernization | Implemented, default off, not yet measured on a real model. `action_protocol="tools"` (execute_code, load_skill, delegate, finish; tag fallback; `tool_choice`, `echo_reasoning`), long outputs to files, compaction, delegate. | `action_protocol`, `tool_choice`, `echo_reasoning`, `observation_max_chars`, `compact_after_chars`, `delegate` / `BIOMNI_*` / `--action-protocol`, `--tool-choice`, `--echo-reasoning`, `--observation-max-chars`, `--compact-after-chars`, `--delegate` |
| 4 Traces for self-improvement | Implemented, default off. One JSONL per run (format in MIGRATION.md §3, Step 4). | `trace_dir` / `BIOMNI_TRACE_DIR` / `--traces` |

Also fixed: upstream bug in `KnowHowLoader.add_custom_document()` (missing `content_without_metadata`).

Also added: `chat_compat=True` / `BIOMNI_CHAT_COMPAT=1` / `--chat-compat` for strict chat servers such as llama.cpp's `llama-server`. It sends observations as user messages, merges consecutive same-role messages, and applies the `</execute>` / `</solution>` stops on the client. Default off.

**First real-model attempt (2026-12-06, Inkling 2 Mini on llama-server):** 0/2 smoke tasks, all protocol or budget problems, none from wrong answers. Details: `docs/sable/evals/2026-12-06-inkling-2-mini-smoke.md`.

**First real-model comparison (2026-12-06/07, Inkling 2 Mini, `--chat-compat`, low reasoning effort, retriever on):** skills 20/20, legacy 16/20, kernel check 3/3. Skills is faster (136 s vs 211 s per task) but uses about twice the input tokens. Runaway generation to the 8,192-token cap caused 3 of 4 failures and 80% of generation time. Results, failure analysis and a proposed Step 3 order: `docs/sable/evals/2026-12-06-inkling-2-mini.md`. Step 3 waits for the user's decision.

## Next job: none (waiting for the target-endpoint matrix)

Steps 3 and 4 are implemented (opt-in) and tested with scripted fake models only. The user runs `sable_eval probe` and `sable_eval matrix` on the target endpoints, outside this machine, following "Running on your own endpoint" in `sable_eval/README.md`, and brings back `summary.md`. The decisions below follow from it.

Work on the local test model (Inkling 2 Mini) is paused by the user's decision (2026-12-07): its results vary by about one task between identical runs. Do not start the 8090 test server or any eval run unless the user asks. If asked to resume, start from `docs/sable/evals/2026-12-07-inkling-2-mini-guards5.md`; a local `matrix` run is a cheap smoke test of the new configurations.

## Design principles

Read MIGRATION.md §1b before changing prompts or the loop: sable must keep A1's plan checklist, code as action, environment (tools, data, software, custom resources) and know-how as background expertise. Every change that alters what the model reads gets checked against that table.

## What the numbers decide

- **Skills mode loses on `judgment` tasks** → know-how is being run as a script; check `knowhow_mode` and the know-how framing.
- **Skills mode loses on `knowhow` or `tool` tasks** → the model answers without loading skills. Improve skill descriptions and `_skills_prompt_section()` wording, or make the catalog more directive, before Step 3.
- **Many malformed turns** → the XML protocol is a problem for this model. Step 3 starts with the native tool-calling protocol (`action_protocol="tools"`).
- **Context overflow or long runs** on `multistep` → Step 3 starts with context compaction.
- **Kernel worse than in-process** → investigate before anything else; it should be neutral. Look for tool binding warnings ("KernelExecutor: binding tools reported") and missing environment variables.

## Step 3 notes

See MIGRATION.md §3, Step 3. Built on A1's hand-built LangGraph (two branches in `generate` and `execute`, one conditional edge), not Deep Agents. Keep the XML protocol as the default: it works with models whose tool calling is weak. Per-call `thread_id` was left out on purpose (see MIGRATION.md).

## Prior art worth reading

- `Kaimen-Inc/Biomni-AD` (Apache-2.0): production hardening of A1 (per-session REPL state, secret scrubbing, LLM router with failover, prompt caching, observability). Keeps the original loop, retrieval and in-process exec. Useful for Step 4.
- `MCBRLab/BioCortex`: early-stage separate agent reusing Biomni tools with planner/executor/critic and hybrid retrieval.
