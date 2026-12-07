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
| 3a Loop guards | Measured, default off. Output cap, runaway-only stubs, rejected-reply records (reasoning, tool calls, raw tokens with `--logprobs`), stop only after consecutive runaway replies. On Inkling 2 Mini: no gain and no loss vs unguarded (8/9 vs 8–9/9); the cap fired 3 times, on degenerate repetition loops. | `loop_guard=True`, `max_output_tokens=N` / `BIOMNI_LOOP_GUARD`, `BIOMNI_MAX_OUTPUT_TOKENS` / `--loop-guard`, `--max-output-tokens` |
| 3 Loop modernization (rest) | Next after 3a is measured: `action_protocol="tools"`. Then maybe a smaller skills catalog. Compaction and `delegate` deferred. | — |
| 4 Traces for self-improvement | Not started. | — |

Also fixed: upstream bug in `KnowHowLoader.add_custom_document()` (missing `content_without_metadata`).

Also added: `chat_compat=True` / `BIOMNI_CHAT_COMPAT=1` / `--chat-compat` for strict chat servers such as llama.cpp's `llama-server`. It sends observations as user messages, merges consecutive same-role messages, and applies the `</execute>` / `</solution>` stops on the client. Default off.

**First real-model attempt (2026-12-06, Inkling 2 Mini on llama-server):** 0/2 smoke tasks, all protocol or budget problems, none from wrong answers. Details: `docs/sable/evals/2026-12-06-inkling-2-mini-smoke.md`.

**First real-model comparison (2026-12-06/07, Inkling 2 Mini, `--chat-compat`, low reasoning effort, retriever on):** skills 20/20, legacy 16/20, kernel check 3/3. Skills is faster (136 s vs 211 s per task) but uses about twice the input tokens. Runaway generation to the 8,192-token cap caused 3 of 4 failures and 80% of generation time. Results, failure analysis and a proposed Step 3 order: `docs/sable/evals/2026-12-06-inkling-2-mini.md`. Step 3 waits for the user's decision.

## Next job: check whether the server hides `<execute>` blocks

Read `docs/sable/evals/2026-12-07-inkling-2-mini-guards5.md` first. The three runaway replies in guards5 are degenerate loops: the visible content is one sentence repeated with nothing between the copies ("I'll load the custom tools skill first to learn how to resolve the alias.I'll load the custom tools skill first..."), and the reasoning repeats "Need actual execute tag now." / "I keep failing. Let me write the execute tag now." The model believes it is writing tags that never reach the content. Together with the earlier empty replies that report hundreds of output tokens, this suggests something between the model and `content` drops text: special tokens the server does not render, or a parser in `--jinja` mode (reasoning or tool-call extraction) that removes blocks.

New: `sable_eval run --logprobs` asks the server for per-token logprobs. Each rejected reply then records the raw generated tokens joined (`raw_head`, `raw_tail`, `raw_token_count`, `raw_chars`, `raw_has_execute`), and results add `rejected_raw_has_execute` per task. If llama-server lists reasoning tokens in logprobs too, `raw_*` covers the whole generation.

1. **Server.** The 8090 test server is down. Ask the user before starting it (rule 5). Same flags as before; do not change them for this run.
2. **Run skills core with logprobs** (same settings as guards5 plus `--logprobs`):
   ```bash
   export LOCAL_KEY=none
   CORE=t01_primes,t04_sql_count,t06_first_fail,t10_spec_tool,t11_alias_tool,t12_knowhow_clean,t13_knowhow_drift,t15_multihop,t17_wrong_table
   COMMON="--llm local --base-url http://localhost:8090/v1 --api-key-env LOCAL_KEY --chat-compat --timeout 3600 --max-llm-calls 12 --jobs 1 --tasks $CORE --loop-guard --max-output-tokens 2048 --logprobs"
   python -m sable_eval run $COMMON --tool-selection skills --label skills-logprobs --workdir ~/sable_runs/skills-logprobs --out results/skills-logprobs.json
   ```
   First check with one `curl` that the server returns `choices[0].logprobs.content` for `"logprobs": true`; if it does not, record that and stop.
3. **Answer:** for rejected replies, compare `raw_token_count` with `output_tokens`, and `raw_chars` with content plus reasoning characters. Quote `raw_tail` of two empty replies and one runaway reply. Is `<execute>` in the raw tokens (`raw_has_execute`)?
   - **Yes, often:** the server drops the blocks. Record which tokens surround them (special tokens such as `<|...|>`, a tool-call marker, a think marker). Stop; the cloud session decides between a client-side fix and a server flag (for example `--reasoning-format none`, which needs the user's approval because it changes the server).
   - **No:** the model really does not write the tag; the text is what it is. Record it; Step 3a stays closed, and the next work moves off this model (see the guards5 record).
4. **Record** in `docs/sable/evals/2026-MM-DD-inkling-2-mini-logprobs.md` plus the JSON report; MIGRATION.md §4 line; commit and push. Ask the user before stopping the server.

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
