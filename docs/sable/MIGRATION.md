# Migrating Biomni A1 to a modern harness

This document is the plan and the log for the sable migration. It is written so that a person or a coding agent can apply the same steps to a downstream `A1` subclass (see `skills/port-to-sable/SKILL.md`).

Line numbers refer to upstream `snap-stanford/Biomni@7748868`.

## 1. Where A1 stands

### Tool selection
- `A1.__init__` loads every tool description (`module2api`), data-lake item, software library and know-how document.
- With `use_tool_retriever=True`, `go()` calls `_prepare_resources_for_retrieval()` (a1.py:1646), which sends the full resource list to the LLM through `ToolRetriever.prompt_based_retrieval()` (model/retriever.py:14). The model returns a subset, and `update_system_prompt_with_selected_resources()` (a1.py:1829) rebuilds the system prompt around it.
- Cost: one extra LLM call per query, a prompt that grows with the catalogue, and a selection the main agent can't revise mid-task.
- Know-how documents (`biomni/know_how/*.md`, loaded by `KnowHowLoader`) are already close to Agent Skills: markdown procedures with a short description.

### Agent loop
- `configure()` (a1.py:1289) builds a two-node LangGraph: `generate` → `execute` → `generate` …, with an optional `self_critic` node.
- Actions are XML tags parsed by regex: `<execute>` (Python by default, `#!R`, `#!BASH`), `<solution>`, optional `<think>` (a1.py:1124-1142, 1415-1477). Malformed turns get a corrective message.
- `go()` (a1.py:1759) streams with `recursion_limit=500` and a fixed `thread_id=42`. There is no context compaction, no sub-agents, and no parallel work: one context window carries the whole task.
- Strength worth keeping: the XML protocol needs no native tool calling, so it works with models whose function calling is weak.

### Code execution
- Python runs through `run_python_repl()` (tool/support_tools.py:13), which calls `exec(command, _persistent_namespace)`: a module-level global dict inside the agent's own process.
- `run_with_timeout()` (utils.py:183) runs that in a thread. A thread can't be killed cleanly, so a runaway cell can keep running after the timeout, and any code has the full permissions, memory and environment variables (API keys included) of the agent process.
- R and Bash run as subprocesses, without isolation.

## 1a. Prior art (checked 2026-12-06)

Before building, we looked for forks or derivatives that had already modernized the harness. None of them changes all three areas, but two are useful references.

- **Kaimen-Inc/Biomni-AD** (Apache-2.0, v1.0.0, 181 commits ahead of upstream as of 2026-12-02). A production-hardened fork for multi-user deployment. It **keeps** the A1 loop (XML `generate`/`execute` graph), LLM-based tool retrieval and in-process `exec()`; its own architecture document says the REPL is not a sandbox. What it adds, and what sable should borrow:
  - per-session REPL namespace and stdout routing, so concurrent users don't see each other's state or output (`biomni/tool/support_tools.py`);
  - scrubbing credential-shaped environment variables for the duration of each `exec()` (`biomni/credentials.py`);
  - a role-based LLM router with transient failover (`biomni/llm_router.py`), prompt caching, run registry and observability.
  These are operational fixes, not harness changes, so they slot into Step 2 (as the minimum bar for `InProcessExecutor`) and Step 4.
- **MCBRLab/BioCortex** (Apache-2.0, early stage). A separate agent that reuses Biomni tools through a bridge, with a planner/executor/critic pipeline and vector + knowledge-graph tool retrieval. Worth reading for Step 1 alternatives; too early to build on.
- Most other activity runs the other way: Biomni packaged *as a skill* for general-purpose harnesses, rather than Biomni's own harness being updated.

Of the 752 upstream forks, the rest that we sampled are unmodified or near-unmodified copies.

## 1b. What A1 is built on, and how each step keeps it (reviewed 2026-12-10)

sable replaces the harness, not Biomni's way of working. These are the design choices visible in A1's system prompt and loop, and the check each sable step must pass. The review was prompted by a real finding: with know-how turned into skills, a model ran the steps of a know-how document whatever the question.

| # | A1's design | Where it lives upstream |
|---|---|---|
| P1 | **Plan as a checklist**, updated after every step, shown to the user | base prompt ("make a plan first", checkbox updates) |
| P2 | **Code is the action.** Tools are Python functions imported and called in code; results are saved and printed like a research log | base prompt, `execute` node, `_persistent_namespace` |
| P3 | **The environment is the asset**: function dictionary, data lake, software library, and custom resources highlighted as priority | `_generate_system_prompt` (environment and PRIORITY CUSTOM RESOURCES sections) |
| P4 | **Know-how is background expertise**, already in context and consulted directly: facts, definitions, pitfalls, and protocols for particular situations. Not a script, not a retrieval step | KNOW-HOW DOCUMENTS section ("reference them directly") |
| P5 | **Retrieval narrows the environment** (tools, data, libraries) to the query, without changing how the agent works | `use_tool_retriever` |
| P6 | Optional **self-critic** round after a solution | `self_critic` node |

**Audit**

| Step | Departure found | Fix |
|---|---|---|
| 1 skills | Know-how became skills, introduced as "rules and definitions that override general assumptions, so load the relevant ones first". Skills read as procedures, and a loaded skill arrives right before the next action, so models ran know-how procedures regardless of the question (P4). | `knowhow_mode`, default `"prompt"`: know-how stays in the system prompt exactly as upstream; only tools become skills. `"reference"` lists notes and the model reads one with `read_note(name)`; `"skills"` keeps the first behaviour. Every mode frames know-how as background ("a procedure applies only when its stated purpose matches the task"). The override wording is gone. |
| 1 skills | Custom tools disappeared from the PRIORITY CUSTOM RESOURCES block, because their documentation moved into a skill (P3). | Skills mode lists custom tools there again (name and description); the full documentation stays in the skill. |
| 1 skills | The retriever is skipped, so data lake and software listings are no longer narrowed (P5). | Kept: the full listings are what legacy mode shows with the retriever off. |
| 3 tools protocol | The protocol section said "think briefly and then call a function", which undercuts the plan checklist (P1). | It now says the earlier instructions still apply and asks for reasoning and the updated checklist as text before each call; `execute_code` asks to save and print results (P2). |
| 3 compaction | The summary prompt did not ask to keep the plan (P1). | The summary keeps the plan checklist with each step's status. |
| 2, 3a, 3 delegate, 4 | None found: the kernel binds the same functions and data paths; guards and traces do not change prompts; a delegated helper gets the same system prompt, environment and know-how. | — |

**What the eval did not catch, and now does.** The know-how tasks (t12, t13) reward following a definition exactly, so "always follow" scored well. Three `judgment` tasks (t21–t23) add a know-how document with a procedure that applies to one kind of question only: t22 needs the procedure, t21 and t23 are ordinary yield questions where running it gives a wrong number. An agent that runs know-how procedures blindly now fails two of them.

## 2. Invariants

Every step must keep these, so downstream subclasses keep working unchanged:

1. Import path `biomni.agent.A1`.
2. Constructor arguments and defaults. New features arrive as new keyword arguments that default to the old behaviour.
3. Public methods: `go`, `go_stream`, `configure`, `add_tool`, `add_mcp`, `add_data`, `add_software`, and their `get_`/`list_`/`remove_` companions.
4. Override hooks keep their names and signatures: `_generate_system_prompt`, `configure`, `update_system_prompt_with_selected_resources`.
5. Return values of `go()` (`(log, final_content)`) and the event shape of `go_stream()`.
6. Custom know-how directories and custom tools registered through `add_tool` behave the same.

## 3. Steps

Each step lands as its own small series of commits. A step is done when its acceptance checks pass and the baseline eval shows no regression.

### Step 0: baseline evaluation harness
Status: harness done (see `sable_eval/README.md`); baseline numbers need a run against a real model.
- `sable_eval/`: a small task set (about 20–30 tasks) that runs offline, with deterministic checks: tool choice, code that must run, answers with known values. No data lake download required.
- One runner for any OpenAI-compatible endpoint (`base_url`, `api_key`, `llm`), so the same tasks run against open-weight models (GLM, Kimi, Qwen, …) served by vLLM, llama.cpp or a gateway.
- Records per task: success, turns, tokens, wall time, malformed-turn count.
- **Accept when:** unmodified A1 produces a stored baseline report.
- **Downstream:** build the same runner over your own task log and record your baseline before porting anything.

### Step 1: skills and progressive disclosure
Status: implemented, off by default. Prompt size measured; task success needs a real-model eval.

**What changed**
- `biomni/skills/`: `Skill`, `SkillRegistry`, SKILL.md parsing (Agent Skills format), and `convert.py`, which turns each tool module into one skill (an index of its functions plus one loadable section per function) and each know-how document into one skill (split at `##` headings when long).
- `A1(tool_selection="skills")`, or `BIOMNI_TOOL_SELECTION=skills` with no code change. In this mode:
  - the system prompt keeps its instructions, data lake and software sections, but replaces the tool list and know-how documents with a skill catalog (one line per skill);
  - the agent calls `load_skill(name)` / `load_skill(name, item)` / `list_skills()` inside `<execute>`; they are injected into the REPL like custom tools;
  - A1's LLM-based tool retriever is skipped, saving one LLM call per query;
  - `skills_dirs=[...]` (or `BIOMNI_SKILLS_DIRS`, `os.pathsep`-separated) adds hand-written skills; a skill on disk replaces a generated one with the same name.
- Custom tools (`add_tool`) and custom know-how (`add_custom_document`) become skills automatically; custom tools are marked "call directly, no import".
- **Know-how (revised 2026-12-10, see §1b).** `knowhow_mode` (`BIOMNI_KNOWHOW_MODE`) decides how know-how reaches the model in skills mode: `"prompt"` (default; in the system prompt, as upstream), `"reference"` (a list of notes; `read_note(name)` / `list_notes()` in code, or the `read_note` function in the tools protocol; works in the kernel executor too) or `"skills"` (the first behaviour). All three frame know-how as background knowledge. Custom tools are listed again in the priority block.
- Every generated skill and section stays under A1's 10,000-character observation limit (tested).
- `python -m biomni.skills.convert --out DIR` writes the generated skills as folders to inspect or hand-edit.

**Measured (offline, built-in Biomni resources)**

| | System prompt | ≈ tokens |
|---|---|---|
| legacy, retriever off | 181,562 chars | 45,400 |
| skills, `knowhow_mode="prompt"` (default since 2026-12-10) | 50,791 chars (28%) | 12,700 |
| skills, `knowhow_mode="reference"` or `"skills"` | about 29,500 chars (16%) | 7,400 |

Biomni's two built-in know-how documents are about 21,000 characters; with your own know-how the `"prompt"` figure grows by its size. If that is too much, use `"reference"`.

In legacy mode with the retriever on, each query also costs one extra LLM call that carries the full resource list; skills mode removes that call. The remaining ~19,000 characters are A1's base instructions plus the data-lake and software listings; moving those into skills is a later option.

**Override points for subclasses**
- `_build_skill_registry()`: add, filter or reorder skills.
- `_skills_prompt_section()`: change how the catalog is introduced.
- `_build_note_registry()` and `_notes_prompt_section()`: the same for reference notes.
- `_generate_system_prompt()` is still called in skills mode, with a short note in place of the tool list, the custom tools, and the know-how documents when `knowhow_mode="prompt"`; the catalog is appended after it. A subclass that only changes prompt wording or domain content keeps working.

**Downstream**
Set `BIOMNI_TOOL_SELECTION=skills`, run your regression set, compare with your baseline. Know-how your subclass loads through `KnowHowLoader` and tools it registers with `add_tool` are converted automatically. A subclass that overrides `configure()` wholesale needs the skills branch copied in.

### Step 2: executor isolation
Status: implemented, off by default (`executor="kernel"` or `BIOMNI_EXECUTOR=kernel`; `pip install -e ".[kernel]"`).

**What changed**
- `biomni/exec/`: an `Executor` interface (`run(code, lang, timeout) -> ExecResult`, `bind_functions`, `set_skills`, `reset`, `close`), `classify()` with A1's exact `#!R` / `#!BASH` / `#!CLI` marker rules, `InProcessExecutor` (the original behaviour as an object), and `KernelExecutor`.
- `KernelExecutor` runs code in a separate IPython kernel owned by one agent:
  - **Per-agent state.** Two agents in one server process never share variables or output (the problem Biomni-AD fixed with per-session namespaces is solved structurally).
  - **Timeouts that stop the code.** The kernel is interrupted; variables survive. If the code ignores the interrupt, the kernel is restarted and the observation says the state was lost. The agent process never keeps a runaway thread.
  - **Credentials hidden.** The kernel starts with environment variables whose names contain KEY, TOKEN, SECRET, PASSWORD, PASSWD, CREDENTIAL, PRIVATE, COOKIE or AUTH removed (plus `DATABASE_URL`, `GOOGLE_APPLICATION_CREDENTIALS`, `AWS_SESSION_TOKEN`). Tools that need one get it through `executor_options={"env_passthrough": ["DB_*"]}`. Biomni's own LLM-backed database tools need the LLM key passed through this way.
  - **R and bash** run as children of the kernel, so they get the same environment and working directory and die with an interrupt.
  - **Custom tools** are bound by import when the function is importable, otherwise by sending its source; a tool that can be neither becomes a stub that explains why.
  - **Skills** (Step 1) are sent as a JSON snapshot and served by `load_skill` inside the kernel.
  - **Working directory** follows the agent process's `os.getcwd()` at each run unless `cwd` is fixed.
  - **Plots** come back as images in `_execution_results`, as before.
  - **Errors** come back with exception type and the last traceback frames, where the in-process path returned only the message. The value of a cell's last expression is shown, as in Jupyter.
- `A1(executor=..., executor_options=...)`, `A1.close()`, `A1.reset_execution_state()`. With the default `"inprocess"`, A1's original execution code runs unchanged.

**What it is not.** Process isolation, not a security sandbox: the kernel runs as the same OS user with the same filesystem and network. For untrusted code, run the agent, or a kernel launcher, inside a container or microVM (gVisor, microsandbox, an E2B-compatible server). A `SandboxExecutor` over such a runtime can implement the same interface later.

**Downstream**
Set `BIOMNI_EXECUTOR=kernel`. Then check each tool the subclass registers: does it read credentials from the environment (add a passthrough pattern), is it a module-level importable function (best), and does it rely on objects created in the agent process (those must be importable or re-created in the kernel, e.g. with `startup_code`). If the service runs many agents in one process, close each agent when its session ends (`agent.close()`), or kernels accumulate until process exit.

### Step 3a: loop guards
Status: implemented, off by default (`loop_guard=True` / `BIOMNI_LOOP_GUARD=1`; `max_output_tokens=N` / `BIOMNI_MAX_OUTPUT_TOKENS`). Ordered first because of the first real-model comparison (`docs/sable/evals/2026-12-06-inkling-2-mini.md`): 6% of calls ran to the 8,192-token output cap, took 80% of generation time and caused 3 of 4 failures, and once a task ran away its retries ran away too.

**What changed**
- `max_output_tokens`: per-call output cap, applied by copying the model with a new `max_tokens` for each agent turn; the configured `self.llm` is untouched. With reasoning models the cap includes reasoning tokens.
- `loop_guard`: when a reply has no valid `<execute>` or `<solution>` tag and ran away (see below), the history keeps only a short stub (`[Previous reply discarded: ...] It began: <first 300 chars>`) instead of the whole reply; short and empty replies stay in the history unchanged, as without the guard. For every tag-less reply, the reply's size, finish reason, token counts, native tool calls and the model's reasoning text (tail, and whether it contains a complete tag block) go to `self.rejected_replies` (reset each run) and are printed. The run ends after `max_consecutive_runaway` (default 2) **runaway** replies in a row: cut at the output cap (`finish_reason` length) or at least 4,000 characters. Short and empty replies are corrected and retried, never counted.
- Revised again 2026-12-07 after guards4: replacing short and empty replies with a stub, or sending them a targeted correction, coincided with long streaks of empty replies (up to 10) and budget failures, while unguarded runs, which keep the empty reply and send the upstream correction, passed 9/9 with a similar number of malformed turns. Only runaway replies are stubbed now; the targeted correction is removed.
- Revised 2026-12-07 after the first guard measurement (`docs/sable/evals/2026-12-07-inkling-2-mini-guards.md`): the first version stopped after 3 consecutive malformed replies of any kind, and on Inkling 2 Mini that stopped two tasks on empty replies that unguarded runs recovered from.
- Reasoning text: for `source="Custom"` (OpenAI-compatible servers), `get_llm` now returns `ChatOpenAIWithReasoning`, a `ChatOpenAI` subclass that copies the server's `reasoning_content` (or `reasoning`) into `AIMessage.additional_kwargs`. Plain `ChatOpenAI` drops it, which made empty replies impossible to explain.
- `sable_eval`: `--loop-guard`, `--max-output-tokens`; results now record `rejected_replies`, up to three `rejected_samples`, and `capped_calls` (calls that ended with `finish_reason == "length"`).

**Upstream bug found, deliberately left in the default path.** A1's own "end after two parse errors" never fires: it counts the correction text in assistant messages, but the correction is appended as a user message. Fixing it as written would end runs after two non-consecutive errors, which would have failed several tasks that recovered in the first comparison. The guard counts consecutive errors instead.

**Downstream:** set `BIOMNI_LOOP_GUARD=1`, and `BIOMNI_MAX_OUTPUT_TOKENS` to a cap above the longest useful reply seen in your logs (check `rejected_replies` and `capped_calls` in a regression run first).

### Step 3: loop modernization

**Status (2026-12-07): implemented, all opt-in, default off; not yet measured on a real model.** Built before measuring, by decision, so that one session on the target endpoints can compare every configuration at once (`sable_eval matrix`).

- **`action_protocol="tools"`** (`BIOMNI_ACTION_PROTOCOL=tools`). The model acts through native function calls: `execute_code(code, language)`, `load_skill(name, item)` (skills mode), `delegate(task)` (when enabled) and `finish(answer)`. Code stays the action language: custom tools are still called from inside `execute_code`, so tools, know-how and the environment are unchanged. Each call gets a `ToolMessage` with its result; `finish` ends the run and leaves a final `<solution>...</solution>` message, so `go()` returns the same shape. Replies that use the tags instead of a call are still accepted (fallback). A reply with neither gets `TOOLS_CORRECTION_TEXT`; `loop_guard` applies as in XML mode. No server-side stop sequences are sent in tools mode.
  - The protocol is explained in a section appended to the system prompt at call time, after any subclass's `_generate_system_prompt`, and it says it replaces the earlier tag instructions. Skills mode words its catalog for `load_skill` calls.
  - `tool_choice="required"` (`BIOMNI_TOOL_CHOICE`) forces a call every turn where the server supports it.
  - `echo_reasoning=True` (`BIOMNI_ECHO_REASONING`, `source="Custom"` only) sends the model's reasoning text back with its earlier function-call turns. Some reasoning models' servers expect that and reject tool turns without it; `sable_eval probe` checks.
  - The upstream execute node's body moved unchanged into `A1._run_code()`, which both protocols use.
- **Long outputs to files.** `observation_max_chars=N` (`BIOMNI_OBSERVATION_MAX_CHARS`): an output longer than N characters is written to `observation_dir` (default `<path>/observations`) and the agent sees the first two thirds and last third of N plus the file path. Default keeps upstream's cut at 10,000 characters.
- **Compaction.** `compact_after_chars=N` (`BIOMNI_COMPACT_AFTER_CHARS`): before a model call, if the history is longer than N characters, every message between the task and the last `compact_keep_turns` turns (default 6) is summarized by the model into one message. A function call is never separated from its results. Recorded in `agent.compactions`. Characters, not tokens, so it works without a tokenizer.
- **Delegate.** `delegate=True` (`BIOMNI_DELEGATE`, tools protocol only): `delegate(task)` runs the same graph with a fresh history (same environment, tools and skills; not offered again inside the helper) for at most `delegate_max_turns` model calls (default 16) and returns the helper's answer.
- **Not done:** per-call `thread_id` (the fixed `42` is harmless because each `go()` overwrites the state; changing it would alter what `app.get_state` returns for callers that rely on it). Deep Agents: not used; the hand-built graph needed only two branches.
- **Accept when:** on the target model, the tools protocol (or tools plus `required`) passes at least as many tasks as the best XML configuration, with fewer malformed turns; compaction and output files cost no tasks.

### Step 4: traces for self-improvement

**Status (2026-12-07): implemented, opt-in.** `trace_dir=DIR` (`BIOMNI_TRACE_DIR`) writes one JSONL file per `go()` / `go_stream()` call; `agent.last_trace_path` names it. Events, one JSON object per line, each with `time` and `event` (and `depth` inside a delegated sub-task):

| event | fields |
|---|---|
| `run_start` | `prompt`, `model`, `action_protocol`, `tool_selection`, `executor`, `system_prompt_chars` |
| `llm_call` | `purpose` (`turn` or `compaction`), `seconds`, `input_messages`, `input_chars`, `output`, `reasoning`, `tool_calls`, `finish_reason`, `input_tokens`, `output_tokens` |
| `execution` | `code`, `output`, `seconds` |
| `tool_result` | `name`, `ok`, `seconds`, `output` |
| `observation_saved`, `compaction`, `delegate_start`, `delegate_end` | what happened |
| `run_end` | `answer`, `error`, `rejected_replies`, `compactions` |

String fields are cut at 50,000 characters. A scheduled job can read these to find failing patterns (errors per tool, skills never loaded, long runs) and propose edits to skills and tools. `sable_eval run --traces` writes them per task. **Accept when:** a downstream nightly job can consume them; replay into a report is left to that job.

## 4. Log

| Date | Step | Change | Eval |
|---|---|---|---|
| 2026-12-10 | 1, 3, eval | Design review against A1's principles (§1b). `knowhow_mode` (default `prompt`: know-how back in the system prompt; `reference` with `read_note`; `skills`), background framing for know-how, custom tools back in the priority block; tools-protocol wording keeps the plan checklist; compaction keeps the plan. Eval: 23 tasks, new `judgment` category (t21–t23) where blindly following a know-how procedure fails; matrix presets for each know-how mode | fake-model tests; real-model run pending |
| 2026-12-07 | 3 | `action_protocol="tools"` (execute_code, load_skill, delegate, finish; tag fallback; `tool_choice`, `echo_reasoning`), long outputs to files, compaction, delegate; `sable_eval probe` and `matrix` for a one-session comparison on the target endpoint. Fake-model tests only | not measured |
| 2026-12-07 | 4 | Run traces (`trace_dir`): JSONL per run with model calls, executions, tool results, compactions; `sable_eval run --traces` | implemented, opt-in |
| 2026-12-07 | 3a | Work on Inkling 2 Mini paused (run-to-run variance of about one task; quirks may not transfer). Logprobs check not run. Next measurement on other OpenAI-compatible endpoints, following the new step-by-step section in `sable_eval/README.md` | paused |
| 2026-12-07 | 3a | `sable_eval run --logprobs`: rejected replies record the raw generated tokens (`raw_head`, `raw_tail`, `raw_has_execute`), to check whether the server drops `<execute>` blocks (guards5 runaway replies repeat one sentence with nothing between copies while the reasoning says it is writing the tag) | pending run |
| 2026-12-06 | — | Imported upstream snapshot; wrote this plan | — |
| 2026-12-06 | — | Fixed upstream bug: `KnowHowLoader.add_custom_document()` omitted `content_without_metadata`, so any know-how added through the API crashed `configure()` with `KeyError` | — |
| 2026-12-07 | 3a | Guard stop now applies only to runaway replies (default 2); short/empty replies are corrected, not counted. Reasoning text kept for Custom sources and recorded on rejected replies | pending rerun |
| 2026-12-07 | 3a | Guards measured on Inkling 2 Mini: skills 9/9→7/9 (two stops on empty replies), legacy 8/9→8/9; no capped calls; rejected replies mostly empty content after reasoning | `docs/sable/evals/2026-12-07-inkling-2-mini-guards.md` |
| 2026-12-07 | 3a | Loop guards (`loop_guard`, `max_output_tokens`), rejected-reply records and capped-call counts in `sable_eval`; documented upstream's dead parse-error stop | core subset, Inkling 2 Mini: skills 7/9 (9/9 unguarded), legacy 8/9, earlier legacy failures 4/4; no capped calls; rejected replies mostly empty content; N=3 stop cost 2 tasks; see `docs/sable/evals/2026-12-07-inkling-2-mini-guards.md` |
| 2026-12-07 | 3a | Revised stop rule (runaway only), reasoning text kept for rejected replies. Rerun on Inkling 2 Mini: skills 8/9, legacy 8/9, no guard stops, no capped calls; 0 of 26 rejected replies had a tag in the reasoning, so no reasoning fallback; some empty replies have unexplained output tokens; see `docs/sable/evals/2026-12-07-inkling-2-mini-guards2.md` | measured |
| 2026-12-07 | 3a | Invisible-token check, skills core rerun 8/9: rejected replies carry no native tool calls (0 of 16); a plain request to the server accounts for all its tokens; the earlier 200+ token oddity did not recur; see `docs/sable/evals/2026-12-07-inkling-2-mini-guards3.md` | not explained; no evidence for `action_protocol="tools"` |
| 2026-12-07 | 3a | Targeted correction for empty replies, skills core rerun: 6/9 (three budget failures, streaks of empty replies up to 10); no benefit on this model; XML protocol suspected, next `action_protocol="tools"`; see `docs/sable/evals/2026-12-07-inkling-2-mini-guards4.md` | measured, negative |
| 2026-12-07 | 3a | Stub only runaway replies; short and empty replies stay unchanged with the upstream correction (guard now matches unguarded behaviour except for runaway replies); targeted empty-reply correction removed; stats kept on budget failures | pending rerun |
| 2026-12-07 | 3a | Stub only runaway replies; skills core rerun: guard5 8/9 vs unguarded rerun 8/9 (first unguarded run was 9/9, so baseline variance is about one task); empty replies 26 → 6 vs guard4; runaway cap fired (3 capped replies, one run stopped); see `docs/sable/evals/2026-12-07-inkling-2-mini-guards5.md` | measured: no regression beyond baseline variance |
| 2026-12-07 | — | First real-model comparison, Inkling 2 Mini: skills 20/20, legacy 16/20 (retriever on); runaway generation caused 3 of 4 failures | `docs/sable/evals/2026-12-06-inkling-2-mini.md` |
| 2026-12-06 | — | `chat_compat` option for strict chat servers (observations as user messages, client-side stops), after the first local smoke test failed on protocol issues; see `docs/sable/evals/2026-12-06-inkling-2-mini-smoke.md` | smoke: 0/2, protocol |
| 2026-12-06 | 1 | First real-model run, Inkling 2 Mini (llama-server, low reasoning effort, `--chat-compat`, retriever on), 9-task core subset; see `docs/sable/evals/2026-12-06-inkling-2-mini.md` | skills-inproc 9/9; legacy 8/9 (t11 timeout, runaway generation); skills-kernel 3/3; all 20 tasks: skills 20/20, legacy 16/20 (3 of 4 failures from runaway generation) |
| 2026-12-06 | 2 | Kernel executor (`executor="kernel"`): per-agent kernel, interrupt/restart timeouts, credential scrubbing, tools and skills bridged into the kernel; oracle eval passes under it | task success pending real-model run |
| 2026-12-06 | 1 | Skills mode (`tool_selection="skills"`): prompt 181,562 → 29,241 chars; retriever call removed | task success pending real-model run |
| 2026-12-06 | 0 | Built `sable_eval`: 20 offline tasks, per-task subprocess runner, compare report, oracle test proving every task solvable | baseline pending a real model run |
