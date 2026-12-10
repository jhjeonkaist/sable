# sable

**sable** is a modernization of the [Biomni](https://github.com/snap-stanford/Biomni) `A1` agent harness.

Biomni's value lives in its environment: curated tools, know-how documents and data. Its agent loop dates from early 2025. sable keeps the environment and the public `A1` API, and replaces the loop, step by step, with current agent practice:

| Area | Biomni A1 today | sable target |
|---|---|---|
| Tool selection | Every resource listed in one prompt; an LLM picks a subset | Progressive disclosure via [Agent Skills](https://agentskills.io) (`SKILL.md`) |
| Agent loop | One `generate` ↔ `execute` loop, XML tags parsed by regex | Same loop plus native tool-calling mode, context compaction, sub-agents |
| Code execution | `exec()` into a global namespace inside the agent process | Pluggable executors: subprocess kernel by default, microVM/container sandbox optional |

## Design rule: drop-in compatible

The import path stays `biomni`, and the public surface of `biomni.agent.A1` stays the same: the constructor arguments, `go`, `go_stream`, `configure`, `add_tool`, `add_mcp`, `add_data`, `add_software`, and the `_generate_system_prompt` hook. A project that subclasses `A1` to change prompts, configuration or domain content should keep working after each migration step, with no change to the subclass.

New behaviour is always opt-in through constructor flags until it has been measured against the baseline.

## Status

sable keeps how A1 works (plan checklist, code as action, the environment as the asset, know-how as background expertise) and replaces the harness around it; see [MIGRATION.md §1b](docs/sable/MIGRATION.md#1b-what-a1-is-built-on-and-how-each-step-keeps-it-reviewed-2026-12-10).

The work happens in steps, each with its own commits and acceptance checks. See [docs/sable/MIGRATION.md](docs/sable/MIGRATION.md).

- [x] Step 0: baseline evaluation harness ([sable_eval](sable_eval/README.md)); baseline run pending
- [x] Step 1: skills and progressive disclosure (`tool_selection="skills"`, off by default; tools become skills, know-how stays background knowledge; prompt 72% smaller)
- [x] Step 2: executor isolation (`executor="kernel"`, off by default)
- [x] Step 3a: loop guards (`loop_guard`, `max_output_tokens`, off by default)
- [x] Step 3: loop modernization (`action_protocol="tools"`, long outputs to files, compaction, `delegate`; all off by default; real-model measurement pending)
- [x] Step 4: JSONL run traces for self-improvement loops (`trace_dir`, off by default)

## Trying it on your own endpoint

[docs/sable/QUICKSTART-VLLM.md](docs/sable/QUICKSTART-VLLM.md): one session with a vLLM (or other OpenAI-compatible) endpoint. Probe the endpoint, run the eval matrix in the background, and try each option on your own `A1` subclass while it runs.

## Porting an existing A1 subclass

To measure sable's options on your own subclass first, point a coding agent at [docs/sable/MEASURE-YOUR-AGENT.md](docs/sable/MEASURE-YOUR-AGENT.md): it compares configurations on a few real questions and summarizes where time goes (`python -m sable_eval traces`).


If you maintain an `A1` subclass in another codebase, give your coding agent [skills/port-to-sable/SKILL.md](skills/port-to-sable/SKILL.md). It walks through applying each step to a downstream subclass and checking for regressions.

## Persona

The agent has a voice of its own. See [docs/sable/PERSONA.md](docs/sable/PERSONA.md).

## Attribution

sable is derived from Biomni by the Stanford SNAP group and collaborators, licensed under Apache-2.0. The first commit of this repository is an unmodified snapshot of `snap-stanford/Biomni@7748868`. The original README is kept as [UPSTREAM_README.md](UPSTREAM_README.md). See [NOTICE](NOTICE).
