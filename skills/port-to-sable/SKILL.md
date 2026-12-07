---
name: port-to-sable
description: Port a downstream subclass of Biomni's A1 agent to the sable harness, one migration step at a time, checking for regressions after each step. Use when a codebase subclasses biomni.agent.A1 and wants sable's skills, executor isolation or loop changes.
---

# Porting an A1 subclass to sable

You are working in a codebase that subclasses `biomni.agent.A1` (for example `class MyAgent(A1)`). The sable repository modernizes A1 in numbered steps. Your job is to bring those steps into this codebase one at a time without breaking it.

## Before you change anything

1. Read `docs/sable/MIGRATION.md` in the sable repository, sections 2 (Invariants) and 3 (Steps).
2. In this codebase, list every method the subclass overrides and every attribute it sets. Write the list into a file `PORTING_NOTES.md` at the root of this codebase, with one line per override saying what it changes (prompt, configuration, domain content, tools, loop, execution).
3. Find how this codebase installs Biomni (pip package, vendored copy, git dependency). Note it in `PORTING_NOTES.md`.
4. Build or locate a regression set: real past queries with known good outcomes. Run it on the current code and save the results as the baseline. Do not continue without a baseline.

## Applying a step

For each step in order (1, 2, 3, 4), and only after the previous one is accepted:

1. Read that step's section in `MIGRATION.md` and the commits that implement it in sable (`git log --grep "Step N"`).
2. Point this codebase's Biomni dependency at the sable commit that completes the step.
3. Enable the step's new option in the subclass's constructor call (for example `tool_selection="skills"`), leaving every other override as it is.
4. Check each override in `PORTING_NOTES.md` against the step's notes for downstream code:
   - Prompt and configuration overrides should need no change.
   - Overrides that touch the loop, retrieval or execution may conflict. Read the new code path and adapt the override minimally, or keep the step's option off for now and record why.
5. Run the regression set. Compare success rate, turns, tokens and time with the baseline.
6. If anything regresses, turn the option off, record the failing cases in `PORTING_NOTES.md`, and stop for human review.
7. If nothing regresses, commit with a message that names the sable step and commit, and update the baseline.

## Step-specific notes

- **Step 1 (skills).** Turn it on with the environment variable `BIOMNI_TOOL_SELECTION=skills`, so the subclass needs no code change for a first measurement. Then check: does the subclass override `configure()` itself (if so, port the skills branch from sable's `configure`), and does its system-prompt override still read well with the skill catalog appended? Domain know-how files and `add_tool` tools become skills automatically. Print `agent.skill_registry.catalog()` and save it in `PORTING_NOTES.md`, so a human can review the descriptions the model will use to choose skills; vague descriptions are the most common cause of skills mode doing worse.

- **Step 2 (executor).** Turn it on with `BIOMNI_EXECUTOR=kernel` (and install the `kernel` extra). Before measuring, list in `PORTING_NOTES.md` every tool the subclass registers and, for each: where it gets credentials (environment variable names only, never values), whether it is a module-level importable function, and whether it depends on objects created in the agent process. Credentials a tool needs go into `executor_options={"env_passthrough": [...]}` as name patterns. If the service creates one agent per chat or session, make sure `agent.close()` runs when the session ends. Run the regression set twice: once normally, and once with concurrent sessions, checking that their outputs never mix.

- **Step 3a (loop guards).** Before enabling, run the regression set once with only the eval's recording on and look at `rejected_replies`, `rejected_samples` and `capped_calls`: they show how often the downstream model produces tag-less or runaway replies. Then set `BIOMNI_LOOP_GUARD=1`, and `BIOMNI_MAX_OUTPUT_TOKENS` above the longest useful reply in the logs. The guard stops a run only after consecutive runaway replies (`BIOMNI_MAX_CONSECUTIVE_RUNAWAY`, default 2); empty and short replies are retried as before. Note that upstream A1's "end after two parse errors" never fires; a subclass that relied on it was relying on nothing.

## Rules

- One step per change set. Never combine steps.
- Never copy data, credentials or internal content from this codebase into the sable repository.
- Keep the old behaviour reachable through configuration until a human has approved removing it.
