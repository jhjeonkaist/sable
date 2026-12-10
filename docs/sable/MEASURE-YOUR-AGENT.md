# Task for a coding agent: measure sable's options on your own A1 subclass

You are a coding agent working in a codebase that subclasses `biomni.agent.A1` and already depends on sable (a branch that installs this repository). Follow this file from top to bottom. A human can start you with one line, for example: *"Follow docs/sable/MEASURE-YOUR-AGENT.md in the sable repository."*

**Goal.** Compare the agent's accuracy and time under sable's options, and find where any extra time comes from. **Measure only:** do not change the agent's behaviour, prompts or know-how in this task.

## Read first (in the sable repository)

- `skills/port-to-sable/SKILL.md`: the notes "Step 1, know-how (revised)" and "Step 3".
- `docs/sable/MIGRATION.md`: §1b (A1's design principles and how each step keeps them) and §3, Steps 1, 3 and 4.

## 1. Prepare

1. Update the sable checkout to the latest commit and reinstall it into the agent's environment (`pip install -e <path to sable>`).
2. Check whether the subclass overrides `configure()` or `_generate_system_prompt()`. In skills mode, sable now passes `custom_tools`, and the know-how documents when `knowhow_mode="prompt"` (the default), into `_generate_system_prompt()`. Confirm the override handles both. Write what you found in `PORTING_NOTES.md` at the root of the agent's codebase.
3. If the endpoint is OpenAI-compatible, run `python -m sable_eval probe` from the sable checkout (see `docs/sable/QUICKSTART-VLLM.md`) and note whether it recommends `--echo-reasoning` or `--chat-compat`.

## 2. Pick questions

Choose **four real questions** whose correct answers are known. At least **one** must be a question where a procedure in the know-how looks relevant but should **not** be applied (the procedure was written for a different purpose).

## 3. Run each configuration

Run every question once per row. Set `BIOMNI_TRACE_DIR` to a separate directory per row in **every** row; it only records, it changes nothing. Change one thing per row.

| Row | Environment variables | Notes |
|---|---|---|
| 1 | none (plus `BIOMNI_TRACE_DIR`) | Baseline. If answers differ from the agent's usual behaviour, stop and report. |
| 2 | `BIOMNI_TOOL_SELECTION=skills` | Tools become skills; know-how stays in the prompt (`knowhow_mode="prompt"`). |
| 3 | row 2 + `BIOMNI_ACTION_PROTOCOL=tools` | Add `BIOMNI_ECHO_REASONING=1` if the probe recommended it; `BIOMNI_CHAT_COMPAT=1` if it recommended `--chat-compat`. |
| 4 | row 2 + `BIOMNI_KNOWHOW_MODE=reference` | Only if the know-how documents together exceed about 20,000 characters. |

If a row fails with an error, do not try to fix it: note the row, the question number and the error message, and go on with the next row.

## 4. Summarize the traces

From the sable checkout:

```bash
python -m sable_eval traces <row1 dir> <row2 dir> <row3 dir> [<row4 dir>] --out traces_summary.md --json
```

It gives, per row and per question: wall time, model calls, model time, execution time, `load_skill` and `read_note` calls, and the largest input. Questions are shown as hashes, not text.

## 5. Report

Write the report into `PORTING_NOTES.md` and print a short version:

1. A table, rows by questions: correct or not / seconds / model calls / `load_skill` calls.
2. If row 2 is slower than row 1, where the extra time comes from, in numbers: (a) extra model calls for `load_skill`, (b) longer model calls, or (c) code execution.
3. For the question where a know-how procedure should not apply: did any row apply it anyway?
4. Anything that broke (errors, logs or UI that no longer display correctly).

Do not put question text, data values or answers in the printed short version; numbers and yes/no only.

## Rules

- Do not commit or push anything to the sable repository.
- Never write API keys or tokens into code or files; keep them in environment variables.
- One change per row. Do not edit the agent's prompts, know-how or tools in this task.
