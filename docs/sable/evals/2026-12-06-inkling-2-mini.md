# 2026-12-06 · Inkling 2 Mini · skills vs legacy

Status: skills core subset done (9/9). Legacy core subset running.

## Setup

- Model: Inkling 2 Mini (Q4_K GGUF), local llama.cpp `llama-server`, context 65,536, one slot, `--jinja --reasoning-effort low`. About 18 tok/s generation on the test machine.
- Low effort: one short coding call used 241 completion tokens (136 reasoning, 98 content) and took 13 s. At the default effort, calls ran to A1's 8,192-token cap (about 9 minutes each); see `2026-12-06-inkling-2-mini-smoke.md`.
- Harness: `sable_eval run --chat-compat --timeout 3600 --max-llm-calls 12 --jobs 1`, tool retriever **on** (Biomni default; matches the downstream agent's setting).
- Core subset (9 of 20 tasks): `t01_primes, t04_sql_count, t06_first_fail, t10_spec_tool, t11_alias_tool, t12_knowhow_clean, t13_knowhow_drift, t15_multihop, t17_wrong_table`.
- Smoke rerun with `--chat-compat`: 2/2 passed (t01, t04), about 100 s per task.

## Skills mode, in-process executor

Report: `2026-12-06-inkling-2-mini-skills-inproc.json`. **9/9 passed**, mean 143 s per task, 6.9 LLM calls, 58,415 input tokens and 744 output tokens per task, peak prompt 33,293 characters.

| Task | Category | Pass | Calls | Input tok | Malformed | `load_skill` calls | Seconds |
|---|---|---|---|---|---|---|---|
| t01_primes | basic | yes | 3 | 23,108 | 1 | 0 | 98 |
| t04_sql_count | sql | yes | 6 | 47,762 | 2 | 0 | 126 |
| t06_first_fail | sql | yes | 4 | 32,464 | 0 | 0 | 111 |
| t10_spec_tool | tool | yes | 10 | 83,090 | 2 | 2 | 149 |
| t11_alias_tool | tool | yes | 8 | 64,317 | 0 | 3 | 116 |
| t12_knowhow_clean | knowhow | yes | 10 | 99,064 | 3 | 1 | 239 |
| t13_knowhow_drift | knowhow | yes | 8 | 65,531 | 2 | 2 | 161 |
| t15_multihop | multistep | yes | 9 | 78,496 | 1 | 0 | 165 |
| t17_wrong_table | robust | yes | 4 | 31,900 | 0 | 0 | 121 |

Observations:

- The model loads skills when the task needs them (tool and know-how tasks) and does not load them for plain coding/SQL tasks.
- **Malformed turns: 11 in 9 tasks (1.2 per task).** Every one came right after an `<observation>`. A1 logs nothing for the bad reply, which suggests an empty or tag-less content (all output in `reasoning_content`). Each costs a full extra LLM call. Not yet confirmed token by token.
- Calls per task are high for simple tasks (t10: 10 calls) partly because of these retries.

## Decisions taken without the user (overnight run)

- Installing `matplotlib` (needed by `tests/test_executor.py::test_plots_become_images`) was deferred until the core runs and the kernel check finish, so all three configurations run in the same environment.
