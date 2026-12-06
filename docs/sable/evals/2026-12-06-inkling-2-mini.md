# 2026-12-06 · Inkling 2 Mini · skills vs legacy

Status: core subset done: skills 9/9, legacy 8/9, kernel check 3/3. Skills on all 20 tasks: 20/20. Legacy on the remaining 11 running.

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
- **Malformed turns: 11 in 9 tasks (1.2 per task).** In this run every one came right after an `<observation>` (legacy shows they also happen on the first reply; see below). A1 does not print the rejected reply, so whether it was empty or tag-less is not visible. Each costs a full extra LLM call.
- Calls per task are high for simple tasks (t10: 10 calls) partly because of these retries.

## Legacy mode, in-process executor, tool retriever on

Report: `2026-12-06-inkling-2-mini-legacy.json`. **8/9 passed.** The only change against skills is `t11_alias_tool` (legacy FAIL, skills PASS).

| Task | Category | Pass | Calls | Input tok | Malformed | Seconds |
|---|---|---|---|---|---|---|
| t01_primes | basic | yes | 4 | 17,186 | 1 | 189 |
| t04_sql_count | sql | yes | 6 | 21,212 | 1 | 194 |
| t06_first_fail | sql | yes | 9 | 27,770 | 3 | 204 |
| t10_spec_tool | tool | yes | 10 | 35,767 | 1 | 249 |
| t11_alias_tool | tool | **no** | – | – | – | 3,600 (timeout) |
| t12_knowhow_clean | knowhow | yes | 12 | 60,577 | 4 | 426 |
| t13_knowhow_drift | knowhow | yes | 6 | 22,724 | 0 | 204 |
| t15_multihop | multistep | yes | 9 | 29,315 | 2 | 233 |
| t17_wrong_table | robust | yes | 5 | 18,303 | 0 | 166 |

`python -m sable_eval compare legacy skills-inproc`:

| Metric (mean per task) | legacy | skills-inproc |
|---|---|---|
| Passed | 8/9 | 9/9 |
| LLM calls | 7.6 | 6.9 |
| Input tokens | 29,107 | 58,415 |
| Output tokens | 1,208 | 744 |
| Peak prompt (chars) | 50,541 | 33,293 |
| Malformed turns | 1.5 | 1.2 |
| Seconds (all 9) | 607 | 143 |
| Seconds (excluding t11) | 233 | 146 |

What this shows:

- **With the retriever on, legacy's per-call prompt is small.** The 50,000-character peak is the one retrieval call, which lists every resource. After retrieval (3 tools, 3 libraries in t01), the agent prompt was about 7,000 characters per call, much smaller than skills mode's about 30,000. Legacy therefore uses **half the input tokens** of skills mode. The 181,562-character prompt measured in Step 1 only applies with the retriever off.
- **Legacy is still slower** (233 s vs 146 s per task, excluding t11): the retrieval call costs about 2 minutes of prompt processing (about 11,900 tokens at roughly 95 tok/s on this machine) before the agent starts, and legacy produced more output tokens (more malformed turns and longer replies).
- **t11 failure: runaway generation, not a wrong answer.** The server log shows five consecutive calls that each ran to A1's 8,192-token output cap (8 to 9.5 minutes each) during this task, which used up the 3,600 s budget. The worker log is empty because A1's log is written only when a task ends. Whether the runaway text was reasoning or content is not recorded.
- Malformed turns appear in both modes at similar rates (1.5 vs 1.2 per task). They are not specific to observations: in legacy t01 the very first reply was malformed. A1 does not print the rejected reply, so its content is not visible in the logs.

### Failure classification (legacy + skills)

| Cause | legacy | skills |
|---|---|---|
| Skill not loaded | – | 0 |
| Wrong tool use | 0 | 0 |
| Tag/format errors (fatal) | 0 | 0 |
| Reasoning or arithmetic error | 0 | 0 |
| Context overflow | 0 | 0 |
| Timeout or call budget (runaway generation to the 8,192-token cap) | 1 (t11) | 0 |
| Protocol/server error | 0 | 0 |

Non-fatal cost: malformed turns (an extra LLM call each) in 6 of 8 completed legacy tasks and 6 of 9 skills tasks.

## Kernel executor sanity check (skills mode)

Report: `2026-12-06-inkling-2-mini-skills-kernel.json`. **3/3 passed** (t01_primes, t10_spec_tool, t12_knowhow_clean). No "KernelExecutor: binding tools reported" warnings in the logs.

| Task | Calls (kernel / in-process) | Malformed | Seconds (kernel / in-process) |
|---|---|---|---|
| t01_primes | 2 / 3 | 0 | 93 / 98 |
| t10_spec_tool | 12 / 10 | 3 | 168 / 149 |
| t12_knowhow_clean | 8 / 10 | 1 | 179 / 239 |

The kernel executor is neutral on this sample. Note: t10 under the kernel passed on its 12th call, the call budget, because of 3 malformed turns. A slightly unluckier run would have failed on budget; this is the cost of malformed turns, not of the kernel.

## Remaining 11 tasks, skills mode (completes all 20)

Report: `2026-12-06-inkling-2-mini-skills-rest.json`. **11/11 passed**, so skills mode passes **20/20** on this model. Mean 134 s, 5.3 LLM calls, 0.4 malformed turns per task. These tasks are simpler (basic CSV/SQL, robustness) and needed no skills; malformed turns were rarer (4 in 11 tasks).

| Task | Category | Calls | Malformed | Seconds |
|---|---|---|---|---|
| t02_csv_mean | basic | 3 | 1 | 108 |
| t03_csv_groupby | basic | 3 | 0 | 103 |
| t05_sql_sequence | sql | 4 | 0 | 113 |
| t07_maint_diff | sql | 5 | 0 | 160 |
| t08_outlier | sql | 5 | 0 | 134 |
| t09_operator_fails | sql | 7 | 1 | 141 |
| t14_report_file | multistep | 6 | 0 | 139 |
| t16_mad | multistep | 6 | 1 | 137 |
| t18_missing_metric | robust | 7 | 0 | 173 |
| t19_most_missing | robust | 3 | 0 | 94 |
| t20_duration | robust | 9 | 1 | 172 |

## Decisions taken without the user (overnight run)

- The first two report JSONs were committed with absolute local log paths (the local home directory). Replaced with `~/` in a follow-up commit; the earlier commits still contain them. Rewriting pushed history needs a force push, so that is left to the user.
- Installing `matplotlib` (needed by `tests/test_executor.py::test_plots_become_images`) was deferred until the core runs and the kernel check finished, so all three configurations ran in the same environment. Installed afterwards: the sable suite now passes 47/47. The remaining-11 runs below have matplotlib installed; none of the eval tasks use it.
- Legacy is about 4 minutes per task (without runaway calls), so the remaining 11 tasks run in **both** modes, skills first, to complete the 20-task comparison.
