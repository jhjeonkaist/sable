# 2026-12-06 · Inkling 2 Mini · skills vs legacy

Status: done. All runs finished; nothing is waiting on the user except the Step 3 decision (proposal at the end).

## Summary (all 20 tasks)

| | legacy (retriever on) | skills |
|---|---|---|
| Passed | **16/20** | **20/20** |
| basic / sql / tool / knowhow / multistep / robust | 3/3 · 4/6 · 1/2 · 2/2 · 3/3 · 3/4 | 3/3 · 6/6 · 2/2 · 2/2 · 3/3 · 4/4 |
| Wall time, all 20 tasks | 3.98 h | 0.77 h |
| Paired, 16 tasks both passed: seconds per task | 211 | 136 |
| … LLM calls per task | 6.7 | 5.8 |
| … input tokens per task | 25,252 | 48,980 |
| … output tokens per task | 975 | 693 |
| … malformed turns per task | 1.1 | 0.9 |

Kernel executor check (skills, 3 tasks): 3/3, neutral.

Main findings:

1. **Skills mode is at least as accurate and much faster.** It never lost a task that legacy passed. Its speed comes mainly from skipping the retrieval call (about 2 minutes of prompt processing per task), plus fewer output tokens; not from a smaller prompt.
2. **Skills mode uses about twice the input tokens.** With the retriever on, legacy's agent prompt holds only the few selected resources (about 7,000 characters per call); skills mode always carries its catalog (about 30,000).
3. **Runaway generation is the dominant failure and cost.** 17 of 299 LLM calls (6%) ran to A1's 8,192-token output cap; they took 149 of 186 minutes of generation time (80%). No call landed between 2,000 and 8,000 tokens: a call either finishes short or runs away. The 17 came in three episodes (legacy t11, t07, t09), each a run of 5 or 6 consecutive capped calls; once a task runs away, the retries run away too. A capped call ends without a tag, so it also counts as a malformed turn.
4. **Malformed turns are frequent but mostly non-fatal** (about 1 per task in both modes), except when they come from runaway generation.

### Failure classification (all 20 tasks)

| Cause | legacy | skills |
|---|---|---|
| Skill not loaded | – | 0 |
| Wrong tool use | 0 | 0 |
| Tag/format errors, fatal (11 consecutive malformed turns, t07) | 1 | 0 |
| Reasoning error (t18: confirmed `ph` is absent but kept re-querying instead of answering) | 1 | 0 |
| Context overflow | 0 | 0 |
| Timeout from runaway generation (t11, t09) | 2 | 0 |
| Protocol/server error | 0 | 0 |

The t07 format failure is itself runaway generation: 6 of its 13 calls hit the cap (49,797 output tokens). So 3 of the 4 legacy failures trace back to runaway generation.

Caveats: one model, one run per configuration, 20 tasks. That all runaway episodes fell in legacy runs may be chance; four failures out of twenty are not enough to call legacy worse on accuracy. The speed and token differences are consistent across tasks.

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

### Failure classification, core subset only (see the summary for all 20)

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

## Remaining 11 tasks, legacy mode

Report: `2026-12-06-inkling-2-mini-legacy-rest.json`. **8/11 passed**, so legacy passes **16/20** overall.

| Task | Category | Pass | Calls | Output tok | Malformed | Seconds | Cause |
|---|---|---|---|---|---|---|---|
| t02_csv_mean | basic | yes | 4 | 344 | 0 | 161 | |
| t03_csv_groupby | basic | yes | 4 | 469 | 0 | 169 | |
| t05_sql_sequence | sql | yes | 5 | 538 | 0 | 168 | |
| t07_maint_diff | sql | **no** | 13 | 49,797 | 11 | 3,461 | Call budget: 11 malformed turns in a row, 6 calls ran to the 8,192-token cap |
| t08_outlier | sql | yes | 7 | 989 | 1 | 209 | |
| t09_operator_fails | sql | **no** | – | – | – | 3,600 | Timeout: 6 consecutive calls at the 8,192-token cap (server log) |
| t14_report_file | multistep | yes | 6 | 884 | 1 | 218 | |
| t16_mad | multistep | yes | 7 | 995 | 1 | 201 | |
| t18_missing_metric | robust | **no** | 13 | 2,068 | 1 | 282 | Call budget: found that only od600/viability/yield exist, then kept re-querying and listing the data-lake folder instead of answering |
| t19_most_missing | robust | yes | 5 | 553 | 0 | 174 | |
| t20_duration | robust | yes | 8 | 1,166 | 2 | 218 | |

Skills mode answered t18 correctly ("no `ph` measurements exist … only od600, viability and yield").

## Decisions taken without the user (overnight run)

- The first two report JSONs were committed with absolute local log paths (the local home directory). Replaced with `~/` in a follow-up commit; the earlier commits still contain them. Rewriting pushed history needs a force push, so that is left to the user.
- Installing `matplotlib` (needed by `tests/test_executor.py::test_plots_become_images`) was deferred until the core runs and the kernel check finished, so all three configurations ran in the same environment. Installed afterwards: the sable suite now passes 47/47. The remaining-11 runs below have matplotlib installed; none of the eval tasks use it.
- The test server was stopped after the last run (it holds about 17 GB). To restart it: `llama-server -m <Inkling-2-Mini Q4_K gguf> --jinja -ngl 99 -c 65536 -np 1 --host 127.0.0.1 --port 8090 --reasoning-effort low`.
- Legacy is about 4 minutes per task (without runaway calls), so the remaining 11 tasks run in **both** modes, skills first, to complete the 20-task comparison.

## Proposal: what Step 3 should do first

Against the criteria in CLAUDE.md ("What the numbers decide"):

| Criterion | Result on this model | Consequence |
|---|---|---|
| Skills mode loses on `knowhow` or `tool` tasks | No. Skills 4/4 on these, legacy 3/4. The model loads skills when a task needs them and skips them otherwise. | No skill-description work needed before Step 3. Step 1 meets its acceptance criterion (no regression) on this model. |
| Many malformed turns | About 1 per task in both modes. Usually recovered on the next call; fatal once (t07), and there it was caused by runaway generation. | A protocol problem, but secondary to runaway generation. |
| Context overflow or long runs on `multistep` | No overflow (largest prompt about 51,000 characters, legacy's retrieval call; agent turns at most about 42,000; context 65,536 tokens); multistep 3/3 in both modes. | Context compaction can wait. |
| Kernel worse than in-process | No (3/3, similar calls and time). | Nothing to investigate. |

Proposed order:

1. **Guard the loop against runaway and repeated malformed turns** (small, first). Runaway calls caused 3 of 4 failures and 80% of generation time, and never produced usable output.
   - Make the per-call output cap configurable (it is hard-coded to 8,192 in `biomni/llm.py`). No useful call on this model exceeded 2,000 tokens; a 2,048 cap would have cut about 110 of the 149 runaway minutes. Default unchanged; opt-in like the other switches.
   - Do not send a rejected (tag-less or capped) reply back in the history; send only the correction message. Today the rejected reply stays in the context, and in all three episodes the next calls ran away again.
   - Stop or reset after N consecutive malformed turns instead of spending the whole call budget (t07 spent 11).
   - Log each rejected reply and the size of its reasoning, so malformed turns can be explained. The rejected replies are not visible in today's logs.
2. **Then `action_protocol="tools"`**, measured with the same setup, to see whether native tool calls remove the remaining short malformed turns. First check that llama-server's tool calling works with Inkling's chat template. Keep the XML protocol as the default.
3. **Later: a smaller skills catalog.** Skills mode sends about twice the input tokens of legacy-with-retriever. This matters less on hosted models with prompt caching. Worth a look, not urgent.
4. **Defer** context compaction and `delegate`: nothing in these runs needs them yet.

Before fixing the order, run the core subset on the models the downstream agent actually uses. These local numbers are a stress test for a small reasoning model; the runaway behaviour may be specific to it.
