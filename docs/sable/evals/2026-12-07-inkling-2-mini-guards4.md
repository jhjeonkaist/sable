# Step 3a: targeted correction for empty replies, 2026-12-07

Status: measured. The new correction text did not help on this model: 6/9 (guard2: 8/9, guard3: 8/9), three budget failures, longer streaks of empty replies. Per the decision rule, the XML protocol itself looks like the problem for this model; next is `action_protocol="tools"` (cloud session).

Setup: same as guard3 (skills, core subset, `--loop-guard --max-output-tokens 2048`, chat-compat, low reasoning effort, 12-call budget); only the correction text for empty replies changed (`EMPTY_CORRECTION_TEXT`). Server unchanged (build 12774, commit 171527522, see the guard3 record).

## Results (one run each)

| Run | Pass | Calls | Rejected | Empty | s/task | Failures |
|---|---|---|---|---|---|---|
| skills, unguarded (first comparison) | 9/9 | 62 | - | - | 143 | - |
| skills, guard2 | 8/9 | 65 | 8 (stats partly lost) | - | 159 | t13 budget |
| skills, guard3 | 8/9 | - | 16 in log (8 stored) | - | - | t12 budget |
| skills, guard4 | 6/9 | 71 | 28 | 26 | 145 | t10, t11, t12 budget |

Per task in guard4 (calls / rejected, all rejected empty except where noted): t10 13/6, t11 13/9, t12 13/10, t13 7/1, t06 5/1 (prose), t17 6/1 (prose); t01, t04, t15 had none. Runaway: 0, capped: 0. Stats are now kept for failed runs, so these are the first complete counts.

## Question: after an empty reply, is the next reply valid?

Streaks of consecutive rejected replies, counted from the logs (rough count; guard2 and guard3 logs lost some stats on budget errors, so their streaks are undercounted):

| Run | Rejected in log | Streak lengths (length: how many) |
|---|---|---|
| guard2 | 16 | 1: 8, 2: 1, 3: 2 |
| guard3 | 16 | 1: 9, 2: 1, 5: 1 |
| guard4 | 28 | 1: 4, 2: 1, 3: 1, 4: 1, 5: 1, 10: 1 |

With the targeted text, empty replies came in longer streaks (one of 10) and three tasks ran out of budget; single empty replies that recover on the next call became rarer. The three failing tasks are the ones that depend on the model producing a long plan or reading a skill. With one run per configuration this is not a statistical result, but it points the wrong way and gives no support for keeping the new text.

## Reading

- Naming the missing step and asking for one `<execute>` block does not make this model produce the block. Once the model starts emitting empty turns it tends to keep doing so; the text of the correction is not what decides it.
- Together with the earlier findings (no tag in the reasoning, no native tool calls, no tokens dropped by the server on a plain request, no runaway calls), the remaining explanation is that this model ends its turn after a short plan when asked for the XML tag protocol. That is a reason to try the native tool-calling protocol (`action_protocol="tools"`), with the XML protocol kept as the default.
- Whether `EMPTY_CORRECTION_TEXT` should stay: not supported by this measurement; consider reverting to the generic text unless a rerun shows otherwise.
- Step 3a as a whole: no guard stop and no capped call occurred in any guard run, so the output cap and runaway stop remain unexercised; the measured benefit of 3a on this model is nil, and the empty-reply correction is negative.
