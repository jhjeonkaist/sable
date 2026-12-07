# Step 3a (loop guards) on Inkling 2 Mini, 2026-12-07

Status: measured. Guards did not show a benefit on this model and cost two skills/legacy tasks; see "Findings".

Setup: same as the first comparison (llama-server, `--reasoning-effort low`, `--chat-compat`, retriever on, 12-call budget, core subset) plus `--loop-guard --max-output-tokens 2048`.

## Results (core subset, 9 tasks)

| Run | Pass | s/task | LLM calls | malformed | rejected | capped | input tok |
|---|---|---|---|---|---|---|---|
| skills, unguarded | 9/9 | 143 | 62 | 11 | - | - | 525,732 |
| skills, guard | 7/9 | 145 | 62 | 9 | 10 | 0 | 512,118 |
| legacy, unguarded | 8/9 | 607 | 61 | 12 | - | - | 232,854 |
| legacy, guard | 8/9 | 218 | 64 | 11 | 12 | 0 | 245,529 |
| legacy, guard, earlier 4 failures (t07, t09, t11, t18) | 4/4 | 204 | 28 | 3 | 3 | 0 | 99,288 |

Legacy's time drop (607 to 218 s/task) comes from the unguarded run having runaway calls; no call hit the cap this time, so the cap itself was not exercised. Run-to-run variance is not measured (single run each).

## Failures

| Run / task | Category | Notes |
|---|---|---|
| skills-guard t12_knowhow_clean | call budget | Computed the right mean (0.8366) but used 13 calls. |
| skills-guard t13_knowhow_drift | guard stop (malformed turns) | 3 consecutive empty replies, loop stopped. |
| legacy-guard t12_knowhow_clean | guard stop (malformed turns) | 3 consecutive empty replies, loop stopped. |

For both guard stops the reported "answer" was 3.0: the number in the stop message ("3 consecutive replies") was picked up as the solution. A fix is needed: the stop message must not contain digits, or the harness must treat a guard stop as no answer.

## What the rejected samples show

22 samples across runs (`rejected_samples`):

- Most are empty content: `chars=0`, `finish_reason=stop`, 45-404 output tokens. The model produced reasoning only, then ended with no visible content.
- A few are one-line prose without a tag ("I'll inspect the database schema first."), 39-78 chars.
- None were runaway or capped.

## Findings

1. Runaway generation did not occur, so the output cap is untested. Keep it; do not claim a benefit yet.
2. The dominant malformed turn on this model is empty content after reasoning, not a bad tag format. Native tool calling (`action_protocol="tools"`) is unlikely to fix empty replies by itself; check first whether llama-server's chat template drops content when reasoning ends (server-side), or whether a plain retry or a larger reasoning budget helps.
3. Stopping after 3 consecutive malformed replies cost two tasks that unguarded runs recovered from. For this model N=3 is too low, or the stop should only apply to capped/runaway replies, not to empty ones.
4. Skills kept its input-token cost (about twice legacy).
