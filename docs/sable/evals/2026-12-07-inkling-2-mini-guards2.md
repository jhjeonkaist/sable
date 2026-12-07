# Step 3a, revised stop rule, on Inkling 2 Mini, 2026-12-07

Status: measured. The revised rule removed the guard-caused failures, but the remaining malformed turns are not explained by a tag hidden in the reasoning. Next: find where the "missing" tokens of some empty replies go, before building any fallback or `action_protocol="tools"`.

Setup as in the first guard run (core subset, `--loop-guard --max-output-tokens 2048`), with the revised rule: stop only after 2 consecutive runaway replies.

## Results (core subset, 9 tasks, one run each)

| Run | Pass | s/task | LLM calls | malformed | rejected | runaway | capped | input tok |
|---|---|---|---|---|---|---|---|---|
| skills, unguarded (first comparison) | 9/9 | 143 | 62 | 11 | - | - | - | 525,732 |
| skills, guard (N=3 on any malformed) | 7/9 | 145 | 62 | 9 | 10 | - | 0 | 512,118 |
| skills, guard2 | 8/9 | 159 | 65 | 8 | 8 | 0 | 0 | 573,804 |
| legacy, unguarded | 8/9 | 607 | 61 | 12 | - | - | - | 232,854 |
| legacy, guard | 8/9 | 218 | 64 | 11 | 12 | - | 0 | 245,529 |
| legacy, guard2 | 8/9 | 217 | 62 | 10 | 10 | 0 | 0 | 235,026 |

Counts for failed tasks are partly missing (a budget error records no rejected stats), so the skills guard2 totals undercount t13.

## Failures

| Run / task | Category | Notes |
|---|---|---|
| skills-guard2 t13_knowhow_drift | call budget | 13 calls. Two stretches of three consecutive empty replies, each answered by a correction message; no runaway, so no guard stop. |
| legacy-guard2 t11_alias_tool | wrong answer | Missing `S-South`. Two short no-tag replies earlier; the answer itself was incomplete. Not caused by the guard. |

Guard stops: none. The digit bug in the stop message was fixed earlier and was not triggered.

## Question: is the answer sitting in the reasoning?

No. `reasoning_has_tag` was False in all 18 stored samples and in every one of the 26 rejected-reply log lines from these two runs. Typical reasoning is one short planning line, for example "Need to call lookup_spec and query SQLite." The model then ends the turn with empty content (16 of 26) or a one-line plan in prose ("I'll inspect the database schema first.") and no tag. A reasoning fallback would recover nothing, so it is not worth building.

## Open point: tokens that are not visible

8 of the 26 rejected replies report more than 200 output tokens, and 5 of those show fewer than 250 characters of reasoning and 0 characters of content (for example 331 output tokens, 24 reasoning characters, no content). That is far fewer visible characters than tokens. Possible causes, none checked: server-side handling of the reasoning/content split, the client-side stop handling in `chat_compat`, or content the server never returned. Check one such call directly against the server (raw response, `usage`) before the next change.

## Reading

- The revised rule fixes the self-inflicted failures of the first guard run (t12 passes in both modes now); skills is still 8/9 vs 9/9 unguarded, a one-task difference with a single run each, so no regression can be claimed or ruled out.
- No runaway call occurred in either guard run, so the output cap has still not been exercised. Keep it opt-in.
- Malformed turns remain about 1 per task and are recovered by the correction message; they cost calls (t12, t13 sit at the 12-call budget).
- `action_protocol="tools"` is still unjustified by these numbers: the failure is empty or tag-less turns, and native tool calls may not change that. Investigate the unexplained tokens first.
