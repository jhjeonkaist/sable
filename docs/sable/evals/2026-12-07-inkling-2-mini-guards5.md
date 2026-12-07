# Step 3a: runaway-only stubs, and an unguarded rerun, 2026-12-07

Status: measured. With stubs only for runaway replies the guard is as good as an unguarded run (8/9 vs 8/9), and the unguarded baseline itself varies between runs (9/9 earlier, 8/9 now). Step 3a can be recorded as measured, no regression; its one real effect here is the runaway cap, which fired for the first time.

Setup: skills, core subset, chat-compat, low reasoning effort, 12-call budget. `skills-guard5` adds `--loop-guard --max-output-tokens 2048` (the guard stubs only runaway replies; short and empty replies stay in the history with the upstream correction). `skills-noguard2` has no guard options. Server: same flags as before (`--jinja -ngl 99 -c 65536 -np 1 --reasoning-effort low`, build 12774), restarted by the user's approval.

## Results (one run each)

| Run | Pass | Calls | Malformed turns | Rejected | Capped (runaway) | s/task | Input tok | Failure |
|---|---|---|---|---|---|---|---|---|
| skills, unguarded (first comparison) | 9/9 | 62 | 11 | - | - | 143 | 525,732 | - |
| skills, guard2 | 8/9 | 65 | 8 | 8 | 0 | 159 | 573,804 | t13 budget |
| skills, guard3 | 8/9 | - | - | 16 (log) | 0 | - | - | t12 budget |
| skills, guard4 (targeted empty text, stubs for all) | 6/9 | 71 | - | 28 | 0 | 145 | 578,541 | t10, t11, t12 budget |
| **skills, guard5** | **8/9** | 56 | 13 | 14 (empty 6) | 3 | 188 | 475,250 | t11 (guard stop after 2 runaway replies) |
| **skills, unguarded rerun (noguard2)** | **8/9** | 63 | 8 | n/a (not logged) | 0 | 152 | 520,120 | t13 budget (13 calls, 0 malformed turns) |

Longest streak of consecutive rejected replies (counted from logs): guard2 3, guard3 5, guard4 10, guard5 4.

## Reading

- **The stub was the likely cause of guard4's losses.** Stubbing only runaway replies cut empty replies from 26 (guard4) to 6 and removed the budget failures caused by streaks. The model's own empty replies still come in streaks of up to 4, so the stub is not the whole story, but the pattern "discarded reply replaced by a stub, then more empty replies" is gone.
- **The unguarded baseline is not stable**: 9/9 first, 8/9 on the rerun (t13 exceeded the budget with no malformed turn: a genuine long path, not a protocol slip). With one run per configuration, guard5 (8/9) and noguard2 (8/9) are indistinguishable; the earlier 9/9 vs 7/9 and 6/9 differences between guarded and unguarded runs were partly noise and partly the stub.
- **The runaway cap fired for the first time.** guard5 had 3 capped replies (finish_reason=length, 2,048 tokens, 3,900 to 5,300 characters of reasoning, no tag): two in t11 (the second ended the run through the 2-runaway stop, so t11 counts as failed with `S-South` missing) and one in t15 (stubbed, recovered, passed). In the unguarded rerun no call ran away. These tasks took 338 s and 349 s with the guard, against 129 to 184 s unguarded, so the cap cost time here rather than saving it; with an 8,192-token cap an unguarded runaway would have cost far more (see the first comparison), which this run did not test.
- **Cost:** guard5 used fewer input tokens (475k vs 520k to 575k) mainly because t11 stopped early.
- **Decision rule outcome:** "about as good as unguarded: the stub was the cause. Record Step 3a as measured and done (default off; its benefit is the runaway cap)". The stop after 2 runaway replies is the only guard behaviour that decided an outcome, and it ended a run that the unguarded rerun solved in 8 calls; whether the runaway in t11 would have recovered if allowed one more try is unknown.
- `action_protocol="tools"` remains an open option for this model (empty and tag-less turns are still about one per task and cost calls), but it is not forced by these numbers: the unguarded baseline has them too and passes 8 or 9 of 9.
