# Step 3a: where do the "invisible" tokens go? 2026-12-07

Status: not explained. Native tool calls are not the cause; a plain request shows no missing tokens; this rerun produced no 200+ token rejected reply to examine.

Server: `llama-server -m Inkling-2-Mini-Uncensored-AD-Q4_K.gguf --jinja -ngl 99 -c 65536 -np 1 --host 127.0.0.1 --port 8090 --reasoning-effort low`; version 1.1.0, build 12774, commit 171527522 (AppleClang, Darwin arm64). Not restarted or reconfigured.

## Rerun: skills, core subset, guards, tool-call records

8/9 passed, 3 to 9 calls per task except the failure. Failure: t12_knowhow_clean, 13 calls, budget exceeded (no stats are recorded for a budget error). Rejected replies in the log: 16. Runaway: 0. Capped: 0.

| Run | Pass | Rejected replies |
|---|---|---|
| skills guard2 | 8/9 (t13 budget) | 8 recorded, 26 log lines across skills and legacy |
| skills guard3 | 8/9 (t12 budget) | 16 log lines, 8 stored samples |

The same tasks (t12, t13) alternate in failing by one call over the budget between runs, which looks like run-to-run variance at the 12-call limit, not a systematic regression.

## Question: do the rejected replies carry native tool calls?

No. All 16 rejected replies in the log show `tool_calls=[]` and `finish_reason=stop`; none of the 8 stored samples has tool calls. Their output-token counts range from 43 to 188, so this run had no reply with 200+ output tokens; the original oddity (300+ tokens, almost no visible text) did not recur and could not be inspected directly. Visible text versus tokens in this run: for example 135 tokens with 153 reasoning characters and no content, which is in line with roughly 1 to 3 characters per token, so the short replies here are not obviously missing tokens.

## Raw request

One request to `/v1/chat/completions` (short system prompt asking for reasoning plus `<execute>` or `<solution>`, one task question, `max_tokens` 2048, no stop), repeated 4 times. Full JSON of the first: `2026-12-07-inkling-2-mini-raw-request.json`.

| Call | finish_reason | completion_tokens | content chars | reasoning_content chars | tool_calls |
|---|---|---|---|---|---|
| 1 | stop | 300 | 427 | 653 | 0 |
| 2 | stop | 350 | 457 | 760 | 0 |
| 3 | stop | 285 | 355 | 735 | 0 |
| 4 | stop | 323 | 352 | 787 | 0 |

About 3.5 characters per token in content plus reasoning combined, so the server accounts for its tokens here: nothing is dropped by the server on a plain request. Both `content` and `reasoning_content` are returned.

## Reading

- The hypothesis "the model answers with a native tool call" is rejected.
- A server that drops tokens is not supported either, at least for a plain request.
- What remains: the earlier oddity may come from the agent path (message history, `chat_compat` client-side stop handling) or from how the record counts reasoning characters; it has not reappeared in the last run. Cheapest next step if it matters: log the full raw response of any rejected reply with 200+ output tokens and under 250 characters of reasoning plus content, then reproduce with that exact message history.
- This does not justify `action_protocol="tools"` by itself. The measured malformed turns are short, empty or tag-less replies that are recovered by the correction message and cost calls (about one per task).
