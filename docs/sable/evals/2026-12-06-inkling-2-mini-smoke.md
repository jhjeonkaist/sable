# 2026-12-06 · Inkling 2 Mini · smoke test (t01, t04)

Local llama.cpp `llama-server`, Inkling 2 Mini (26.4B total / 3.4B active, always-on reasoning), context 65,536, about 15.6 tokens/s generation on the test machine. Configuration: skills mode, in-process executor.

Result: no task completed. None of the failures were the model producing wrong answers; all three are protocol or budget problems.

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | t01: HTTP 400 on the second LLM call | A1 appends each `<observation>` as an **assistant** message right after the assistant's `<execute>` turn. llama-server rejects consecutive assistant messages before the model sees them. Hosted OpenAI/Anthropic APIs accept or merge them, which is why upstream never hit this. | `chat_compat=True`: observations sent as user messages, consecutive same-role messages merged (state unchanged). |
| 2 | Empty `content` (seen with curl) | llama-server applies stop strings (`</execute>`, `</solution>`) to the whole output, reasoning included. When the model quotes a tag while thinking ("I should wrap code in `<execute>...</execute>`"), generation stops there. Inkling's template keeps reasoning on; `--reasoning off`, budget 0 and effort none did not disable it (budget 0 looped on special tokens). | `chat_compat=True`: no stop sent to the server; the client keeps the reply up to the first `</execute>` / `</solution>`. |
| 3 | t04: 1800 s timeout with no reply | Each call ran to A1's 8,192-token output cap (about 9 minutes at 15.6 tok/s). Probably long reasoning; not verified token by token. | Run the server with low reasoning effort; raise per-task timeout; smaller task subset first. |

Reasoning does **not** leak into `content`: llama-server returns it in `reasoning_content`, which LangChain ignores.

Next: rerun with `--chat-compat` and low reasoning effort on a core subset (see CLAUDE.md, "Next job").
