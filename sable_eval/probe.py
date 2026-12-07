"""Check what an OpenAI-compatible endpoint supports, before spending time on eval runs.

    python -m sable_eval probe --llm MODEL --base-url URL --api-key-env VAR

Each check sends one or two small requests. The result says which sable_eval flags fit the
endpoint (--chat-compat, --action-protocol tools, --tool-choice required).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

EXECUTE_CODE = {
    "type": "function",
    "function": {
        "name": "execute_code",
        "description": "Run Python code and return its printed output.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
    },
}
FINISH = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Give the final answer.",
        "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
    },
}


def _client(args):
    from openai import OpenAI

    key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    return OpenAI(base_url=args.base_url, api_key=key or "EMPTY", timeout=args.timeout, max_retries=0)


def _msg(resp) -> dict:
    data = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
    choice = (data.get("choices") or [{}])[0]
    m = choice.get("message") or {}
    return {
        "content": m.get("content") or "",
        "reasoning": m.get("reasoning_content") or m.get("reasoning") or "",
        "tool_calls": m.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage") or {},
    }


def _err(e: Exception) -> str:
    text = f"{type(e).__name__}: {e}"
    return text[:400]


def run_probe(args) -> dict:
    client = _client(args)
    model = args.llm
    checks: dict[str, dict] = {}

    def check(name, fn):
        t0 = time.time()
        try:
            res = fn()
            res.setdefault("ok", True)
        except Exception as e:  # noqa: BLE001 - every failure is a finding
            res = {"ok": False, "error": _err(e)}
        res["seconds"] = round(time.time() - t0, 2)
        checks[name] = res
        mark = "ok  " if res["ok"] else "FAIL"
        detail = res.get("note") or res.get("error") or ""
        print(f"{mark} {name:22} {res['seconds']:>6}s  {detail}", flush=True)

    def models():
        ids = [m.id for m in client.models.list().data]
        found = model in ids
        return {"ok": found, "models": ids[:50], "note": "model listed" if found else f"'{model}' not in {ids[:10]}"}

    def chat():
        r = _msg(client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Reply with the single word OK."}], max_tokens=args.max_tokens))
        return {
            "ok": bool(r["content"].strip()),
            "content": r["content"][:200],
            "reasoning_chars": len(r["reasoning"]),
            "usage": r["usage"],
            "note": f"content={r['content'][:40]!r}, reasoning={len(r['reasoning'])} chars",
        }

    def consecutive_assistant():
        msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Compute 2+3 with code."},
            {"role": "assistant", "content": "<execute>print(2+3)</execute>"},
            {"role": "assistant", "content": "<observation>5</observation>"},
        ]
        r = _msg(client.chat.completions.create(model=model, messages=msgs, max_tokens=args.max_tokens))
        return {"ok": True, "note": "two assistant messages in a row accepted", "content": r["content"][:200]}

    def stop_sequences():
        msgs = [
            {"role": "system", "content": "Wrap code in <execute></execute> tags. Never explain."},
            {"role": "user", "content": "Write code that prints 7, inside <execute> tags."},
        ]
        r = _msg(client.chat.completions.create(model=model, messages=msgs, max_tokens=args.max_tokens, stop=["</execute>", "</solution>"]))
        ok = "<execute>" in r["content"]
        note = "tag survives server-side stop" if ok else (
            "content has no <execute> with server-side stops"
            + (" (reasoning present: the stop may have hit the reasoning)" if r["reasoning"] else "")
        )
        return {"ok": ok, "note": note, "content": r["content"][:200], "reasoning_chars": len(r["reasoning"])}

    def tool_call():
        msgs = [{"role": "user", "content": "Use the execute_code function to print 2+2. Do not answer in text."}]
        r = _msg(client.chat.completions.create(model=model, messages=msgs, tools=[EXECUTE_CODE, FINISH], max_tokens=args.max_tokens))
        calls = r["tool_calls"]
        parsed = False
        if calls:
            try:
                json.loads(calls[0]["function"]["arguments"] or "{}")
                parsed = True
            except Exception:
                parsed = False
        note = f"{len(calls)} call(s), arguments {'valid' if parsed else 'not valid'} JSON" if calls else (
            "no tool call; content=" + repr(r["content"][:80])
        )
        return {"ok": bool(calls) and parsed, "note": note, "tool_calls": calls[:2], "finish_reason": r["finish_reason"]}

    def tool_roundtrip():
        msgs = [
            {"role": "user", "content": "Use execute_code to print 2+2, then call finish with the result."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_probe1", "type": "function", "function": {"name": "execute_code", "arguments": json.dumps({"code": "print(2+2)"})}}]},
            {"role": "tool", "tool_call_id": "call_probe1", "content": "4"},
        ]
        r = _msg(client.chat.completions.create(model=model, messages=msgs, tools=[EXECUTE_CODE, FINISH], max_tokens=args.max_tokens))
        names = [c["function"]["name"] for c in r["tool_calls"]]
        return {"ok": True, "note": f"tool result accepted; next: {names or repr(r['content'][:60])}"}

    def reasoning_echo():
        msgs = [
            {"role": "user", "content": "Use execute_code to print 2+2, then call finish with the result."},
            {"role": "assistant", "content": "", "reasoning_content": "I should run the code first.", "tool_calls": [
                {"id": "call_probe2", "type": "function", "function": {"name": "execute_code", "arguments": json.dumps({"code": "print(2+2)"})}}]},
            {"role": "tool", "tool_call_id": "call_probe2", "content": "4"},
        ]
        client.chat.completions.create(model=model, messages=msgs, tools=[EXECUTE_CODE, FINISH], max_tokens=args.max_tokens)
        return {"ok": True, "note": "reasoning_content on an assistant turn accepted"}

    def tool_choice_required():
        msgs = [{"role": "user", "content": "What is 2+2?"}]
        r = _msg(client.chat.completions.create(model=model, messages=msgs, tools=[EXECUTE_CODE, FINISH], tool_choice="required", max_tokens=args.max_tokens))
        ok = bool(r["tool_calls"])
        return {"ok": ok, "note": "a call was forced" if ok else "accepted, but no call came back"}

    check("models", models)
    check("chat", chat)
    check("consecutive_assistant", consecutive_assistant)
    check("stop_sequences", stop_sequences)
    check("tool_call", tool_call)
    check("tool_roundtrip", tool_roundtrip)
    check("reasoning_echo", reasoning_echo)
    check("tool_choice_required", tool_choice_required)

    flags = []
    if not checks["consecutive_assistant"]["ok"] or not checks["stop_sequences"]["ok"]:
        flags.append("--chat-compat")
    tools_ok = checks["tool_call"]["ok"] and (checks["tool_roundtrip"]["ok"] or checks["reasoning_echo"]["ok"])
    echo = checks["tool_call"]["ok"] and not checks["tool_roundtrip"]["ok"] and checks["reasoning_echo"]["ok"]
    recommendation = {
        "flags_for_every_run": flags,
        "tools_protocol": tools_ok,
        "tool_choice_required": tools_ok and checks["tool_choice_required"]["ok"],
        "echo_reasoning": echo,
        "reasoning_returned": checks["chat"].get("reasoning_chars", 0) > 0,
    }
    print()
    print("Flags for every run: " + (" ".join(flags) if flags else "(none)"))
    print("Tools protocol (--action-protocol tools): " + ("usable" if tools_ok else "NOT usable on this endpoint"))
    if echo:
        print("Tools protocol needs --echo-reasoning (tool turns are rejected without the reasoning text)")
    if tools_ok:
        print("--tool-choice required: " + ("usable" if recommendation["tool_choice_required"] else "not supported"))
    print("Reasoning text returned: " + ("yes" if recommendation["reasoning_returned"] else "no"))
    report = {"model": model, "checks": checks, "recommendation": recommendation, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, default=str))
        print(f"Report: {args.out}")
    return report
