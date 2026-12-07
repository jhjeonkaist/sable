"""Run one sable_eval task in a fresh process and write a JSON result.

Invoked by the runner as:
    python -m sable_eval.worker --task t01_primes --config cfg.json --out result.json

One process per task keeps A1's module-level REPL namespace from leaking
between tasks and lets the runner kill a task that runs past its timeout.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import sqlite3
import sys
import time
import traceback
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

from sable_eval import fixtures as F
from sable_eval.checks import extract_solution


class BudgetExceeded(RuntimeError):
    pass


class Meter(BaseCallbackHandler):
    """Counts LLM calls and tokens; stops the run past a call budget."""

    raise_error = True

    def __init__(self, max_calls: int):
        self.max_calls = max_calls
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.input_chars = 0
        self.peak_input_chars = 0
        self.capped_calls = 0

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.calls += 1
        if self.max_calls and self.calls > self.max_calls:
            raise BudgetExceeded(f"LLM call budget of {self.max_calls} exceeded")
        chars = sum(len(str(m.content)) for batch in messages for m in batch)
        self.input_chars += chars
        self.peak_input_chars = max(self.peak_input_chars, chars)

    def on_llm_end(self, response, **kwargs):
        for gens in response.generations:
            for g in gens:
                info = getattr(g, "generation_info", None) or {}
                meta = getattr(getattr(g, "message", None), "response_metadata", None) or {}
                if (info.get("finish_reason") or meta.get("finish_reason")) == "length":
                    self.capped_calls += 1
                usage = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                self.input_tokens += usage.get("input_tokens", 0) or 0
                self.output_tokens += usage.get("output_tokens", 0) or 0


def _load(target: str):
    mod, _, attr = target.partition(":")
    obj = importlib.import_module(mod)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _register_tool(agent, tool):
    """Register a fixture tool through the agent's own add_tool, with a fixed schema.

    add_tool normally asks the LLM to write the schema; patching that step keeps
    runs deterministic and avoids an extra model call.
    """
    if isinstance(tool, str):
        func, schema = F.TOOLS[tool], dict(F.TOOL_SCHEMAS[tool])
    else:
        func, schema = tool[0], dict(tool[1])
    module = inspect.getmodule(type(agent).add_tool)
    original = getattr(module, "function_to_api_schema", None)
    module.function_to_api_schema = lambda code, llm: dict(schema)
    try:
        agent.add_tool(func)
    finally:
        if original is not None:
            module.function_to_api_schema = original


def _agent_messages(agent) -> list:
    state = getattr(agent, "_conversation_state", None) or {}
    return list(state.get("messages", []) or [])


def _turn_stats(messages) -> dict:
    executes = malformed = tool_calls = 0
    for m in messages:
        text = str(getattr(m, "content", ""))
        if "<execute>" in text and getattr(m, "type", "") == "ai":
            executes += 1
        calls = getattr(m, "tool_calls", None) or []
        tool_calls += len(calls)
        executes += sum(1 for c in calls if c.get("name") == "execute_code")
        if getattr(m, "type", "") == "human" and (
            "Please follow the instruction" in text or "did not call a function" in text
        ):
            malformed += 1
        elif "repeated parsing errors" in text:
            malformed += 1
    return {"messages": len(messages), "execute_turns": executes, "malformed_turns": malformed, "tool_calls": tool_calls}


def _rejected_stats(agent) -> dict:
    rejected = list(getattr(agent, "rejected_replies", []) or [])
    return {
        "rejected_replies": len(rejected),
        "rejected_samples": [
            {k: (v if k in ("raw_head", "raw_tail") else v[-300:] if k == "reasoning_tail" else v[:200])
             if isinstance(v, str) else v for k, v in r.items()}
            for r in rejected[:8]
        ],
        "rejected_empty": sum(1 for r in rejected if not r.get("chars")),
        "rejected_reasoning_has_tag": sum(1 for r in rejected if r.get("reasoning_has_tag")),
        "rejected_runaway": sum(1 for r in rejected if r.get("runaway")),
        "rejected_with_tool_calls": sum(1 for r in rejected if r.get("tool_calls")),
        "rejected_raw_has_execute": sum(1 for r in rejected if r.get("raw_has_execute")),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text())
    tasks = _load(cfg.get("tasks_module") or "sable_eval.tasks:TASKS")
    task = {t.id: t for t in tasks}[args.task]
    workdir = Path(cfg["workdir_root"]) / task.id
    paths = task.setup(workdir) if task.setup else F.build(workdir)
    result = {"task": task.id, "category": task.category, "passed": False, "error": None}
    t0 = time.time()
    meter = Meter(cfg.get("max_llm_calls", 0))

    try:
        agent_cls = _load(cfg.get("agent", "biomni.agent:A1"))
        kwargs = {
            "path": str(workdir / "_agent_data"),
            "llm": cfg.get("llm"),
            "source": cfg.get("source"),
            "base_url": cfg.get("base_url"),
            "api_key": os.environ.get(cfg["api_key_env"]) if cfg.get("api_key_env") else None,
            "use_tool_retriever": cfg.get("use_tool_retriever", True),
            "expected_data_lake_files": [],
        }
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        kwargs.update(cfg.get("agent_kwargs") or {})
        if cfg.get("traces"):
            kwargs["trace_dir"] = str(workdir / "_traces")
        agent = agent_cls(**kwargs)

        fake = os.environ.get("SABLE_EVAL_FAKE")
        if fake:
            from langchain_core.language_models.fake_chat_models import FakeListChatModel

            script = json.loads(Path(fake).read_text())[task.id]

            class _ScriptedFake(FakeListChatModel):
                def bind_tools(self, tools, **kwargs):  # tools protocol: scripted replies use the tag fallback
                    return self

            agent.llm = _ScriptedFake(responses=script)

        if cfg.get("logprobs") and "logprobs" in getattr(type(agent.llm), "model_fields", {}):
            agent.llm = agent.llm.model_copy(update={"logprobs": True})
        agent.llm.callbacks = [meter]

        for tool in task.tools:
            _register_tool(agent, tool)
        if task.know_how:
            for doc in task.know_how:
                agent.know_how_loader.add_custom_document(**doc)
        agent.configure()

        os.chdir(workdir)
        _log, final = agent.go(task.render(paths))
        answer = extract_solution(str(final))
        result["answer"] = answer[:2000]

        con = sqlite3.connect(paths["db"]) if paths.get("db") else None
        check = task.truth(con, paths)
        if con is not None:
            con.close()
        passed, detail = check(answer, workdir)
        result.update(passed=bool(passed), detail=detail)
    except BudgetExceeded as e:
        result["error"] = f"budget: {e}"
    except Exception as e:  # noqa: BLE001 - every failure is a result
        if isinstance(e.__cause__, BudgetExceeded) or "budget" in str(e).lower():
            result["error"] = f"budget: {e}"
        else:
            result["error"] = f"{type(e).__name__}: {e}"
            result["traceback"] = traceback.format_exc()[-4000:]

    # Turn and rejected-reply stats also for failed runs: a budget failure is exactly
    # where wasted turns matter.
    if "agent" in locals():
        try:
            result.update(_rejected_stats(agent))
            result.update(_turn_stats(_agent_messages(agent)))
            result["compactions"] = len(getattr(agent, "compactions", []) or [])
            if getattr(agent, "last_trace_path", None):
                result["trace"] = agent.last_trace_path
        except Exception:  # noqa: BLE001 - stats are best effort
            pass

    result.update(
        llm_calls=meter.calls,
        input_tokens=meter.input_tokens,
        output_tokens=meter.output_tokens,
        input_chars=meter.input_chars,
        peak_input_chars=meter.peak_input_chars,
        capped_calls=meter.capped_calls,
        seconds=round(time.time() - t0, 2),
    )
    try:
        if "agent" in locals() and hasattr(agent, "close"):
            agent.close()
    except Exception:
        pass
    Path(args.out).write_text(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
