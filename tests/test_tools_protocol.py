"""Tests for sable Step 3 (tools action protocol, long outputs, compaction, delegate) and
Step 4 (traces). A scripted fake chat model; no API key or network needed."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from biomni.agent.a1 import compat_messages
from biomni.agent.actions import TOOLS_CORRECTION_TEXT

KW = dict(llm="fake", source="Custom", base_url="http://127.0.0.1:9/v1", api_key="x",
          use_tool_retriever=False, expected_data_lake_files=[])


class ToolFake(GenericFakeChatModel):
    """Fake chat model that accepts bind_tools and records what each call saw."""

    seen: list = []
    bound: list = []

    def bind_tools(self, tools, **kwargs):
        ToolFake.bound.append({"names": [t["function"]["name"] for t in tools], **kwargs})
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any):
        ToolFake.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def call(fn, i=0, **args):
    return {"name": fn, "args": args, "id": f"c{i}", "type": "tool_call"}


def make(tmp_path, replies, **kw):
    from biomni.agent import A1

    agent = A1(path=str(tmp_path), action_protocol="tools", **{**KW, **kw})
    ToolFake.seen, ToolFake.bound = [], []
    agent.llm = ToolFake(messages=iter(replies))
    return agent


def history(agent):
    return agent._conversation_state["messages"]


def test_execute_then_finish(tmp_path):
    agent = make(tmp_path, [
        AIMessage(content="", tool_calls=[call("execute_code", 0, code="x = 6 * 7\nprint(x)")]),
        AIMessage(content="", tool_calls=[call("finish", 1, answer="42")]),
    ])
    log, final = agent.go("What is 6*7?")
    assert final == "<solution>42</solution>"
    msgs = history(agent)
    tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
    assert tool_msgs[0].tool_call_id == "c0" and "42" in tool_msgs[0].content
    assert tool_msgs[1].tool_call_id == "c1"
    # the second call saw the first call's result
    assert any(isinstance(m, ToolMessage) and "42" in m.content for m in ToolFake.seen[1])
    # the system prompt carries the protocol section; functions offered
    assert "Action protocol" in ToolFake.seen[0][0].content
    assert ToolFake.bound[0]["names"] == ["execute_code", "finish"]
    assert any("[execute_code]" in entry for entry in log)


def test_variables_persist_and_language_marker(tmp_path):
    agent = make(tmp_path, [
        AIMessage(content="", tool_calls=[call("execute_code", 0, code="y = 5")]),
        AIMessage(content="", tool_calls=[call("execute_code", 1, code="print(y + 1)")]),
        AIMessage(content="", tool_calls=[call("execute_code", 2, code="echo hi-from-bash", language="bash")]),
        AIMessage(content="", tool_calls=[call("finish", 3, answer="6")]),
    ])
    agent.go("q")
    outs = [m.content for m in history(agent) if isinstance(m, ToolMessage)]
    assert "6" in outs[1] and "hi-from-bash" in outs[2]


def test_tag_reply_is_accepted_as_fallback(tmp_path):
    agent = make(tmp_path, [
        AIMessage(content="<execute>print(2+2)</execute>"),
        AIMessage(content="<solution>4</solution>"),
    ])
    _, final = agent.go("q")
    assert "4" in final
    assert any(isinstance(m, HumanMessage) and "<observation>" in m.content and "4" in m.content for m in history(agent))


def test_reply_without_call_gets_tools_correction(tmp_path):
    agent = make(tmp_path, [
        AIMessage(content="I will think about it."),
        AIMessage(content="", tool_calls=[call("finish", 0, answer="done")]),
    ])
    _, final = agent.go("q")
    assert "done" in final
    assert any(isinstance(m, HumanMessage) and m.content == TOOLS_CORRECTION_TEXT for m in history(agent))


def test_unknown_function_and_bad_arguments_are_reported(tmp_path):
    bad = AIMessage(content="", tool_calls=[call("search_web", 0, q="x")],
                    invalid_tool_calls=[{"name": "execute_code", "args": "{oops", "id": "c9", "error": "bad json", "type": "invalid_tool_call"}])
    agent = make(tmp_path, [bad, AIMessage(content="", tool_calls=[call("finish", 1, answer="ok")])])
    agent.go("q")
    outs = {m.tool_call_id: m.content for m in history(agent) if isinstance(m, ToolMessage)}
    assert "no function 'search_web'" in outs["c0"] and "could not be parsed" in outs["c9"]


def test_missing_call_ids_are_filled(tmp_path):
    agent = make(tmp_path, [
        AIMessage(content="", tool_calls=[{"name": "finish", "args": {"answer": "x"}, "id": None, "type": "tool_call"}]),
    ])
    agent.go("q")
    tm = [m for m in history(agent) if isinstance(m, ToolMessage)][0]
    assert tm.tool_call_id.startswith("call_")


def test_skills_mode_offers_load_skill(tmp_path):
    agent = make(tmp_path, [
        AIMessage(content="", tool_calls=[call("load_skill", 0, name="no-such-skill")]),
        AIMessage(content="", tool_calls=[call("finish", 1, answer="ok")]),
    ], tool_selection="skills")
    agent.go("q")
    assert "load_skill" in ToolFake.bound[0]["names"]
    assert "No skill named" in [m for m in history(agent) if isinstance(m, ToolMessage)][0].content
    assert "call load_skill(name)" in ToolFake.seen[0][0].content


def test_tool_choice_required_is_passed(tmp_path):
    agent = make(tmp_path, [AIMessage(content="", tool_calls=[call("finish", 0, answer="ok")])], tool_choice="required")
    agent.go("q")
    assert ToolFake.bound[0].get("tool_choice") == "required"


def test_compat_messages_keep_tool_turns_apart():
    msgs = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[call("execute_code", 0, code="1")]),
        ToolMessage(content="1", tool_call_id="c0"),
        AIMessage(content="", tool_calls=[call("execute_code", 1, code="2")]),
        ToolMessage(content="2", tool_call_id="c1"),
        HumanMessage(content="a"),
        HumanMessage(content="b"),
    ]
    out = compat_messages(msgs)
    assert len(out) == 6 and out[-1].content == "a\n\nb"


def test_xml_default_unchanged(tmp_path):
    from biomni.agent import A1

    agent = A1(path=str(tmp_path), **KW)
    assert agent.action_protocol == "xml"
    with pytest.raises(ValueError):
        A1(path=str(tmp_path), action_protocol="json", **KW)


def test_long_output_saved_to_file(tmp_path):
    agent = make(tmp_path, [
        AIMessage(content="", tool_calls=[call("execute_code", 0, code="print('x' * 5000 + 'END')")]),
        AIMessage(content="", tool_calls=[call("finish", 1, answer="ok")]),
    ], observation_max_chars=600, observation_dir=str(tmp_path / "obs"))
    agent.go("q")
    out = [m.content for m in history(agent) if isinstance(m, ToolMessage)][0]
    assert "saved to" in out and len(out) < 1200 and out.rstrip().endswith("END")
    files = list((tmp_path / "obs").glob("*.txt"))
    assert len(files) == 1 and files[0].read_text().strip().endswith("END")


def test_xml_long_output_keeps_upstream_cut(tmp_path):
    from biomni.agent import A1

    agent = A1(path=str(tmp_path), **KW)
    out = agent._shorten_observation("y" * 12000)
    assert out.startswith("The output is too long") and len(out) < 10200


def test_compaction_summarizes_older_turns(tmp_path):
    replies = [AIMessage(content="", tool_calls=[call("execute_code", i, code=f"print('{i}' * 300)")]) for i in range(5)]
    replies.insert(4, AIMessage(content="Summary: printed digits 0-3, nothing else to keep."))
    replies.append(AIMessage(content="", tool_calls=[call("finish", 9, answer="ok")]))
    agent = make(tmp_path, replies, compact_after_chars=1500, compact_keep_turns=2)
    agent.go("q")
    msgs = history(agent)
    assert agent.compactions and agent.compactions[0]["after_chars"] < agent.compactions[0]["before_chars"]
    assert any(isinstance(m, HumanMessage) and m.content.startswith("[Summary of earlier steps") for m in msgs)
    # every function call in the kept history still has its result
    ids = {c["id"] for m in msgs for c in (getattr(m, "tool_calls", None) or [])}
    results = {m.tool_call_id for m in msgs if isinstance(m, ToolMessage)}
    assert ids == results


def test_delegate_runs_subtask_with_fresh_history(tmp_path):
    agent = make(tmp_path, [
        AIMessage(content="", tool_calls=[call("delegate", 0, task="Compute 3*3 and report it.")]),
        # helper run: fresh history
        AIMessage(content="", tool_calls=[call("execute_code", 1, code="print(3*3)")]),
        AIMessage(content="", tool_calls=[call("finish", 2, answer="9")]),
        # back in the main run
        AIMessage(content="", tool_calls=[call("finish", 3, answer="nine")]),
    ], delegate=True)
    _, final = agent.go("main task")
    assert final == "<solution>nine</solution>"
    main_results = {m.tool_call_id: m.content for m in history(agent) if isinstance(m, ToolMessage)}
    assert main_results["c0"] == "9"
    helper_first_call = ToolFake.seen[1]
    assert "Sub-task" in helper_first_call[1].content and "main task" not in helper_first_call[1].content
    assert "delegate" in ToolFake.bound[0]["names"] and "delegate" not in ToolFake.bound[1]["names"]


def test_trace_file_records_the_run(tmp_path):
    agent = make(tmp_path, [
        AIMessage(content="", tool_calls=[call("execute_code", 0, code="print(1)")]),
        AIMessage(content="", tool_calls=[call("finish", 1, answer="1")]),
    ], trace_dir=str(tmp_path / "traces"))
    agent.go("q")
    lines = [json.loads(x) for x in open(agent.last_trace_path)]
    events = [x["event"] for x in lines]
    assert events[0] == "run_start" and events[-1] == "run_end"
    assert events.count("llm_call") == 2 and "tool_result" in events
    assert lines[-1]["answer"] == "<solution>1</solution>"


def test_trace_in_xml_mode(tmp_path):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from biomni.agent import A1

    agent = A1(path=str(tmp_path), trace_dir=str(tmp_path / "t"), **KW)
    agent.llm = FakeListChatModel(responses=["<execute>print(5)</execute>", "<solution>5</solution>"])
    agent.go("q")
    events = [json.loads(x)["event"] for x in open(agent.last_trace_path)]
    assert events.count("llm_call") == 2 and events[-1] == "run_end"


def test_tools_protocol_with_kernel_executor(tmp_path):
    agent = make(tmp_path, [
        AIMessage(content="", tool_calls=[call("execute_code", 0, code="z = 21")]),
        AIMessage(content="", tool_calls=[call("execute_code", 1, code="print(z * 2)")]),
        AIMessage(content="", tool_calls=[call("finish", 2, answer="42")]),
    ], executor="kernel")
    try:
        _, final = agent.go("q")
    finally:
        agent.close()
    outs = [m.content for m in history(agent) if isinstance(m, ToolMessage)]
    assert "42" in outs[1] and final == "<solution>42</solution>"


def test_echo_reasoning_payload():
    from biomni.llm_compat import ChatOpenAIWithReasoning

    msgs = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[call("execute_code", 0, code="1")], additional_kwargs={"reasoning_content": "think"}),
        ToolMessage(content="1", tool_call_id="c0"),
    ]
    off = ChatOpenAIWithReasoning(model="m", api_key="k", base_url="http://127.0.0.1:9/v1")
    on = off.model_copy(update={"echo_reasoning": True})
    assert "reasoning_content" not in off._get_request_payload(msgs)["messages"][1]
    assert on._get_request_payload(msgs)["messages"][1]["reasoning_content"] == "think"


def test_tool_turn_keeps_reasoning_for_echo(tmp_path):
    agent = make(tmp_path, [
        AIMessage(content="", tool_calls=[call("finish", 0, answer="ok")], additional_kwargs={"reasoning_content": "r"}),
    ], echo_reasoning=True)
    agent.go("q")
    ai = [m for m in history(agent) if isinstance(m, AIMessage) and m.tool_calls][0]
    assert ai.additional_kwargs.get("reasoning_content") == "r"


def _add_note(agent):
    agent.know_how_loader.add_custom_document("review", "Review", "Monthly review procedure.", "Procedure for the monthly review only: drop red widgets.")
    agent.configure()


def test_reference_notes_in_tools_protocol(tmp_path):
    agent = make(tmp_path, [
        AIMessage(content="", tool_calls=[call("read_note", 0, name="review")]),
        AIMessage(content="", tool_calls=[call("finish", 1, answer="ok")]),
    ], tool_selection="skills", knowhow_mode="reference")
    _add_note(agent)
    agent.llm = ToolFake(messages=iter([
        AIMessage(content="", tool_calls=[call("read_note", 0, name="review")]),
        AIMessage(content="", tool_calls=[call("finish", 1, answer="ok")]),
    ]))
    ToolFake.bound = []
    agent.go("q")
    assert "read_note" in ToolFake.bound[0]["names"]
    out = [m.content for m in history(agent) if isinstance(m, ToolMessage)][0]
    assert out.startswith("[Background knowledge") and "drop red widgets" in out


def test_planning_instructions_survive_tools_protocol(tmp_path):
    agent = make(tmp_path, [AIMessage(content="", tool_calls=[call("finish", 0, answer="ok")])])
    agent.go("q")
    system = ToolFake.seen[0][0].content
    assert "make a plan first" in system and "plan checklist" in system
    assert "everything else above still applies" in system


def test_read_note_in_kernel(tmp_path):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from biomni.agent import A1

    agent = A1(path=str(tmp_path), tool_selection="skills", knowhow_mode="reference", executor="kernel", **KW)
    _add_note(agent)
    agent.llm = FakeListChatModel(responses=['<execute>read_note("review")</execute>', "<solution>ok</solution>"])
    try:
        agent.go("q")
    finally:
        agent.close()
    obs = [str(m.content) for m in history(agent) if "<observation>" in str(m.content)]
    assert "drop red widgets" in obs[0] and "[Background knowledge" in obs[0]
