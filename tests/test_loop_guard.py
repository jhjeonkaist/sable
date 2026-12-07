"""Tests for the Step 3a loop guards. No API key or network needed."""

from typing import Any

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from biomni.agent.a1 import CORRECTION_TEXT, REJECTED_STUB_RUNAWAY

KW = dict(llm="fake", source="Custom", base_url="http://127.0.0.1:9/v1", api_key="x",
          use_tool_retriever=False, expected_data_lake_files=[])

CALLS: list = []
RUNAWAY = "I think about the problem. " * 400  # a long reply with no tag


class CountingFake(FakeListChatModel):
    def _call(self, messages, stop=None, run_manager=None, **kwargs: Any) -> str:
        CALLS.append(list(messages))
        return super()._call(messages, stop=stop, run_manager=run_manager, **kwargs)


def make(tmp_path, responses, **kw):
    from biomni.agent import A1

    agent = A1(path=str(tmp_path), **{**KW, **kw})
    CALLS.clear()
    agent.llm = CountingFake(responses=responses)
    return agent


def history(agent):
    return agent._conversation_state["messages"]


def test_default_keeps_upstream_behaviour(tmp_path):
    # Upstream keeps the full rejected reply, and its "stop after two errors" never fires:
    # it looks for the correction among assistant messages, but the correction is a user message.
    agent = make(tmp_path, [RUNAWAY, RUNAWAY, RUNAWAY, RUNAWAY, "<solution>ok</solution>"])
    assert agent.loop_guard is False
    _, final = agent.go("q")
    assert len(CALLS) == 5 and "ok" in final
    assert any(str(m.content) == RUNAWAY.strip() for m in history(agent) if isinstance(m, AIMessage))
    assert agent.rejected_replies == []


def test_guard_replaces_rejected_reply_with_stub_and_records_it(tmp_path):
    agent = make(tmp_path, [RUNAWAY, "<solution>ok</solution>"], loop_guard=True)
    _, final = agent.go("q")
    assert "ok" in final
    msgs = history(agent)
    stubs = [m for m in msgs if isinstance(m, AIMessage) and str(m.content).startswith(REJECTED_STUB_RUNAWAY)]
    assert len(stubs) == 1 and len(stubs[0].content) < 500
    assert not any(str(m.content) == RUNAWAY.strip() for m in msgs)
    assert any(isinstance(m, HumanMessage) and m.content == CORRECTION_TEXT for m in msgs)
    # the second call saw the stub, not the runaway text
    assert not any(RUNAWAY.strip() == str(m.content) for m in CALLS[1])
    assert len(agent.rejected_replies) == 1
    assert agent.rejected_replies[0]["chars"] == len(RUNAWAY)
    assert agent.rejected_replies[0]["preview"].startswith("I think")


def test_guard_stops_after_consecutive_runaway(tmp_path):
    agent = make(tmp_path, [RUNAWAY] * 5 + ["<solution>late</solution>"], loop_guard=True, max_consecutive_runaway=3)
    _, final = agent.go("q")
    assert len(CALLS) == 3
    assert "terminated after repeated runaway replies" in final
    assert not any(ch.isdigit() for ch in final)
    assert len(agent.rejected_replies) == 3 and all(r["runaway"] for r in agent.rejected_replies)


def test_default_stops_after_two_runaway(tmp_path):
    agent = make(tmp_path, [RUNAWAY] * 4 + ["<solution>late</solution>"], loop_guard=True)
    agent.go("q")
    assert agent.max_consecutive_runaway == 2 and len(CALLS) == 2


def test_short_and_empty_replies_are_corrected_not_counted(tmp_path):
    agent = make(tmp_path, ["", "I'll check the schema first.", "", "", "<solution>ok</solution>"], loop_guard=True)
    _, final = agent.go("q")
    assert "ok" in final and len(CALLS) == 5
    assert len(agent.rejected_replies) == 4 and not any(r["runaway"] for r in agent.rejected_replies)


def test_guard_counts_only_consecutive_replies(tmp_path):
    agent = make(
        tmp_path,
        [RUNAWAY, RUNAWAY, "<execute>print(1)</execute>", RUNAWAY, RUNAWAY, "<solution>ok</solution>"],
        loop_guard=True,
        max_consecutive_runaway=3,
    )
    _, final = agent.go("q")
    assert "ok" in final and len(CALLS) == 6
    assert len(agent.rejected_replies) == 4


def test_short_and_empty_replies_stay_unchanged_like_unguarded(tmp_path):
    agent = make(tmp_path, ["", "plain prose", "<solution>ok</solution>"], loop_guard=True)
    _, final = agent.go("q")
    assert "ok" in final
    msgs = history(agent)
    assert not any(str(m.content).startswith("[Previous reply discarded") for m in msgs)
    assert any(isinstance(m, AIMessage) and str(m.content) == "plain prose" for m in msgs)
    corrections = [m for m in msgs if isinstance(m, HumanMessage) and m.content == CORRECTION_TEXT]
    assert len(corrections) == 2 and len(agent.rejected_replies) == 2


def test_rejected_replies_reset_each_run(tmp_path):
    agent = make(tmp_path, [RUNAWAY, "<solution>a</solution>", "<solution>b</solution>"], loop_guard=True)
    agent.go("q1")
    assert len(agent.rejected_replies) == 1
    agent.go("q2")
    assert agent.rejected_replies == []


def test_max_output_tokens(tmp_path):
    from biomni.agent import A1

    plain = A1(path=str(tmp_path / "a"), **KW)
    assert plain._llm_for_call() is plain.llm and plain.llm.max_tokens == 8192
    capped = A1(path=str(tmp_path / "b"), max_output_tokens=2048, **KW)
    assert capped._llm_for_call().max_tokens == 2048
    assert capped.llm.max_tokens == 8192  # the configured model itself is unchanged
    both = A1(path=str(tmp_path / "c"), max_output_tokens=1024, chat_compat=True, **KW)
    m = both._llm_for_call()
    assert m.max_tokens == 1024 and m.stop is None


def test_config_switches(tmp_path, monkeypatch):
    from biomni.agent import A1
    from biomni.config import default_config

    monkeypatch.setattr(default_config, "loop_guard", True)
    monkeypatch.setattr(default_config, "max_output_tokens", 1500)
    monkeypatch.setattr(default_config, "max_consecutive_runaway", 4)
    agent = A1(path=str(tmp_path), **KW)
    assert agent.loop_guard and agent.max_output_tokens == 1500 and agent.max_consecutive_runaway == 4


def test_custom_source_keeps_reasoning_content():
    from biomni.llm import get_llm
    from biomni.llm_compat import ChatOpenAIWithReasoning

    llm = get_llm("m", source="Custom", base_url="http://127.0.0.1:9/v1", api_key="x")
    assert isinstance(llm, ChatOpenAIWithReasoning)
    raw = {
        "id": "1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "", "reasoning_content": "plan <execute>print(1)</execute>"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
    }
    msg = llm._create_chat_result(raw).generations[0].message
    assert msg.additional_kwargs["reasoning_content"].startswith("plan")
    assert msg.content == ""


def test_rejected_record_includes_reasoning(tmp_path):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from biomni.agent import A1

    agent = A1(path=str(tmp_path), loop_guard=True, **KW)
    agent.llm = GenericFakeChatModel(messages=iter([
        AIMessage(content="", additional_kwargs={"reasoning_content": "I will run <execute>print(2)</execute>"},
                  response_metadata={"finish_reason": "stop"}),
        AIMessage(content="<solution>ok</solution>"),
    ]))
    agent.go("q")
    r = agent.rejected_replies[0]
    assert r["chars"] == 0 and r["finish_reason"] == "stop" and r["runaway"] is False
    assert r["reasoning_has_tag"] is True and r["reasoning_tail"].endswith("</execute>")


def test_rejected_record_includes_native_tool_calls(tmp_path):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from biomni.agent import A1

    agent = A1(path=str(tmp_path), loop_guard=True, **KW)
    agent.llm = GenericFakeChatModel(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "lookup_spec", "args": {"protocol": "P-A"}, "id": "c1"}],
                  response_metadata={"finish_reason": "tool_calls"}),
        AIMessage(content="<solution>ok</solution>"),
    ]))
    agent.go("q")
    r = agent.rejected_replies[0]
    assert r["chars"] == 0 and r["tool_calls"] == [{"name": "lookup_spec", "args": "{'protocol': 'P-A'}"}]



def test_rejected_record_includes_raw_tokens_from_logprobs(tmp_path):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from biomni.agent import A1

    lp = {"content": [{"token": t, "logprob": -0.1} for t in ["Plan.", "<execute>", "x=1", "</execute>"]]}
    agent = A1(path=str(tmp_path), loop_guard=True, **KW)
    agent.llm = GenericFakeChatModel(messages=iter([
        AIMessage(content="Plan.", response_metadata={"finish_reason": "stop", "logprobs": lp}),
        AIMessage(content="<solution>ok</solution>"),
    ]))
    agent.go("q")
    r = agent.rejected_replies[0]
    assert r["raw_token_count"] == 4 and r["raw_has_execute"] and r["raw_tail"].endswith("</execute>")
