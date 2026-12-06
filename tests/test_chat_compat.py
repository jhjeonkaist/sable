"""Tests for chat_compat: strict chat-API servers such as llama.cpp's llama-server."""

from typing import Any

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from biomni.agent.a1 import compat_messages, cut_after_first_stop

KW = dict(llm="fake", source="Custom", base_url="http://127.0.0.1:9/v1", api_key="x",
          use_tool_retriever=False, expected_data_lake_files=[])


CALLS: list = []


class RecordingFake(FakeListChatModel):
    """Fake chat model that records what each call received (in CALLS)."""

    def _call(self, messages, stop=None, run_manager=None, **kwargs: Any) -> str:
        CALLS.append({"messages": list(messages), "stop": stop})
        return super()._call(messages, stop=stop, run_manager=run_manager, **kwargs)


def roles(messages):
    return [type(m).__name__ for m in messages]


def test_compat_messages_alternate_roles():
    msgs = [
        SystemMessage(content="sys"),
        HumanMessage(content="q"),
        AIMessage(content="<execute>print(1)</execute>"),
        AIMessage(content="<observation>1</observation>"),
        AIMessage(content="<execute>print(2)</execute>"),
        AIMessage(content="<observation>2</observation>"),
        HumanMessage(content="Please follow the instruction"),
    ]
    out = compat_messages(msgs)
    assert roles(out) == ["SystemMessage", "HumanMessage", "AIMessage", "HumanMessage", "AIMessage", "HumanMessage"]
    assert "<observation>2</observation>" in out[-1].content and "Please follow" in out[-1].content
    # the input list is left alone
    assert isinstance(msgs[3], AIMessage)


def test_cut_after_first_stop():
    assert cut_after_first_stop("<execute>a</execute>\n<observation>fake</observation>") == "<execute>a</execute>"
    assert cut_after_first_stop("x <solution>42</solution> more <execute>b</execute>") == "x <solution>42</solution>"
    assert cut_after_first_stop("no tags") == "no tags"


def _agent(tmp_path, compat):
    from biomni.agent import A1

    agent = A1(path=str(tmp_path), chat_compat=compat, **KW)
    CALLS.clear()
    agent.llm = RecordingFake(responses=[
        # The model keeps going past </execute> and invents an observation.
        "<execute>print(6 * 7)</execute>\n<observation>999</observation>",
        "<solution>42</solution> trailing text",
    ])
    return agent


def test_compat_mode_end_to_end(tmp_path):
    agent = _agent(tmp_path, compat=True)
    _, final = agent.go("q")
    second = CALLS[1]["messages"]
    for a, b in zip(second, second[1:], strict=False):
        assert type(a) is not type(b), roles(second)
    assert isinstance(second[-1], HumanMessage) and "<observation>42" in second[-1].content
    assert all(c["stop"] is None for c in CALLS)
    # the invented observation was cut before it reached the state or the executor
    stored = [str(m.content) for m in agent._conversation_state["messages"]]
    assert not any("999" in c for c in stored)
    assert final.strip().endswith("</solution>")
    # state keeps A1's original shape: the observation is still an assistant message
    obs = [m for m in agent._conversation_state["messages"] if "<observation>" in str(m.content)]
    assert obs and isinstance(obs[0], AIMessage)


def test_default_mode_is_unchanged(tmp_path):
    agent = _agent(tmp_path, compat=False)
    assert agent.chat_compat is False
    agent.go("q")
    second = CALLS[1]["messages"]
    assert isinstance(second[-1], AIMessage) and isinstance(second[-2], AIMessage)


def test_server_stop_is_dropped_only_in_compat(tmp_path):
    from biomni.agent import A1

    agent = A1(path=str(tmp_path), chat_compat=True, **KW)
    assert agent.llm.stop == ["</execute>", "</solution>"]
    assert agent._llm_without_stop().stop is None
    assert agent.llm.stop == ["</execute>", "</solution>"]


def test_env_var_enables_compat(tmp_path, monkeypatch):
    from biomni.agent import A1
    from biomni.config import default_config

    monkeypatch.setattr(default_config, "chat_compat", True)
    agent = A1(path=str(tmp_path), **{k: v for k, v in KW.items()})
    assert agent.chat_compat is True
