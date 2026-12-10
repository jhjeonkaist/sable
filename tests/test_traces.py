"""sable_eval traces: summaries of Step 4 run traces. Scripted fake model, no network."""

from __future__ import annotations

from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import FakeListChatModel

KW = dict(llm="fake", source="Custom", base_url="http://127.0.0.1:9/v1", api_key="x",
          use_tool_retriever=False, expected_data_lake_files=[])


def _run(tmp_path, name, replies, prompt, **kw):
    from biomni.agent import A1

    agent = A1(path=str(tmp_path / f"a-{name}"), trace_dir=str(tmp_path / name), **{**KW, **kw})
    agent.llm = FakeListChatModel(responses=replies)
    agent.go(prompt)


def test_trace_summary_lines_up_questions(tmp_path):
    from sable_eval.traces import run_traces, summarize_dirs

    _run(tmp_path, "row1", ["<execute>print(1)</execute>", "<solution>1</solution>"], "question one")
    _run(tmp_path, "row1", ["<solution>2</solution>"], "question two")
    _run(tmp_path, "row2", ['<execute>load_skill("tools-database")</execute>', "<execute>print(1)</execute>",
                            "<solution>1</solution>"], "question one", tool_selection="skills")
    summary = summarize_dirs([str(tmp_path / "row1"), str(tmp_path / "row2")])
    r1 = {r["prompt_head"]: r for r in summary["row1"]}
    r2 = summary["row2"][0]
    assert r1["question one"]["llm_calls"] == 2 and r1["question one"]["load_skill"] == 0
    assert r2["llm_calls"] == 3 and r2["load_skill"] == 1 and r2["finished"]
    assert r2["prompt_key"] == r1["question one"]["prompt_key"]

    out = tmp_path / "s.md"
    text = run_traces(SimpleNamespace(dirs=[str(tmp_path / "row1"), str(tmp_path / "row2")], out=str(out),
                                      json=True, show_prompts=False))
    assert "question one" not in text and "| row2 | 1 |" in text
    assert out.exists() and out.with_suffix(".json").exists()
