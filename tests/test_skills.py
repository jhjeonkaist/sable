"""Tests for skills mode (sable Step 1). No API key or network needed."""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from biomni.skills import Skill, SkillRegistry, parse_skill_md
from biomni.skills.convert import skills_from_know_how, skills_from_tool_modules
from biomni.skills.registry import MAX_LOAD_CHARS
from biomni.utils import read_module2api

KW = dict(llm="fake", source="Custom", base_url="http://127.0.0.1:9/v1", api_key="x", expected_data_lake_files=[])


def make_agent(tmp_path, **kw):
    from biomni.agent import A1

    return A1(path=str(tmp_path), **{**KW, **kw})


def observations(agent):
    return [str(m.content) for m in agent._conversation_state["messages"] if "<observation>" in str(m.content)]


# ---- format -----------------------------------------------------------------------


def test_parse_skill_md():
    meta, body = parse_skill_md("---\nname: a-b\ndescription: Does X.\n---\n\n# Body\ntext\n")
    assert meta == {"name": "a-b", "description": "Does X."}
    assert body.startswith("# Body")
    assert parse_skill_md("no frontmatter") == ({}, "no frontmatter")


def test_skill_roundtrip(tmp_path):
    s = Skill("my-skill", "Does things.", body="Use carefully.", sections={"f1": "### f1\ndetail"})
    folder = s.write(tmp_path)
    assert (folder / "SKILL.md").exists() and (folder / "references" / "f1.md").exists()
    back = Skill.from_folder(folder)
    assert back.name == "my-skill" and back.description == "Does things."
    assert "Use carefully." in back.body and back.sections["f1"].startswith("### f1")
    assert "detail" in back.render("f1")
    assert "references/f1.md" in back.render()


def test_registry_load_unknown_and_path_escape(tmp_path):
    folder = Skill("s", "d", body="b").write(tmp_path)
    (tmp_path / "secret.txt").write_text("nope")
    reg = SkillRegistry()
    reg.add(Skill.from_folder(folder))
    assert "No skill named" in reg.load("missing")
    assert "nope" not in reg.load("s", "../secret.txt")


# ---- conversion -------------------------------------------------------------------


def test_every_tool_lands_in_exactly_one_skill():
    module2api = read_module2api()
    skills = skills_from_tool_modules(module2api)
    seen = {}
    for s in skills:
        for fn in s.sections:
            seen[fn] = seen.get(fn, 0) + 1
    expected = {f["name"] for fs in module2api.values() for f in fs if f["name"] != "run_python_repl"}
    assert set(seen) == expected
    assert all(n == 1 for n in seen.values())


def test_generated_skills_fit_the_observation_limit():
    from biomni.know_how import KnowHowLoader

    reg = SkillRegistry()
    for s in skills_from_tool_modules(read_module2api()) + skills_from_know_how(KnowHowLoader().documents):
        reg.add(s)
        assert len(s.description) <= 1024
    for s in reg:
        assert len(reg.load(s.name)) <= MAX_LOAD_CHARS + 200, s.name
        for item in s.sections:
            assert len(reg.load(s.name, item)) <= MAX_LOAD_CHARS + 200, (s.name, item)


# ---- agent integration ------------------------------------------------------------


@pytest.fixture(scope="module")
def legacy_prompt_len(tmp_path_factory):
    return len(make_agent(tmp_path_factory.mktemp("l"), use_tool_retriever=False).system_prompt)


def test_skills_mode_shrinks_the_prompt(tmp_path, legacy_prompt_len):
    agent = make_agent(tmp_path, tool_selection="skills")
    assert len(agent.system_prompt) < 0.3 * legacy_prompt_len
    assert "- tools-database:" in agent.system_prompt
    assert "query_uniprot(" not in agent.system_prompt  # signatures live in the skill, not the prompt


def test_legacy_is_the_default(tmp_path):
    agent = make_agent(tmp_path, use_tool_retriever=False)
    assert agent.tool_selection == "legacy" and agent.skill_registry is None
    assert "query_uniprot" in agent.system_prompt


def test_invalid_tool_selection(tmp_path):
    with pytest.raises(ValueError):
        make_agent(tmp_path, tool_selection="magic")


def test_default_config_switches_mode(tmp_path, monkeypatch):
    from biomni.config import default_config

    monkeypatch.setattr(default_config, "tool_selection", "skills")
    assert make_agent(tmp_path).tool_selection == "skills"


def test_load_skill_in_the_loop_and_no_retriever_call(tmp_path):
    # use_tool_retriever=True would spend the first scripted response on retrieval;
    # skills mode must skip it.
    agent = make_agent(tmp_path, tool_selection="skills", use_tool_retriever=True)
    agent.llm = FakeListChatModel(
        responses=[
            '<execute>load_skill("tools-database")</execute>',
            '<execute>load_skill("tools-database", "query_uniprot")</execute>',
            "<execute>list_skills()</execute>",
            "<solution>done</solution>",
        ]
    )
    _, final = agent.go("q")
    obs = observations(agent)
    assert "# Skill: tools-database" in obs[0]
    assert "from biomni.tool.database import query_uniprot" in obs[1]
    assert "- tools-database:" in obs[2] and "- know-how-" not in obs[2]
    assert "done" in final


def _agent_with_custom_tool_and_note(tmp_path, **kw):
    from biomni.agent import a1 as a1_module

    agent = make_agent(tmp_path, tool_selection="skills", **kw)

    def shout(text: str) -> str:
        """Upper-case text."""
        return text.upper()

    schema = {"name": "shout", "description": "Upper-case a string.", "required_parameters":
              [{"name": "text", "type": "str", "description": "input", "default": None}], "optional_parameters": []}
    orig = a1_module.function_to_api_schema
    a1_module.function_to_api_schema = lambda code, llm: dict(schema)
    try:
        agent.add_tool(shout)
    finally:
        a1_module.function_to_api_schema = orig
    agent.know_how_loader.add_custom_document(
        "house_rules", "House rules", "Local definitions and the monthly review procedure.",
        "Widgets are blue.\n\nProcedure for the monthly review only: 1. drop red widgets."
    )
    agent.configure()
    return agent


def test_custom_tool_becomes_skill_and_stays_highlighted(tmp_path):
    agent = _agent_with_custom_tool_and_note(tmp_path)
    custom = [s for s in agent.skill_registry if "shout" in s.sections]
    assert custom and custom[0].name.startswith("custom-tools-")
    # upstream's priority block still names custom tools
    assert "CUSTOM TOOLS" in agent.system_prompt and "shout" in agent.system_prompt

    agent.llm = FakeListChatModel(
        responses=[f'<execute>load_skill("{custom[0].name}")\nprint(shout("ok"))</execute>', "<solution>ok</solution>"]
    )
    agent.go("q")
    obs = observations(agent)
    assert "call them directly" in obs[0].lower() and "OK" in obs[0]


def test_know_how_stays_in_prompt_by_default(tmp_path):
    agent = _agent_with_custom_tool_and_note(tmp_path)
    assert agent.knowhow_mode == "prompt"
    assert "Widgets are blue." in agent.system_prompt and "KNOW-HOW DOCUMENTS" in agent.system_prompt
    assert not any(s.name.startswith("know-how-") for s in agent.skill_registry)
    assert agent.note_registry is None
    assert "override general assumptions" not in agent.system_prompt


def test_know_how_as_reference_notes(tmp_path):
    agent = _agent_with_custom_tool_and_note(tmp_path, knowhow_mode="reference")
    assert "Widgets are blue." not in agent.system_prompt
    assert "Reference notes:" in agent.system_prompt and "- house-rules: Local definitions" in agent.system_prompt
    assert "not steps to execute" in agent.system_prompt
    agent.llm = FakeListChatModel(
        responses=['<execute>read_note("house-rules")</execute>', "<execute>read_note('nope')</execute>",
                   "<solution>blue</solution>"]
    )
    agent.go("q")
    obs = observations(agent)
    assert obs[0].startswith("<observation>[Background knowledge") and "Widgets are blue." in obs[0]
    assert "No note named 'nope'" in obs[1]


def test_know_how_as_skills_is_framed_as_background(tmp_path):
    agent = _agent_with_custom_tool_and_note(tmp_path, knowhow_mode="skills")
    assert "know-how-house-rules" in {s.name for s in agent.skill_registry}
    assert "Widgets are blue." not in agent.system_prompt
    assert "Know-how skills hold background knowledge" in agent.system_prompt
    assert agent.skill_registry.load("know-how-house-rules").count("[Background knowledge") == 1


def test_bad_knowhow_mode(tmp_path):
    with pytest.raises(ValueError):
        make_agent(tmp_path, tool_selection="skills", knowhow_mode="rules")


def test_skills_dir_overrides_generated_skill(tmp_path):
    Skill("tools-database", "Hand-written database guide.", body="Prefer UniProt.").write(tmp_path / "skills")
    agent = make_agent(tmp_path / "a", tool_selection="skills", skills_dirs=[str(tmp_path / "skills")])
    assert agent.skill_registry.get("tools-database").description == "Hand-written database guide."
    assert "- tools-database: Hand-written database guide." in agent.system_prompt
