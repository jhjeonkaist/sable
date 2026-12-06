"""Tests for executor isolation (sable Step 2). No API key or network needed."""

import json
import os
import time

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from biomni.exec import InProcessExecutor, classify, make_executor
from biomni.exec.kernel import KernelExecutor, scrub_env

KW = dict(llm="fake", source="Custom", base_url="http://127.0.0.1:9/v1", api_key="x", expected_data_lake_files=[])


@pytest.fixture
def kx(tmp_path):
    ex = KernelExecutor(cwd=str(tmp_path), timeout=20, interrupt_grace=3)
    yield ex
    ex.close()


# ---- pure functions ---------------------------------------------------------------


def test_classify_matches_a1_markers():
    assert classify("print(1)") == ("python", "print(1)")
    assert classify("#!R\nx <- 1") == ("r", "x <- 1")
    assert classify("# R script\nx <- 1")[0] == "r"
    assert classify("#!BASH\necho hi") == ("bash", "echo hi")
    assert classify("#!CLI ls\n-la") == ("bash", "ls -la")


def test_scrub_env():
    env = {"PATH": "/bin", "OPENAI_API_KEY": "s", "GH_TOKEN": "t", "DB_PASSWORD": "p", "HOME": "/h", "DB_HOST": "h"}
    clean, removed = scrub_env(env)
    assert clean == {"PATH": "/bin", "HOME": "/h", "DB_HOST": "h"}
    assert removed == ["DB_PASSWORD", "GH_TOKEN", "OPENAI_API_KEY"]
    clean, _ = scrub_env(env, passthrough=["DB_*"])
    assert "DB_PASSWORD" in clean and "OPENAI_API_KEY" not in clean


def test_make_executor():
    assert make_executor("inprocess") is None and make_executor(None) is None
    ex = InProcessExecutor()
    assert make_executor(ex) is ex
    with pytest.raises(ValueError):
        make_executor("docker-magic")


# ---- kernel executor --------------------------------------------------------------


def test_state_persists_and_last_value_is_shown(kx):
    assert kx.run("x = 20").output == ""
    out = kx.run("print('x is', x)\nx + 1").output
    assert "x is 20" in out and "21" in out


def test_errors_come_back_with_type_and_traceback(kx):
    out = kx.run("def f():\n    return 1/0\nf()").output
    assert out.startswith("Error: ZeroDivisionError") and "f()" in out


def test_timeout_interrupts_and_keeps_state(kx):
    kx.run("kept = 7")
    t = time.monotonic()
    res = kx.run("while True:\n    pass", timeout=2)
    assert res.timed_out and not res.restarted
    assert time.monotonic() - t < 10
    assert "7" in kx.run("print(kept)").output


def test_uninterruptible_code_restarts_the_kernel(kx):
    kx.run("lost = 1")
    code = "while True:\n    try:\n        while True:\n            pass\n    except KeyboardInterrupt:\n        pass"
    res = kx.run(code, timeout=2)
    assert res.timed_out and res.restarted and "restarted" in res.output
    assert "NameError" in kx.run("print(lost)").output  # fresh kernel
    assert "ok" in kx.run("print('ok')").output


def test_credentials_are_not_visible(tmp_path, monkeypatch):
    monkeypatch.setenv("SABLE_TEST_API_KEY", "secret-value")
    monkeypatch.setenv("SABLE_TEST_DB_TOKEN", "db-secret")
    monkeypatch.setenv("SABLE_TEST_PLAIN", "visible")
    with KernelExecutor(cwd=str(tmp_path), env_passthrough=["SABLE_TEST_DB_*"]) as ex:
        out = ex.run("import os\nprint([os.environ.get(k) for k in ('SABLE_TEST_API_KEY','SABLE_TEST_DB_TOKEN','SABLE_TEST_PLAIN')])").output
        assert "secret-value" not in out
        assert "db-secret" in out and "visible" in out
        assert "SABLE_TEST_API_KEY" in ex.removed_env
        bash = ex.run('echo "[$SABLE_TEST_API_KEY]"', lang="bash").output
        assert "[]" in bash


def test_two_executors_do_not_share_state(tmp_path):
    with KernelExecutor(cwd=str(tmp_path)) as a, KernelExecutor(cwd=str(tmp_path)) as b:
        a.run("mine = 'a'")
        assert "NameError" in b.run("print(mine)").output


def test_bound_functions_by_import_by_source_and_unavailable(kx):
    def double(x):
        return 2 * x

    kx.bind_functions({"jdumps": json.dumps, "double": double, "anon": lambda: 1})
    out = kx.run("print(jdumps({'a': 1}), double(21))").output
    assert '{"a": 1} 42' in out
    assert "not available in the isolated kernel" in kx.run("anon()").output


def test_cwd_follows_the_agent_process(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    with KernelExecutor() as ex:
        monkeypatch.chdir(a)
        assert str(a) in ex.run("import os; print(os.getcwd())").output
        monkeypatch.chdir(b)
        assert str(b) in ex.run("print(os.getcwd())").output
        ex.run("open('made_here.txt', 'w').write('x')")
        assert (b / "made_here.txt").exists()


def test_plots_become_images(kx):
    res = kx.run("import matplotlib.pyplot as plt\nplt.plot([1, 2, 3])\nplt.show()")
    assert res.images and res.images[0].startswith("data:image/png;base64,")


def test_shell_languages(kx):
    assert "hello" in kx.run("echo hello", lang="bash").output
    assert "exit code 3" in kx.run("exit 3", lang="bash").output
    r = kx.run("cat(1+1)", lang="r").output
    assert "2" in r or "not installed" in r


def test_skills_inside_the_kernel(kx):
    from biomni.skills import Skill, SkillRegistry

    reg = SkillRegistry()
    reg.add(Skill("demo", "Demo skill.", body="Use demo carefully.", sections={"f": "### f\ndetails"}))
    kx.set_skills(reg)
    kx._ensure()
    assert "Use demo carefully." in kx.run("load_skill('demo')").output
    assert "details" in kx.run("load_skill('demo', 'f')").output
    assert "- demo: Demo skill." in kx.run("list_skills()").output


# ---- A1 integration ---------------------------------------------------------------


def test_a1_default_is_inprocess(tmp_path):
    from biomni.agent import A1

    agent = A1(path=str(tmp_path), use_tool_retriever=False, **KW)
    assert agent._executor is None and agent.executor_kind == "inprocess"


def test_a1_with_kernel_executor_and_custom_tool(tmp_path, monkeypatch):
    from biomni.agent import A1
    from biomni.agent import a1 as a1_module

    monkeypatch.setenv("SABLE_TEST_API_KEY", "secret-value")
    monkeypatch.chdir(tmp_path)
    agent = A1(path=str(tmp_path / "d"), use_tool_retriever=False, executor="kernel", timeout_seconds=30, **KW)

    def triple(x: int) -> int:
        """Multiply by three."""
        return 3 * x

    schema = {"name": "triple", "description": "x3", "required_parameters":
              [{"name": "x", "type": "int", "description": "n", "default": None}], "optional_parameters": []}
    monkeypatch.setattr(a1_module, "function_to_api_schema", lambda code, llm: dict(schema))
    agent.add_tool(triple)
    agent.llm = FakeListChatModel(responses=[
        "<execute>import os\nprint(triple(14), os.environ.get('SABLE_TEST_API_KEY'))</execute>",
        "<solution>42</solution>",
    ])
    try:
        agent.go("q")
        obs = [str(m.content) for m in agent._conversation_state["messages"] if "<observation>" in str(m.content)]
        assert "42 None" in obs[0]
    finally:
        agent.close()


def test_inprocess_executor_class(tmp_path):
    ex = InProcessExecutor(timeout=10)
    ex.bind_functions({"plus_one": lambda v: v + 1})
    assert "3" in ex.run("print(plus_one(2))").output
    assert ex.run("echo hi", lang="bash").output.strip().endswith("hi")
    ex.reset()


def test_env_var_selects_executor(tmp_path, monkeypatch):
    from biomni.agent import A1
    from biomni.config import default_config

    monkeypatch.setattr(default_config, "executor", "kernel")
    agent = A1(path=str(tmp_path), use_tool_retriever=False, **KW)
    try:
        assert isinstance(agent._executor, KernelExecutor)
    finally:
        agent.close()


def test_no_kernel_processes_leak(tmp_path):
    ex = KernelExecutor(cwd=str(tmp_path))
    ex.run("1")
    pid = ex._km.provisioner.process.pid
    ex.close()
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_executor_can_run_again_after_close(tmp_path):
    ex = KernelExecutor(cwd=str(tmp_path))
    ex.run("a = 1")
    ex.close()
    assert "2" in ex.run("print(1 + 1)").output
    ex.close()
