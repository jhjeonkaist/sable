"""The original A1 execution model, behind the Executor interface.

Python runs with exec() in a module-global namespace inside the agent's own
process; timeouts run in a thread that can't be force-stopped. A1 keeps using
its original code path when executor="inprocess"; this class exists so the
same behaviour can be used wherever an Executor object is expected.
"""

from __future__ import annotations

from biomni.exec.base import ExecResult, Executor


class InProcessExecutor(Executor):
    def __init__(self, timeout: float = 600):
        self.timeout = timeout
        self._functions: dict = {}

    def bind_functions(self, functions: dict) -> None:
        self._functions = dict(functions or {})

    def set_skills(self, registry) -> None:
        if registry is None:
            return

        def load_skill(name, item=None):
            print(registry.load(name, item))

        def list_skills():
            print(registry.catalog())

        self._functions.update(load_skill=load_skill, list_skills=list_skills)

    def run(self, code: str, lang: str = "python", timeout: float | None = None) -> ExecResult:
        from biomni.tool.support_tools import clear_captured_plots, get_captured_plots, run_python_repl
        from biomni.utils import inject_custom_functions_to_repl, run_bash_script, run_r_code, run_with_timeout

        timeout = timeout or self.timeout
        if lang == "r":
            return ExecResult(run_with_timeout(run_r_code, [code], timeout=timeout))
        if lang == "bash":
            return ExecResult(run_with_timeout(run_bash_script, [code], timeout=timeout))
        clear_captured_plots()
        inject_custom_functions_to_repl(self._functions)
        out = run_with_timeout(run_python_repl, [code], timeout=timeout)
        return ExecResult(out, images=list(get_captured_plots()), timed_out=out.startswith("ERROR: Code execution timed out"))

    def reset(self) -> None:
        from biomni.tool.support_tools import _persistent_namespace

        _persistent_namespace.clear()
