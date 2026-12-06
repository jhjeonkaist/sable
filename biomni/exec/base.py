"""Executor interface: where the agent's <execute> code runs."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

R_MARKERS = ("#!R", "# R code", "# R script")
BASH_MARKERS = ("#!BASH", "# Bash script")
CLI_MARKER = "#!CLI"


@dataclass
class ExecResult:
    output: str
    images: list[str] = field(default_factory=list)  # data:image/png;base64,... strings
    timed_out: bool = False
    restarted: bool = False  # the execution environment was restarted and its state lost


def classify(code: str) -> tuple[str, str]:
    """Split an <execute> block into (language, code) using A1's marker rules.

    Languages: "python", "r", "bash". A "#!CLI" block becomes a one-line bash command.
    """
    stripped = code.strip()
    if stripped.startswith(R_MARKERS):
        return "r", re.sub(r"^#!R|^# R code|^# R script", "", code, count=1).strip()
    if stripped.startswith(CLI_MARKER):
        return "bash", re.sub(r"^#!CLI", "", code, count=1).strip().replace("\n", " ")
    if stripped.startswith(BASH_MARKERS):
        return "bash", re.sub(r"^#!BASH|^# Bash script", "", code, count=1).strip()
    return "python", code


class Executor(ABC):
    """Runs code for an agent and keeps Python state between calls."""

    @abstractmethod
    def run(self, code: str, lang: str = "python", timeout: float | None = None) -> ExecResult:
        """Run code and return its output. Never raises for errors in the code itself."""

    def bind_functions(self, functions: dict) -> None:  # noqa: B027 - optional hook
        """Make these callables available by name to the code being run."""

    def set_skills(self, registry) -> None:  # noqa: B027 - optional hook
        """Make load_skill()/list_skills() for this skill registry available."""

    def reset(self) -> None:  # noqa: B027 - optional hook
        """Drop all state."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources (processes, temp files)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
