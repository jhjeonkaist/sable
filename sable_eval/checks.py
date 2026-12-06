"""Answer checks for sable_eval.

Each check takes (answer, workdir) and returns (passed: bool, detail: str).
The answer is the text inside the agent's final <solution> tag, or its whole
final message when there is no tag.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

_NUM = re.compile(r"(?<![A-Za-z0-9_-])-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")


def extract_solution(text: str) -> str:
    m = re.findall(r"<solution>(.*?)</solution>", text or "", re.DOTALL | re.IGNORECASE)
    return m[-1].strip() if m else (text or "").strip()


def numbers_in(text: str) -> list[float]:
    out = []
    for tok in _NUM.findall(text):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            pass
    return out


@dataclass
class Number:
    value: float
    tol: float = 1e-6

    def __call__(self, answer: str, workdir: Path) -> tuple[bool, str]:
        nums = numbers_in(answer)
        ok = any(abs(n - self.value) <= self.tol for n in nums)
        return ok, f"expected {self.value}±{self.tol}, found {nums[:8]}"


@dataclass
class Contains:
    """All tokens must appear as whole words (case-insensitive)."""

    tokens: list[str]

    def __call__(self, answer: str, workdir: Path) -> tuple[bool, str]:
        missing = [
            t for t in self.tokens if not re.search(rf"(?<![\w-]){re.escape(t)}(?![\w-])", answer, re.IGNORECASE)
        ]
        return not missing, f"missing {missing}" if missing else "all tokens present"


@dataclass
class Sequence:
    """Items must appear in this order, comma-separated (spaces ignored)."""

    items: list[str]

    def __call__(self, answer: str, workdir: Path) -> tuple[bool, str]:
        norm = re.sub(r"\s+", "", answer)
        want = ",".join(self.items)
        return want in norm, f"expected sequence {want}"


@dataclass
class Regex:
    pattern: str

    def __call__(self, answer: str, workdir: Path) -> tuple[bool, str]:
        ok = re.search(self.pattern, answer, re.IGNORECASE | re.DOTALL) is not None
        return ok, f"pattern {self.pattern!r}"


@dataclass
class CsvFile:
    """A CSV the agent must write: required columns and expected rows (by key column)."""

    name: str
    key: str
    expected: dict[str, dict[str, float]]
    tol: float = 1e-3

    def __call__(self, answer: str, workdir: Path) -> tuple[bool, str]:
        path = workdir / self.name
        if not path.exists():
            return False, f"{self.name} not written"
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        got = {r.get(self.key, ""): r for r in rows}
        for k, cols in self.expected.items():
            if k not in got:
                return False, f"row {k} missing"
            for c, v in cols.items():
                try:
                    if abs(float(got[k][c]) - v) > self.tol:
                        return False, f"{k}.{c}={got[k][c]} expected {v}"
                except (KeyError, ValueError):
                    return False, f"{k}.{c} unreadable"
        return True, "file ok"


@dataclass
class AllOf:
    checks: list = field(default_factory=list)

    def __call__(self, answer: str, workdir: Path) -> tuple[bool, str]:
        details = []
        for c in self.checks:
            ok, d = c(answer, workdir)
            details.append(d)
            if not ok:
                return False, "; ".join(details)
        return True, "; ".join(details)
