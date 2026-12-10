"""Code that runs inside the isolated kernel. Imported there by KernelExecutor."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

_registry = None
_notes = None


def install_skills(snapshot_path: str) -> None:
    """Rebuild the agent's skill registry from the JSON snapshot KernelExecutor wrote."""
    global _registry
    from biomni.skills import Skill, SkillRegistry

    global _notes
    data = json.loads(Path(snapshot_path).read_text())
    reg = SkillRegistry()
    notes = SkillRegistry()
    for d in data:
        (notes if d.get("kind") == "note" else reg).add(
            Skill(
                name=d["name"],
                description=d["description"],
                body=d["body"],
                sections=d["sections"],
                path=Path(d["path"]) if d.get("path") else None,
                source=d.get("source", ""),
            )
        )
    _registry = reg
    _notes = notes if len(list(notes)) else None


def load_skill(name: str, item: str | None = None) -> None:
    """Print a skill, or one item of it."""
    if _registry is None:
        print("No skills are available in this session.")
        return
    print(_registry.load(name, item))


def list_skills() -> None:
    """Print the name and description of every skill."""
    if _registry is None:
        print("No skills are available in this session.")
        return
    print(_registry.catalog())


def read_note(name: str, item: str | None = None) -> None:
    """Print a reference note (background knowledge)."""
    from biomni.skills.notes import read_note as _read

    print(_read(_notes, name, item))


def list_notes() -> None:
    """Print the name and description of every reference note."""
    print(_notes.catalog() if _notes is not None else "No reference notes are available in this session.")


def run_shell(lang: str, code: str) -> None:
    """Run R or bash in a child process of the kernel, so it inherits the kernel's
    scrubbed environment and working directory, and dies with an interrupt."""
    import tempfile

    suffix = ".R" if lang == "r" else ".sh"
    cmd = ["Rscript"] if lang == "r" else ["bash"]
    with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False) as f:
        f.write(code)
        path = f.name
    try:
        proc = subprocess.run([*cmd, path], capture_output=True, text=True)
    except FileNotFoundError:
        print(f"Error: {cmd[0]} is not installed in this environment.")
        return
    finally:
        Path(path).unlink(missing_ok=True)
    out = proc.stdout
    if proc.returncode != 0:
        out += f"\nError (exit code {proc.returncode}):\n{proc.stderr}"
    elif proc.stderr.strip():
        out += f"\n{proc.stderr}"
    print(out.rstrip())


def _unavailable(name: str, reason: str):
    def stub(*args, **kwargs):
        raise RuntimeError(f"Tool '{name}' is not available in the isolated kernel: {reason}")

    stub.__name__ = name
    return stub
