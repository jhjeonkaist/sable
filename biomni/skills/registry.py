"""Skill objects, a registry, and SKILL.md parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Keep every observation under A1's 10,000-character truncation limit.
MAX_LOAD_CHARS = 9000

_NAME_RE = re.compile(r"[^a-z0-9-]+")


def slugify(text: str) -> str:
    """Lowercase, hyphen-separated skill name as the Agent Skills spec expects."""
    s = _NAME_RE.sub("-", text.strip().lower()).strip("-")
    return re.sub(r"-{2,}", "-", s)[:64] or "skill"


def parse_skill_md(text: str) -> tuple[dict, str]:
    """Split a SKILL.md into (frontmatter dict, body). Missing frontmatter gives {}."""
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.DOTALL)
    if not m:
        return {}, text
    meta = yaml.safe_load(m.group(1)) or {}
    if not isinstance(meta, dict):
        meta = {}
    return meta, m.group(2)


@dataclass
class Skill:
    name: str
    description: str
    body: str = ""
    # Named sections the agent can load one at a time, e.g. one per function.
    sections: dict[str, str] = field(default_factory=dict)
    # Folder on disk for skills loaded from files; bundled files live under it.
    path: Path | None = None
    source: str = "generated"

    def files(self) -> list[str]:
        if not self.path:
            return []
        return sorted(
            str(p.relative_to(self.path)) for p in self.path.rglob("*") if p.is_file() and p.name != "SKILL.md"
        )

    def render(self, section: str | None = None) -> str:
        if section:
            if section in self.sections:
                return self.sections[section]
            if self.path:
                candidate = (self.path / section).resolve()
                if candidate.is_file() and self.path.resolve() in candidate.parents:
                    return candidate.read_text()
            options = sorted(self.sections) + self.files()
            return f"Skill '{self.name}' has no section or file '{section}'. Available: {', '.join(options) or 'none'}"
        text = f"# Skill: {self.name}\n\n{self.body.strip()}\n"
        files = self.files()
        if files:
            text += "\n## Bundled files\n" + "\n".join(f"- {f}" for f in files)
            text += f"\nOpen one with load_skill({self.name!r}, '<file>'), or read it from {self.path}.\n"
        if self.sections:
            text += (
                f"\n## Details\nFull documentation for each item: load_skill({self.name!r}, '<item>'). "
                f"Items: {', '.join(sorted(self.sections))}\n"
            )
        return text

    def to_skill_md(self) -> str:
        meta = yaml.safe_dump({"name": self.name, "description": self.description}, sort_keys=False, allow_unicode=True)
        out = f"---\n{meta}---\n\n{self.body.strip()}\n"
        if self.sections:
            out += "\n## Details\n\nFull documentation for each item is in references/.\n"
        return out

    def write(self, root: Path) -> Path:
        """Write this skill as a folder under root; sections become references/<item>.md."""
        folder = Path(root) / self.name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_text(self.to_skill_md())
        if self.sections:
            ref = folder / "references"
            ref.mkdir(exist_ok=True)
            for key, text in self.sections.items():
                (ref / f"{key}.md").write_text(text)
        return folder

    @classmethod
    def from_folder(cls, folder: Path, source: str = "file") -> Skill:
        folder = Path(folder)
        meta, body = parse_skill_md((folder / "SKILL.md").read_text())
        name = str(meta.get("name") or folder.name)
        desc = str(meta.get("description") or "").strip()
        sections = {}
        ref = folder / "references"
        if ref.is_dir():
            sections = {p.stem: p.read_text() for p in sorted(ref.glob("*.md"))}
        return cls(name=name, description=desc, body=body, sections=sections, path=folder, source=source)


class SkillRegistry:
    """Ordered collection of skills. Later additions with the same name win."""

    def __init__(self):
        self._skills: dict[str, Skill] = {}

    def __contains__(self, name: str) -> bool:
        return name in self._skills

    def __len__(self) -> int:
        return len(self._skills)

    def __iter__(self):
        return iter(self._skills.values())

    def add(self, skill: Skill) -> None:
        self._skills[skill.name] = skill

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def add_dir(self, root: str | Path) -> int:
        """Add every <root>/<skill>/SKILL.md. Returns how many were added."""
        root = Path(root)
        n = 0
        if not root.is_dir():
            return 0
        for skill_md in sorted(root.glob("*/SKILL.md")):
            self.add(Skill.from_folder(skill_md.parent))
            n += 1
        return n

    def catalog(self) -> str:
        """One line per skill: the only part of each skill that sits in the system prompt."""
        return "\n".join(f"- {s.name}: {s.description}" for s in self._skills.values())

    def load(self, name: str, section: str | None = None) -> str:
        skill = self.get(name)
        if skill is None:
            close = [n for n in self._skills if name.lower() in n or n in name.lower()]
            hint = f" Did you mean: {', '.join(close[:5])}?" if close else ""
            return f"No skill named '{name}'.{hint} Call list_skills() to see all skills."
        text = skill.render(section)
        if len(text) > MAX_LOAD_CHARS:
            text = (
                text[:MAX_LOAD_CHARS]
                + f"\n\n[truncated at {MAX_LOAD_CHARS} characters; load a single item with load_skill({name!r}, '<item>')]"
            )
        return text
