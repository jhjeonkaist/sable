"""Know-how as background knowledge (sable Step 1, ``knowhow_mode``).

Biomni's know-how documents are expert knowledge the agent consults while it works:
definitions, facts, known pitfalls, and procedures that hold for particular situations.
Upstream A1 puts them in the system prompt as reference material. Turned into skills,
they read like procedures to execute, and models tend to run their steps whatever the
question. This module keeps them as reference notes:

- ``knowhow_mode="prompt"`` (default in skills mode): know-how stays in the system prompt,
  exactly as upstream; only tools become skills.
- ``knowhow_mode="reference"``: the prompt lists note names and descriptions; the agent reads
  a note with ``read_note(name)``. Every note is framed as background, not as steps.
- ``knowhow_mode="skills"``: know-how becomes skills (the first Step 1 behaviour), with the
  same background framing added to each.
"""

from __future__ import annotations

from biomni.skills.registry import Skill, SkillRegistry, slugify

KNOWHOW_MODES = ("prompt", "reference", "skills")

BACKGROUND_HEADER = (
    "[Background knowledge: definitions, facts, known pitfalls, and procedures for particular "
    "situations. Use what applies to the current question. A procedure applies only when its "
    "stated purpose matches the task; general facts and definitions apply wherever they are relevant.]"
)


def notes_from_know_how(documents: dict) -> list[Skill]:
    """One reference note per know-how document (KnowHowLoader.documents)."""
    notes = []
    for doc_id, doc in documents.items():
        content = doc.get("content_without_metadata") or doc.get("content") or ""
        from biomni.skills.convert import _split_markdown

        body, sections = _split_markdown(content)
        desc = " ".join(str(doc.get("description") or doc.get("name") or doc_id).split())
        notes.append(Skill(name=slugify(str(doc_id)), description=desc[:1024], body=body, sections=sections,
                           source=f"know_how:{doc_id}"))
    return notes


def read_note(registry: SkillRegistry | None, name: str, item: str | None = None) -> str:
    """A note's text with the background framing, or a hint when the name is unknown."""
    if registry is None:
        return "No reference notes are available in this session."
    if registry.get(name) is None:
        close = [n for n in (s.name for s in registry) if name.lower() in n or n in name.lower()]
        hint = f" Did you mean: {', '.join(close[:5])}?" if close else ""
        return f"No note named '{name}'.{hint} Call list_notes() to see all notes."
    text = registry.load(name, item).replace("load_skill(", "read_note(")
    return f"{BACKGROUND_HEADER}\n\n{text}"


def notes_catalog(registry: SkillRegistry | None) -> str:
    return registry.catalog() if registry is not None else ""
