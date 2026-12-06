"""Agent Skills support for A1 (sable Step 1).

A skill is a folder with a SKILL.md file: YAML frontmatter with at least
``name`` and ``description``, then a markdown body. Optional ``references/``
and ``scripts/`` folders hold material the agent opens only when needed.
See https://agentskills.io for the format.

In ``tool_selection="skills"`` mode the system prompt lists only each skill's
name and description. The agent reads a skill's body on demand by calling
``load_skill(name)`` inside an ``<execute>`` block.
"""

from __future__ import annotations

from biomni.skills.registry import Skill, SkillRegistry, parse_skill_md

__all__ = ["Skill", "SkillRegistry", "parse_skill_md"]
