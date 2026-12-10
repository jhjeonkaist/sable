"""Native tool-calling action protocol for A1 (sable Step 3).

With ``action_protocol="tools"`` the model acts through function calls instead of the
``<execute>`` / ``<solution>`` tags. The functions are deliberately few and coarse:
code stays the action language (custom tools are still called from inside code), so the
environment, tools and know-how that make an A1 agent useful are unchanged.
"""

from __future__ import annotations

import uuid

TOOLS_CORRECTION_TEXT = (
    "Your reply did not call a function. Call execute_code to run code, "
    "load_skill to read a skill, or finish with the final answer."
)

LANG_PREFIX = {"python": "", "r": "#!R\n", "bash": "#!BASH\n"}


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


EXECUTE_CODE = _fn(
    "execute_code",
    "Run code in the persistent environment and return its printed output and errors. Variables, "
    "imports and loaded data persist between calls. Print what you need to see.",
    {
        "code": {"type": "string", "description": "The code to run."},
        "language": {
            "type": "string",
            "enum": ["python", "r", "bash"],
            "description": "Language of the code. Default python.",
        },
    },
    ["code"],
)

LOAD_SKILL = _fn(
    "load_skill",
    "Return a skill: what it is for, how to import or call its functions, and its procedures. "
    "Pass item to get the full details of one function or one section.",
    {
        "name": {"type": "string", "description": "Skill name from the Skills list."},
        "item": {"type": "string", "description": "Optional function or section name within the skill."},
    },
    ["name"],
)

READ_NOTE = _fn(
    "read_note",
    "Return a reference note: background knowledge such as definitions, facts, known pitfalls, and "
    "procedures for particular situations. Apply what fits the task; a procedure applies only when its "
    "stated purpose matches it.",
    {
        "name": {"type": "string", "description": "Note name from the Reference notes list."},
        "item": {"type": "string", "description": "Optional section name within the note."},
    },
    ["name"],
)

FINISH = _fn(
    "finish",
    "Give the final answer and end the task. Call it once, when you are done. The answer must be "
    "complete and self-contained: the user sees only this text.",
    {"answer": {"type": "string", "description": "The final answer."}},
    ["answer"],
)

DELEGATE = _fn(
    "delegate",
    "Hand a self-contained sub-task to a helper that starts with a fresh history but the same "
    "environment, tools and skills. Returns the helper's answer. Use it for a separable piece of "
    "work whose intermediate steps you do not need to see. State everything the helper needs.",
    {
        "task": {"type": "string", "description": "The sub-task, with all needed context and the expected answer format."},
    },
    ["task"],
)


def action_tools(skills: bool, delegate: bool, notes: bool = False) -> list[dict]:
    tools = [EXECUTE_CODE]
    if skills:
        tools.append(LOAD_SKILL)
    if notes:
        tools.append(READ_NOTE)
    if delegate:
        tools.append(DELEGATE)
    tools.append(FINISH)
    return tools


def protocol_prompt(skills: bool, delegate: bool, notes: bool = False) -> str:
    lines = [
        "",
        "",
        "Action protocol (this replaces every earlier instruction about <execute>, <solution> and",
        "<observation> tags; do not write those tags; everything else above still applies):",
        "You act by calling functions.",
        "- execute_code(code, language): run Python (default), R or Bash in a persistent environment and",
        "  get the printed output back. Call the functions described above from inside your code, and",
        "  save and print their results.",
    ]
    if skills:
        lines.append("- load_skill(name, item): read a skill before using its functions.")
    if notes:
        lines.append("- read_note(name, item): read a reference note (background knowledge).")
    if delegate:
        lines.append("- delegate(task): hand a self-contained sub-task to a helper with a fresh history.")
    lines += [
        "- finish(answer): give the complete final answer. This ends the task.",
        "In every reply, write your reasoning and the plan checklist (updated as described above) as text,",
        "then call a function. A reply without a function call does nothing.",
    ]
    return "\n".join(lines) + "\n"


def content_text(content) -> str:
    """Plain text of a message content (string or list of content blocks)."""
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") in ("text", "output_text", "redacted_text"):
                part = block.get("text") or block.get("content") or ""
                if isinstance(part, str):
                    parts.append(part)
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return "" if content is None else str(content)


def with_ids(calls: list[dict]) -> list[dict]:
    """Tool calls with an id each (some servers omit it; the reply must reference one)."""
    out = []
    for c in calls or []:
        c = dict(c)
        if not c.get("id"):
            c["id"] = f"call_{uuid.uuid4().hex[:12]}"
        out.append(c)
    return out
