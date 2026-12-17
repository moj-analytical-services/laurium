#!/usr/bin/env python3
"""Sanity-check the starter's Copilot instruction, agent and skill metadata."""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ERRORS = []


def frontmatter(path: Path):
    """Parse the YAML frontmatter at the top of a Markdown file.

    Problems with the frontmatter are recorded in ``ERRORS``.

    Parameters
    ----------
    path : Path
        Markdown file to read.

    Returns
    -------
    dict
        The parsed frontmatter, or an empty dict if it is missing or
        invalid.
    """
    content = path.read_text(encoding="utf-8")
    if not content.startswith("---\n"):
        ERRORS.append(f"{path}: missing YAML frontmatter")
        return {}
    parts = content.split("---\n", 2)
    if len(parts) < 3:
        ERRORS.append(f"{path}: unterminated YAML frontmatter")
        return {}
    try:
        data = yaml.safe_load(parts[1])
    except yaml.YAMLError as exc:
        ERRORS.append(f"{path}: invalid YAML: {exc}")
        return {}
    if not isinstance(data, dict):
        ERRORS.append(f"{path}: YAML frontmatter should be mapping")
        return {}
    return data


def require(cond, message):
    """Record ``message`` in ``ERRORS`` if ``cond`` is false."""
    if not cond:
        ERRORS.append(message)


def main():
    """Check the harness files and print a summary.

    Returns
    -------
    int
        Exit code: 0 if every check passes, otherwise 1.
    """
    require(
        (ROOT / ".github/copilot-instructions.md").is_file(),
        "Missing repository instructions",
    )
    agents = sorted((ROOT / ".github/agents").glob("*.agent.md"))
    skills = sorted((ROOT / ".github/skills").glob("*/SKILL.md"))
    instructions = sorted(
        (ROOT / ".github/instructions").glob("*.instructions.md")
    )
    require(bool(agents), "No custom agents found")
    require(bool(skills), "No skills found")
    for path in agents:
        info = frontmatter(path)
        for field in ("name", "description"):
            require(
                isinstance(info.get(field), str)
                and bool(info.get(field).strip()),
                f"{path}: missing {field}",
            )
        require(
            info.get("include-custom-instructions") is True,
            f"{path}: include-custom-instructions must be true",
        )
        require(
            isinstance(info.get("tools"), list) and bool(info["tools"]),
            f"{path}: specify tool groups",
        )
    for path in skills:
        info = frontmatter(path)
        require(
            info.get("name") == path.parent.name,
            f"{path}: name should match directory",
        )
        require(
            isinstance(info.get("description"), str)
            and bool(info["description"].strip()),
            f"{path}: missing description",
        )
    for path in instructions:
        info = frontmatter(path)
        require(
            isinstance(info.get("applyTo"), str)
            and bool(info["applyTo"].strip()),
            f"{path}: missing applyTo",
        )
    for name in ("SPECIFICATION.md", "ARCHITECTURE.md", "REVIEW_REPORT.md"):
        require((ROOT / "docs" / name).is_file(), f"Missing docs/{name}")
    if ERRORS:
        print("Harness validation failed:")
        for err in ERRORS:
            print(" -", err)
        return 1
    print(
        f"Harness validation passed: {len(agents)} agents, "
        f"{len(skills)} skills, {len(instructions)} scoped instructions"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
