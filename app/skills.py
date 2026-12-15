"""A small vocabulary of technical skills, used for fast, deterministic checks."""
import json
import re
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def vocab() -> dict[str, list[str]]:
    return json.loads((Path(__file__).parent / "skills.json").read_text(encoding="utf-8"))


def _pattern(alias: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])")


def find_skills(text: str) -> list[str]:
    """Canonical skill names found in `text`, in order of first appearance."""
    low = text.lower()
    found: list[tuple[int, str]] = []
    for canonical, aliases in vocab().items():
        positions = [m.start() for a in aliases if (m := _pattern(a).search(low))]
        if positions:
            found.append((min(positions), canonical))
    return [name for _, name in sorted(found)]


def aliases_for(requirement: str) -> list[str]:
    for canonical, aliases in vocab().items():
        if canonical.lower() == requirement.lower():
            return aliases
    return [requirement.lower()]


def matches(text: str, requirement: str) -> bool:
    low = text.lower()
    return any(_pattern(a).search(low) for a in aliases_for(requirement))
