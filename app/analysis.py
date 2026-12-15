"""Step 1 and 2: what does the job ask for, and how well does the CV prove it?"""
import re
from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel

from .llm import LLM, ask_validated
from .retrieval import CVIndex
from .skills import find_skills, matches

STRONG, PARTIAL, MISSING = "strong", "partial", "missing"


class Requirement(BaseModel):
    name: str
    category: str = "skill"


class RequirementList(BaseModel):
    requirements: list[Requirement]


class Assessment(BaseModel):
    name: str
    level: Literal["strong", "partial", "none"]
    chunk_ids: list[str] = []
    reason: str = ""


class AssessmentList(BaseModel):
    items: list[Assessment]


# Too vague to be useful: every job asks for these, and every developer has them.
GENERIC = {"software development", "writing code", "programming", "coding", "software engineering",
           "software engineer", "development", "engineering"}


@dataclass
class Gap:
    requirement: str
    status: str            # strong | partial | missing
    reason: str
    score: float = 0.0
    evidence: list[str] = field(default_factory=list)  # chunk ids
    category: str = "skill"   # skill | tool | responsibility (responsibilities are not scored)
    assessed_by: str = "rules"  # rules | ai (AI judged the CV lines it was shown)


SOFT = re.compile(
    r"\b(team|teamwork|agile|scrum|communicat\w*|collaborat\w*|remote|methodolog\w*|stakeholder\w*|"
    r"mentor\w*|leadership|problem.solving|detail.oriented|sdlc|life.?cycle)\b", re.I)


def _category(name: str, given: str) -> str:
    """Safety net: Gemini labels vary between runs, so ways of working are always 'responsibility'."""
    return "responsibility" if SOFT.search(name) else given


def extract_requirements(jd: str, llm: LLM, limit: int = 15) -> list[Requirement]:
    prompt = (
        "Read this job description and list the concrete skills, tools and responsibilities it asks for. "
        'Reply as JSON: {"requirements":[{"name":"short name","category":"tool|skill|responsibility"}]}. '
        "Category rules: tool = a named language, product or framework (Python, Terraform); "
        "skill = a technical ability (Infrastructure as Code); "
        "responsibility = a task or way of working (writing tests, teamwork, Agile, communication). "
        "Skip vague items every developer has, such as 'software development' or 'writing code'. "
        f"At most {limit} items, names under 40 characters.\n\nJOB DESCRIPTION:\n{jd}"
    )
    parsed = ask_validated(llm, prompt, RequirementList)
    items: list[Requirement] = []
    if parsed:
        seen: set[str] = set()
        for r in parsed.requirements:
            name = r.name.strip()
            if name and len(name) <= 40 and name.lower() not in seen and name.lower() not in GENERIC:
                seen.add(name.lower())
                items.append(Requirement(name=name, category=r.category))
    if not items:  # fallback: scan for known skills
        items = [Requirement(name=n) for n in find_skills(jd)]
    return [Requirement(name=r.name, category=_category(r.name, r.category)) for r in items][:limit]


MAX_CV_CHARS = 16000


def assess_responsibilities(reqs: list[Requirement], index: CVIndex, llm: LLM) -> dict[str, Gap]:
    """One model call judges every responsibility against the whole CV.

    Showing the whole CV (not a few search results) means a retrieval miss cannot hide a line, and a single
    call at temperature 0 keeps answers consistent between runs.
    Guard rails: the model must cite CV line ids that really exist. A 'strong' or 'partial' answer that
    cites none is ignored, and that responsibility falls back to the plain similarity check.
    """
    wanted = {r.name.lower(): r.name for r in reqs}
    if not wanted or not index.chunks:
        return {}
    lines, used = [], 0
    for c in index.chunks:
        line = f"[{c.id}] {c.labelled}"
        used += len(line)
        if used > MAX_CV_CHARS:
            break
        lines.append(line)
    prompt = (
        "Below are the lines of a CV, then a list of job responsibilities. For EACH responsibility decide "
        "whether the CV clearly shows the person has done it. Reply as JSON: "
        '{"items":[{"name":"the responsibility, copied exactly","level":"strong|partial|none",'
        '"chunk_ids":["ids of the CV lines you relied on"],"reason":"one short sentence"}]}. '
        "strong = a line directly shows it; partial = related but indirect; none = no line shows it. "
        "Use only the CV lines given. Do not assume anything that is not written.\n\nCV LINES:\n"
        + "\n".join(lines) + "\n\nRESPONSIBILITIES:\n" + "\n".join(f"- {name}" for name in wanted.values())
    )
    parsed = ask_validated(llm, prompt, AssessmentList)
    if parsed is None:
        return {}
    out: dict[str, Gap] = {}
    for item in parsed.items:
        key = item.name.strip().lower()
        if key not in wanted or key in out:
            continue
        name = wanted[key]
        valid = [c for c in item.chunk_ids if c in index.by_id]
        if item.level == "none":
            out[key] = Gap(name, MISSING, "No CV line clearly shows this. Prepare a real example if you have one.",
                           0.0, [], assessed_by="ai")
        elif valid:
            status = STRONG if item.level == "strong" else PARTIAL
            out[key] = Gap(name, status, (item.reason or "Related CV lines found.") + " Prepare an example.",
                           0.0, valid, assessed_by="ai")
    return out


def check_gaps(requirements: list[Requirement], index: CVIndex, llm: Optional[LLM] = None) -> list[Gap]:
    gaps: list[Gap] = []
    pending = [r for r in requirements if r.category == "responsibility"]
    judged = assess_responsibilities(pending, index, llm) if pending and llm is not None and llm.available else {}
    for req in requirements:
        if req.category == "responsibility" and req.name.lower() in judged:
            gaps.append(judged[req.name.lower()])
            continue
        proof = [c for c in index.chunks if c.section.lower() != "skills" and matches(c.text, req.name)]
        listed = [c for c in index.chunks if c.section.lower() == "skills" and matches(c.text, req.name)]
        if proof:
            gaps.append(Gap(req.name, STRONG, "Used in your experience or projects.", 1.0, [c.id for c in proof[:3]]))
        elif listed:
            gaps.append(Gap(req.name, PARTIAL, "Listed in skills, but no project or job line shows it in use.",
                            0.5, [c.id for c in listed[:2]]))
        else:
            hits = index.search(req.name, k=2)
            if hits and hits[0].score >= index.partial_threshold:
                gaps.append(Gap(req.name, PARTIAL, "Related experience found, but not this exact skill.",
                                hits[0].score, [h.chunk.id for h in hits[:2]]))
            else:
                gaps.append(Gap(req.name, MISSING, "Nothing in your CV supports this.", 0.0, []))

    for gap, req in zip(gaps, requirements):
        gap.category = req.category
        if gap.category == "responsibility" and gap.assessed_by == "rules":
            # Matching a sentence is a weak test for "how you work", so do not call it a failure.
            gap.reason = ("Prepare a real example from your work for this."
                          if gap.status == MISSING else gap.reason + " Prepare an example.")
    return gaps


def is_scored(gap: Gap) -> bool:
    """Skills and tools count toward readiness; responsibilities are interview topics only."""
    return gap.category != "responsibility"
