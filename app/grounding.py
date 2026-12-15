"""The heart of the project: is each claim in an answer backed by the CV?

Order of checks (all deterministic):
  1. Find the best matching CV lines (vector search).
  2. No close line         -> unsupported
  3. Tool/skill named in the claim that appears nowhere in the CV -> unsupported
  4. Numbers in the claim that are not in the evidence:
        same unit as an evidence number but different value -> contradicted
        otherwise                                           -> unsupported
  5. Otherwise            -> supported

An optional LLM judge may then make a verdict STRICTER, never more lenient.
"""
import re
from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel

from .llm import LLM, ask_validated
from .retrieval import CVIndex
from .skills import find_skills

SUPPORTED, UNSUPPORTED, CONTRADICTED = "supported", "unsupported", "contradicted"
_SEVERITY = {SUPPORTED: 0, UNSUPPORTED: 1, CONTRADICTED: 2}

_NUMBER = re.compile(r"(\d+(?:\.\d+)?)\s*(%|[A-Za-z]+)?")
_UNIT_STOP = {"of", "and", "to", "in", "on", "at", "for", "with", "the", "a", "by", "from", "or"}


@dataclass
class ClaimResult:
    claim: str
    verdict: str
    reason: str
    evidence: list[dict] = field(default_factory=list)  # [{id, section, text, score}]


class Judgement(BaseModel):
    verdict: Literal["supported", "unsupported", "contradicted"]
    reason: str = ""


def split_claims(answer: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
    claims = []
    for p in parts:
        p = re.sub(r"^\s*[-*•\d.)]+\s*", "", p).strip()
        if len(p.split()) >= 4 and not p.endswith("?"):
            claims.append(p)
    return claims


def numbers(text: str) -> list[tuple[str, str]]:
    """[(value, unit)] such as ('84', '%'), ('4', 'team'). Unit is the next word, singularised."""
    out = []
    for m in _NUMBER.finditer(text):
        value, unit = m.group(1), (m.group(2) or "").lower()
        if unit != "%":
            unit = "" if unit in _UNIT_STOP else unit.rstrip("s")
        out.append((value, unit))
    return out


def _stricter(a: str, b: str) -> str:
    return a if _SEVERITY[a] >= _SEVERITY[b] else b


def check_claim(claim: str, index: CVIndex, llm: Optional[LLM] = None) -> ClaimResult:
    hits = index.search(claim, k=3)
    good = [h for h in hits if h.score >= index.support_threshold]
    evidence = [{"id": h.chunk.id, "section": h.chunk.section, "text": h.chunk.labelled, "score": round(h.score, 2)}
                for h in (good or hits[:1])]

    # Name the missing tool first: "AWS is not in your CV" is more useful than "no line matches".
    missing_skills = sorted(set(find_skills(claim)) - set(find_skills(index.full_text())))
    if missing_skills:
        return ClaimResult(claim, UNSUPPORTED, f"Not in your CV: {', '.join(missing_skills)}.", evidence)
    if not good:
        return ClaimResult(claim, UNSUPPORTED, "Your CV does not say this. The closest line is shown for reference, but it is not a match.", evidence)

    ev_nums = numbers(" ".join(h.chunk.text for h in good))
    ev_values = {v for v, _ in ev_nums}
    verdict, reason = SUPPORTED, "Matches your CV."
    for value, unit in numbers(claim):
        if value in ev_values:
            continue
        clash = [v for v, u in ev_nums if unit and u == unit]
        if clash:
            verdict, reason = CONTRADICTED, f"Your CV says {clash[0]}{'' if unit == '%' else ' ' + unit}, not {value}."
            break
        verdict, reason = UNSUPPORTED, f"The number {value} is not in your CV."

    if verdict == SUPPORTED and llm is not None and llm.available:
        verdict, reason = _judge(claim, good, llm, verdict, reason)
    return ClaimResult(claim, verdict, reason, evidence)


def _judge(claim, good, llm, verdict, reason):
    facts = "\n".join(f"- {h.chunk.labelled}" for h in good)
    prompt = (
        "Check a claim against facts from a CV. Reply as JSON: "
        '{"verdict":"supported|unsupported|contradicted","reason":"one short sentence"}. '
        "Say supported only if the facts clearly back every part of the claim.\n"
        f"FACTS:\n{facts}\n\nCLAIM: {claim}"
    )
    judged = ask_validated(llm, prompt, Judgement)
    if judged and _stricter(verdict, judged.verdict) != verdict:  # can only downgrade
        return judged.verdict, judged.reason or "Flagged by the AI judge."
    return verdict, reason


def check_answer(answer: str, index: CVIndex, llm: Optional[LLM] = None) -> list[ClaimResult]:
    return [check_claim(c, index, llm) for c in split_claims(answer)]
