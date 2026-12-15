"""Step 3: mock-interview questions and grounded answer drafts."""
import re
from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel

from .analysis import MISSING, PARTIAL, STRONG, Gap
from .grounding import ClaimResult, check_claim, split_claims, SUPPORTED
from .llm import LLM, ask
from .retrieval import CVIndex

BEHAVIOURAL = [
    "Tell me about a time you debugged a hard problem. How did you find the cause?",
    "Describe a time you disagreed with a teammate. What happened?",
]


class Question(BaseModel):
    id: int
    text: str
    requirement: str = ""
    status: str = ""


def make_questions(gaps: list[Gap]) -> list[Question]:
    order = {MISSING: 0, PARTIAL: 1, STRONG: 2}   # practise weak spots first
    templates = {
        STRONG: "Your CV shows {r} in real work. Walk me through one example: the problem, what you did, and the result.",
        PARTIAL: "{r} appears on your CV, but without a concrete example. Describe a time you really used it.",
        MISSING: "This role asks for {r}, which is not on your CV. How would you become productive with it in your first month?",
    }
    # Responsibilities ("technical design decisions", "agile teamwork") are about how you work,
    # so ask for a real story instead of "how would you learn it?".
    story = {
        STRONG: "Tell me about a time you did this in your work: {r}. What was the situation, what did you do, and what was the result?",
        PARTIAL: "Tell me about a time you did this in your work: {r}. What was the situation, what did you do, and what was the result?",
        MISSING: "This job involves {r}. Do you have a real example, even from a project or your studies? If not, how would you approach it?",
    }

    def text_for(g: Gap) -> str:
        table = story if g.category == "responsibility" else templates
        return table[g.status].format(r=g.requirement)

    questions = [
        Question(id=i, text=text_for(g), requirement=g.requirement, status=g.status)
        for i, g in enumerate(sorted(gaps, key=lambda g: order[g.status]), start=1)
    ]
    start = len(questions) + 1
    questions += [Question(id=start + i, text=t, requirement="behavioural") for i, t in enumerate(BEHAVIOURAL)]
    return questions


@dataclass
class Draft:
    text: str
    sources: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)   # sentences dropped because the CV does not back them
    note: str = ""


def draft_answer(question: Question, index: CVIndex, llm: Optional[LLM]) -> Draft:
    query = question.requirement if question.requirement != "behavioural" else question.text
    hits = [h for h in index.search(query, k=3) if h.score >= index.partial_threshold]
    if not hits:
        return Draft("[Add real experience here. Your CV has nothing to support an answer to this yet.]",
                     note="Nothing in your CV matches, so nothing was invented.")
    # A title line ("Open source - DevTrack") carries no detail: bring in the bullets written under it.
    chosen, seen = [], set()
    for h in hits:
        group = [h.chunk] + [c for c in index.chunks if c.context and c.context == h.chunk.text]
        for c in group:
            if c.id not in seen:
                seen.add(c.id)
                chosen.append(c)
    chosen = chosen[:6]
    sources = [c.id for c in chosen]
    facts = "\n".join(f"[{c.id}] {c.labelled}" for c in chosen)

    reply = ask(llm, (
        "Write a first-person interview answer of 4 to 6 sentences in Situation, Action, Result order. "
        "Use ONLY the facts below. Do not add any tool, number, employer or outcome that is not listed. "
        "Describe the person's role exactly as the facts do: if they contributed one pull request, say that, "
        "never that they built, led or owned the whole project. If the facts give no result, leave the Result "
        "out instead of inventing one. "
        f"Question: {question.text}\nFACTS:\n{facts}"
    )) if llm is not None else None

    if not reply:  # no model: give the verified facts plus a structure to fill in
        bullets = "\n".join(f"- {c.text}  [{c.id}]" for c in chosen)
        return Draft(
            f"Facts your CV supports:\n{bullets}\n\nStructure: Situation, then Task, then what YOU did, then the Result. "
            "Add your own real details; add nothing your CV cannot back.",
            sources, note="No AI model configured, so this is an outline from your CV.")

    kept, removed = [], []
    for sentence in split_claims(re.sub(r"\[C\d+\]", "", reply)):
        result: ClaimResult = check_claim(sentence, index, llm)
        (kept if result.verdict == SUPPORTED else removed).append(sentence)
    text = " ".join(kept) or "[The model's draft could not be backed by your CV. Use the facts above.]"
    return Draft(text, sources, removed, "Every sentence was re-checked against your CV.")
