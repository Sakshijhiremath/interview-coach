"""Turn a CV (text or PDF) into small, addressable pieces called chunks.

Every bullet becomes one chunk with an id like C7. Later, every claim we
check is matched back to one of these ids, so you can always see the exact
CV line that supports (or fails to support) a sentence.
"""
import io
import re
from dataclasses import dataclass

# Some PDF fonts export bullets as odd characters: DEL (U+007F) or private-use symbols (U+E000-F8FF).
BULLET = re.compile(r"^\s*(?:[•\-\*•▪●◦▪●◦\x7f-]|\d+[.)])\s+")
HEADINGS = {
    "summary", "profile", "objective", "skills", "technical skills", "experience",
    "professional experience", "work experience", "projects", "personal projects",
    "education", "certifications", "internship", "internships", "achievements",
    "coding profiles",
}
HEADER_SECTION = "Header"  # name, phone, email: never indexed


@dataclass(frozen=True)
class Chunk:
    id: str
    section: str
    text: str
    context: str = ""   # the job or project title line above a bullet, e.g. "DocuAsk | Python, FastAPI"

    @property
    def labelled(self) -> str:
        """Text with its title, so a model can see which job or project a bullet belongs to."""
        return f"({self.context}) {self.text}" if self.context else self.text


def extract_pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _is_heading(line: str) -> bool:
    plain = line.strip().rstrip(":").lower()
    if plain in HEADINGS:
        return True
    return line.isupper() and len(line) < 40 and len(line.split()) <= 4


_TITLE_SEP = re.compile(r"\||\s[—–]\s")   # "|", " — " or " – "


def _continues(current: list[str], line: str, in_bullet: bool) -> bool:
    """Is `line` the wrapped tail of the text collected so far, rather than a new item?"""
    if line[0].islower():
        return True                    # wrapped lines usually start lowercase
    if _TITLE_SEP.search(line):
        return False                   # "Project name | tools" or "Project name — tools" starts a new item
    ended = current[-1].rstrip().endswith((".", "!", "?", ":", ";"))
    return in_bullet and not ended      # inside a bullet: keep going until the sentence ends


def parse_cv(text: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = HEADER_SECTION
    current: list[str] = []
    in_bullet = False

    title = ""   # most recent non-bullet line in this section: a job or project title

    def flush() -> None:
        nonlocal current, in_bullet, title
        joined = " ".join(current).strip()
        if joined and section != HEADER_SECTION and len(joined.split()) >= 2:
            chunks.append(Chunk(f"C{len(chunks) + 1}", section, joined, context=title if in_bullet else ""))
            if not in_bullet:
                title = joined
        current, in_bullet = [], False

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        if _is_heading(line):
            flush()
            section = line.rstrip(":").title()
            title = ""
            continue
        if BULLET.match(line):
            flush()
            current = [BULLET.sub("", line)]
            in_bullet = True
        elif current and _continues(current, line, in_bullet):
            current.append(line)  # a wrapped line belonging to the text above
        else:
            flush()
            current = [line]
    flush()
    return chunks
