"""The web API. Routes stay thin: the logic lives in analysis, grounding, interview and scoring."""
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .analysis import MISSING, PARTIAL, STRONG, Gap, Requirement, check_gaps, extract_requirements, is_scored
from .config import Settings, load_settings
from .cv_parser import extract_pdf_text, parse_cv
from .embeddings import TfidfEmbedder, make_embedder
from .grounding import check_answer
from .interview import Question, draft_answer, make_questions
from .llm import LLM, make_llm
from .retrieval import CVIndex
from .scoring import score_answer

ROOT = Path(__file__).resolve().parent.parent
MAX_SESSIONS = 20
MAX_UPLOAD = 2_000_000


@dataclass
class Session:
    index: CVIndex
    requirements: list[Requirement]
    gaps: list[Gap]
    questions: list[Question]


class SessionIn(BaseModel):
    cv_text: str = Field(min_length=20, max_length=30000)
    jd_text: str = Field(min_length=20, max_length=20000)


class AnswerIn(BaseModel):
    answer: str = Field(min_length=1, max_length=3000)


class DraftIn(BaseModel):
    question_id: int


def create_app(settings: Optional[Settings] = None, llm: Optional[LLM] = None) -> FastAPI:
    settings = settings or load_settings()
    llm = llm or make_llm(settings)
    app = FastAPI(title="Interview Coach", description="Mock interviews that only use what is in your CV.")
    sessions: "OrderedDict[str, Session]" = OrderedDict()
    shared = {}

    def new_embedder():
        if settings.embedder == "fastembed":
            if "fe" not in shared:
                shared["fe"] = make_embedder("fastembed")   # loaded once: the model is heavy
            if shared["fe"].name == "fastembed":
                return shared["fe"]
        return TfidfEmbedder()

    def get(session_id: str) -> Session:
        if session_id not in sessions:
            raise HTTPException(404, "Session not found. Analyse your CV again.")
        sessions.move_to_end(session_id)
        return sessions[session_id]

    @app.get("/api/health")
    def health():
        return {"llm": llm.name, "embedder": new_embedder().name}

    @app.get("/api/sample")
    def sample():
        return {
            "cv": (ROOT / "data/sample_cv.txt").read_text(encoding="utf-8"),
            "jd": (ROOT / "data/sample_jd.txt").read_text(encoding="utf-8"),
        }

    @app.post("/api/parse-cv")
    async def parse_upload(file: UploadFile = File(...)):
        data = await file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "File is larger than 2 MB.")
        if file.filename and file.filename.lower().endswith(".pdf"):
            try:
                return {"text": extract_pdf_text(data)}
            except Exception:
                raise HTTPException(422, "Could not read that PDF.")
        return {"text": data.decode("utf-8", errors="ignore")}

    @app.post("/api/session")
    def create_session(body: SessionIn):
        chunks = parse_cv(body.cv_text)
        if not chunks:
            raise HTTPException(422, "No CV lines found. Use headings like EXPERIENCE and bullet points.")
        index = CVIndex(chunks, new_embedder())
        requirements = extract_requirements(body.jd_text, llm)
        if not requirements:
            raise HTTPException(422, "No requirements found in the job description.")
        gaps = check_gaps(requirements, index, llm)
        questions = make_questions(gaps)

        session_id = uuid.uuid4().hex
        sessions[session_id] = Session(index, requirements, gaps, questions)
        while len(sessions) > MAX_SESSIONS:
            sessions.popitem(last=False)
        return {
            "session_id": session_id,
            "chunks": [asdict(c) for c in chunks],
            "gaps": [asdict(g) for g in gaps],
            "questions": [q.model_dump() for q in questions],
        }

    @app.post("/api/session/{session_id}/check")
    def check(session_id: str, body: AnswerIn):
        s = get(session_id)
        results = check_answer(body.answer, s.index, llm)
        return {"claims": [asdict(r) for r in results], "quality": score_answer(body.answer, results)}

    @app.post("/api/session/{session_id}/draft")
    def draft(session_id: str, body: DraftIn):
        s = get(session_id)
        question = next((q for q in s.questions if q.id == body.question_id), None)
        if question is None:
            raise HTTPException(404, "Unknown question.")
        return asdict(draft_answer(question, s.index, llm))

    @app.get("/api/session/{session_id}/report")
    def report(session_id: str):
        s = get(session_id)
        scored = [g for g in s.gaps if is_scored(g)]
        topics = [g for g in s.gaps if not is_scored(g)]
        counts = {k: sum(g.status == k for g in scored) for k in (STRONG, PARTIAL, MISSING)}
        n = len(scored)
        readiness = round(100 * (counts[STRONG] + 0.5 * counts[PARTIAL]) / n) if n else 0
        return {
            "readiness": readiness,
            "counts": counts,
            "scored": n,
            "responsibilities": len(topics),
            "to_work_on": [g.requirement for g in scored if g.status == MISSING],
            "to_prove": [g.requirement for g in scored if g.status == PARTIAL],
            "to_prepare": [g.requirement for g in topics if g.status != STRONG],
        }

    app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")

    @app.get("/")
    def home():
        return FileResponse(ROOT / "app" / "static" / "index.html")

    return app


app = create_app()
