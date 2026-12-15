import pytest
from fastapi.testclient import TestClient

from app.config import load_settings
from app.main import create_app
from conftest import FakeLLM


@pytest.fixture()
def client():
    return TestClient(create_app(load_settings()))


@pytest.fixture()
def session(client, cv_text, jd_text):
    r = client.post("/api/session", json={"cv_text": cv_text, "jd_text": jd_text})
    assert r.status_code == 200, r.text
    return r.json()


def test_full_flow(client, session):
    assert session["gaps"] and session["questions"]
    sid = session["session_id"]

    report = client.get(f"/api/session/{sid}/report").json()
    assert 0 <= report["readiness"] <= 100
    assert "AWS" in report["to_work_on"]
    assert report["scored"] == sum(report["counts"].values())

    good = "I built a Django REST API for invoice generation that serves 4 internal teams."
    bad = "I managed a team of 50 engineers."
    r = client.post(f"/api/session/{sid}/check", json={"answer": f"{good} {bad}"}).json()
    verdicts = [c["verdict"] for c in r["claims"]]
    assert verdicts == ["supported", "unsupported"]
    assert r["quality"]["grounded_ratio"] == 0.5


def test_draft_without_model_is_an_outline_from_the_cv(client, session):
    sid = session["session_id"]
    q = next(q for q in session["questions"] if q["requirement"] == "FastAPI")
    d = client.post(f"/api/session/{sid}/draft", json={"question_id": q["id"]}).json()
    assert d["sources"] and "FastAPI" in d["text"]


def test_draft_for_missing_skill_never_invents(client, session):
    sid = session["session_id"]
    q = next(q for q in session["questions"] if q["requirement"] == "Kubernetes")
    d = client.post(f"/api/session/{sid}/draft", json={"question_id": q["id"]}).json()
    assert "Kubernetes" not in d["text"].replace("[Add real experience here", "")
    assert d["text"].startswith("[Add real experience here")


def test_model_draft_has_unbacked_sentences_removed(cv_text, jd_text):
    reply = ("I built a RAG assistant that answers questions from PDF manuals and cites the page number. "
             "I also ran it on Kubernetes for 10 million users.")
    client = TestClient(create_app(load_settings(), llm=FakeLLM(reply)))
    s = client.post("/api/session", json={"cv_text": cv_text, "jd_text": jd_text}).json()
    q = next(q for q in s["questions"] if q["requirement"] == "RAG")
    d = client.post(f"/api/session/{s['session_id']}/draft", json={"question_id": q["id"]}).json()
    assert "Kubernetes" not in d["text"]
    assert any("Kubernetes" in r for r in d["removed"])
    assert "RAG assistant" in d["text"]


def test_unknown_session_is_404(client):
    assert client.post("/api/session/nope/check", json={"answer": "hello there"}).status_code == 404


def test_bad_input_is_rejected(client, jd_text):
    assert client.post("/api/session", json={"cv_text": "short", "jd_text": jd_text}).status_code == 422
    r = client.post("/api/session", json={"cv_text": "just a paragraph with no headings at all here", "jd_text": jd_text})
    assert r.status_code == 422


def test_home_page_and_health(client):
    assert "Interview Coach" in client.get("/").text
    assert client.get("/api/health").json()["llm"] == "none"
