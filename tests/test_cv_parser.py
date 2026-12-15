from app.cv_parser import parse_cv


def test_header_lines_are_not_indexed(cv_text):
    text = " ".join(c.text for c in parse_cv(cv_text))
    assert "asha.rao@example.com" not in text
    assert "90000" not in text


def test_each_bullet_is_one_chunk_with_section(cv_text):
    chunks = parse_cv(cv_text)
    bullets = [c for c in chunks if c.section == "Experience" and c.text.startswith("Built a Django")]
    assert len(bullets) == 1
    assert bullets[0].id.startswith("C")


def test_wrapped_lines_are_joined():
    text = "EXPERIENCE\n• Built a service that handles\nlong reports without blocking.\n• Wrote tests."
    chunks = parse_cv(text)
    assert chunks[0].text == "Built a service that handles long reports without blocking."
    assert len(chunks) == 2


def test_wrapped_summary_stays_in_one_chunk():
    text = "SUMMARY\nPython developer with almost 2 years of experience building APIs and\nreport tools used by real teams.\n"
    chunks = parse_cv(text)
    assert len(chunks) == 1 and "real teams" in chunks[0].text


def test_project_title_after_a_bullet_is_not_glued_to_it():
    text = "PROJECTS\n• Built a retrieval assistant that cites its sources.\nExpense Tracker | Django\n• Designed a schema with 6 tables."
    texts = [c.text for c in parse_cv(text)]
    assert texts == ["Built a retrieval assistant that cites its sources.", "Expense Tracker | Django", "Designed a schema with 6 tables."]


def test_pdf_bullets_exported_as_control_or_private_use_characters():
    text = "EXPERIENCE\n\x7f Built a service that handles\nlong reports.\n Wrote 60 tests."
    texts = [c.text for c in parse_cv(text)]
    assert texts == ["Built a service that handles long reports.", "Wrote 60 tests."]


def test_empty_cv_gives_no_chunks():
    assert parse_cv("") == []


def test_bullets_know_their_project_title_and_titles_with_a_dash_split():
    cv = ("PROJECTS\nOpen source — DevTrack (Next.js)\n• PR #1: fixed the token budget; added tests.\n"
          "Loan Default Prediction — Python, Flask\n• Built a scoring app for loan officers.\n")
    chunks = parse_cv(cv)
    bullet = next(c for c in chunks if "token budget" in c.text)
    assert "DevTrack" in bullet.context and "DevTrack" in bullet.labelled
    assert "Loan Default" not in bullet.text          # next title is not glued onto the bullet


def test_draft_uses_the_bullet_under_a_matching_title_line():
    from app.embeddings import TfidfEmbedder
    from app.interview import Question, draft_answer
    from app.retrieval import CVIndex
    cv = ("PROJECTS\nOpen source — DevTrack (Next.js)\n• PR #4795: gave pt-BR its own token budget.\n")
    idx = CVIndex(parse_cv(cv), TfidfEmbedder())
    d = draft_answer(Question(id=1, text="Tell me about open source", requirement="Open source", status="strong"), idx, None)
    assert "PR #4795" in d.text
