from app.redact import redact


def test_removes_email_phone_and_links():
    text = "Mail asha.rao@example.com or call +91 90000 00000, see linkedin.com/in/asha and https://github.com/asha"
    out = redact(text)
    assert "@" not in out
    assert "90000" not in out
    assert "linkedin.com" not in out and "github.com" not in out
    assert "[EMAIL]" in out and "[PHONE]" in out and "[LINK]" in out


def test_keeps_ordinary_numbers():
    text = "Reduced time from 40 seconds to 12 seconds, coverage 78%, years 2021 - 2025, CGPA 8.1"
    assert redact(text) == text
