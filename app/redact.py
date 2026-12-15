"""Remove contact details before any text is sent to a language model."""
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"(?:https?://|www\.)\S+|(?:linkedin|github)\.com/\S+", re.I)
# a run of digits/spaces/dashes/brackets that contains at least 10 digits
PHONE_LIKE = re.compile(r"(?<![\w.])\+?\d[\d\s().-]{8,}\d(?![\w.])")


def _phone(match: re.Match) -> str:
    digits = sum(c.isdigit() for c in match.group(0))
    return "[PHONE]" if digits >= 10 else match.group(0)


def redact(text: str) -> str:
    text = EMAIL.sub("[EMAIL]", text)
    text = URL.sub("[LINK]", text)
    return PHONE_LIKE.sub(_phone, text)
