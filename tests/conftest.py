import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / ".deps"):          # .deps exists when packages were installed with --target
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Tests never call a real model or download anything.
os.environ["LLM_PROVIDER"] = "none"
os.environ["EMBEDDER"] = "tfidf"

import pytest  # noqa: E402

from app.cv_parser import parse_cv          # noqa: E402
from app.embeddings import TfidfEmbedder    # noqa: E402
from app.llm import LLM                     # noqa: E402
from app.retrieval import CVIndex           # noqa: E402


@pytest.fixture(scope="session")
def cv_text():
    return (ROOT / "data/sample_cv.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def jd_text():
    return (ROOT / "data/sample_jd.txt").read_text(encoding="utf-8")


@pytest.fixture()
def index(cv_text):
    return CVIndex(parse_cv(cv_text), TfidfEmbedder())


class FakeLLM(LLM):
    """Returns a fixed reply and remembers every prompt it received."""
    name = "fake"
    available = True

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def complete(self, prompt, json_mode=False):
        self.prompts.append(prompt)
        return self.reply
