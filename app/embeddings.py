"""Turn text into vectors so similar meanings can be found by distance.

Two embedders share one interface:
  * TfidfEmbedder   - pure numpy, no download, instant. Used by tests and as a fallback.
  * FastEmbedder    - a small neural model (bge-small) run on CPU through `fastembed`.
Each carries its own score thresholds, because the two score scales differ.
"""
import math
import re
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "at", "by",
    "is", "are", "was", "were", "i", "my", "me", "we", "our", "it", "that", "this",
    "as", "from", "so", "be", "have", "has", "had", "using", "used", "use",
}


def _stem(token: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class TfidfEmbedder:
    name = "tfidf"
    # Set from the score gap seen in eval/claims_labelled.json (false claims scored <= 0.35,
    # true claims >= 0.64). Re-check on eval/claims_heldout.json, which was NOT used to tune.
    support_threshold = 0.45   # claim vs CV line: at least this similar to count as evidence
    partial_threshold = 0.25   # requirement vs CV: weak signal

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0)

    def fit(self, corpus: list[str]) -> None:
        docs = [set(tokenize(t)) for t in corpus]
        terms = sorted({tok for d in docs for tok in d})
        self.vocab = {t: i for i, t in enumerate(terms)}
        n = len(docs)
        df = Counter(tok for d in docs for tok in d)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1.0 for t in terms])

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), max(len(self.vocab), 1)), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok, count in Counter(tokenize(text)).items():
                idx = self.vocab.get(tok)
                if idx is not None:
                    out[row, idx] = count * self.idf[idx]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class FastEmbedder:
    name = "fastembed"
    support_threshold = 0.72   # starting values: tune them with eval/run_eval.py
    partial_threshold = 0.60

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding  # imported lazily: heavy and optional

        self._model = TextEmbedding(model_name=model)

    def fit(self, corpus: list[str]) -> None:  # nothing to learn
        return None

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


def make_embedder(kind: str):
    if kind == "fastembed":
        try:
            return FastEmbedder()
        except Exception as exc:  # missing package or no network for the model download
            print(f"[embeddings] fastembed unavailable ({exc}); falling back to tfidf")
    return TfidfEmbedder()
