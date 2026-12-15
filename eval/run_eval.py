"""Measure how well the grounding checker separates true claims from false ones.

Run:  PYTHONPATH=.deps:. python eval/run_eval.py
Set EMBEDDER=fastembed to compare the neural embedder with the tfidf baseline.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import load_settings          # noqa: E402
from app.cv_parser import parse_cv            # noqa: E402
from app.embeddings import make_embedder      # noqa: E402
from app.grounding import SUPPORTED, check_claim  # noqa: E402
from app.retrieval import CVIndex             # noqa: E402

LABELS = ["supported", "unsupported", "contradicted"]


def run(path: str = "eval/claims_labelled.json", embedder_kind: str | None = None, verbose: bool = True) -> dict:
    settings = load_settings()
    embedder = make_embedder(embedder_kind or settings.embedder)
    index = CVIndex(parse_cv((ROOT / "data/sample_cv.txt").read_text(encoding="utf-8")), embedder)
    cases = json.loads((ROOT / path).read_text(encoding="utf-8"))

    confusion: Counter = Counter()
    wrong = []
    for case in cases:
        got = check_claim(case["claim"], index, llm=None).verdict   # no AI: tests the rules alone
        confusion[(case["label"], got)] += 1
        if got != case["label"]:
            wrong.append((case["label"], got, case["claim"]))

    total = len(cases)
    exact = sum(confusion[(l, l)] for l in LABELS)
    false_claims = [c for c in cases if c["label"] != SUPPORTED]
    leaked = sum(confusion[(l, SUPPORTED)] for l in LABELS if l != SUPPORTED)
    true_claims = total - len(false_claims)
    flagged_true = sum(confusion[(SUPPORTED, g)] for g in LABELS if g != SUPPORTED)

    result = {
        "embedder": embedder.name,
        "cases": total,
        "exact_accuracy": round(exact / total, 3),
        "false_claims_accepted": f"{leaked}/{len(false_claims)}",      # the dangerous error
        "true_claims_flagged": f"{flagged_true}/{true_claims}",        # the annoying error
        "wrong": wrong,
    }
    if verbose:
        print(f"Embedder: {embedder.name}   cases: {total}")
        print(f"Exact 3-way accuracy        : {result['exact_accuracy']:.1%}")
        print(f"False claims accepted (bad) : {result['false_claims_accepted']}")
        print(f"True claims flagged (annoy) : {result['true_claims_flagged']}")
        print("\nconfusion (rows = truth, columns = predicted)")
        print(f"{'':14}" + "".join(f"{l:>14}" for l in LABELS))
        for t in LABELS:
            print(f"{t:14}" + "".join(f"{confusion[(t, p)]:>14}" for p in LABELS))
        if wrong:
            print("\nmistakes:")
            for truth, got, claim in wrong:
                print(f"  [{truth} -> {got}] {claim}")
    return result


if __name__ == "__main__":
    for name in ("eval/claims_labelled.json", "eval/claims_heldout.json"):
        print("=" * 70 + f"\n{name}\n" + "=" * 70)
        run(name)
        print()
