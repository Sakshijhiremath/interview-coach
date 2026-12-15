"""Guard rail: the checker must keep rejecting false claims, even after future edits."""
from eval.run_eval import run


def test_no_false_claim_is_accepted_on_either_set():
    for path in ("eval/claims_labelled.json", "eval/claims_heldout.json"):
        result = run(path, embedder_kind="tfidf", verbose=False)
        accepted = int(result["false_claims_accepted"].split("/")[0])
        assert accepted == 0, f"{path}: a false claim was accepted: {result['wrong']}"


def test_most_true_claims_are_not_flagged():
    result = run("eval/claims_labelled.json", embedder_kind="tfidf", verbose=False)
    assert int(result["true_claims_flagged"].split("/")[0]) <= 1
