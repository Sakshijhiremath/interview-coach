import pytest

from app.grounding import CONTRADICTED, SUPPORTED, UNSUPPORTED, check_claim, numbers, split_claims
from conftest import FakeLLM


def test_true_claim_is_supported(index):
    r = check_claim("I reduced PDF report generation time from 40 seconds to 12 seconds by caching database queries.", index)
    assert r.verdict == SUPPORTED
    assert r.evidence and r.evidence[0]["id"].startswith("C")


def test_invented_team_size_is_flagged(index):
    r = check_claim("I managed 50 engineers at Brightline Labs.", index)
    assert r.verdict != SUPPORTED


def test_wrong_number_with_same_unit_is_contradicted(index):
    r = check_claim("I reached a Hit@3 of 95% on my retrieval tests.", index)
    assert r.verdict == CONTRADICTED
    assert "84" in r.reason


def test_tool_missing_from_cv_is_unsupported(index):
    r = check_claim("I deployed the system on AWS using Kubernetes.", index)
    assert r.verdict == UNSUPPORTED
    assert "AWS" in r.reason and "Kubernetes" in r.reason


def test_unrelated_claim_has_no_evidence(index):
    assert check_claim("I trained a neural network for image recognition.", index).verdict == UNSUPPORTED


def test_ai_judge_can_only_make_verdicts_stricter(index):
    true_claim = "I built a Django REST API for invoice generation that serves 4 internal teams."
    false_claim = "I managed a team of 12 engineers at Brightline Labs."

    # A lenient judge must NOT rescue a false claim.
    lenient = FakeLLM('{"verdict":"supported","reason":"looks fine"}')
    assert check_claim(false_claim, index, lenient).verdict == UNSUPPORTED

    # A strict judge CAN downgrade a claim the rules accepted.
    strict = FakeLLM('{"verdict":"unsupported","reason":"overstated"}')
    assert check_claim(true_claim, index, strict).verdict == UNSUPPORTED


def test_garbage_judge_output_is_ignored(index):
    r = check_claim("I built a Django REST API for invoice generation that serves 4 internal teams.", index, FakeLLM("not json"))
    assert r.verdict == SUPPORTED


def test_split_claims_skips_questions_and_fragments():
    claims = split_claims("Thanks. I built an API for four teams. Did that make sense? Yes.")
    assert claims == ["I built an API for four teams."]


@pytest.mark.parametrize("text,expected", [
    ("coverage from 35% to 78%", [("35", "%"), ("78", "%")]),
    ("serves 4 internal teams", [("4", "internal")]),
    ("from 40 seconds", [("40", "second")]),
])
def test_number_extraction(text, expected):
    assert numbers(text) == expected
