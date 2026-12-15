"""A simple, explainable quality score for a typed answer. No AI involved."""
import re

from .grounding import ClaimResult, SUPPORTED

ACTION = re.compile(r"\b(built|designed|implemented|wrote|created|developed|deployed|reduced|improved|fixed|led|added|automated)\b", re.I)
RESULT = re.compile(r"\b(reduced|improved|increased|saved|raised|cut|result|outcome|achieved|%|faster)\b", re.I)


def score_answer(answer: str, results: list[ClaimResult]) -> dict:
    words = len(answer.split())
    tips, points = [], 0

    if 40 <= words <= 180:
        points += 25
    else:
        tips.append("Aim for 40 to 180 words, roughly 30 to 90 seconds spoken." if words else "Write an answer first.")
    if ACTION.search(answer):
        points += 20
    else:
        tips.append("Say what YOU did, using verbs like built, designed or fixed.")
    if RESULT.search(answer):
        points += 20
    else:
        tips.append("End with a result: what changed because of your work?")
    if re.search(r"\d", answer):
        points += 15
    else:
        tips.append("Add one real number from your CV, such as a time, size or percentage.")

    if results:
        ratio = sum(r.verdict == SUPPORTED for r in results) / len(results)
        points += round(20 * ratio)
        if ratio < 1:
            tips.append("Some statements are not backed by your CV. Remove them or add the real experience first.")
    else:
        ratio = 0.0
    return {"score": points, "words": words, "grounded_ratio": round(ratio, 2), "tips": tips}
