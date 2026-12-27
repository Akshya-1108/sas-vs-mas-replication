"""
Programmatic grader for short-answer multi-hop QA (HotpotQA standard).
Computes normalized Exact Match (EM) and Token F1 without requiring an LLM judge.
"""

from __future__ import annotations

import re
import string
from collections import Counter


def normalize_answer(text: str) -> str:
    """Lowercase, strip articles, punctuation, and extra whitespace."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, ground_truth: str) -> float:
    """Return 1.0 if normalized prediction matches ground truth, else 0.0."""
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def token_f1(prediction: str, ground_truth: str) -> float:
    """Return token-level F1 score between normalized prediction and ground truth."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    # Yes/no special case from official HotpotQA evaluator
    if pred_tokens[0] in ("yes", "no", "noanswer") and pred_tokens != gold_tokens:
        return 0.0
    if gold_tokens[0] in ("yes", "no", "noanswer") and pred_tokens != gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def grade_answer(prediction: str, ground_truth: str) -> dict[str, float]:
    """Return both Exact Match and Token F1."""
    return {
        "em": exact_match(prediction, ground_truth),
        "f1": round(token_f1(prediction, ground_truth), 4),
    }
