"""QASPER's official answer metric (token F1, max over annotators), with the system's
citation labels and abstention phrase mapped to QASPER's conventions first."""
import re
import string
from collections import Counter


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(prediction, truth):
    p, t = normalize_answer(prediction).split(), normalize_answer(truth).split()
    common = sum((Counter(p) & Counter(t)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(t)
    return 2 * precision * recall / (precision + recall)


def clean_prediction(answer, abstained):
    if abstained:
        return "Unanswerable"
    return re.sub(r"\[\d+\]", "", answer).strip()


def best_f1(answer, abstained, references):
    pred = clean_prediction(answer, abstained)
    return max(token_f1(pred, r) for r in references)
