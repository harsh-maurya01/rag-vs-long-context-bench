"""Citation precision and recall against the gold evidence paragraphs (ALCE-style, but
judged by gold labels instead of an entailment model, so precision is a lower bound)."""


def citation_scores(cited, gold):
    gold = set(gold)
    if not cited:
        return {"cite_precision": 0.0 if gold else None, "cite_recall": 0.0 if gold else None}
    hits = len(set(cited) & gold)
    return {"cite_precision": hits / len(cited),
            "cite_recall": hits / len(gold) if gold else None}
