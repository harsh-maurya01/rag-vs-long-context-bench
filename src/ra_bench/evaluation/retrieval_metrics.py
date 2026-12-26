"""Retrieval metrics. `retrieved` is a ranked list of chunk IDs, `gold` a collection of IDs."""
import math

from ra_bench.data.io import paper_of_chunk


def recall_at_k(retrieved, gold, k):
    gold = set(gold)
    return len(gold & set(retrieved[:k])) / len(gold)


def reciprocal_rank(retrieved, gold):
    gold = set(gold)
    for i, cid in enumerate(retrieved):
        if cid in gold:
            return 1 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved, gold, k):
    gold = set(gold)
    dcg = sum(1 / math.log2(i + 2) for i, cid in enumerate(retrieved[:k]) if cid in gold)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal


def paper_recall_at_k(retrieved, paper_id, k):
    return float(any(paper_of_chunk(cid) == paper_id for cid in retrieved[:k]))


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")
