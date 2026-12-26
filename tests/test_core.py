"""Unit tests for the pieces whose bugs would silently corrupt results.
Run from the repository root: python -m pytest"""
import numpy as np

from ra_bench.context import pack, parse_citations
from ra_bench.evaluation.answer_f1 import token_f1
from ra_bench.evaluation.failure import classify
from ra_bench.evaluation.retrieval_metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from ra_bench.evaluation.stats import holm, paired_bootstrap
from ra_bench.retrieval.hybrid import rrf


def test_rrf_toy():
    assert rrf([["A", "B", "C"], ["B", "D", "A"]]) == ["B", "A", "D", "C"]


def test_metrics():
    assert recall_at_k(["C", "A", "D", "E", "F"], ["A", "B"], 5) == 0.5
    assert reciprocal_rank(["C", "A"], ["A", "B"]) == 0.5
    assert reciprocal_rank(["C"], ["A"]) == 0.0
    assert abs(ndcg_at_k(["X", "A", "Y"], ["A"], 10) - 1 / np.log2(3)) < 1e-9


def test_token_f1():
    assert token_f1("a lexicon of 15 seed words", "the seed lexicon of 15 words") == 1.0
    assert abs(token_f1("15 words", "the seed lexicon of 15 words") - 2 * 0.4 / 1.4) < 1e-9


def test_holm_toy():
    assert holm([0.01, 0.04, 0.03]) == [True, False, False]


def test_bootstrap_contains_mean():
    m, lo, hi = paired_bootstrap([1, 0, 1, 1, 0, 1, 0, 1])
    assert lo <= m <= hi


def test_citations():
    cited, bad = parse_citations("Yes [2][5] and [2]", {1: "a", 2: "b"})
    assert cited == ["b"] and bad == 1


class Store:
    def __init__(self, sizes):
        self.sizes = sizes

    def ntok(self, cid):
        return self.sizes[cid]


def test_pack_budget_and_order():
    store = Store({"CIDp_0_1": 50, "CIDp_0_0": 50, "CIDq_1_0": 80})
    used, total = pack(["CIDp_0_1", "CIDq_1_0", "CIDp_0_0"], store, 120)
    assert total <= 120 and used == ["CIDp_0_0", "CIDp_0_1"]


def test_failure_rules():
    base = {"system": "rag_hybrid", "gold_chunk_ids": ["g"], "cited_chunk_ids": []}
    assert classify({**base, "correct": False, "retrieved_ids": ["x"], "context_chunk_ids": ["x"]}, True) == "retrieval_miss"
    assert classify({**base, "correct": False, "retrieved_ids": ["x", "g"], "context_chunk_ids": ["x"]}, True) == "ranking"
    assert classify({**base, "correct": False, "retrieved_ids": ["g"], "context_chunk_ids": ["g"]}, True) == "context_use"
    assert classify({**base, "correct": False, "retrieved_ids": ["g"], "context_chunk_ids": ["g"]}, False) == "reasoning"
    assert classify({**base, "correct": True, "retrieved_ids": ["g"], "context_chunk_ids": ["g"]}, True) == "citation"


def test_analysis_recovers_planted_effects(tmp_path):
    """The whole analysis runs on synthetic graded records and finds the planted effects."""
    from ra_bench.analysis import answers as analyze
    from synthetic import main as make_synthetic
    make_synthetic(tmp_path / "graded")
    df = analyze.failures(analyze.load(tmp_path / "graded"))
    assert analyze.h2(df)["supported"]          # planted: RAG wins clearly at N=80
    assert analyze.h4(df)["effect"].startswith("middle - mean(start, end) -")
    assert analyze.h6(df)["p"] is not None
