"""Corpus construction for the corpus-size experiment.

build(paper_id, n, mode) returns n paper IDs: the question's own paper first, then n-1
distractors from the same split.
  hard   = most similar papers by abstract embedding (title + abstract, bge-small)
  random = a fixed pseudo-random order per paper (seeded)
Both orders are fixed per paper, so corpora are nested: build(p, 5) is a prefix of build(p, 10).
"""
import os
import random

import numpy as np


class CorpusBuilder:
    def __init__(self, papers, split, seed=0, cache_dir="cache"):
        self.papers = [p for p in papers if p["n_chunks"] > 0]
        self.pids = [p["paper_id"] for p in self.papers]
        self.pos = {pid: i for i, pid in enumerate(self.pids)}
        self.split, self.seed, self.cache_dir = split, seed, cache_dir
        self._A = None

    def _abstract_vectors(self):
        if self._A is None:
            path = os.path.join(self.cache_dir, f"abstracts_bge-small_{self.split}.npy")
            if os.path.exists(path):
                self._A = np.load(path)
            else:
                from ra_bench.retrieval.dense import embed
                self._A = embed([f"{p['title']}. {p['abstract']}" for p in self.papers])
                os.makedirs(self.cache_dir, exist_ok=True)
                np.save(path, self._A)
            assert len(self._A) == len(self.pids)
        return self._A

    def order(self, paper_id, mode="hard"):
        others = [p for p in self.pids if p != paper_id]
        if mode == "random":
            random.Random(f"{self.seed}-{paper_id}").shuffle(others)
            return others
        A = self._abstract_vectors()
        sims = A @ A[self.pos[paper_id]]
        ranked = np.argsort(-sims, kind="stable")
        return [self.pids[i] for i in ranked if self.pids[i] != paper_id]

    def build(self, paper_id, n, mode="hard"):
        return [paper_id] + self.order(paper_id, mode)[: n - 1]
