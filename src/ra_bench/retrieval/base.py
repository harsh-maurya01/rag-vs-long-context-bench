"""Shared pieces of the retriever contract.

Every retriever is built once from a list of chunks and offers
    retrieve(query, k)                     search every chunk
    retrieve_in(query, paper_ids, k)       search only the chunks of these papers
    retrieve_in_paper(query, paper_id, k)  search one paper
each returning chunk IDs, best first. Subclasses only implement scores(query),
one score per chunk in self.ids order; ranking and filtering live here.
"""
from collections import defaultdict

import numpy as np

from ra_bench.data.io import paper_of_chunk


class Retriever:
    name = "base"

    def __init__(self, chunks):
        self.ids = [c["chunk_id"] for c in chunks]
        self.paper_idx = defaultdict(list)
        for i, cid in enumerate(self.ids):
            self.paper_idx[paper_of_chunk(cid)].append(i)

    def prepare(self, queries):
        """Optional batch pre-computation for a list of queries (dense retrievers use it)."""

    def scores(self, query):
        raise NotImplementedError

    def _top(self, scores, idx, k):
        sub = scores[idx]
        if k < len(idx):
            part = np.argpartition(-sub, k)[:k]
            order = part[np.argsort(-sub[part], kind="stable")]
        else:
            order = np.argsort(-sub, kind="stable")
        return [self.ids[i] for i in idx[order]]

    def retrieve(self, query, k):
        return self._top(self.scores(query), np.arange(len(self.ids)), k)

    def retrieve_in(self, query, paper_ids, k):
        idx = np.array([i for p in paper_ids for i in self.paper_idx[p]], dtype=int)
        if len(idx) == 0:
            return []
        return self._top(self.scores(query), idx, k)

    def retrieve_in_paper(self, query, paper_id, k):
        return self.retrieve_in(query, [paper_id], k)
