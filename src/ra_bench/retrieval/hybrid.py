"""Hybrid retrieval: several retrievers fused with reciprocal rank fusion (RRF)."""
from ra_bench.retrieval.base import Retriever


def rrf(rank_lists, k=60):
    """rank_lists: lists of IDs, best first. Returns IDs sorted by sum of 1/(k + rank)."""
    total = {}
    for lst in rank_lists:
        for rank, cid in enumerate(lst, start=1):
            total[cid] = total.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(total, key=lambda c: (-total[c], c))


class Hybrid(Retriever):
    """Fuses the top `depth` of each member retriever, then cuts to k."""
    name = "hybrid"

    def __init__(self, members, depth=100):
        self.members = members
        self.depth = depth
        self.ids = members[0].ids
        self.paper_idx = members[0].paper_idx

    def prepare(self, queries):
        for m in self.members:
            m.prepare(queries)

    def retrieve(self, query, k):
        return rrf([m.retrieve(query, self.depth) for m in self.members])[:k]

    def retrieve_in(self, query, paper_ids, k):
        return rrf([m.retrieve_in(query, paper_ids, self.depth) for m in self.members])[:k]
