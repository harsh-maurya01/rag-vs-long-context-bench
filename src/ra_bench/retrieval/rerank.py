"""Retrieve-then-rerank: a first-stage retriever proposes `pool` candidates and a
cross-encoder re-scores each (question, paragraph) pair.

Cross-encoder scores are cached on disk by (question, chunk_id), because they are the
slow part and the same pairs come up across corpus sizes.
"""
import json
import os
from functools import lru_cache

from ra_bench.retrieval.base import Retriever

RERANKER_DIR = "models/ms-marco-MiniLM-L-12-v2"


@lru_cache(maxsize=1)
def load_reranker(path=RERANKER_DIR):
    import torch
    from sentence_transformers import CrossEncoder
    device = "cuda" if torch.cuda.is_available() else "cpu"   # a GPU is much faster here
    return CrossEncoder(path, device=device, max_length=512)


class Rerank(Retriever):
    name = "rerank"

    def __init__(self, first_stage, chunks, model_path=RERANKER_DIR, pool=100,
                 cache_path="cache/rerank.json"):
        self.first = first_stage
        self.ids, self.paper_idx = first_stage.ids, first_stage.paper_idx
        self.text = {c["chunk_id"]: c["text"] for c in chunks}
        self.model_path, self.pool, self.cache_path = model_path, pool, cache_path
        self.cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
        self._dirty = 0

    def _rerank(self, query, candidates, k):
        missing = [c for c in candidates if f"{query}\t{c}" not in self.cache]
        if missing:
            scores = load_reranker(self.model_path).predict(
                [(query, self.text[c]) for c in missing], batch_size=32, show_progress_bar=False)
            for c, s in zip(missing, scores):
                self.cache[f"{query}\t{c}"] = float(s)
            self._dirty += len(missing)
            if self._dirty > 5000:
                self.save()
        return sorted(candidates, key=lambda c: -self.cache[f"{query}\t{c}"])[:k]

    def save(self):
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f)
        self._dirty = 0

    def prepare(self, queries):
        self.first.prepare(queries)

    def retrieve(self, query, k):
        return self._rerank(query, self.first.retrieve(query, self.pool), k)

    def retrieve_in(self, query, paper_ids, k):
        return self._rerank(query, self.first.retrieve_in(query, paper_ids, self.pool), k)
