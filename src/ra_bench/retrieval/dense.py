"""Dense retrieval with a sentence-embedding bi-encoder (default bge-small-en-v1.5).

Chunk vectors are computed once and cached as .npy; row i belongs to self.ids[i].
Vectors are normalized, so a dot product is the cosine similarity.
"""
import os
from functools import lru_cache

import numpy as np

from ra_bench.retrieval.base import Retriever

MODEL_DIR = "models/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=2)
def load_encoder(path=MODEL_DIR):
    from sentence_transformers import SentenceTransformer
    import torch
    return SentenceTransformer(path, device="cuda" if torch.cuda.is_available() else "cpu")


def embed(texts, model_path=MODEL_DIR, batch_size=64):
    model = load_encoder(model_path)
    return np.asarray(model.encode(texts, normalize_embeddings=True, batch_size=batch_size,
                                   show_progress_bar=len(texts) > 1000), dtype=np.float32)


class Dense(Retriever):
    name = "dense"

    def __init__(self, chunks, model_path=MODEL_DIR, cache_path="cache/emb.npy",
                 query_prefix=BGE_QUERY_PREFIX):
        super().__init__(chunks)
        self.model_path = model_path
        self.query_prefix = query_prefix
        if os.path.exists(cache_path):
            self.E = np.load(cache_path)
        else:
            self.E = embed([c["text"] for c in chunks], model_path)
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            np.save(cache_path, self.E)
        assert len(self.E) == len(self.ids), f"{cache_path} doesn't match the chunks; delete it"
        self._qcache = {}

    def prepare(self, queries):
        """Embed many queries in one batch (much faster than one at a time)."""
        new = [q for q in dict.fromkeys(queries) if q not in self._qcache]
        if new:
            for q, v in zip(new, embed([self.query_prefix + q for q in new], self.model_path)):
                self._qcache[q] = v

    def scores(self, query):
        if query not in self._qcache:
            self._qcache[query] = embed([self.query_prefix + query], self.model_path)[0]
        return self.E @ self._qcache[query]
