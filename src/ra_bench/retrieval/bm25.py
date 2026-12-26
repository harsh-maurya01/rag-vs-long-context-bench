"""BM25 (k1=1.2, b=0.75, no stopword removal), via the bm25s library.

A hand-written version closely matched bm25s, so the library is
used here for speed. Scores for a query are computed over every chunk, then the base
class filters to the requested papers before taking the top k.
"""
import bm25s
import numpy as np

from ra_bench.retrieval.base import Retriever


class BM25(Retriever):
    name = "bm25"

    def __init__(self, chunks, k1=1.2, b=0.75):
        super().__init__(chunks)
        tokens = bm25s.tokenize([c["text"] for c in chunks], stopwords=None, show_progress=False)
        self.model = bm25s.BM25(k1=k1, b=b)
        self.model.index(tokens, show_progress=False)
        self.vocab = tokens.vocab

    def scores(self, query):
        q = bm25s.tokenize([query], stopwords=None, show_progress=False, return_ids=False)[0]
        q = [t for t in q if t in self.vocab]   # words never seen in the corpus score nothing
        if not q:
            return np.zeros(len(self.ids), dtype=np.float32)
        return np.asarray(self.model.get_scores(q), dtype=np.float32)
