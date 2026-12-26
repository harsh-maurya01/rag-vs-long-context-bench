"""Build a retriever by name, so scripts can say --retriever dense."""


def build_retriever(name, chunks, split):
    if name == "bm25":
        from ra_bench.retrieval.bm25 import BM25
        return BM25(chunks)
    if name == "dense":
        from ra_bench.retrieval.dense import Dense
        return Dense(chunks, cache_path=f"cache/emb_bge-small_{split}.npy")
    if name == "hybrid":
        from ra_bench.retrieval.bm25 import BM25
        from ra_bench.retrieval.dense import Dense
        from ra_bench.retrieval.hybrid import Hybrid
        return Hybrid([BM25(chunks), Dense(chunks, cache_path=f"cache/emb_bge-small_{split}.npy")])
    if name == "rerank":
        from ra_bench.retrieval.bm25 import BM25
        from ra_bench.retrieval.dense import Dense
        from ra_bench.retrieval.hybrid import Hybrid
        from ra_bench.retrieval.rerank import Rerank
        first = Hybrid([BM25(chunks), Dense(chunks, cache_path=f"cache/emb_bge-small_{split}.npy")])
        return Rerank(first, chunks, cache_path=f"cache/rerank_{split}.json")
    raise ValueError(f"unknown retriever: {name}")
