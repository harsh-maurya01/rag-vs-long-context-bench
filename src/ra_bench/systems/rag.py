"""RAG: retrieve within the corpus, pack up to a token budget, answer from that.

The retriever is passed by name (env.retrievers[name]), so one function covers
BM25, dense, hybrid and hybrid+rerank RAG. The 200 retrieved IDs are kept in the record
for the failure analysis (retrieval miss vs ranking failure).
"""
from ra_bench.context import pack, render
from ra_bench.systems.common import ask, make_record

POOL = 200


def answer(q, corpus, env, retriever="hybrid", budget=16000):
    ranked = env.retrievers[retriever].retrieve_in(q["question"], corpus, POOL)
    used, _ = pack(ranked, env.store, budget)
    text, labels = render(used, env.store)
    out = ask(env, text, q["question"])
    return make_record(q, f"rag_{retriever}", env, corpus, out, labels,
                       {"retriever": retriever, "budget": budget},
                       retrieved_ids=ranked, context_ids=used)
