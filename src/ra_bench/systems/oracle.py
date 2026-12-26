"""Oracle: the gold evidence paragraphs only, same prompt. Upper bound for retrieval."""
from ra_bench.context import render
from ra_bench.systems.common import ask, make_record


def answer(q, corpus, env):
    ids = sorted(q["gold_chunk_ids"], key=lambda c: tuple(int(x) for x in c.rsplit("_", 2)[1:]))
    text, labels = render(ids, env.store)
    out = ask(env, text, q["question"])
    return make_record(q, "oracle", env, [q["paper_id"]], out, labels, {}, context_ids=ids)
