"""Long context: every paragraph of every corpus paper, in one prompt.

Paper order is a seeded shuffle (the same for all questions of a paper, so they share a
cached prefix). position='start'|'middle'|'end' instead fixes where the question's own
paper goes, with the distractors in their seeded order (the evidence-position experiment).
Refuses to run if the prompt would not fit the model's window: no silent truncation.
"""
import os

from ra_bench.llm import CONTEXT_LIMIT
from ra_bench.context import render
from ra_bench.systems.common import ask, make_record, paper_order


class ContextOverflow(Exception):
    pass


def ordered_papers(q, corpus, env, position=None):
    own, others = q["paper_id"], [p for p in corpus if p != q["paper_id"]]
    if position is None:
        return paper_order(corpus, env.seed, own)
    others = paper_order(others, env.seed, own)
    at = {"start": 0, "middle": len(others) // 2, "end": len(others)}[position]
    return others[:at] + [own] + others[at:]


def answer(q, corpus, env, position=None):
    papers = ordered_papers(q, corpus, env, position)
    ids = [cid for p in papers for cid in env.store.by_paper.get(p, [])]
    est = sum(env.store.ntok(c) for c in ids)
    # local models: set OPENAI_CONTEXT_LIMIT to the server's context length (e.g. 24576 for Ollama)
    limit = CONTEXT_LIMIT.get(env.generator) or int(os.environ.get("OPENAI_CONTEXT_LIMIT", "128000"))
    if est > limit * 0.9:
        raise ContextOverflow(f"{len(corpus)} papers ~{est} tokens > 90% of {limit}")
    text, labels = render(ids, env.store)
    out = ask(env, text, q["question"], cache_context=True)
    own_pos = papers.index(q["paper_id"])
    return make_record(q, "long_context", env, corpus, out, labels,
                       {"position": position, "own_paper_index": own_pos},
                       context_ids=ids)
