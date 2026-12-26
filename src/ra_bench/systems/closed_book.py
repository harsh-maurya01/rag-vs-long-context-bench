"""Closed-book control: the question (and paper title) only, no paragraphs."""
from ra_bench import llm
from ra_bench import prompts
from ra_bench.systems.common import make_record


def answer(q, corpus, env):
    title = env.store.title.get(q["paper_id"], "")
    out = llm.generate(prompts.closed_book_prompt(q["question"], title), env.generator,
                       system=None, max_tokens=env.max_tokens, effort=env.effort,
                       dry_run=env.dry_run)
    return make_record(q, "closed_book", env, [q["paper_id"]], out, {}, {})
