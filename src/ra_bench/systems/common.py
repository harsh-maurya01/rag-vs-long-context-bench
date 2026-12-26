"""Pieces shared by every answering system (the system contract).

Every system is a function answer(q, corpus, env, **settings) -> record, where
  q       a question dict from questions_<split>.jsonl
  corpus  the list of paper IDs the system may use (own paper first)
  env     an Env with the chunk store, retrievers and generator settings
and the record always has the same keys (see make_record).
"""
import random
from dataclasses import dataclass, field

from ra_bench import llm
from ra_bench import prompts
from ra_bench.context import parse_citations, render


@dataclass
class Env:
    store: object                       # context.ChunkStore
    generator: str = "claude-opus-5-5"
    effort: str = "medium"
    max_tokens: int = 4000
    retrievers: dict = field(default_factory=dict)
    seed: int = 0
    dry_run: bool = False


def is_abstention(text):
    return prompts.ABSTAIN in text.strip().lower()[:80]


def make_record(q, system, env, corpus, out, labels, settings, retrieved_ids=None,
                context_ids=None):
    cited, invalid = parse_citations(out["text"], labels) if labels else ([], 0)
    return {"question_id": q["question_id"], "paper_id": q["paper_id"], "system": system,
            "generator": env.generator, "effort": env.effort, "corpus_size": len(corpus),
            **settings,
            "answer": out["text"], "abstained": is_abstention(out["text"]),
            "stop_reason": out.get("stop_reason"),
            "retrieved_ids": retrieved_ids or [], "context_chunk_ids": context_ids or [],
            "cited_chunk_ids": cited, "invalid_citations": invalid,
            "tokens_in": out["tokens_in"], "tokens_out": out["tokens_out"],
            "cache_read_tokens": out.get("cache_read_tokens", 0), "cost": out["cost"],
            "latency": out["latency"], "llm_cached": out.get("cached", False),
            "dry_run": out.get("dry_run", False)}


def ask(env, context_text, question, cache_context=False):
    return llm.generate(prompts.answer_prompt(question), env.generator, system=prompts.SYSTEM,
                        context=context_text, max_tokens=env.max_tokens, effort=env.effort,
                        cache_context=cache_context, dry_run=env.dry_run)


def paper_order(corpus, seed, key):
    """A fixed shuffle of the corpus papers, the same for every question of a paper."""
    order = list(corpus)
    random.Random(f"{seed}-{key}").shuffle(order)
    return order
