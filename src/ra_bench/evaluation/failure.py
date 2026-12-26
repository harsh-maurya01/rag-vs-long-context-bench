"""Failure decomposition: one primary cause per incorrect answer, rules applied in order.

  retrieval_miss  no gold paragraph in the candidate pool (RAG: the 200 retrieved IDs;
                  long context: gold not in the context, impossible by construction)
  ranking         gold in the pool but none of it made it into the packed context
  context_use     gold in the context, oracle (same generator) correct, system wrong
  reasoning       the oracle is wrong too
Correct answers can get one label:
  citation        correct, but cites none of the gold paragraphs (citation recall 0)
"""


def classify(rec, oracle_correct):
    gold = set(rec["gold_chunk_ids"])
    if rec["correct"]:
        if gold and rec["system"] != "closed_book" and not (set(rec["cited_chunk_ids"]) & gold):
            return "citation"
        return None
    if rec["system"] == "closed_book":
        return "no_context"
    pool = set(rec["retrieved_ids"]) if rec["retrieved_ids"] else set(rec["context_chunk_ids"])
    if gold and not (pool & gold):
        return "retrieval_miss"
    if gold and not (set(rec["context_chunk_ids"]) & gold):
        return "ranking"
    if oracle_correct is None:
        return "unknown"
    return "context_use" if oracle_correct else "reasoning"
