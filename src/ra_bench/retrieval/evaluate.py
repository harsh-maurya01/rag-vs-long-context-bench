"""Score retrievers against gold evidence.

ra-bench eval-retrieval --split train --retriever bm25 --scope paper
ra-bench eval-retrieval --split validation --retriever dense --scope corpus --n-papers 20
Scopes: paper (own paper only), corpus (own paper + n-1 distractors), all (whole split).
Writes one JSON line per run to results/retrieval/summary.jsonl and per-question rows
to results/retrieval/<split>_<retriever>_<scope>[_N].jsonl.
"""
import argparse
import json
import time
from pathlib import Path

from ra_bench.corpus import CorpusBuilder
from ra_bench.data.io import load_split, save_jsonl
from ra_bench.evaluation.retrieval_metrics import (mean, ndcg_at_k, paper_recall_at_k,
                                        recall_at_k, reciprocal_rank)
from ra_bench.retrieval.registry import build_retriever

OUT = Path("results/retrieval")
KS = (1, 5, 10, 20)


def evaluate(retriever, questions, scope, corpora=None, depth=100):
    rows = []
    for q in questions:
        if scope == "paper":
            ranked = retriever.retrieve_in_paper(q["question"], q["paper_id"], depth)
        elif scope == "corpus":
            ranked = retriever.retrieve_in(q["question"], corpora(q["paper_id"]), depth)
        else:
            ranked = retriever.retrieve(q["question"], depth)
        g = q["gold_chunk_ids"]
        row = {"question_id": q["question_id"], "paper_id": q["paper_id"],
               "mrr@10": reciprocal_rank(ranked[:10], g), "rr@100": reciprocal_rank(ranked, g), "ndcg@10": ndcg_at_k(ranked, g, 10),
               "paper@10": paper_recall_at_k(ranked, q["paper_id"], 10),
               "r@100": recall_at_k(ranked, g, 100), "top20": ranked[:20]}
        for k in KS:
            row[f"r@{k}"] = recall_at_k(ranked, g, k)
        rows.append(row)
    return rows


def summarize(rows):
    keys = [f"r@{k}" for k in KS] + ["ndcg@10", "mrr@10", "rr@100", "paper@10", "r@100"]
    return {k: round(mean(r[k] for r in rows), 4) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--retriever", default="bm25")
    ap.add_argument("--scope", default="paper", choices=["paper", "corpus", "all"])
    ap.add_argument("--n-papers", type=int, nargs="+", default=[20])
    ap.add_argument("--distractors", default="hard", choices=["hard", "random"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--qids", default=None, help="file with one question_id per line to restrict to")
    args = ap.parse_args()

    chunks, questions, papers = load_split(args.split)
    dev = [q for q in questions if q["has_gold"]]
    if args.qids:
        keep = set(Path(args.qids).read_text(encoding="utf-8").split())
        dev = [q for q in dev if q["question_id"] in keep]
    if args.n:
        dev = dev[:args.n]
    retriever = build_retriever(args.retriever, chunks, args.split)
    retriever.prepare([q["question"] for q in dev])
    OUT.mkdir(parents=True, exist_ok=True)

    sizes = args.n_papers if args.scope == "corpus" else [None]
    for n in sizes:
        t = time.time()
        corpora = None
        if n:
            builder = CorpusBuilder(papers, args.split)
            corpora = lambda pid, n=n: builder.build(pid, n, args.distractors)
        rows = evaluate(retriever, dev, args.scope, corpora)
        if hasattr(retriever, "save"):
            retriever.save()
        tag = f"{args.split}_{args.retriever}_{args.scope}" + (f"_{args.distractors}{n}" if n else "")
        save_jsonl(rows, OUT / f"{tag}.jsonl")
        summary = {"split": args.split, "retriever": args.retriever, "scope": args.scope,
                   "n_papers": n, "distractors": args.distractors if n else None,
                   "questions": len(rows), **summarize(rows), "seconds": round(time.time() - t, 1)}
        with open(OUT / "summary.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
