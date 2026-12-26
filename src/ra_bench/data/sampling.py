"""Draw the frozen evaluation sample from the QASPER validation split.

Stratified by answer type x evidence count (1, 2-3, 4+; unanswerable separate),
proportional allocation, fixed seed. Questions whose only evidence is a figure or table
(answerable, no text gold) are excluded from the main sample.
ra-bench sample --n 300 --seed 0
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ra_bench.data.io import load_split


def evidence_bin(q):
    if q["unanswerable"]:
        return "none"
    n = q["n_gold"]
    return "1" if n == 1 else "2-3" if n <= 3 else "4+"


def stratum(q):
    return f"{q['answer_type']}|{evidence_bin(q)}"


def eligible(q):
    return q["unanswerable"] or q["has_gold"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="samples/qasper_val_300.json")
    args = ap.parse_args()

    _, questions, _ = load_split(args.split)
    pool = [q for q in questions if eligible(q)]
    groups = defaultdict(list)
    for q in pool:
        groups[stratum(q)].append(q)
    rng = random.Random(args.seed)
    # largest-remainder allocation so the total is exactly n
    quotas = {s: args.n * len(g) / len(pool) for s, g in groups.items()}
    alloc = {s: int(v) for s, v in quotas.items()}
    for s in sorted(quotas, key=lambda s: quotas[s] - alloc[s], reverse=True)[: args.n - sum(alloc.values())]:
        alloc[s] += 1
    chosen = []
    for s in sorted(groups):
        g = sorted(groups[s], key=lambda q: q["question_id"])
        chosen += rng.sample(g, min(alloc[s], len(g)))
    out = {"split": args.split, "seed": args.seed, "n": len(chosen),
           "strata": {s: alloc[s] for s in sorted(alloc)},
           "question_ids": sorted(q["question_id"] for q in chosen)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "question_ids"}, indent=1))
    print("papers covered:", len({q["paper_id"] for q in chosen}))


if __name__ == "__main__":
    main()
