"""Cost of the whole grid for each Claude model, without calling any API or retriever.

ra-bench cost                    # configs/main.yaml, 600 output tokens per answer
ra-bench cost --out-tokens 1500  # if your dev run shows longer answers
Input tokens: long context = the real corpus texts (characters / 3.5, the same estimate as
llm.py's dry run); RAG = the context budget (packing fills it) + prompt; oracle = gold paragraphs.
Output tokens are an assumption (thinking + answer); check it against the dev run's tokens_out.
"""
import argparse
import json
from pathlib import Path

import yaml

from ra_bench import llm
from ra_bench.corpus import CorpusBuilder
from ra_bench.data.io import load_split
from ra_bench.runner import expand

PROMPT_TOKENS = 600       # system prompt + question + instructions, measured in the RAG dry run
JUDGE_IN, JUDGE_OUT = 900, 150


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", nargs="?", default="configs/main.yaml")
    ap.add_argument("--out-tokens", type=int, default=600)
    args = ap.parse_args()
    runs = expand(yaml.safe_load(open(args.grid, encoding="utf-8")))
    split = runs[0]["split"]
    chunks, questions, papers = load_split(split)
    ptok = {p["paper_id"]: p["n_chars"] / 3.5 for p in papers}
    ctok = {c["chunk_id"]: len(c["text"]) / 3.5 for c in chunks}
    qmap = {q["question_id"]: q for q in questions}
    builder = CorpusBuilder(papers, split)
    qids = json.loads(Path(runs[0]["sample"]).read_text(encoding="utf-8"))["question_ids"]
    models = list(llm.PRICES)
    blocks = {}
    for cfg in runs:
        tin = []
        for qid in qids:
            q = qmap[qid]
            if cfg["system"] == "long_context":
                t = sum(ptok[p] for p in builder.build(q["paper_id"], cfg["corpus_size"], cfg["distractors"]))
            elif cfg["system"] == "rag":
                t = cfg["budget"]
            elif cfg["system"] == "oracle":
                t = sum(ctok[c] for c in q["gold_chunk_ids"])
            else:
                t = 0
            tin.append(t + PROMPT_TOKENS)
        b = blocks.setdefault(cfg["block"], {"runs": 0, "calls": 0, "tokens_in": 0, **{m: 0.0 for m in models}})
        b["runs"] += 1
        b["calls"] += len(tin)
        b["tokens_in"] += sum(tin)
        for m in models:
            b[m] += sum(llm.cost_of(m, t, args.out_tokens) for t in tin)
    print(f"{len(qids)} questions, {args.out_tokens} output tokens per answer (assumption), full price; "
          "Batch API halves every number.\n")
    head = f"{'block':14} {'configs':>7} {'calls':>7} {'input tokens':>14} " + " ".join(f"{m:>18}" for m in models)
    print(head)
    print("-" * len(head))
    tot = {m: 0.0 for m in models}
    calls = 0
    for name, b in blocks.items():
        print(f"{name:14} {b['runs']:7d} {b['calls']:7d} {b['tokens_in']:14,.0f} " + " ".join(f"${b[m]:17,.2f}" for m in models))
        calls += b["calls"]
        for m in models:
            tot[m] += b[m]
    print("-" * len(head))
    print(f"{'total':14} {'':7} {calls:7d} {'':14} " + " ".join(f"${tot[m]:17,.2f}" for m in models))
    print(f"{'with batch':14} {'':7} {'':7} {'':14} " + " ".join(f"${tot[m] / 2:17,.2f}" for m in models))
    judge = {m: calls * llm.cost_of(m, JUDGE_IN, JUDGE_OUT) for m in models}
    print(f"{'judge (all)':14} {'':7} {calls:7d} {'':14} " + " ".join(f"${judge[m]:17,.2f}" for m in models))
    print("\nThe judge must be a different family from the generator (ra-bench grade); "
          "the judge row shows what a Claude judge would cost if you generate with another family.")


if __name__ == "__main__":
    main()
