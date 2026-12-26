"""Retrieval-only analysis (no LLM needed): results table, H3 on retrieval, the R@10-vs-N figure,
and BM25-vs-dense disagreement examples.

ra-bench report-retrieval --split validation
Reads results/retrieval/<split>_*.jsonl, writes results/analysis/retrieval_<split>.md and
results/figures/retrieval_vs_n_<split>.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ra_bench.data.io import load_split
from ra_bench.evaluation.question_features import lexical_overlap
from ra_bench.evaluation.stats import holm, paired_bootstrap, paired_permutation

RET = Path("results/retrieval")
OUT = Path("results/analysis")
FIG = Path("results/figures")
RETRIEVERS = ["bm25", "dense", "hybrid", "rerank"]


def load_rows(path):
    return pd.DataFrame([json.loads(l) for l in path.open(encoding="utf-8")]) if path.exists() else None


def setting_name(stem, split):
    """'validation_bm25_corpus_hard20' -> ('bm25', 'hard N=20')."""
    parts = stem[len(split) + 1:].split("_")
    retriever, rest = parts[0], parts[1:]
    if rest == ["paper"]:
        return retriever, "own paper (N=1)"
    if rest == ["all"]:
        return retriever, "whole split"
    kind = rest[1].rstrip("0123456789")
    return retriever, f"{kind} N={rest[1][len(kind):]}"


def t2_table(split):
    rows = []
    for p in sorted(RET.glob(f"{split}_*.jsonl")):
        retriever, setting = setting_name(p.stem, split)
        df = load_rows(p)
        rows.append({"retriever": retriever, "setting": setting, "questions": len(df),
                     **{k: df[k].mean() for k in ["r@1", "r@5", "r@10", "r@20", "ndcg@10",
                                                  "mrr@10", "paper@10", "r@100"]}})
    t = pd.DataFrame(rows)
    order = {"own paper (N=1)": 0, "hard N=5": 1, "hard N=10": 2, "hard N=20": 3, "hard N=40": 4,
             "hard N=80": 5, "random N=40": 6, "whole split": 7}
    t["o"] = t["setting"].map(order).fillna(9)
    t["r"] = t["retriever"].map({r: i for i, r in enumerate(RETRIEVERS)})
    return t.sort_values(["o", "r"]).drop(columns=["o", "r"])


def h3(split, setting_stem="corpus_hard20"):
    """H3: hybrid beats dense on the top lexical-overlap tercile (R@10, paired)."""
    chunks, questions, _ = load_split(split)
    text = {c["chunk_id"]: c["text"] for c in chunks}
    qmap = {q["question_id"]: q for q in questions}
    dense = load_rows(RET / f"{split}_dense_{setting_stem}.jsonl")
    hybrid = load_rows(RET / f"{split}_hybrid_{setting_stem}.jsonl")
    bm25 = load_rows(RET / f"{split}_bm25_{setting_stem}.jsonl")
    if dense is None or hybrid is None:
        return None
    df = dense[["question_id", "r@10"]].rename(columns={"r@10": "dense"})
    df = df.merge(hybrid[["question_id", "r@10"]].rename(columns={"r@10": "hybrid"}), on="question_id")
    df = df.merge(bm25[["question_id", "r@10"]].rename(columns={"r@10": "bm25"}), on="question_id")
    df["overlap"] = [lexical_overlap(qmap[i]["question"], [text[c] for c in qmap[i]["gold_chunk_ids"]])
                     for i in df["question_id"]]
    df["tercile"] = pd.qcut(df["overlap"].rank(method="first"), 3, labels=["low", "mid", "high"])
    out = []
    for t, g in df.groupby("tercile", observed=True):
        d = (g["hybrid"] - g["dense"]).to_numpy()
        m, lo, hi = paired_bootstrap(d)
        out.append({"tercile": t, "n": len(g), "overlap range": f"{g.overlap.min():.2f}-{g.overlap.max():.2f}",
                    "bm25": g["bm25"].mean(), "dense": g["dense"].mean(), "hybrid": g["hybrid"].mean(),
                    "hybrid-dense": m, "ci": f"[{lo:+.3f}, {hi:+.3f}]", "p": paired_permutation(d)})
    res = pd.DataFrame(out)
    res["holm reject"] = holm(res["p"].tolist())
    return res, df


def disagreements(split, df, k=5, setting_stem="corpus_hard20"):
    """Questions where exactly one of BM25 / dense finds gold in the top 10."""
    _, questions, _ = load_split(split)
    qmap = {q["question_id"]: q for q in questions}
    lines = []
    for label, cond in [("BM25 finds it, dense does not", (df.bm25 > 0) & (df.dense == 0)),
                        ("Dense finds it, BM25 does not", (df.dense > 0) & (df.bm25 == 0))]:
        sub = df[cond]
        lines.append(f"\n**{label}** ({len(sub)} questions, {len(sub) / len(df):.0%}; "
                     f"mean lexical overlap {sub.overlap.mean():.2f} vs {df.overlap.mean():.2f} overall)\n")
        for qid in sub.sample(min(k, len(sub)), random_state=0)["question_id"]:
            lines.append(f"- {qmap[qid]['question']}  (overlap {df.set_index('question_id').overlap[qid]:.2f})")
    return "\n".join(lines)


def figure(t, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for metric, ax in zip(["r@10", "paper@10"], axes):
        for r in RETRIEVERS:
            s = t[(t.retriever == r) & t.setting.str.match(r"own|hard")]
            if s.empty:
                continue
            n = [1 if x.startswith("own") else int(x.split("=")[1]) for x in s.setting]
            ax.plot(n, s[metric], marker="o", label=r)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks([1, 5, 10, 20, 40, 80], labels=["1", "5", "10", "20", "40", "80"])
        ax.set_xlabel("papers in corpus (own paper + hard distractors)")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[0].set_title("Gold paragraph in top 10")
    axes[1].set_title("Own paper in top 10")
    path = FIG / f"retrieval_vs_n_{split}.png"
    fig.savefig(path, dpi=150)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t = t2_table(args.split)
    md = [f"# Retrieval results ({args.split}, questions with gold evidence)\n",
          "## All retrievers and corpus settings\n", t.to_markdown(index=False, floatfmt=".3f"), ""]
    res = h3(args.split)
    if res is not None:
        h3t, df = res
        md += ["## H3 on retrieval: hybrid minus dense R@10 by lexical-overlap tercile (hard N=20)\n",
               h3t.to_markdown(index=False, floatfmt=".3f"), "",
               "## BM25 vs dense disagreements (hard N=20)", disagreements(args.split, df)]
    fig = figure(t, args.split)
    md += ["", f"Figure: `{fig}`"]
    path = OUT / f"retrieval_{args.split}.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
