"""Turn graded run records into the report: per-condition table, H1-H8, figures, failures.

ra-bench analyze                        # reads results/graded/*.jsonl
ra-bench analyze --graded some/dir      # another folder (e.g. a PeerQA run)
Writes results/analysis/report.md, conditions.csv and figures/F*.png.

Every comparison is paired: the same questions under two conditions, difference per question,
bootstrap CI and sign-flip permutation p-value (evaluate/stats.py). Thresholds are fixed
in docs/methodology.md: H1 "within 3 points", H2 and H4 "at least 5 points".
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ra_bench.evaluation.failure import classify
from ra_bench.evaluation.stats import holm, paired_bootstrap, paired_permutation

OUT = Path("results/analysis")
SIZES = [5, 10, 20, 40, 80]


# ---------------------------------------------------------------- loading

def condition(r):
    """A short readable name for one experimental condition."""
    s, n = r["system"], r["corpus_size"]
    if s == "rag":
        name = f"rag-{r['retriever']}@{int(r['budget']) // 1000}k"
    elif s == "long_context":
        name = "long_context" + (f"-{r['position']}" if isinstance(r.get("position"), str) else "")
    else:
        name = s
    if r.get("distractors") == "random":
        name += "-random"
    return name


def load(graded_dir):
    rows = []
    for p in sorted(Path(graded_dir).glob("*.jsonl")):
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            c = r.pop("config")
            r.update({k: c.get(k) for k in ["block", "split", "distractors", "budget", "retriever", "position"]})
            r["corpus_size"] = c["corpus_size"]
            r["system"] = c["system"]          # records say e.g. "rag_dense"; the config says "rag"
            rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no graded records in {graded_dir}")
    df["correct"] = df["correct"].astype(float)
    df["condition"] = df.apply(condition, axis=1)
    df["multi_evidence"] = df["n_gold"] > 1
    return df


def paired(df, a, b, metric="correct"):
    """Per-question metric of condition a minus condition b (two boolean masks), on shared questions."""
    x = df[a].set_index("question_id")[metric]
    y = df[b].set_index("question_id")[metric]
    shared = x.index.intersection(y.index)
    return (x[shared] - y[shared]).to_numpy(), len(shared)


def compare(df, a, b, metric="correct"):
    d, n = paired(df, a, b, metric)
    if n == 0:
        return None
    m, lo, hi = paired_bootstrap(d)
    return {"diff": m, "lo": lo, "hi": hi, "p": paired_permutation(d), "n": n}


# ---------------------------------------------------------------- tables

def conditions_table(df):
    def ci(x):
        m, lo, hi = paired_bootstrap(x.to_numpy(), n_boot=2000)
        return f"[{lo:.3f}, {hi:.3f}]"
    g = df.groupby(["block", "condition", "corpus_size"])
    t = g.agg(n=("correct", "size"), correct=("correct", "mean"), f1=("f1", "mean"),
              abstained=("abstained", "mean"), cite_precision=("cite_precision", "mean"),
              cite_recall=("cite_recall", "mean"), tokens_in=("tokens_in", "mean"),
              cost_per_q=("cost", "mean")).reset_index()
    t["correct_ci"] = [ci(df[(df.block == b) & (df.condition == c) & (df.corpus_size == n)]["correct"])
                       for b, c, n in zip(t.block, t.condition, t.corpus_size)]
    return t


def mask(df, block, condition=None, n=None):
    m = df.block == block
    if condition is not None:
        m &= df.condition == condition
    if n is not None:
        m &= df.corpus_size == n
    return m


def best_rag(df, n, block="main_rag"):
    sub = df[mask(df, block, n=n)]
    return None if sub.empty else sub.groupby("condition")["correct"].mean().idxmax()


# ---------------------------------------------------------------- hypotheses

def h1(df):
    """Long context within 3 points of the best RAG at N = 5 and 10."""
    out = []
    for n in (5, 10):
        rag = best_rag(df, n)
        if rag is None or not mask(df, "main_lc", n=n).any():
            continue
        c = compare(df, mask(df, "main_lc", n=n), mask(df, "main_rag", rag, n))
        c.update({"N": n, "vs": rag, "supported": c["lo"] > -0.03})
        out.append(c)
    if not out:
        return None
    return {"id": "H1", "claim": "Long context is within 3 points of the best RAG at N=5 and N=10",
            "supported": all(o["supported"] for o in out), "detail": out,
            "effect": "; ".join(f"N={o['N']}: LC-{o['vs']} {o['diff']:+.3f} [{o['lo']:+.3f}, {o['hi']:+.3f}]" for o in out),
            "p": max(o["p"] for o in out), "test": "CI lower bound above -0.03 at both sizes"}


def h2(df):
    """At the largest N, best RAG is at least 5 points better with at most 1/5 of the input tokens."""
    sizes = sorted(set(df[mask(df, "main_lc")].corpus_size) & set(df[mask(df, "main_rag")].corpus_size))
    if not sizes:
        return None
    n = sizes[-1]
    rag = best_rag(df, n)
    c = compare(df, mask(df, "main_rag", rag, n), mask(df, "main_lc", n=n))
    ratio = df[mask(df, "main_rag", rag, n)].tokens_in.mean() / df[mask(df, "main_lc", n=n)].tokens_in.mean()
    gaps = []
    for s in sizes:
        r = best_rag(df, s)
        g = compare(df, mask(df, "main_rag", r, s), mask(df, "main_lc", n=s))
        gaps.append(f"N={s}: {g['diff']:+.3f}")
    ok = c["diff"] >= 0.05 and c["lo"] > 0 and ratio <= 0.2
    return {"id": "H2", "claim": f"At N={n}, best RAG beats long context by >=5 points using <=1/5 of the tokens",
            "supported": ok, "p": c["p"],
            "effect": f"{rag}-LC {c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}], token ratio {ratio:.3f}; gap by N: " + ", ".join(gaps),
            "test": "mean >= 0.05, CI above 0, token ratio <= 0.2"}


def h4(df):
    """Long context drops >= 5 points when the gold paper is in the middle (N = 20)."""
    if not mask(df, "position").any():
        return None
    pos = df[mask(df, "position")].pivot_table(index="question_id", columns="condition", values="correct")
    need = {"long_context-start", "long_context-middle", "long_context-end"}
    if not need <= set(pos.columns):
        return None
    pos = pos.dropna()
    d = (pos["long_context-middle"] - (pos["long_context-start"] + pos["long_context-end"]) / 2).to_numpy()
    m, lo, hi = paired_bootstrap(d)
    means = {c.split("-")[1]: pos[c].mean() for c in need}
    return {"id": "H4", "claim": "Long context drops >=5 points with the gold paper in the middle (N=20)",
            "supported": m <= -0.05 and hi < 0, "p": paired_permutation(d),
            "effect": f"middle - mean(start, end) {m:+.3f} [{lo:+.3f}, {hi:+.3f}]; "
                      + ", ".join(f"{k} {v:.3f}" for k, v in sorted(means.items())),
            "test": "mean <= -0.05 and CI below 0"}


def failures(df):
    """Primary failure cause per record (same generator's oracle decides context_use vs reasoning)."""
    oracle = {}
    for gen, sub in df[df.system == "oracle"].groupby("generator"):
        oracle[gen] = dict(zip(sub.question_id, sub.correct.astype(bool)))
    df = df.copy()
    df["failure"] = [classify(r, oracle.get(r["generator"], {}).get(r["question_id"]))
                     for r in df.to_dict("records")]
    return df


def failure_table(df):
    err = df[df.correct == 0]
    t = pd.crosstab([err.block, err.condition, err.corpus_size], err.failure, normalize="index")
    t["errors"] = err.groupby(["block", "condition", "corpus_size"]).size()
    return t.reset_index()


def h5(df):
    """Most RAG errors are retrieval errors (retrieval_miss + ranking)."""
    err = df[(df.block == "main_rag") & (df.correct == 0)]
    if err.empty:
        return None
    is_ret = err.failure.isin(["retrieval_miss", "ranking"]).astype(float).to_numpy()
    m, lo, hi = paired_bootstrap(is_ret)
    p = paired_permutation(is_ret - 0.5)
    return {"id": "H5", "claim": "Most RAG errors are retrieval errors (miss + ranking)",
            "supported": lo > 0.5, "p": p,
            "effect": f"share {m:.3f} [{lo:.3f}, {hi:.3f}] of {len(err)} errors",
            "test": "CI above 0.5"}


def h6(df):
    """Best strategy depends on answer type and evidence count: interaction terms in a mixed model."""
    import statsmodels.formula.api as smf
    sub = df[df.block.isin(["main_lc", "main_rag"])].copy()
    # long context vs one RAG system (rerank, the main RAG system, fixed in advance)
    if (sub.retriever == "rerank").any():
        sub = sub[(sub.block == "main_lc") | (sub.retriever == "rerank")]
    if sub.empty or sub.system.nunique() < 2:
        return None
    sub["is_rag"] = (sub.system == "rag").astype(float)
    sub["logN"] = np.log2(sub.corpus_size)
    sub["multi"] = sub.multi_evidence.astype(float)
    formula = "correct ~ is_rag * (logN + C(answer_type) + multi)"
    fit, err = None, None
    for method in ("lbfgs", "powell", "nm"):   # lbfgs can hit a singular matrix; fall back
        try:
            fit = smf.mixedlm(formula, sub, groups=sub["question_id"]).fit(method=method)
            break
        except Exception as e:
            err = e
    if fit is None:
        return {"id": "H6", "claim": "Best strategy depends on answer type and evidence count",
                "supported": None, "p": None, "effect": f"mixed model failed: {err}", "test": "-"}
    terms = [t for t in fit.params.index if t.startswith("is_rag:") and "logN" not in t]
    pvals = fit.pvalues[terms]
    effect = "; ".join(f"{t} {fit.params[t]:+.3f} (p={pvals[t]:.3g})" for t in terms)
    slope = f"is_rag:logN {fit.params.get('is_rag:logN', float('nan')):+.3f} (p={fit.pvalues.get('is_rag:logN', float('nan')):.3g})"
    rej = holm(pvals.tolist()) if len(pvals) else []
    return {"id": "H6", "claim": "Best strategy (rerank RAG vs long context) depends on answer type and evidence count",
            "supported": any(rej), "p": float(pvals.min()) if len(pvals) else None,
            "effect": effect + "; corpus-size slope " + slope,
            "test": "any interaction term significant after Holm (linear-probability mixed model, random intercept per question)",
            "model": fit.summary().as_text()}


def h7(df):
    if "peerqa" not in set(df.split):
        return {"id": "H7", "claim": "Findings replicate on PeerQA", "supported": None, "p": None,
                "effect": "not run: no PeerQA records", "test": "same sign of H1/H2 effects on PeerQA"}
    return {"id": "H7", "claim": "Findings replicate on PeerQA", "supported": None, "p": None,
            "effect": "run ra-bench analyze --graded on the PeerQA folder and compare signs", "test": "same sign"}


def h8(df):
    """Exploratory: a simple size-based router vs every fixed strategy (correct per dollar)."""
    main = df[df.block.isin(["main_lc", "main_rag"])]
    if main.empty or main.system.nunique() < 2:
        return None
    rows = []
    for n, g in main.groupby("corpus_size"):
        for c, gc in g.groupby("condition"):
            rows.append({"N": n, "condition": c, "correct": gc.correct.mean(), "cost": gc.cost.mean()})
    t = pd.DataFrame(rows)
    # router: at each N pick whichever of long_context / best RAG was better on half the questions,
    # evaluate on the other half (honest split by question hash)
    main = main.assign(half=main.question_id.map(lambda q: int(q[:8], 16) % 2))
    picks, score = {}, []
    for n, g in main.groupby("corpus_size"):
        dev = g[g.half == 0].groupby("condition").correct.mean()
        picks[n] = dev.idxmax()
        score.append(g[(g.half == 1) & (g.condition == picks[n])].correct.mean())
    fixed_best = main[main.half == 1].groupby("condition").correct.mean().max()
    routed = float(np.nanmean(score))
    return {"id": "H8", "claim": "(exploratory) A size-based router beats every fixed strategy",
            "supported": routed > fixed_best, "p": None,
            "effect": f"router {routed:.3f} vs best fixed {fixed_best:.3f} on held-out half; picks " +
                      ", ".join(f"N={k}: {v}" for k, v in picks.items()),
            "test": "held-out accuracy; no significance test (exploratory)", "frontier": t}


# ---------------------------------------------------------------- figures

def figures(df, ct, FIG):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    paths = []

    def band(sub):
        xs, ms, los, his = [], [], [], []
        for n, g in sub.groupby("corpus_size"):
            m, lo, hi = paired_bootstrap(g.correct.to_numpy(), n_boot=2000)
            xs.append(n); ms.append(m); los.append(lo); his.append(hi)
        return xs, ms, los, his

    # F1 correctness vs corpus size
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for c, sub in df[df.block.isin(["main_lc", "main_rag"])].groupby("condition"):
        xs, ms, los, his = band(sub)
        ax.plot(xs, ms, marker="o", label=c, lw=2.5 if c == "long_context" else 1.5)
        ax.fill_between(xs, los, his, alpha=0.12)
    for c, ls in [("oracle", "--"), ("closed_book", ":")]:
        if (df.condition == c).any():
            ax.axhline(df[df.condition == c].correct.mean(), ls=ls, color="gray", label=c)
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(SIZES, labels=[str(s) for s in SIZES])
    ax.set_xlabel("papers in corpus"); ax.set_ylabel("correct (judge)"); ax.grid(alpha=0.3)
    ax.legend(fontsize=8); ax.set_title("F1: correctness vs corpus size")
    paths.append(FIG / "F1_correct_vs_n.png"); fig.savefig(paths[-1], dpi=150); plt.close(fig)

    # F2 position
    pos = df[df.block == "position"]
    if not pos.empty:
        fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
        order = ["long_context-start", "long_context-middle", "long_context-end"]
        vals = [pos[pos.condition == c].correct for c in order]
        cis = [paired_bootstrap(v.to_numpy(), n_boot=2000) for v in vals]
        ax.bar(["start", "middle", "end"], [c[0] for c in cis],
               yerr=[[c[0] - c[1] for c in cis], [c[2] - c[0] for c in cis]], capsize=4)
        ax.set_ylabel("correct"); ax.set_title("F2: gold paper position (N=20)")
        paths.append(FIG / "F2_position.png"); fig.savefig(paths[-1], dpi=150); plt.close(fig)

    # F3 quality vs tokens frontier
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for (blk, c), sub in ct[ct.block.isin(["main_lc", "main_rag", "budget_sweep"])].groupby(["block", "condition"]):
        ax.plot(sub.tokens_in, sub.correct, marker="o", label=f"{c}" + (" (sweep)" if blk == "budget_sweep" else ""))
        for _, r in sub.iterrows():
            ax.annotate(str(r.corpus_size), (r.tokens_in, r.correct), fontsize=6)
    ax.set_xscale("log"); ax.set_xlabel("mean input tokens per question"); ax.set_ylabel("correct")
    ax.grid(alpha=0.3); ax.legend(fontsize=7); ax.set_title("F3: quality vs input tokens (labels = N)")
    paths.append(FIG / "F3_frontier.png"); fig.savefig(paths[-1], dpi=150); plt.close(fig)

    # F4 budget
    bud = df[(df.system == "rag") & df.corpus_size.isin([20, 80])]
    if not bud.empty and bud.budget.nunique() > 1:
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        for (r, n), sub in bud.groupby(["retriever", "corpus_size"]):
            s = sub.groupby("budget").correct.mean()
            ax.plot(s.index, s.values, marker="o", label=f"{r} N={n}")
        ax.set_xscale("log"); ax.set_xlabel("context budget (tokens)"); ax.set_ylabel("correct")
        ax.grid(alpha=0.3); ax.legend(fontsize=7); ax.set_title("F4: RAG correctness vs budget")
        paths.append(FIG / "F4_budget.png"); fig.savefig(paths[-1], dpi=150); plt.close(fig)

    # F5 failure categories vs N
    err = df[(df.correct == 0) & df.block.isin(["main_lc", "main_rag"])]
    if not err.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True, sharey=True)
        for ax, (name, sub) in zip(axes, [("long context", err[err.system == "long_context"]),
                                         ("RAG (all retrievers)", err[err.system == "rag"])]):
            if sub.empty:
                continue
            t = pd.crosstab(sub.corpus_size, sub.failure, normalize="index")
            t.plot(kind="bar", stacked=True, ax=ax, legend=ax is axes[-1])
            ax.set_title(name); ax.set_xlabel("papers in corpus"); ax.set_ylabel("share of errors")
        fig.suptitle("F5: failure categories vs corpus size")
        paths.append(FIG / "F5_failures.png"); fig.savefig(paths[-1], dpi=150); plt.close(fig)
    return paths


# ---------------------------------------------------------------- report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graded", default="results/graded")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    df = failures(load(args.graded))
    ct = conditions_table(df)
    ct.to_csv(out / "conditions.csv", index=False)

    # memorization control: drop questions closed-book already gets right
    cb_right = set(df[(df.system == "closed_book") & (df.correct == 1)].question_id)
    hyps = [h for h in (h1(df), h2(df), h4(df), h5(df), h6(df), h7(df), h8(df)) if h]
    confirm = [h for h in hyps if h["id"] in {"H1", "H2", "H4", "H5"} and h["p"] is not None]
    for h, rej in zip(confirm, holm([h["p"] for h in confirm])):
        h["holm_significant"] = rej
    robust = [h for h in (h1(df[~df.question_id.isin(cb_right)]), h2(df[~df.question_id.isin(cb_right)]),
                          h4(df[~df.question_id.isin(cb_right)])) if h]

    def yn(v):
        return "inconclusive / not run" if v is None else ("supported" if v else "not supported")
    lines = ["# Results report", "",
             f"{df.question_id.nunique()} questions, {len(df)} graded answers, generators: "
             f"{', '.join(sorted(df.generator.unique()))}.", "",
             "## Hypotheses", "", "| H | claim | verdict | effect (95% CI) | p | Holm | test |",
             "|---|---|---|---|---|---|---|"]
    for h in hyps:
        p = "-" if h["p"] is None else f"{h['p']:.4f}"
        lines.append(f"| {h['id']} | {h['claim']} | {yn(h['supported'])} | {h['effect']} | {p} | "
                     f"{h.get('holm_significant', '-')} | {h['test']} |")
    lines += ["", f"### Robustness: without the {len(cb_right)} questions closed-book answers correctly", ""]
    lines += [f"- {h['id']}: {yn(h['supported'])}; {h['effect']}" for h in robust]
    lines += ["", "## All conditions", "", ct.to_markdown(index=False, floatfmt=".3f"),
              "", "## Failure categories (share of errors)", "",
              failure_table(df).to_markdown(index=False, floatfmt=".2f")]
    for h in hyps:
        if "model" in h:
            lines += ["", "## H6 mixed model", "", "```", h["model"], "```"]
    lines += ["", "## Figures", ""] + [f"- `{p}`" for p in figures(df, ct, out / "figures")]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:20 + len(hyps)]))
    print(f"\nwrote {out / 'report.md'}")


if __name__ == "__main__":
    main()
