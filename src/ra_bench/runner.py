"""Run one experiment config (or a whole grid) and write one record per question.

ra-bench run configs/main.yaml --only oracle --dry-run     # estimate cost, no API calls
ra-bench run configs/main.yaml --only main_lc              # one block
ra-bench run configs/main.yaml --batch                     # cheaper: Message Batches API

A config names: system, sample, split, corpus sizes, distractors, and per-system settings
(retriever, budget, position), plus the generator. Each (config, corpus size) writes
results/runs/<name>__<hash>.jsonl. Already-finished questions are skipped, so a crashed
run resumes. Grading is a separate step (ra-bench grade).
"""
import argparse
import hashlib
import json
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import yaml

from ra_bench import llm
from ra_bench.context import ChunkStore
from ra_bench.corpus import CorpusBuilder
from ra_bench.data.io import load_split
from ra_bench.systems import closed_book, long_context, oracle, rag
from ra_bench.systems.common import Env
from ra_bench.systems.long_context import ContextOverflow

SYSTEMS = {"closed_book": closed_book.answer, "long_context": long_context.answer,
           "rag": rag.answer, "oracle": oracle.answer}
RUNS = Path("results/runs")


@lru_cache(maxsize=1)
def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def expand(grid, only=None):
    """Grid YAML -> list of flat run configs (one per block x corpus size x setting)."""
    defaults = grid.get("defaults", {})
    runs = []
    for name, block in grid["blocks"].items():
        if only and name not in only:
            continue
        b = {**defaults, **block}
        sizes = b.get("corpus_sizes", [1])
        for n in sizes:
            for budget in b.get("budgets", [None]):
                for retriever in b.get("retrievers", [None]):
                    for position in b.get("positions", [None]):
                        cfg = {"block": name, "system": b["system"], "split": b["split"],
                               "sample": b["sample"], "generator": b["generator"],
                               "effort": b.get("effort", "medium"), "seed": b.get("seed", 0),
                               "corpus_size": n, "distractors": b.get("distractors", "hard")}
                        if budget:
                            cfg["budget"] = budget
                        if retriever:
                            cfg["retriever"] = retriever
                        if position:
                            cfg["position"] = position
                        runs.append(cfg)
    return runs


class World:
    """Data and retrievers for one split, built once and shared by all runs."""
    def __init__(self, split):
        self.chunks, self.questions, self.papers = load_split(split)
        self.store = ChunkStore(self.chunks, self.papers)
        self.builder = CorpusBuilder(self.papers, split)
        self.qmap = {q["question_id"]: q for q in self.questions}
        self.split = split
        self._retrievers = {}

    def retriever(self, name):
        if name not in self._retrievers:
            from ra_bench.retrieval.registry import build_retriever
            self._retrievers[name] = build_retriever(name, self.chunks, self.split)
        return self._retrievers[name]


def run_one(cfg, world, dry_run=False, limit=None):
    qids = json.loads(Path(cfg["sample"]).read_text(encoding="utf-8"))["question_ids"]
    questions = [world.qmap[i] for i in qids][:limit]
    tag = f"{cfg['block']}__{config_hash(cfg)}"
    out_path = RUNS / f"{tag}.jsonl"
    done = set()
    if out_path.exists() and not dry_run:
        done = {json.loads(l)["question_id"] for l in out_path.open(encoding="utf-8")}
    env = Env(store=world.store, generator=cfg["generator"], effort=cfg["effort"],
              seed=cfg["seed"], dry_run=dry_run)
    kwargs = {}
    if cfg["system"] == "rag":
        r = world.retriever(cfg["retriever"])
        r.prepare([q["question"] for q in questions])
        env.retrievers = {cfg["retriever"]: r}
        kwargs = {"retriever": cfg["retriever"], "budget": cfg["budget"]}
    if cfg["system"] == "long_context" and cfg.get("position"):
        kwargs["position"] = cfg["position"]
    # questions about the same paper share a long-context prefix: run them back to back
    questions = sorted(questions, key=lambda q: (q["paper_id"], q["question_id"]))

    rows, totals = [], {"n": 0, "tokens_in": 0, "cost": 0.0, "overflow": 0, "skipped": len(done)}
    for q in questions:
        if q["question_id"] in done:
            continue
        corpus = world.builder.build(q["paper_id"], cfg["corpus_size"], cfg["distractors"])
        try:
            rec = SYSTEMS[cfg["system"]](q, corpus, env, **kwargs)
        except ContextOverflow as e:
            totals["overflow"] += 1
            rec = {"question_id": q["question_id"], "system": cfg["system"], "overflow": str(e)}
            if dry_run:
                continue
        except llm.Collected:
            totals["n"] += 1
            continue
        rec.update({"config": cfg, "config_hash": config_hash(cfg), "git": git_commit(),
                    "gold_chunk_ids": q["gold_chunk_ids"], "time": time.time()})
        totals["n"] += 1
        totals["tokens_in"] += rec.get("tokens_in", 0)
        totals["cost"] += rec.get("cost", 0.0)
        rows.append(rec)
    if not dry_run and rows:
        RUNS.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return tag, totals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--only", nargs="*", help="block names to run")
    ap.add_argument("--dry-run", action="store_true", help="estimate tokens and cost, no API calls")
    ap.add_argument("--batch", action="store_true", help="send uncached requests via the Batch API")
    ap.add_argument("--limit", type=int, default=None, help="first N questions per config")
    args = ap.parse_args()

    grid = yaml.safe_load(Path(args.grid).read_text(encoding="utf-8"))
    runs = expand(grid, args.only)
    worlds = {}
    grand = {"tokens_in": 0, "cost": 0.0}
    if args.batch and not args.dry_run:
        llm.start_collecting()
    for cfg in runs:
        if cfg["split"] not in worlds:
            worlds[cfg["split"]] = World(cfg["split"])
        world = worlds[cfg["split"]]
        tag, t = run_one(cfg, world, args.dry_run, args.limit)
        grand["tokens_in"] += t["tokens_in"]
        grand["cost"] += t["cost"]
        print(f"{tag:45s} n={t['n']:4d} skipped={t['skipped']:4d} overflow={t['overflow']:3d} "
              f"tokens_in={t['tokens_in']:>12,d} cost=${t['cost']:9.2f}", flush=True)
    if args.batch and not args.dry_run:
        n = llm.submit_collected_and_wait()
        print(f"batch done: {n} requests. Re-run the same command (without --batch) to write records from the cache.")
    print(f"TOTAL tokens_in={grand['tokens_in']:,d} cost=${grand['cost']:.2f}"
          + (" (estimate; batch API halves it)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
