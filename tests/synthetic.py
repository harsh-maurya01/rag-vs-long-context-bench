"""Synthetic graded records with planted effects, used only to test the analysis code.

These are not results. Long context wins at small N, RAG wins at large N and the middle
position is worse by construction, so the analysis must recover those effects.
"""
import json
import random
from pathlib import Path

import yaml

from ra_bench.runner import expand


CONFIG = Path(__file__).resolve().parent.parent / "configs" / "free_tier.yaml"


def p_correct(cfg, q_easy):
    n = cfg["corpus_size"]
    base = {"closed_book": 0.15, "oracle": 0.80}.get(cfg["system"])
    if base is None and cfg["system"] == "long_context":
        base = 0.75 - 0.06 * (n.bit_length() - 1)
        if cfg.get("position") == "middle":
            base -= 0.10
    if base is None:
        base = {"bm25": 0.55, "dense": 0.58, "hybrid": 0.61, "rerank": 0.66}[cfg["retriever"]] - 0.01 * (n.bit_length() - 1)
        base += {4000: -0.06, 16000: 0.0, 64000: 0.02}[cfg["budget"]]
    return min(0.98, max(0.02, base + q_easy))


def main(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    qs = [{"question_id": f"{rng.getrandbits(64):016x}", "easy": rng.gauss(0, 0.15),
           "answer_type": rng.choice(["extractive", "abstractive", "boolean", "none"]),
           "n_gold": rng.choice([1, 1, 2, 3])} for _ in range(300)]
    for cfg in expand(yaml.safe_load(open(CONFIG, encoding="utf-8"))):
        rows = []
        for q in qs:
            ok = rng.random() < p_correct(cfg, q["easy"])
            gold = [f"CIDsynthetic_{q['question_id'][:4]}_{i}" for i in range(q["n_gold"])]
            in_pool = ok or rng.random() < 0.4
            ctx = gold if (cfg["system"] != "rag" or in_pool) else []
            rows.append({"question_id": q["question_id"], "paper_id": "synthetic",
                         "system": cfg["system"] + (f"_{cfg['retriever']}" if cfg.get("retriever") else ""),
                         "generator": cfg["generator"], "corpus_size": cfg["corpus_size"],
                         "answer": "synthetic", "abstained": False, "correct": ok, "label": "correct" if ok else "incorrect",
                         "f1": 0.6 if ok else 0.1, "cite_precision": 0.5, "cite_recall": 0.5,
                         "retrieved_ids": ctx if cfg["system"] == "rag" else [], "context_chunk_ids": ctx,
                         "cited_chunk_ids": ctx[:1] if ok else [], "gold_chunk_ids": gold,
                         "tokens_in": 7200 * cfg["corpus_size"] if cfg["system"] == "long_context" else cfg.get("budget", 300),
                         "cost": 0.0, "answer_type": q["answer_type"], "unanswerable": q["answer_type"] == "none",
                         "n_gold": q["n_gold"], "config": {**cfg, "split": "validation"}})
        name = f"{cfg['block']}__{cfg['system']}_{cfg['corpus_size']}_{cfg.get('retriever', '')}_{cfg.get('budget', '')}_{cfg.get('position', '')}_{cfg['distractors']}"
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"wrote synthetic graded records to {out}")
