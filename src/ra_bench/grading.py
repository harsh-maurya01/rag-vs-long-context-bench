"""Grade every run record: correctness (rules + LLM judge), token F1, citations, abstention.

ra-bench grade --judge openai:<model>      # judge must not be the generator's family
ra-bench grade --judge claude-sonnet-5-5 --allow-same-family   # only for dev checks
Reads results/runs/*.jsonl, writes results/graded/<same name>.jsonl (resumable).
"""
import argparse
import json
from pathlib import Path

from ra_bench.data.io import load_split
from ra_bench.evaluation.answer_f1 import best_f1
from ra_bench.evaluation.citations import citation_scores
from ra_bench.evaluation.judge import judge, references

RUNS, GRADED = Path("results/runs"), Path("results/graded")


FAMILIES = {"claude": "anthropic", "gemini": "google", "gemma": "google", "qwen": "qwen",
            "llama": "meta", "gpt": "openai", "o1": "openai", "o3": "openai", "o4": "openai",
            "mistral": "mistral", "ministral": "mistral", "deepseek": "deepseek", "phi": "microsoft"}


def family(model):
    """'claude-sonnet-5-5' -> anthropic, 'openai:gemini-3.8-flash' -> google, 'openai:qwen3:4b' -> qwen."""
    name = model.split("openai:", 1)[-1].lower()
    for prefix, fam in FAMILIES.items():
        if name.startswith(prefix):
            return fam
    return name.split(":")[0].split("-")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    ap.add_argument("--allow-same-family", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    GRADED.mkdir(parents=True, exist_ok=True)
    qmaps = {}
    total_cost = 0.0
    for run in sorted(RUNS.glob("*.jsonl")):
        out = GRADED / run.name
        done = {json.loads(l)["question_id"] for l in out.open(encoding="utf-8")} if out.exists() else set()
        rows = []
        for line in run.open(encoding="utf-8"):
            r = json.loads(line)
            if r["question_id"] in done or "overflow" in r:
                continue
            split = r["config"]["split"]
            if split not in qmaps:
                qmaps[split] = {q["question_id"]: q for q in load_split(split)[1]}
            q = qmaps[split][r["question_id"]]
            if family(r["generator"]) == family(args.judge) and not args.allow_same_family:
                raise SystemExit(f"judge {args.judge} is the same family as generator {r['generator']}")
            j = judge(q, r["answer"], r["abstained"], args.judge, dry_run=args.dry_run)
            total_cost += j.get("judge_cost", 0.0)
            r.update({"label": j["label"], "correct": j["label"] == "correct", "judge_how": j["how"],
                      "judge_reason": j.get("reason"), "judge_cost": j.get("judge_cost", 0.0),
                      "f1": best_f1(r["answer"], r["abstained"], references(q) if not q["unanswerable"] else ["Unanswerable"]),
                      "answer_type": q["answer_type"], "unanswerable": q["unanswerable"],
                      "n_gold": q["n_gold"], "n_gold_sections": q["n_gold_sections"],
                      **citation_scores(r["cited_chunk_ids"], q["gold_chunk_ids"])})
            rows.append(r)
        if rows and not args.dry_run:
            with out.open("a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{run.name}: graded {len(rows)}")
    print(f"judge cost ${total_cost:.2f}")


if __name__ == "__main__":
    main()
