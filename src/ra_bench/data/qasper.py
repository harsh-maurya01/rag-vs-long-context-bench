"""QASPER raw JSON -> chunks / questions / papers JSONL, one set per split.

ra-bench ingest
Reads  data/raw/qasper-{train,dev,test}-v0.3.json
Writes data/processed/{chunks,questions,papers}_{train,validation,test}.jsonl
"""
import json
from collections import Counter
from pathlib import Path

from ra_bench.data.io import PROCESSED, save_jsonl

RAW = Path("data") / "raw"
SPLITS = {"train": "qasper-train-v0.3.json",
          "validation": "qasper-dev-v0.3.json",
          "test": "qasper-test-v0.3.json"}


def chunk_id(paper_id, sec, para):
    return f"CID{paper_id}_{sec}_{para}"


def paper_chunks(paper_id, paper):
    """One chunk per non-empty paragraph. Section and paragraph numbers count from 0
    over the paper's original order."""
    chunks = []
    for s, section in enumerate(paper["full_text"]):
        for p, text in enumerate(section["paragraphs"]):
            if text.strip():
                chunks.append({"chunk_id": chunk_id(paper_id, s, p), "paper_id": paper_id,
                               "section": section["section_name"] or "", "paragraph_number": p,
                               "text": text})
    return chunks


def answer_type(ans):
    if ans["unanswerable"]:
        return "unanswerable"
    if ans["yes_no"] is not None:
        return "yes_no"
    if ans["extractive_spans"]:
        return "extractive"
    return "abstractive"


def answer_text(ans):
    t = answer_type(ans)
    if t == "unanswerable":
        return "Unanswerable"
    if t == "yes_no":
        return "Yes" if ans["yes_no"] else "No"
    if t == "extractive":
        return ", ".join(ans["extractive_spans"])
    return ans["free_form_answer"]


def build_question(paper_id, qa, text_to_id):
    answers, gold, n_unmatched, n_float = [], [], 0, 0
    for a in qa["answers"]:
        ans = a["answer"]
        ev_ids = []
        for ev in ans["evidence"]:
            if ev.startswith("FLOAT SELECTED"):
                n_float += 1
                continue
            cid = text_to_id.get(ev.strip())
            if cid is None:
                n_unmatched += 1
            else:
                ev_ids.append(cid)
        answers.append({"type": answer_type(ans), "text": answer_text(ans),
                        "evidence_ids": ev_ids, "n_evidence": len(ans["evidence"])})
        for cid in ev_ids:
            if cid not in gold:
                gold.append(cid)
    types = Counter(a["type"] for a in answers)
    # majority answer type; ties go to the first annotator's type
    top = max(types.values())
    atype = next(a["type"] for a in answers if types[a["type"]] == top)
    return {"question_id": qa["question_id"], "paper_id": paper_id, "question": qa["question"],
            "gold_chunk_ids": gold,
            "unanswerable": all(a["type"] == "unanswerable" for a in answers),
            "has_gold": len(gold) > 0,
            "answer_type": atype,
            "n_gold": len(gold),
            "n_gold_sections": len({g.split("_")[1] for g in gold}),
            "has_float_evidence": n_float > 0,
            "n_unmatched_evidence": n_unmatched,
            "answers": answers}


def build_split(raw):
    chunks, questions, papers = [], [], []
    for paper_id, paper in raw.items():
        pc = paper_chunks(paper_id, paper)
        chunks.extend(pc)
        text_to_id = {}
        for c in pc:
            text_to_id.setdefault(c["text"].strip(), c["chunk_id"])
        papers.append({"paper_id": paper_id, "title": paper["title"], "abstract": paper["abstract"],
                       "n_chunks": len(pc), "n_chars": sum(len(c["text"]) for c in pc)})
        for qa in paper["qas"]:
            questions.append(build_question(paper_id, qa, text_to_id))
    return chunks, questions, papers


def main():
    for split, fname in SPLITS.items():
        raw = json.load(open(RAW / fname, encoding="utf-8"))
        chunks, questions, papers = build_split(raw)
        for name, rows in [("chunks", chunks), ("questions", questions), ("papers", papers)]:
            save_jsonl(rows, PROCESSED / f"{name}_{split}.jsonl")
        n_gold = sum(q["has_gold"] for q in questions)
        print(f"{split:10s} papers={len(papers)} with_chunks={sum(p['n_chunks'] > 0 for p in papers)} "
              f"chunks={len(chunks)} questions={len(questions)} has_gold={n_gold}")


if __name__ == "__main__":
    main()
