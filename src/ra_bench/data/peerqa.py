"""PeerQA -> the same processed format as QASPER, so every script works with --split peerqa.

Needs the PeerQA data folder (papers.jsonl, qa.jsonl), made with the PeerQA repo's own steps:
  1. download peerqa-data-v1.0.zip from tudatalib (see https://github.com/UKPLab/PeerQA README)
  2. run their download_openreview.py and extract_text_from_pdf.py to fill in the paper texts
ra-bench ingest-peerqa --src path/to/PeerQA/data
Writes data/processed/{chunks,questions,papers}_peerqa.jsonl.

Differences from QASPER, decided here:
  - papers.jsonl has one row per sentence; a chunk is one paragraph (all sentences of a pidx).
  - Paper IDs look like "openreview/ICLR-2022-conf/abc_d"; chunk IDs need IDs without "_",
    so each paper gets a short ID "PQ0001" and the original ID is kept as source_id.
  - Chunk ID is CID<PQxxxx>_0_<pidx> (section number 0; PeerQA has headings but no section index).
  - Gold = paragraphs holding any mapped evidence sentence (as in their retrieval_create_qrels.py).
  - One author answer per question: answer_type "abstractive", or "none" if not answerable.
"""
import argparse
from collections import defaultdict
from pathlib import Path

from ra_bench.data.io import PROCESSED, load_jsonl, save_jsonl


def build(src):
    sents = load_jsonl(src / "papers.jsonl")
    qas = load_jsonl(src / "qa.jsonl")
    by_paper = defaultdict(list)
    for s in sents:
        by_paper[s["paper_id"]].append(s)
    short = {pid: f"PQ{i:04d}" for i, pid in enumerate(sorted(by_paper))}

    chunks, papers, idx_to_chunk = [], [], {}
    for pid in sorted(by_paper):
        rows = sorted(by_paper[pid], key=lambda s: s["idx"])
        title = next((s["content"] for s in rows if s["type"] == "title"), "")
        paras = defaultdict(list)
        heading = {}
        for s in rows:
            if s["type"] in ("title", "heading"):
                continue
            paras[s["pidx"]].append(s["content"])
            heading.setdefault(s["pidx"], s.get("last_heading") or "")
            idx_to_chunk[(pid, s["idx"])] = s["pidx"]
        sp = short[pid]
        paper_chunks = []
        for n, pidx in enumerate(sorted(paras)):
            text = " ".join(paras[pidx]).strip()
            if text:
                paper_chunks.append({"chunk_id": f"CID{sp}_0_{pidx}", "paper_id": sp,
                                     "section": heading[pidx], "paragraph_number": n, "text": text})
        abstract = " ".join(c["text"] for c in paper_chunks if c["section"].lower().startswith("abstract"))
        if not abstract and paper_chunks:
            abstract = paper_chunks[0]["text"]
        chunks += paper_chunks
        papers.append({"paper_id": sp, "source_id": pid, "title": title, "abstract": abstract,
                       "n_chunks": len(paper_chunks), "n_chars": sum(len(c["text"]) for c in paper_chunks)})

    valid = {c["chunk_id"] for c in chunks}
    questions = []
    for qa in qas:
        pid = qa["paper_id"]
        if pid not in short:
            continue                      # paper text not extracted
        sp = short[pid]
        gold, unmatched = set(), 0
        for ev in qa.get("answer_evidence_mapped") or []:
            for idx in ev["idx"]:
                if idx is None or (pid, idx) not in idx_to_chunk:
                    unmatched += 1
                    continue
                cid = f"CID{sp}_0_{idx_to_chunk[(pid, idx)]}"
                if cid in valid:
                    gold.add(cid)
        answerable = bool(qa.get("answerable"))
        gold = sorted(gold, key=lambda c: int(c.rsplit("_", 1)[1]))
        text = qa.get("answer_free_form") or ""
        questions.append({"question_id": qa["question_id"], "paper_id": sp, "question": qa["question"],
                          "gold_chunk_ids": gold, "unanswerable": not answerable, "has_gold": bool(gold),
                          "answer_type": "abstractive" if answerable else "none", "n_gold": len(gold),
                          "n_gold_sections": len({c.split("_")[1] for c in gold}),
                          "has_float_evidence": False, "n_unmatched_evidence": unmatched,
                          "answers": [{"type": "abstractive" if answerable else "none",
                                       "text": text if answerable else "Unanswerable",
                                       "evidence_ids": gold, "n_evidence": len(gold)}]})
    return chunks, questions, papers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    args = ap.parse_args()
    chunks, questions, papers = build(args.src)
    for name, rows in [("chunks", chunks), ("questions", questions), ("papers", papers)]:
        save_jsonl(rows, PROCESSED / f"{name}_peerqa.jsonl")
    print(f"{len(papers)} papers, {len(chunks)} chunks, {len(questions)} questions, "
          f"{sum(q['has_gold'] for q in questions)} with gold, "
          f"{sum(q['unanswerable'] for q in questions)} unanswerable")


if __name__ == "__main__":
    main()
