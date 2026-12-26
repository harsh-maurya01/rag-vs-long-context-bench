"""Checks on the processed data files (skipped until `ra-bench ingest` has been run)."""
import pytest

from ra_bench.data.io import PROCESSED, load_split


@pytest.fixture(scope="module", params=["train", "validation", "test"])
def split(request):
    if not (PROCESSED / f"chunks_{request.param}.jsonl").exists():
        pytest.skip("processed data not present")
    return load_split(request.param)


def test_ids_unique(split):
    chunks, _, _ = split
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_no_empty_chunks(split):
    assert all(c["text"].strip() for c in split[0])


def test_gold_ids_exist(split):
    chunks, questions, _ = split
    ids = {c["chunk_id"] for c in chunks}
    assert all(g in ids for q in questions for g in q["gold_chunk_ids"])


def test_has_gold_consistent(split):
    assert all(q["has_gold"] == (len(q["gold_chunk_ids"]) > 0) for q in split[1])


def test_ingest_peerqa_tiny(tmp_path):
    """Sentences group into paragraphs; mapped evidence sentence -> its paragraph's chunk."""
    import json
    from ra_bench.data.peerqa import build
    pid = "openreview/ICLR-2022-conf/ab_c"
    sents = [{"idx": 0, "pidx": 0, "sidx": 0, "type": "title", "content": "A Title", "last_heading": None, "paper_id": pid},
             {"idx": 1, "pidx": 1, "sidx": 0, "type": "paragraph", "content": "We study X.", "last_heading": "Abstract", "paper_id": pid},
             {"idx": 2, "pidx": 2, "sidx": 0, "type": "paragraph", "content": "The result is 5.", "last_heading": "Results", "paper_id": pid},
             {"idx": 3, "pidx": 2, "sidx": 1, "type": "paragraph", "content": "It holds.", "last_heading": "Results", "paper_id": pid}]
    qa = [{"paper_id": pid, "question_id": "q1", "question": "What is the result?", "answerable": True,
           "answer_free_form": "5", "answer_evidence_mapped": [{"sentence": "The result is 5.", "idx": [2, None]}]}]
    for name, rows in [("papers.jsonl", sents), ("qa.jsonl", qa)]:
        (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows))
    chunks, questions, papers = build(tmp_path)
    assert [c["text"] for c in chunks] == ["We study X.", "The result is 5. It holds."]
    assert papers[0]["title"] == "A Title" and papers[0]["abstract"] == "We study X."
    assert questions[0]["gold_chunk_ids"] == ["CIDPQ0000_0_2"] and questions[0]["n_unmatched_evidence"] == 1
