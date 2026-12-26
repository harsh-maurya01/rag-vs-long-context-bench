"""Loading the processed files. Every other module reads data through here."""
import json
from pathlib import Path

PROCESSED = Path("data") / "processed"      # commands run from the repository root


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_split(split):
    """Returns (chunks, questions, papers) for 'train', 'validation' or 'test'."""
    return (load_jsonl(PROCESSED / f"chunks_{split}.jsonl"),
            load_jsonl(PROCESSED / f"questions_{split}.jsonl"),
            load_jsonl(PROCESSED / f"papers_{split}.jsonl"))


def paper_of_chunk(chunk_id):
    """CID1909.00694_14_1 -> 1909.00694"""
    return chunk_id[len("CID"):].split("_")[0]
