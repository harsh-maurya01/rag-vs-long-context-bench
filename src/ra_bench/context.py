"""Turning chunk IDs into the context text an LLM reads.

Paragraphs are labelled [1], [2], ... in the order given; the label map translates the
model's citations back to chunk IDs. Paragraphs are grouped under their paper's title.
"""
import re

from ra_bench.data.io import paper_of_chunk
from ra_bench.llm import estimate_tokens


class ChunkStore:
    def __init__(self, chunks, papers):
        self.text = {c["chunk_id"]: c["text"] for c in chunks}
        self.section = {c["chunk_id"]: c["section"] for c in chunks}
        self.by_paper = {}
        for c in chunks:
            self.by_paper.setdefault(c["paper_id"], []).append(c["chunk_id"])
        self.title = {p["paper_id"]: p["title"] for p in papers}
        self._ntok = {}

    def ntok(self, cid):
        if cid not in self._ntok:
            self._ntok[cid] = estimate_tokens(self.text[cid]) + 6   # + label and newlines
        return self._ntok[cid]

    def paper_tokens(self, pid):
        return sum(self.ntok(c) for c in self.by_paper.get(pid, []))


def render(chunk_ids, store, group_by_paper=True):
    """chunk_ids in the order to show them -> (context text, {label: chunk_id})."""
    labels, lines, current = {}, [], None
    for i, cid in enumerate(chunk_ids, start=1):
        labels[i] = cid
        pid = paper_of_chunk(cid)
        if group_by_paper and pid != current:
            lines.append(f"\n=== Paper: {store.title.get(pid, pid)} ===")
            current = pid
        lines.append(f"[{i}] ({store.section[cid]}) {store.text[cid]}")
    return "\n".join(lines).strip(), labels


def pack(ranked_ids, store, budget):
    """Take chunks best-first until the token budget is reached. Returns the IDs used,
    re-ordered by paper and position so the context reads naturally."""
    used, total = [], 0
    for cid in ranked_ids:
        n = store.ntok(cid)
        if total + n > budget:
            continue          # a long paragraph may not fit, a shorter later one still can
        used.append(cid)
        total += n
    rank = {cid: r for r, cid in enumerate(used)}
    # keep retrieval order between papers (best paper first), document order within a paper
    first_rank = {}
    for cid in used:
        first_rank.setdefault(paper_of_chunk(cid), rank[cid])
    def doc_order(cid):
        _, s, p = cid.rsplit("_", 2)
        return (first_rank[paper_of_chunk(cid)], int(s), int(p))
    return sorted(used, key=doc_order), total


CITE = re.compile(r"\[(\d+)\]")


def parse_citations(text, labels):
    """Returns (valid cited chunk IDs in order, number of invalid labels)."""
    cited, invalid = [], 0
    for m in CITE.findall(text):
        cid = labels.get(int(m))
        if cid is None:
            invalid += 1
        elif cid not in cited:
            cited.append(cid)
    return cited, invalid
