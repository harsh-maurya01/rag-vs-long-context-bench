"""Pre-compute and cache chunk and abstract embeddings for each split.
ra-bench embed validation train
"""
import argparse
import time

from ra_bench.corpus import CorpusBuilder
from ra_bench.data.io import load_split
from ra_bench.retrieval.dense import Dense


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="+")
    for split in ap.parse_args().splits:
        t = time.time()
        chunks, _, papers = load_split(split)
        Dense(chunks, cache_path=f"cache/emb_bge-small_{split}.npy")
        CorpusBuilder(papers, split)._abstract_vectors()
        print(split, len(chunks), "chunks embedded in", round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main()
