# ra_bench

**A controlled benchmark of retrieval vs long-context reading on scientific question answering.**

![status](https://img.shields.io/badge/status-in%20progress-orange)

> **Benchmarking is in progress.** The pipeline is implemented, but the main experiments are not complete.
> Metrics will be added here once the runs are finished and checked.

## Research question

An LLM can answer a question about a set of papers in two ways: read all of them in a long context
window, or read only the passages a retriever selects. Existing comparisons often change the task,
domain and context length together, which makes it hard to say why one approach fails.

`ra_bench` changes one factor at a time and asks:

> Under which conditions does selective retrieval outperform direct long-context reading on scientific
> question answering, and what is the main cause of failure in each approach?

## Benchmark design

| Component | Setting |
|---|---|
| Datasets | [QASPER](https://huggingface.co/datasets/allenai/qasper) (primary), [PeerQA](https://github.com/UKPLab/PeerQA) (replication) |
| Questions | 300 QASPER validation questions, stratified by answer type and evidence count, fixed in `samples/` |
| Corpus size | 5, 10, 20, 40 or 80 papers: the question's own paper plus distractors |
| Distractors | Most similar papers by title and abstract; random papers as an ablation |
| Evidence position | Start, middle or end of the context, at 20 papers |
| Retrieval budget | 4k, 16k or 64k tokens |

**Systems compared**

| System | What the model reads |
|---|---|
| Closed book | The question and paper title only (memorization control) |
| Long context | Every paper in the corpus |
| RAG: BM25 | Passages from lexical search |
| RAG: dense | Passages from embedding search (`bge-small-en-v1.5`) |
| RAG: hybrid | BM25 and dense combined with reciprocal rank fusion |
| RAG: hybrid + rerank | Hybrid candidates reordered by a cross-encoder |
| Oracle | The gold evidence only (upper reference point) |

**What is measured:** answer correctness, token F1, citation precision and recall, abstention,
retrieval quality, input tokens and cost. Each wrong answer is assigned one cause: retrieval miss,
ranking, context use or reasoning.

The hypotheses, controls and statistical tests are in [docs/methodology.md](docs/methodology.md).

## Progress

- [x] QASPER processing and evidence mapping
- [x] BM25, dense, hybrid and rerank retrievers
- [x] Closed-book, long-context, RAG and oracle systems
- [x] Grading, failure classification and statistical analysis code
- [ ] Reranker evaluation
- [ ] Main answer experiments on QASPER
- [ ] Validation of the LLM judge against human grades
- [ ] PeerQA replication
- [ ] Metrics and analysis released

## Installation

Requires Python 3.12 or later. Run every command from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

**Data.** Download the two QASPER v0.3 archives and extract the JSON files into `data/raw/`:
[train and dev](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz),
[test](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz).

**Models.**

```bash
hf download BAAI/bge-small-en-v1.5 --local-dir models/bge-small-en-v1.5
hf download cross-encoder/ms-marco-MiniLM-L-12-v2 --local-dir models/ms-marco-MiniLM-L-12-v2
```

## Usage

```bash
ra-bench ingest                                   # process QASPER
ra-bench embed validation                         # compute embeddings
ra-bench eval-retrieval --split validation --retriever hybrid --scope corpus --n-papers 5 20 80
ra-bench cost configs/main.yaml                   # estimate cost, no model calls
ra-bench run configs/main.yaml --dry-run          # check a run, no model calls
```

Answer experiments need a model provider. See [docs/running.md](docs/running.md).

## Repository structure

```
configs/              experiment definitions
samples/              frozen question samples
src/ra_bench/
  data/               QASPER and PeerQA processing, sampling
  retrieval/          BM25, dense, hybrid, rerank and their evaluation
  systems/            closed book, long context, RAG, oracle
  evaluation/         answer, citation, retrieval and failure measures; statistics
  analysis/           reports and hypothesis tests
  corpus.py           corpus construction with distractor papers
  runner.py           config-driven, resumable experiment runner
  grading.py          rule-based and LLM-judge grading
tests/                unit tests
docs/                 methodology and run guide
```

## Data and references

The datasets are not redistributed here. Please follow their own licenses.

- **QASPER** (CC BY 4.0): P. Dasigi et al., *A Dataset of Information-Seeking Questions and Answers
  Anchored in Research Papers*, NAACL 2021.
- **PeerQA**: *PeerQA: A Scientific Question Answering Dataset from Peer Reviews*,
  [arXiv:2502.13668](https://arxiv.org/abs/2502.13668).

## License

The code is released under the [MIT License](LICENSE). The datasets and models keep their own licenses.
