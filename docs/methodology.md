# Methodology

**Status: in progress.** This document describes the design. It contains no results.

## 1. Hypotheses

The thresholds are the smallest effects considered practically meaningful.

| ID | Hypothesis | Criterion |
|---|---|---|
| H1 | Long context is competitive on small corpora | At 5 and 10 papers, long context is within 3 points of the best RAG system: the lower 95% confidence bound of the difference is above -3 points |
| H2 | Retrieval gains value as the corpus grows | At the largest shared corpus size, the best RAG system is at least 5 points better, with a confidence interval above 0 and at most 1/5 of the input tokens |
| H3 | Hybrid retrieval helps when the question shares words with the evidence | Hybrid Recall@10 exceeds dense Recall@10 in the top third of lexical overlap |
| H4 | Long context is sensitive to evidence position | Correctness is at least 5 points lower with the paper in the middle than at the start or end, with a confidence interval below 0 |
| H5 | Most RAG errors are retrieval errors | Retrieval misses plus ranking failures exceed half of all RAG errors, with a confidence interval above 50% |
| H6 | The better system depends on the question | At least one interaction of system with answer type or evidence count is significant after Holm correction |
| H7 | The findings replicate | H1 and H2 effects have the same sign on PeerQA |
| H8 | Exploratory: a router based on corpus size beats every fixed system | Correctness on a held-out half of the questions |

## 2. Data

- **Splits.** The QASPER train split is for development, the validation split for reported numbers. The
  test split is not used.
- **Unit of retrieval.** One paragraph. QASPER marks evidence as paragraphs, so retrieval can be scored
  directly.
- **Gold evidence.** The union of all annotators' evidence. A question is unanswerable only if every
  annotator says so.
- **Sample.** 300 questions, stratified by answer type and evidence count, seed 0. A 100-question subset
  supports cheaper runs. Questions whose only evidence is a figure or table are excluded.

## 3. Corpus construction

For a question about paper *p* and corpus size *N*, the corpus is *p* plus *N* - 1 distractors from the
same split.

- **Hard distractors** are the papers most similar to *p* by title and abstract embedding.
- **Random distractors** are an ablation at *N* = 40.
- **Corpora are nested**: the 5-paper corpus is contained in the 10-paper corpus, and so on. Differences
  between sizes come only from the added papers.

## 4. Systems

All context-based systems use the same prompt. They differ only in the paragraphs they receive.

- **Retrieval.** BM25 (k1 = 1.2, b = 0.75), dense search with `bge-small-en-v1.5`, reciprocal rank
  fusion of the two (k = 60, top 100 of each), and a `ms-marco-MiniLM-L-12-v2` cross-encoder over the
  hybrid top 100.
- **RAG context.** Up to 200 candidates are retrieved, then packed into the token budget and shown in
  document order within each paper.
- **Long context.** Every paragraph of every paper, in a seeded paper order. A prompt that would exceed
  90% of the model's window is refused, never truncated.

## 5. Evaluation

- **Correctness** is the primary measure. Unanswerable and yes/no questions are scored by rule. Other
  answers go to an LLM judge, which must come from a different model family than the generator.
- **Token F1** follows the QASPER convention, taking the best match over annotators.
- **Citations** are compared with the gold paragraphs. Precision is a lower bound, since a cited
  paragraph can be valid without being annotated.
- **Judge validation.** A sample of answers will be graded by hand and agreement reported as Cohen's
  kappa. This step is still to be done.

### Failure classification

Each wrong answer gets the first cause that applies:

1. **Retrieval miss**: no gold paragraph among the retrieved candidates.
2. **Ranking**: gold was retrieved but did not make it into the context.
3. **Context use**: gold was in the context and the oracle answered correctly, but the system did not.
4. **Reasoning**: the oracle was wrong too.

A correct answer that cites no gold paragraph is labelled a citation failure.

## 6. Statistical analysis

- Comparisons are paired by question, with bootstrap 95% confidence intervals and sign-flip permutation
  tests.
- Holm correction is applied across H1, H2, H4 and H5.
- H6 uses a linear mixed model with a random intercept per question.
- H1, H2 and H4 are repeated without the questions the closed-book system answers correctly.

"Best RAG" is the best of the retrievers at each corpus size. Choosing it from the same data slightly
favours RAG.

## 7. Limitations

- **Incomplete evidence labels.** Annotators mark sufficient evidence, not all of it, so retrieval recall
  is a lower bound.
- **Single-paper questions.** Extra papers test search difficulty, not reasoning across papers.
- **Domain.** QASPER covers NLP papers only.
- **Contamination.** The datasets are public, so models may have seen them. The closed-book system
  measures part of this effect.
