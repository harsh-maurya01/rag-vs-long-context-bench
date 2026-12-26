# Running the experiments

Complete the installation, data and model steps in the [README](../README.md) first. The commands below
use a Unix shell. In PowerShell, set variables with `$env:NAME = "value"`.

## Configurations

| File | Purpose |
|---|---|
| `configs/dev.yaml` | Development on the train split. Never reported |
| `configs/main.yaml` | Full grid, 300 questions |
| `configs/small.yaml` | Reduced grid, 100 questions |
| `configs/free_tier.yaml` | 100 questions on Gemini through its OpenAI-compatible API |
| `configs/local.yaml` | RAG only, on a small local model |

Each file lists the generator, question sample and experimental factors. Check the expected cost first:

```bash
ra-bench cost configs/small.yaml
ra-bench run configs/small.yaml --dry-run
```

Prices are set in `src/ra_bench/llm.py`. Check them against current prices before a large run.

## Model providers

- **Claude models** (`claude-*`) use `ANTHROPIC_API_KEY`. Add `--batch` to use the Batch API, then run
  the same command again without it to write the records.
- **OpenAI-compatible servers** (`openai:<model>`), including Gemini, vLLM and Ollama:

| Variable | Meaning |
|---|---|
| `OPENAI_BASE_URL` | Server address |
| `OPENAI_API_KEY` | API key |
| `OPENAI_CONTEXT_LIMIT` | Context window in tokens (default 128000) |
| `OPENAI_MIN_INTERVAL` | Seconds between requests, for rate limits |
| `OPENAI_REASONING_EFFORT` | Optional reasoning setting |

Set `OPENAI_CONTEXT_LIMIT` to the model's real window before long-context runs. With the default, corpora of
about 20 papers or more are refused as too large.

Keep keys in environment variables, never in the repository.

## Run, grade, analyse

```bash
ra-bench run configs/free_tier.yaml --only oracle --limit 10   # smoke test
ra-bench run configs/free_tier.yaml                            # full config
ra-bench grade --judge openai:qwen3:8b                         # judge from another model family
ra-bench analyze                                               # writes results/analysis/report.md
```

Runs are resumable: finished questions are skipped and model responses are cached on disk. Every record
stores its config, retrieved passages, answer, token counts and the git commit.

## Retrieval evaluation

```bash
for r in bm25 dense hybrid rerank; do
  ra-bench eval-retrieval --split validation --retriever $r --scope paper
  ra-bench eval-retrieval --split validation --retriever $r --scope corpus --n-papers 5 10 20 40 80
  ra-bench eval-retrieval --split validation --retriever $r --scope corpus --n-papers 40 --distractors random
done
ra-bench report-retrieval --split validation
```

A GPU is recommended for the reranker.
