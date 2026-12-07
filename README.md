# search-platform

Streaming ingestion, hybrid retrieval (dense + BM25), a GPU relevance model, a RAG shopping assistant with
citations, and DuckDB + Arrow analytics over Amazon ESCI product data.
Built on Qdrant, Redpanda, Postgres, S3, Redis, FastAPI, ONNX Runtime and DuckDB. Deployed on AWS with
Terraform for benchmark sessions, not running in production.

## Ranking hot path

```
query -> fine-tuned BGE (dense) + BM25 -> Qdrant -> reciprocal rank fusion -> top 200
      -> relevance service (DeBERTa-v3-base on the GPU, ESCI human labels) -> best first
```

Both the search route and the RAG route (`/v1/chunks`) use the fine-tuned retriever. The relevance service ranks
product search only (any failure keeps the fusion order); RAG chunks keep the MiniLM cross encoder on the chunk
text. See `services/relevance/README.md`.

## Answer model study

`make llm-study` has two answering models answer the same frozen prompts and compares their cost and their
cited answers, within a hard spend cap in dollars. **The verdict (switch, keep, undecided) is the tier 1 one**:
tier 1 checks the numbers and names of every cited claim on every answer, and a second model from another
provider judges only a sample, so the judge rate and its interval are reported beside the verdict and never
decide it. Numbers come only from the result files under `benchmarks/results/`.

## Quick start

```bash
uv sync            # Python 3.12 + dependencies
uv run pytest      # fast tests, no Docker
make up            # Redpanda + Qdrant + Redis (needs Docker and GNU make)
```
