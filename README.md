# search-platform

Streaming ingestion, hybrid retrieval (dense + BM25), learned ranking, a RAG shopping assistant with
citations, and Spark analytics over Amazon ESCI product data.
Built on Qdrant, Redpanda, Postgres, S3, Redis, FastAPI, gRPC, LightGBM and PySpark. Deployed on AWS (EKS) with
Terraform, not running in production.

Status: design phase; no service code yet.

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
