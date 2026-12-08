# Discovery Engine

[![ci](https://github.com/kumar306/discovery-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/kumar306/discovery-engine/actions/workflows/ci.yml)
[![quality](https://github.com/kumar306/discovery-engine/actions/workflows/quality.yml/badge.svg)](https://github.com/kumar306/discovery-engine/actions/workflows/quality.yml)

A production-style product discovery platform combining hybrid retrieval, neural reranking, RAG, and resilient
fallback on AWS.

Built on the Amazon ESCI dataset (shopping queries with human relevance labels).

Stack: Python 3.12, FastAPI, Qdrant, Redpanda, Postgres, S3, PyTorch, ONNX Runtime, DuckDB, Arrow,
Docker Compose, Terraform, k6.

![architecture](diagrams/architecture.png)

## Production delta

| Area | Today (repo / benchmark) | Day-1 real traffic |
|---|---|---|
| State and stream | Postgres + Redpanda in Compose, dead letter topic | Managed DB and replicated broker, backups |
| Write/read isolation | Not load tested together | Throttle upserts, watch Qdrant p95 during HNSW merges |
| Relay and worker recovery | Idempotent replay, offset committed after indexing, crash tested in CI | S3 orphan sweep, consumer lag alerts |
| GPU tier | 1 T4 on AWS, about 12 reranked searches/s, fusion fallback at 0.4 s | Autoscaled replicas, keep the fusion fallback |
| Shopping assistant | rag service in Compose, 200-question offline eval | Deploy beside query, rate and spend limits on LLM calls |

## Architecture

### Write path

The ingest API stores the product body in S3 (claim check) and writes the metadata and an outbox row to Postgres
in one transaction. An outbox relay publishes to Redpanda. The embed worker chunks each product, computes
BGE-small dense and BM25 sparse vectors, stages the points in Qdrant and then commits them, so a half-indexed
product is never searchable.

### Search

1. 300 candidates from the dense index, 300 from BM25.
2. Reciprocal rank fusion (k = 60), top 200 kept.
3. Top 30 rescored by a DeBERTa-v3-base cross encoder fine-tuned on ESCI labels (fp16 on a T4).
4. If step 3 times out (0.4 s), is overloaded or fails, the fusion order is returned as is.

### Shopping assistant

`rag` asks `query` for chunks (`POST /v1/chunks` with `rerank: true`). `query` reranks them with a MiniLM cross
encoder and the top chunks go into the prompt for Claude Haiku. Citations are validated in code, and any citation
pointing at a chunk outside the prompt is dropped.

## Results

Raw numbers: [`benchmarks/results/`](benchmarks/results/). Quality metric is nDCG@10 on the ESCI labels (Exact,
Substitute, Complement, Irrelevant).

### Ranking quality

350 held-out queries, December 2026:

| Pipeline | nDCG@10 |
|---|---|
| Retrieval only (dense + BM25) | 0.697 |
| + DeBERTa, top 30 (deployed) | 0.756 |
| + DeBERTa, top 50 | 0.761 |
| + DeBERTa, top 100 | 0.772 |
| + DeBERTa, top 200 | 0.777 |

![search quality](benchmarks/charts/quality-vs-k.png)

Two of the 350 queries, top 5 before and after reranking. Picked because the difference is easy to see; the
average effect is the table above. Labels are ESCI's (Exact, Substitute, Complement, Irrelevant). Titles
shortened. Product titles and labels from the
[Shopping Queries Dataset](https://github.com/amazon-science/esci-data) (Apache 2.0).

`dyson v10`

| # | Retrieval only | DeBERTa top 30 |
|---|---|---|
| 1 | Complement: Energup replacement 3000mAh V10 Dyson battery | Exact: Dyson V10 Animal Cordfree Vacuum Cleaner (Renewed) |
| 2 | Complement: LhhTing replacement V10 filters for Dyson V10 | Exact: Dyson Cyclone V10 Animal Cordless Stick Vacuum Cleaner |
| 3 | Complement: Replacement V10 filters for Dyson V10 | Exact: Dyson Cyclone V10 Total Clean+ with Mini Motorized Tool |
| 4 | Complement: Dyson V10 Docking Station | Substitute: Dyson Cyclone V10 Animal Pro with 15 Tools |
| 5 | Exact: Dyson Cyclone V10 Total Clean+ with Mini Motorized Tool | Complement: Replacement V10 filters for Dyson V10 |

`c4 without creatine`

| # | Retrieval only | DeBERTa top 30 |
|---|---|---|
| 1 | Irrelevant: C4 Ultimate Pre Workout Powder, Sour Batch Bros | Exact: C4 Ripped Pre Workout Capsules, Creatine Free |
| 2 | Irrelevant: C4 Original Pre Workout Powder, Fruit Punch | Exact: C4 Ripped Pre Workout Powder, Creatine Free |
| 3 | Exact: C4 Ripped Pre Workout Capsules, Creatine Free | Exact: Cellucor C4 Ultimate Shred Pre Workout Powder |
| 4 | Exact: C4 Ultimate Pre Workout Powder, Cherry Limeade | Exact: C4 Ripped Sport Pre Workout Powder, Fruit Punch |
| 5 | Exact: C4 Ripped Pre Workout Powder, Creatine Free | Not labelled: C4 Ultimate Power P6 Pre Workout Powder, Cherry Pie |

Rerank depth is 30. Going deeper adds little quality and the GPU time grows with every extra product (latency
table below).

Retriever fine-tuning (BGE-small on ESCI): share of exact-match products in the top 200 went from 84.5% to 87.6%.

Final hold-out (1,000 queries, evaluated once at the end): nDCG@10 0.755 with the stock retriever, 0.768 with the
fine-tuned one.

### Latency

Setup (2026-12-07, us-east-1):

- system under test: g4dn.xlarge (4 vCPU, 16 GiB, 1x T4), Docker Compose
- load: k6 v2.2.0 from a c7i.large in the same subnet, closed model (constant VUs), 60 s per level, 350 ESCI
  query texts
- relevance timeout raised to 1.5 s for this run, so no fallbacks

| Pipeline | 1 VU p50 / p95 | 1 VU req/s | 4 VU p95 | 4 VU req/s |
|---|---|---|---|---|
| Retrieval only | 55 / 73 ms | 17.5 | 241 ms | 22 |
| DeBERTa top 30 | 136 / 147 ms | 7.2 | 353 ms | 12 |
| DeBERTa top 50 | 186 / 196 ms | 5.3 | 531 ms | 7.6 |
| DeBERTa top 100 | 320 / 330 ms | 3.2 | 1,068 ms | 3.9 |

![load test](benchmarks/charts/load-test.png)

- With reranking on, the GPU is the bottleneck. PyTorch fp16 is about 3x faster than ONNX fp32 on the T4.
- Retrieval alone saturates at about 22 req/s on 4 vCPUs.
- One T4 sustains about 12 reranked searches/s.

### Fallback tuning

The relevance stage has two limits: the timeout on the query side and the number of concurrent jobs the relevance
service accepts. Hitting either one returns the fusion order. The first values (0.1 s, 2 jobs) were compared with
0.4 s, 4 jobs on 2026-12-08 (same setup, 90 s per level, Prometheus and Grafana on the box):

| VUs | 0.1 s, 2 jobs | 0.4 s, 4 jobs (deployed) |
|---|---|---|
| 1 | p95 144 ms, 7.4/s, 100% reranked | p95 145 ms, 7.4/s, 100% reranked |
| 4 | p95 341 ms, 17/s, 22% reranked | p95 348 ms, 12.1/s, 100% reranked |
| 8 | p95 575 ms, 18.8/s, 22% reranked | p95 641 ms, 17.8/s, 67% reranked |
| 16 | p95 1,382 ms, 17.3/s, 25% reranked | p95 1,380 ms, 16.5/s, 71% reranked |

With 0.1 s and 2 jobs, 75 to 78% of searches skipped the GPU from 4 VUs up, with no latency gain, since the CPU
was already the limit at that point. With 0.4 s and 4 jobs (1 running, 3 queued), every search is reranked up to
the T4's capacity of about 12/s, and the excess falls back to fusion order. Zero errors in both runs.

![grafana](benchmarks/charts/grafana/tuned/dashboard.png)

Grafana, 0.4 s run. Dashed lines mark the load steps (1, 4, 8, 16 VUs). Dashboard for the 0.1 s run:
[`benchmarks/charts/grafana/tight`](benchmarks/charts/grafana/tight).

### Shopping assistant

Offline eval, 2026-11-07, run locally, Claude Haiku, 200 questions:

| Metric | Value |
|---|---|
| Questions answered | 200 / 200 |
| Broken citations | 0 |
| Checkable facts correct | 88% |

Gemini Flash Lite was evaluated as an alternative. Haiku was kept.

## Deployment

![aws](diagrams/aws.png)

Terraform in [`deploy/terraform/gpu-box`](deploy/terraform/gpu-box):

- default VPC, no NAT gateway or load balancer
- AWS Deep Learning AMI (NVIDIA drivers preinstalled)
- models and the Qdrant snapshot pulled from S3 at boot
- access through SSM Session Manager, no SSH, no inbound ports
- instances self-terminate after 5 hours

One full benchmark session costs about $2. EKS across 3 AZs was the original plan. It was dropped for a single
box, as there is no real traffic to justify it.

### Scaling (estimates, not load tested)

- 10x (about 100 searches/s): stateless query replicas behind a load balancer. 8 to 10 T4s at about 12 reranked
  searches/s each, or fewer larger GPUs (A10G, L4) with request batching. Qdrant replicas.
- 100x: EKS with an autoscaling GPU node pool, Qdrant sharded and replicated across 3 AZs, a model server with
  dynamic batching (Triton), a distilled reranker, caching for frequent queries.

## Tests and CI

- [`ci`](https://github.com/kumar306/discovery-engine/actions/workflows/ci.yml), on every push to `main` and every
  PR: ruff, mypy `--strict`, about 2,100 unit tests, then integration and crash tests against the Compose stack
  (Postgres, Redpanda, Qdrant, S3 through Moto).
- Unit test line coverage is written to the CI job summary (89% on 2026-12-08). The job fails below 85%.
- Crash tests kill the embed worker before every call it makes, redeliver the message, and assert that the end
  state matches a clean run and that no partially indexed product was ever visible to search.
- [`quality`](https://github.com/kumar306/discovery-engine/actions/workflows/quality.yml): builds a small ESCI
  index and fails if retrieval quality drops more than 2% below the stored baseline. Runs when retrieval or eval
  code changes.

## Running locally

```bash
uv sync                  # dependencies
uv run pytest            # unit tests, no Docker
make up                  # Redpanda, Qdrant, Postgres, S3 (Moto) in Docker
make test-integration    # against the running stack
make data                # small ESCI sample into ./data
```

Relevance service details: [`services/relevance/README.md`](services/relevance/README.md).

## Layout

```
services/      ingest, embed, query, relevance, rag
libs/          schemas, embedding, timeouts and retries, metrics
eval/          datasets, metrics, benchmark scripts
deploy/        docker, compose, terraform, migrations
benchmarks/    results and charts
diagrams/      draw.io sources
```

## Next

- Merge the LightGBM click ranker (`feat/click-loop-ranker`) once real click data exists.
- Replace MiniLM with DeBERTa for RAG chunk reranking (nDCG@10 0.562 vs 0.513 on RAG chunks).
- Alerts, chaos testing, multi-AZ.
