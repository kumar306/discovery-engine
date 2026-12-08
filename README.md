# search-platform

Product search and a small shopping assistant on the Amazon ESCI dataset. It covers ingestion, hybrid
retrieval (dense + BM25), a fine-tuned DeBERTa ranker on a GPU, RAG with citations, and a Terraform
deployment on AWS.

Stack: Python, FastAPI, Qdrant, Redpanda (Kafka), Postgres, S3, PyTorch / ONNX Runtime, DuckDB + Arrow, Docker,
Terraform, k6.

![architecture](diagrams/architecture.png)

## How it works

**Write path.** Products come in through the ingest API. The body goes to S3, and the metadata and an outbox row
go to Postgres in the same transaction. A relay pushes the outbox to Redpanda, and the embed worker picks it up.
It chunks the product, embeds it (BGE-small for dense, BM25 for sparse) and writes it to Qdrant.

**Search.** The query service pulls 300 results from the dense index and 300 from BM25, merges them with
reciprocal rank fusion, and keeps the top 200. The top 30 then go to the relevance service, a DeBERTa-v3 cross
encoder fine-tuned on ESCI's labels, which runs on the GPU and puts them in a better order. If the GPU is slow
or down, search skips that step and returns the fused order, so a search never fails because of the model.

**Shopping assistant.** The rag service gets chunks from the query service, reranks them with a small MiniLM
model, and sends the best ones to Claude Haiku. Every citation in the answer is checked in code, and citations
to chunks the model never saw are dropped.

## Results

Quality is nDCG@10 against ESCI's human labels (Exact / Substitute / Complement / Irrelevant). The raw numbers are
in [`benchmarks/results/`](benchmarks/results/).

### Search quality

On 350 queries the models never trained on:

| What runs | nDCG@10 |
|---|---|
| Retrieval only (dense + BM25) | 0.697 |
| + DeBERTa on the top 30 **(deployed)** | **0.756** |
| + DeBERTa on the top 50 | 0.761 |
| + DeBERTa on the top 100 | 0.772 |
| + DeBERTa on all 200 | 0.777 |

![search quality](benchmarks/charts/quality-vs-k.png)

Reranking deeper helps a little more, but the GPU cost grows fast (see below), so I went with 30.

I also fine-tuned the retriever (BGE-small) on ESCI. It now gets more of the exact-match products into the top
200: 87.6% instead of 84.5%.

For a final check, I kept 1,000 queries aside the whole time and ran the finished system on them once at the end.
The fine-tuned retriever took nDCG@10 from 0.755 to 0.768 there.

### Latency on AWS

Everything runs on one g4dn.xlarge (4 vCPUs, one T4 GPU). k6 sends the load from a second machine.

| Setup | 1 user: p50 / p95 | 1 user: req/s | 4 users: p95 | 4 users: req/s |
|---|---|---|---|---|
| Retrieval only | 55 / 73 ms | 17.5 | 241 ms | 22 |
| **DeBERTa top 30** | **136 / 147 ms** | **7.2** | 353 ms | 12 |
| DeBERTa top 50 | 186 / 196 ms | 5.3 | 531 ms | 7.6 |
| DeBERTa top 100 | 320 / 330 ms | 3.2 | 1,068 ms | 3.9 |

![load test](benchmarks/charts/load-test.png)

A few takeaways:

- The GPU is the bottleneck. Switching from ONNX fp32 to PyTorch fp16 made the model about 3x faster. Past that,
  it's raw GPU compute: one T4 scores about 12 searches a second.
- Retrieval alone maxes out around 22 req/s on 4 CPUs.

### Tuning the GPU limit

Search only waits so long for the GPU, and the relevance service only takes so many jobs at once. If either
limit is hit, the search skips reranking and returns the retrieval order. I first set them tight (0.1 s, 2 jobs)
to keep latency flat, then load tested that with Prometheus and Grafana running on the box:

| Users | 0.1 s, 2 jobs | 0.4 s, 4 jobs **(deployed)** |
|---|---|---|
| 1 | p95 144 ms, 7.4/s, 100% reranked | p95 145 ms, 7.4/s, 100% reranked |
| 4 | p95 341 ms, 17/s, 22% reranked | p95 348 ms, 12.1/s, **100% reranked** |
| 8 | p95 575 ms, 18.8/s, 22% reranked | p95 641 ms, 17.8/s, 67% reranked |
| 16 | p95 1,382 ms, 17.3/s, 25% reranked | p95 1,380 ms, 16.5/s, 71% reranked |

The tight setting skipped the GPU for most searches once there was any load, and it didn't even buy lower
latency, because by then the CPU was the limit. With 0.4 s and 4 jobs (one running, three waiting), every search
gets reranked up to about 12 searches/s. Past that the GPU is full, and the extra searches fall back instead of
piling up. No errors at any level in either run.

![grafana](benchmarks/charts/grafana/tuned/dashboard.png)

That's the Grafana dashboard from the 0.4 s run. The dashed lines mark the jump to 1, 4, 8 and 16 users. The
tight run's dashboard is in [`benchmarks/charts/grafana/tight`](benchmarks/charts/grafana/tight).

### Shopping assistant

On 200 questions with Claude Haiku, all 200 got answers with zero broken citations, and 88% of the facts I could
check against the product data were right. I also compared Haiku with Gemini Flash Lite, and Haiku stayed.

## Deployment

![aws](diagrams/aws.png)

The Terraform in [`deploy/terraform/gpu-box`](deploy/terraform/gpu-box) keeps it cheap:

- the default VPC, so there's no NAT gateway or load balancer to pay for;
- the AWS Deep Learning AMI, so the GPU drivers are already there;
- the models and the Qdrant snapshot in S3;
- SSM for access, so no SSH and no open ports.

Each box shuts itself down after 5 hours, so I can't forget one running. A full benchmark session cost about $2.

I originally planned EKS across 3 AZs, but for a project with no real traffic that's paying for nothing. So it's
one box, and the scaling plan is below.

### Scaling it up

- **10x (about 100 searches/s):** the query service is stateless, so run more copies behind a load balancer. One
  T4 handles about 12 searches/s with reranking, so you'd need about 8 to 10 of them, or fewer bigger GPUs (A10G,
  L4) that batch requests together. Add Qdrant replicas.
- **100x:** EKS with an autoscaling GPU node pool, Qdrant sharded and replicated across 3 AZs, a model server with
  dynamic batching (e.g. Triton), a smaller distilled model, and a cache for popular queries.

## Run it locally

```bash
uv sync                  # install dependencies
uv run pytest            # about 2,100 unit tests, no Docker needed
make up                  # start Redpanda, Qdrant, Postgres and the rest in Docker
make test-integration    # tests against the real containers
make data                # build a small ESCI dataset in ./data
```

The relevance service has its own README: [`services/relevance/README.md`](services/relevance/README.md).

## Repo layout

```
services/      ingest, embed, query, relevance, rag
libs/          shared code: schemas, embedding, timeouts and retries, metrics
eval/          datasets, metrics, benchmark scripts
deploy/        docker, compose, terraform, migrations
benchmarks/    results and charts
diagrams/      draw.io files
```

## What's next

- **Learning from clicks:** a LightGBM ranker trained on clicks, with DuckDB + Arrow for the click log, is on the
  `feat/click-loop-ranker` branch. I'll merge it once there are real clicks to train on.
- **DeBERTa for the assistant:** it also beat MiniLM on the RAG chunks (0.562 vs 0.513), so that's an easy next
  swap.
- Dashboards, alerts, chaos tests and multi-AZ.
