# relevance service

The relevance model on the GPU: DeBERTa-v3-base fine-tuned on the ESCI human labels (four classes: Exact,
Substitute, Complement, Irrelevant). One query and its candidate products in, one score per product out:
`P(Exact) + 0.1 P(Substitute) + 0.01 P(Complement)`, the expected gain the model was evaluated on.

## Why a separate service

The query service runs on CPUs and must stay up if the model is slow or gone. The model needs a GPU (on a
CPU it scores a few pairs per second; search sends 200 per query). So the GPU sits behind one small HTTP
service that product search calls, and search falls back to its fusion order when it fails. In a larger
setup the GPU pool scales on its own, apart from the CPU services.

Product search only. The model judges a query against a whole product record, so it cannot tell which
chunk of a product answers a question (two chunks of one product would tie). The chunk flow that rag
calls keeps its cross encoder on the chunk text; product relevance in rag is a separate, later design.

## Flow of one request

```
POST /v1/score {"query": "...", "product_ids": ["B0...", ...]}      (at most RELEVANCE_MAX_PRODUCTS)
  bulkhead (RELEVANCE_MAX_INFLIGHT, no waiting)   full  -> 503 overloaded
  one model thread, deadline RELEVANCE_TIMEOUT_S  late  -> 503 timeout
    per product: the training input (libs/relevance/text.py), 128 tokens:
      [CLS] query [SEP] title | brand: B | colour: C | bullets | description [SEP]
    batches of similar length -> onnx (CUDA) -> softmax -> expected gain
  -> {"scores": [0.93, null, ...]}     null: a product with no fields in the store
```

The caller, `services/query` `/v1/search`, sends the first `QUERY_RELEVANCE_CANDIDATES` (30) fused
products and orders them best first, the unscored ones after, the rest of the fusion order after.

Contracts: a query longer than 93 tokens (training always left at least 32 tokens for the product) is
refused with 422, never cut; the caller validates every answer (one finite number or null per product)
and treats anything else as a failure.
## Parity with training

Serving must see exactly what training saw. Checked before deployment (2026-12-07): the ONNX export
against PyTorch, and this service's whole input path (`libs/relevance/text.py`, the `tokenizers`
library, onnx) against the training pipeline's saved scores on 600 dev pairs: largest score
difference below 1e-5. A change to `text.py` changes what the model sees, so it is a model change.

## Configuration (`RELEVANCE_*`)

| Setting | Default | Note |
|---|---|---|
| `MODEL_DIR` | `models/deberta-v3-base-esci` | `model.onnx` + `tokenizer.json` (exported from the training checkpoint) |
| `PRODUCTS_PATH` | `data/relevance/products.parquet` | ESCI product fields, licensed data, never in the repo or an image |
| `DEVICE` | `cuda` | `cpu` for a laptop (correct, slow); asking for `cuda` without a GPU stops the process |
| `BATCH_SIZE`, `MAX_INFLIGHT`, `TIMEOUT_S` | 64, 2, 1.0 | max in flight from the AWS benchmark (one running, one waiting) |
| `RUNTIME` | `onnx` | `torch_fp16` on the GPU box: 3x faster on a T4, same top 10 |
| `MAX_BODY_BYTES` | 65536 | a larger body is refused (413) before it is read |

## Failure modes

| Failure | What the service does | What the caller does |
|---|---|---|
| model or product file missing, GPU missing | the process stops at start-up | falls back to fusion order until restarted |
| still loading | `/readyz` 503, `/v1/score` 503 | fusion order |
| queue full (jobs in flight, running or queued) | 503 at once | fusion order, `query_relevance_fallback_total{reason="overloaded"}` |
| slow call | 503 at the deadline; a job already running finishes and keeps its place until then | fusion order, reason `timeout` |
| query too long | 422 | fusion order, reason `error` |
| malformed answer | (n/a) | fusion order, reason `error` |
| unknown product id | `null` for that product | the product follows the scored ones |

Metrics: `relevance_score_seconds`, `relevance_products_per_request`, `relevance_unknown_products_total`,
`relevance_refused_total{reason}`, `relevance_jobs_in_flight`.

## Run

```bash
RELEVANCE_DEVICE=cpu RELEVANCE_MODEL_DIR=... RELEVANCE_PRODUCTS_PATH=... uv run python -m services.relevance.main
QUERY_RELEVANCE_URL=http://127.0.0.1:8020 uv run python -m services.query.main
```

On the GPU box: `deploy/compose/box.yml` (built by `deploy/box/bootstrap.sh`).
