.DEFAULT_GOAL := help
COMPOSE := docker compose -f deploy/compose/docker-compose.yml
UV := uv run

.PHONY: help setup up down topics init test test-integration test-crash test-spark lint typecheck eval bench chaos deploy data data-validation data-full load-mini load-full oracle build-index distractor-ladder avg-len-preview bakeoff gate baseline quality rag-eval rerank-study llm-probe llm-study

help:            ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-18s %s\n",$$1,$$2}'

setup:           ## install Python 3.12 deps (uv)
	uv sync --group ml --group dev

up:              ## start Redpanda, Qdrant, Redis, Postgres, PgBouncer, Moto (S3)
	$(COMPOSE) up -d --wait

down:            ## stop and delete local stack volumes
	$(COMPOSE) down -v

topics:          ## create the Kafka topics (doc.events with 24 partitions, and its dead letter topic)
	$(COMPOSE) exec -T redpanda sh -c 'rpk topic describe doc.events >/dev/null 2>&1 || rpk topic create doc.events -p 24 -r 1'
	$(COMPOSE) exec -T redpanda sh -c 'rpk topic describe doc.events.dlq >/dev/null 2>&1 || rpk topic create doc.events.dlq -p 24 -r 1'

init: up topics  ## one command from nothing to a usable dev stack, safe to repeat
	$(UV) python scripts/dev_init.py

lint:            ## ruff
	$(UV) ruff check . && $(UV) ruff format --check .

typecheck:       ## mypy --strict
	$(UV) mypy

test: lint typecheck  ## fast tests (unit + property + contract), no Docker
	$(UV) pytest

test-integration: ## tests that need the compose stack, run make up first, the slow crash tests are separate
	$(UV) pytest -m "integration and not crash" -o addopts=""

test-crash:      ## kill the worker at every call and in random histories, then check it recovers
	$(UV) pytest -m crash -o addopts=""

test-spark:      ## Spark tests inside Docker (Windows hosts lack winutils)
	docker build -f deploy/compose/spark-test.Dockerfile -t sp-spark-test . && docker run --rm sp-spark-test

data:            ## build the small ESCI set in ./data (never committed), reads only the test files, in pieces
	$(UV) python scripts/download_data.py --size mini

data-validation: ## build the validation set (500 queries, 100000 products: the judged ones and the distractors of the ladder) from the train files, about 15 minutes
	$(UV) python scripts/download_data.py --size validation --queries 500 --products 100000

data-full:       ## build the 100 thousand product selection from all files, run at will
	$(UV) python scripts/download_data.py --size full

load-mini:       ## send the mini set through the running ingest api and wait until every product is indexed
	$(UV) python scripts/load_data.py --size mini

load-full:       ## the same for the 100 thousand product set, run at will
	$(UV) python scripts/load_data.py --size full

oracle:          ## compare our sparse search with a reference bm25 on the real index, needs make load-mini
	$(UV) pytest -m eval tests/eval/test_bm25_oracle.py -o addopts="" -s

build-index:     ## fill a Qdrant collection straight from a dataset (no Kafka, Postgres or S3), see eval/index_builder.py
	$(UV) python -m eval.index_builder

distractor-ladder: ## nDCG of the 500 validation queries as distractors double until two flat steps, needs EPSILON=0.01 and the dev stack, takes hours
	@test -n "$(EPSILON)" || { echo "EPSILON is required, for example: make distractor-ladder EPSILON=0.01 (the band and its reason are in docs/DECISIONS.md)"; exit 1; }
	$(UV) python -m eval.distractor_ladder --epsilon $(EPSILON)

DISTRACTORS ?= 4000

avg-len-preview: ## does the BM25 length constant change the ranking: the oracle ranks the validation queries with 64, the true mean, 256 and 512 (BM25 alone, offline, minutes), size: make avg-len-preview DISTRACTORS=500
	$(UV) python -m eval.avg_len_preview --distractors $(DISTRACTORS)

BAKEOFF_DISTRACTORS ?= 500

bakeoff:         ## which dense model: bge-small, arctic-embed-s and bge-base, each plain and with the query prefix, on the validation queries (hours, needs the dev stack and the model downloads, keep the machine idle), size: make bakeoff BAKEOFF_DISTRACTORS=500
	$(UV) python -m eval.bakeoff --distractors $(BAKEOFF_DISTRACTORS)

gate:            ## run the ladder, then fail if a rung lost more than 2 percent against benchmarks/baseline/ladder-mini.json
	$(UV) python -m eval.ladder && $(UV) python -m eval.gate check

quality:         ## CI in one command: build or reuse the index of the mini set, run the ladder, run the gate (needs Qdrant on 6333)
	$(UV) python -m eval.quality_job

baseline:        ## write a PROPOSED baseline from the newest ladder result, read it and commit it on purpose
	$(UV) python -m eval.gate propose

RAG_EVAL_QUESTIONS ?= 200
RAG_EVAL_JUDGE ?= none

rag-eval:        ## ask the running rag service validation questions, then check its recorded answers (tier 1 on all, a judge on a sample), writes benchmarks/results/rag-eval, needs the rag service on port 8020, size: make rag-eval RAG_EVAL_QUESTIONS=200 RAG_EVAL_JUDGE=none
	$(UV) python -m eval.rag_eval --questions $(RAG_EVAL_QUESTIONS) --judge $(RAG_EVAL_JUDGE)

rerank-study:    ## fetch size and reranker study (quality half) on the validation queries, writes benchmarks/results/m3-s-c-fetch-and-rerank, hours, needs the dev stack and four model downloads, the confidence is chosen by the owner: make rerank-study RERANK_CONFIDENCE=0.99
	$(UV) python -m eval.rerank_study --confidence $(RERANK_CONFIDENCE)

llm-probe:       ## send one tiny prompt to every model of data/llm-study/models.json to see that the keys, ids and request shapes work, costs a fraction of a cent
	$(UV) python -m eval.llm_study --probe

llm-study:       ## answer model study (S-A) on the frozen prompts of one rag-eval run, spends real money up to the cap, the confidence, the price of a doubling and the cap are the owner's: make llm-study LLM_PREFIX=rageval-20261108-101500- LLM_CONFIDENCE=0.99 LLM_PER_DOUBLING=0.05 LLM_MAX_SPEND=10
	$(UV) python -m eval.llm_study --request-prefix $(LLM_PREFIX) --confidence $(LLM_CONFIDENCE) --per-doubling $(LLM_PER_DOUBLING) --max-spend $(LLM_MAX_SPEND)

eval:            ## retrieval ladder on the loaded mini set, writes benchmarks/results/g6-ladder-mini
	$(UV) python -m eval.ladder

bench:           ## load-test scenarios, writes benchmarks/results/
	$(UV) python -m loadtest.run --all

chaos:           ## fault-injection suite through Toxiproxy
	$(COMPOSE) --profile chaos up -d --wait && $(UV) pytest -m failure -o addopts=""

deploy:          ## terraform apply + post-deploy smoke test
	cd deploy/terraform && terraform apply && cd ../.. && $(UV) python scripts/smoke_test.py
