from pydantic import PositiveFloat, PositiveInt
from pydantic_settings import SettingsConfigDict

from libs.embedding.settings import IndexSettings
from libs.settings import HealthSettings


# these values are only fallbacks for when an environment variable is not present in the pod
# on the cluster every one of them is injected from a config map and wins over what is written here
# the numbers about depth, fusion and timeouts are starting guesses, quality is tuned on ESCI-mini
# in the evaluation ladder and what they cost in latency is measured only on the aws deployment
class QuerySettings(IndexSettings, HealthSettings):
    model_config = SettingsConfigDict(env_prefix="QUERY_", env_file=None)

    # http, the host is only widened to all interfaces inside a container
    host: str = "127.0.0.1"
    port: PositiveInt = 8010
    max_body_bytes: PositiveInt = 16 * 1024
    # seconds a client is told to wait before retrying after a 503
    retry_after_s: PositiveInt = 1
    # the outermost limit: requests being served at once, a full house answers 503 at once
    max_inflight_requests: PositiveInt = 32
    admission_wait_s: PositiveFloat = 0.05

    # how many products each retriever returns in the search flow, and how many chunks in the
    # chunk flow when the request does not say
    candidates_per_retriever: PositiveInt = 100
    chunks_per_retriever: PositiveInt = 20
    # the constant of reciprocal rank fusion, 60 is the value of the original paper
    rrf_k: PositiveInt = 60
    # a retriever is encode plus search, this long for both together, then it is left out
    retriever_timeout_s: PositiveFloat = 2.0
    # the dense model call alone, it cannot be interrupted, only waited for
    encode_timeout_s: PositiveFloat = 2.0
    # threads that run the dense model for queries at the same time, each uses embed_threads cpu
    # threads inside, so workers times embed_threads is what one process asks of the cores
    # a guess until the aws benchmark, the worker that indexes keeps one
    encode_workers: PositiveInt = 2
    # the cross encoder that reorders chunks, a fastembed model name, None means no reranker. the
    # study of the fetch size and the rerankers (S-C) chose MiniLM L6: the smallest of the four and
    # the gain of the L12 is no bigger
    rerank_model: str | None = "Xenova/ms-marco-MiniLM-L-6-v2"
    # cpu threads inside one cross encoder call; workers times this is what the reranker asks
    # of the cores. a guess until the aws benchmark
    rerank_threads: PositiveInt = 2
    # pairs per model call. also the longest a job that ran out of time keeps its worker thread, one
    # batch. a guess until the aws benchmark
    rerank_batch: PositiveInt = 32
    # threads of the rerank pool, apart from the encoder's. each runs one cross encoder call using
    # rerank_threads cpu threads, so workers times that is what the reranker asks of the cores, and
    # it must fit the cores given to rerank: the query encoder asks for its own share too
    # (encode_workers times embed_threads), so the pod needs about both together
    # a guess until the aws load test (study S-E)
    rerank_workers: PositiveInt = 2
    # the whole rerank, queue wait included, then the answer falls back to the fusion order. the
    # target of the degradation table, not measured, so a real model on a small cpu may miss it
    # and fall back every time, the metric by reason shows that. a guess until the aws benchmark
    rerank_timeout_s: PositiveFloat = 0.15
    # requests inside the rerank pool at once, running or queued, a full pool refuses at once.
    # equal to rerank_workers there is no queue: a third request is refused now instead of
    # failing at the time limit. a queued job spends its own time budget waiting, so places beyond
    # the workers only help when a job is much shorter than half the timeout
    # a guess until the aws load test (study S-E)
    max_inflight_rerank: PositiveInt = 2
    # loading the model and the first call may take this long, then the service starts without
    # a reranker. a guess, the baked model files load from local disk
    rerank_start_timeout_s: PositiveFloat = 120.0
    # the relevance service (DeBERTa on the gpu), product search only; None means off and search
    # keeps the fusion order. search sends its first relevance_candidates fused products. the chunk
    # flow never uses it: it judges a whole product, not which chunk answers a question
    relevance_url: str | None = None
    # the whole call, queue wait included, then the fusion order stays. set from the aws load
    # test (2026-12-08, one T4, fp16, top 30): 0.4 s covers one job running and three waiting,
    # so up to 4 users every search is reranked (p95 348 ms); with 0.1 s and 2 jobs only 22%
    # were. past about 12 searches a second the gpu is full and the extra searches answer in
    # fusion order instead of queueing
    relevance_timeout_s: PositiveFloat = 0.4
    # products of the fusion order sent to be scored. the cost is about 2.5 ms per product on a
    # T4 in fp16; measured: 30 gives p95 147 ms at about 7 searches a second (nDCG@10 0.756 on the
    # selection queries, 0.777 at 200, 0.697 with no relevance stage). the retrievers must return
    # enough for it (candidates_per_retriever)
    relevance_candidates: PositiveInt = 30
    # characters of the best chunk shown as the snippet of a result
    snippet_chars: PositiveInt = 300
