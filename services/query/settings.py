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
    # the cross encoder that reorders chunks, a fastembed model name, None means no reranker
    rerank_model: str | None = None
    # cpu threads inside one cross encoder call; workers times this is what the reranker asks
    # of the cores. a guess until the aws benchmark
    rerank_threads: PositiveInt = 2
    # pairs per model call. also the longest a job that ran out of time keeps its worker thread, one
    # batch. a guess until the aws benchmark
    rerank_batch: PositiveInt = 32
    # characters of the best chunk shown as the snippet of a result
    snippet_chars: PositiveInt = 300
