from pathlib import Path

from pydantic import Field, PositiveFloat, PositiveInt
from pydantic_settings import SettingsConfigDict

from libs.settings import HealthSettings


# these values are only fallbacks for when an environment variable is not present in the pod
# every number about the prompt is a starting guess, what the answers look like at each value is
# measured later by studies, and what they cost in latency only on the aws deployment
class RagSettings(HealthSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=None)

    # how many chunks, at most, go into the prompt. the owner's range is 6 to 8. a guess
    chunks_in_prompt: PositiveInt = 6
    # at most this many chunks of one product in the prompt, None means no limit. off because
    # nothing says a limit helps. a guess
    max_chunks_per_product: PositiveInt | None = None
    # the whole prompt, in estimated tokens (see estimate_tokens). a guess until the studies
    token_budget: PositiveInt = 1500
    # the question limit leaves room for this many chunks of the largest possible size, so even
    # the longest question still lets one chunk into the prompt. the owner's value, a guess
    min_chunks_in_prompt: PositiveInt = 1
    # the service refuses to start unless a question of at least this many characters fits. a guess
    min_question_chars: PositiveInt = 20
    # the most words a chunk can hold, the indexing limit of 496 embedding model tokens, a word
    # being at least one token. it sets the largest chunk the question limit must leave room for
    chunk_max_words: PositiveInt = 496
    # longest title, brand and color shown to the model, a chunk with a longer one is left out
    # whole, never cut. guesses, not taken from the corpus
    title_max_chars: PositiveInt = 300
    brand_max_chars: PositiveInt = 100
    color_max_chars: PositiveInt = 60

    # the time allowed for query to answer, in seconds. it has to be more than query's own limit
    # for a retriever (2.0) plus its rerank limit, with some margin. a guess until the aws load test
    query_timeout_s: PositiveFloat = 3.0
    # how long the model may take to send its first piece. after it the products are already
    # shown, so the answer ends with llm_unavailable. a guess
    llm_first_token_timeout_s: PositiveFloat = 5.0
    # how long the whole answer may take from the moment the model is called. a guess
    answer_timeout_s: PositiveFloat = 30.0

    # http, the host is only widened to all interfaces inside a container
    host: str = "127.0.0.1"
    port: PositiveInt = 8020
    # seconds a client is told to wait before retrying after a 503
    retry_after_s: PositiveInt = 1
    # the biggest request body accepted, judged by the declared content length before the body is
    # read. the same limit as query. a guess
    max_body_bytes: PositiveInt = 16 * 1024
    # answers being written at once, each holds one place for as long as its stream is open. a
    # full house answers 503 at once. a guess until the aws load test
    max_inflight_requests: PositiveInt = 20
    admission_wait_s: PositiveFloat = 0.05

    # query, the search service: its base address and the chunks asked of each retriever. query
    # fuses the two lists, so up to twice this many go to the cross encoder. the owner's range is
    # 30 to 50, the top of what query accepts is 100. a guess until the study of the fetch size
    query_url: str = "http://127.0.0.1:8010"
    chunks_per_retriever: int = Field(default=30, ge=1, le=100)
    # the whole http call to query, inside the circuit breaker. it must be shorter than
    # query_timeout_s above, so the breaker sees its own timeout before the flow cancels the call
    # from outside (a cancel is no failure for the breaker). the client checks it when it is
    # built. a guess until the aws load test
    query_http_timeout_s: PositiveFloat = 2.5
    # failures in a row that open the breaker on query, and seconds it stays open. guesses
    query_breaker_failures: PositiveInt = 5
    query_breaker_open_s: PositiveFloat = 10.0

    # the model, inside its circuit breaker. the wait for the first piece, which must be under
    # llm_first_token_timeout_s above (the model client checks it when it is built, for the same
    # reason as query_http_timeout_s), and the longest wait between two later pieces. guesses
    llm_first_piece_s: PositiveFloat = 4.5
    llm_piece_gap_s: PositiveFloat = 10.0
    # failures in a row that open the breaker on the model, and seconds it stays open. guesses
    llm_breaker_failures: PositiveInt = 5
    llm_breaker_open_s: PositiveFloat = 10.0

    # the audit record, one json line per request. the folder is under data/, which is never
    # committed. the queue holds records waiting for the disk, a record is about tens of KB, so
    # the default is some tens of MB at most. the retention is a guess until a study needs longer
    audit_dir: Path = Path("data/audit/rag")
    audit_queue_size: PositiveInt = 1000
    audit_retention_days: PositiveInt = 14
    # how long a stop waits for the queue to empty before the rest is given up
    audit_close_wait_s: PositiveFloat = 5.0
