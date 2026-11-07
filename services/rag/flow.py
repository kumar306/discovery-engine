"""One answer from the question to the last event: the orchestrator of the rag service.

`AnswerFlow.run` asks `query` for chunks, builds the context and the prompt, streams the model's
answer through the citation parser, and yields the events of the answer in their fixed order:
`meta`, then `token` and `citation`, then `done`. It joins the pieces built before it and adds
the decisions about time and failure. Nothing here knows about http: the web layer turns the
events into bytes and decides the status code.

Every answer, however it ends, also leaves one audit record, handed to the audit writer from the
`finally` of `run`. The flow remembers what it saw at each step for that; the record never changes
what the client gets.
"""

import asyncio
import hashlib
import logging
from collections.abc import AsyncGenerator
from datetime import UTC, datetime

from libs.observability.metrics import RagMetrics
from services.rag.audit import (
    AuditCitation,
    AuditDropped,
    AuditFetchedChunk,
    AuditKept,
    AuditOutcome,
    AuditRecord,
    AuditSink,
    AuditTimings,
)
from services.rag.context import Context, build_context, build_prompt
from services.rag.events import (
    AnswerEvent,
    CitationEvent,
    DoneEvent,
    FinishCode,
    MetaEvent,
    MetaProduct,
    TokenEvent,
)
from services.rag.llm import LlmClient, LlmRefused, LlmUnavailable, Prompt
from services.rag.parser import CitationParser, ParsedText
from services.rag.query_client import ChunksResult, QueryClient, QueryUnavailable
from services.rag.settings import RagSettings

log = logging.getLogger("rag.flow")

# the settings that shape an answer, copied into every audit record so the answer can be replayed.
# a list of names on purpose: a setting added later (a key, an address) is not copied until
# someone decides that it is safe and useful, a test fails until that is decided
AUDITED_SETTINGS = {
    "chunks_in_prompt",
    "max_chunks_per_product",
    "token_budget",
    "title_max_chars",
    "brand_max_chars",
    "color_max_chars",
    "chunks_per_retriever",
    "query_timeout_s",
    "query_http_timeout_s",
    "llm_first_token_timeout_s",
    "llm_first_piece_s",
    "llm_piece_gap_s",
    "llm_max_output_tokens",
    "answer_timeout_s",
}


class AnswerFlow:
    def __init__(
        self,
        query: QueryClient,
        llm: LlmClient,
        settings: RagSettings,
        metrics: RagMetrics,
        audit: AuditSink,
    ) -> None:
        self._query = query
        self._llm = llm
        self._settings = settings
        self._metrics = metrics
        self._audit = audit

    async def run(self, question: str, request_id: str) -> AsyncGenerator[AnswerEvent, None]:
        """Yield the events of one answer.

        Raises QueryUnavailable before it yields anything when query is down or too late, so the
        web layer can still answer 503. Once the first event (`meta`) is out, the stream always
        ends with `done`, whatever happens to the model: that is the only way it ends, except for
        a client that left (cancelled) or a bug (the exception goes up, it is not hidden).
        The reader must read to the end; closing the generator early counts as a client that left.
        """
        settings = self._settings
        loop = asyncio.get_running_loop()
        parser: CitationParser | None = None
        stream: AsyncGenerator[str, None] | None = None
        # what the audit record is made from, filled in as the answer goes. the empty values are
        # what the record shows for a step that never ran
        started_at = datetime.now(UTC)
        started = loop.time()
        fetched = ChunksResult(chunks=())
        context = Context(kept=(), products=(), dropped=(), tokens_estimated=0)
        prompt: Prompt | None = None
        response_pieces: list[str] = []
        audited_citations: list[AuditCitation] = []
        query_s: float | None = None
        first_piece_s: float | None = None
        # None until an end is reached, so a bug (an exception nobody planned) is the only way
        # to arrive in the finally with it still empty
        outcome: AuditOutcome | None = None
        try:
            # 1. ask query. down or late: nothing has been yielded yet
            query_started = loop.time()
            try:
                async with asyncio.timeout(settings.query_timeout_s):
                    fetched = await self._query.chunks(question, request_id)
            except (QueryUnavailable, TimeoutError) as error:
                query_s = loop.time() - query_started
                outcome = "query_unavailable"
                self._metrics.query_errors.inc()
                log.warning(
                    "query did not answer", extra={"fields": {"error_type": type(error).__name__}}
                )
                raise QueryUnavailable("query was down or too late") from error
            query_s = loop.time() - query_started
            for part in fetched.degraded:
                self._metrics.degraded.labels(part=part).inc()

            # 2. choose, clean, fit and number the chunks, then show the products
            context = build_context(fetched.chunks, question, settings)
            yield MetaEvent(
                request_id=request_id,
                products=tuple(
                    MetaProduct(
                        doc_id=product.doc_id,
                        title=product.title,
                        brand=product.brand,
                        color=product.color,
                        ns=product.numbers,
                    )
                    for product in context.products
                ),
                degraded=fetched.degraded,
            )

            # 3. nothing to answer from: no model call, no cost, no invention
            if not context.kept:
                self._metrics.no_results.inc()
                outcome = "no_results"
                yield DoneEvent(
                    degraded=fetched.degraded, invalid_citations=0, cited=(), finish="no_results"
                )
                return

            # 4. call the model and read its answer piece by piece through the parser
            prompt = build_prompt(context, question)
            parser = CitationParser(prompt.chunk_count)
            stream = self._llm.stream(prompt)
            model_started = loop.time()
            answer_deadline = model_started + settings.answer_timeout_s
            received_first_piece = False
            cited: set[int] = set()
            finish: FinishCode = "stop"
            ended = False
            while not ended:
                seconds_left = answer_deadline - loop.time()
                if received_first_piece:
                    allowed = seconds_left
                else:
                    allowed = min(settings.llm_first_token_timeout_s, seconds_left)
                try:
                    async with asyncio.timeout(allowed):
                        piece = await anext(stream)
                except StopAsyncIteration:
                    # the model finished: what the parser still holds back is plain text after all
                    items = parser.finish()
                    ended = True
                except (LlmUnavailable, TimeoutError) as error:
                    # the held back characters are dropped, not sent: a half marker is not text
                    if isinstance(error, LlmRefused):
                        # the breaker did not call the model, so it is not a model error
                        self._metrics.llm_refused.inc()
                    elif received_first_piece:
                        self._metrics.llm_interrupted.inc()
                    else:
                        self._metrics.llm_errors.inc()
                    log.warning(
                        "the model did not finish",
                        extra={
                            "fields": {
                                "error_type": type(error).__name__,
                                "received_first_piece": received_first_piece,
                            }
                        },
                    )
                    finish = "llm_unavailable"
                    break
                else:
                    if not received_first_piece:
                        first_piece_s = loop.time() - model_started
                    received_first_piece = True
                    response_pieces.append(piece)
                    items = parser.feed(piece)
                for item in items:
                    if isinstance(item, ParsedText):
                        yield TokenEvent(text=item.text)
                    else:
                        chunk = context.kept[item.n - 1].chunk
                        cited.add(item.n)
                        audited_citations.append(AuditCitation(n=item.n, at=item.at))
                        yield CitationEvent(
                            n=item.n,
                            doc_id=chunk.doc_id,
                            chunk_idx=chunk.chunk_idx,
                            point_id=chunk.point_id,
                            at=item.at,
                        )

            # 5. the end, always sent
            outcome = finish
            yield DoneEvent(
                degraded=fetched.degraded,
                invalid_citations=parser.invalid_citations,
                cited=tuple(sorted(cited)),
                finish=finish,
            )
        except (asyncio.CancelledError, GeneratorExit):
            # a client that left wins over any end reached before: it may not have got the `done`
            outcome = "client_left"
            self._metrics.cancelled.inc()
            raise
        finally:
            # runs on every way out: the end, a client that left, a bug
            # 1. the audit record, first and with no await, so a second cancel cannot skip it. a
            #    record that cannot be made or handed over is counted and never touches the answer
            try:
                self._audit.submit(
                    AuditRecord(
                        request_id=request_id,
                        at=started_at,
                        question=question,
                        settings=settings.model_dump(mode="json", include=AUDITED_SETTINGS),
                        llm_model_id=self._llm.model_id,
                        fetched=tuple(
                            AuditFetchedChunk(
                                point_id=fetched_chunk.point_id,
                                doc_id=fetched_chunk.doc_id,
                                chunk_idx=fetched_chunk.chunk_idx,
                                text_sha256=hashlib.sha256(fetched_chunk.text.encode()).hexdigest(),
                                rank=rank,
                                rrf=fetched_chunk.rrf,
                                dense_rank=fetched_chunk.dense_rank,
                                sparse_rank=fetched_chunk.sparse_rank,
                                rerank_score=fetched_chunk.rerank_score,
                                rerank_rank=fetched_chunk.rerank_rank,
                            )
                            for rank, fetched_chunk in enumerate(fetched.chunks, start=1)
                        ),
                        degraded=fetched.degraded,
                        rerank_skipped=fetched.rerank_skipped,
                        kept=tuple(
                            AuditKept(
                                number=kept.number,
                                point_id=kept.chunk.point_id,
                                rank=kept.rank,
                                estimated_tokens=kept.estimated_tokens,
                            )
                            for kept in context.kept
                        ),
                        dropped=tuple(
                            AuditDropped(
                                point_id=drop.point_id,
                                reason=drop.reason,
                                rank=drop.rank,
                                estimated_tokens=drop.estimated_tokens,
                            )
                            for drop in context.dropped
                        ),
                        prompt=prompt.text if prompt is not None else None,
                        prompt_tokens_estimated=(
                            context.tokens_estimated if prompt is not None else None
                        ),
                        response="".join(response_pieces) if prompt is not None else None,
                        citations=tuple(audited_citations),
                        invalid_citations=parser.invalid_citations if parser is not None else 0,
                        outcome=outcome if outcome is not None else "internal_error",
                        timings=AuditTimings(
                            query_s=query_s,
                            first_piece_s=first_piece_s,
                            total_s=loop.time() - started,
                        ),
                    )
                )
            except Exception:
                self._metrics.audit_write_failures.labels(reason="build_error").inc()
                log.exception("the audit record could not be made")
            # 2. the counters and the model stream
            if parser is not None:
                self._metrics.invalid_citations.inc(parser.invalid_citations)
            if stream is not None:
                # makes the real client close its connection: no paying for words nobody reads
                await stream.aclose()
