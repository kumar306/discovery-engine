"""One answer from the question to the last event: the orchestrator of the rag service.

`AnswerFlow.run` asks `query` for chunks, builds the context and the prompt, streams the model's
answer through the citation parser, and yields the events of the answer in their fixed order:
`meta`, then `token` and `citation`, then `done`. It joins the pieces built before it and adds
the decisions about time and failure. Nothing here knows about http: the web layer turns the
events into bytes and decides the status code.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator

from libs.observability.metrics import RagMetrics
from services.rag.context import build_context, build_prompt
from services.rag.events import (
    AnswerEvent,
    CitationEvent,
    DoneEvent,
    FinishCode,
    MetaEvent,
    MetaProduct,
    TokenEvent,
)
from services.rag.llm import LlmClient, LlmRefused, LlmUnavailable
from services.rag.parser import CitationParser, ParsedText
from services.rag.query_client import QueryClient, QueryUnavailable
from services.rag.settings import RagSettings

log = logging.getLogger("rag.flow")


class AnswerFlow:
    def __init__(
        self, query: QueryClient, llm: LlmClient, settings: RagSettings, metrics: RagMetrics
    ) -> None:
        self._query = query
        self._llm = llm
        self._settings = settings
        self._metrics = metrics

    async def run(self, question: str, request_id: str) -> AsyncGenerator[AnswerEvent, None]:
        """Yield the events of one answer.

        Raises QueryUnavailable before it yields anything when query is down or too late, so the
        web layer can still answer 503. Once the first event (`meta`) is out, the stream always
        ends with `done`, whatever happens to the model: that is the only way it ends, except for
        a client that left (cancelled) or a bug (the exception goes up, it is not hidden).
        The reader must read to the end; closing the generator early counts as a client that left.
        """
        settings = self._settings
        parser: CitationParser | None = None
        stream: AsyncGenerator[str, None] | None = None
        try:
            # 1. ask query. down or late: nothing has been yielded yet
            try:
                async with asyncio.timeout(settings.query_timeout_s):
                    fetched = await self._query.chunks(question, request_id)
            except (QueryUnavailable, TimeoutError) as error:
                self._metrics.query_errors.inc()
                log.warning(
                    "query did not answer", extra={"fields": {"error_type": type(error).__name__}}
                )
                raise QueryUnavailable("query was down or too late") from error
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
                yield DoneEvent(
                    degraded=fetched.degraded, invalid_citations=0, cited=(), finish="no_results"
                )
                return

            # 4. call the model and read its answer piece by piece through the parser
            prompt = build_prompt(context, question)
            parser = CitationParser(prompt.chunk_count)
            stream = self._llm.stream(prompt)
            loop = asyncio.get_running_loop()
            answer_deadline = loop.time() + settings.answer_timeout_s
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
                    received_first_piece = True
                    items = parser.feed(piece)
                for item in items:
                    if isinstance(item, ParsedText):
                        yield TokenEvent(text=item.text)
                    else:
                        chunk = context.kept[item.n - 1].chunk
                        cited.add(item.n)
                        yield CitationEvent(
                            n=item.n,
                            doc_id=chunk.doc_id,
                            chunk_idx=chunk.chunk_idx,
                            point_id=chunk.point_id,
                            at=item.at,
                        )

            # 5. the end, always sent
            yield DoneEvent(
                degraded=fetched.degraded,
                invalid_citations=parser.invalid_citations,
                cited=tuple(sorted(cited)),
                finish=finish,
            )
        except (asyncio.CancelledError, GeneratorExit):
            self._metrics.cancelled.inc()
            raise
        finally:
            # runs on every way out: the end, a client that left, a bug
            if parser is not None:
                self._metrics.invalid_citations.inc(parser.invalid_citations)
            if stream is not None:
                # makes the real client close its connection: no paying for words nobody reads
                await stream.aclose()
