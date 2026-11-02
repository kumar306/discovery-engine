"""Flow C: raw chunks for the shopping assistant. Several chunks of one product are allowed.

Two retrievers run at the same time, each "encode the query, then search Qdrant" with its own
timeout, and neither groups: a ranking here is a list of chunks. The two chunk rankings are fused
with reciprocal rank fusion, keyed by the chunk, so two chunks of one product stay two separate
results. An optional list of product ids restricts the search to products already shown. This flow
shares no handler code with Flow S, only the primitives. With rerank asked for, the fused chunks
are reordered by a cross encoder score; without one the fusion order stays.
"""

import asyncio
import logging
import time
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from libs.observability.metrics import QueryMetrics
from libs.schemas.documents import DocId
from services.query.api_models import ErrorBody, ValidationFailedBody
from services.query.encoder import QueryEncoder
from services.query.primitives import Hit, QueryText, Retrieval, Unavailable, rrf
from services.query.rerank import Reranker, RerankFallbackReason, RerankUnavailable
from services.query.search import Filters, QdrantSearch
from services.query.settings import QuerySettings

log = logging.getLogger("query.chunks")


class ChunkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    query: QueryText
    # chunks asked of each retriever, the configured default when absent
    per_retriever_limit: int | None = Field(default=None, ge=1, le=100)
    # only these products, for a follow up question about products already shown
    doc_ids: list[DocId] = Field(default_factory=list, max_length=100)
    # score the chunks with the cross encoder and return them in that order, plain callers skip it
    rerank: bool = False


class ChunkResult(BaseModel):
    point_id: str
    doc_id: str
    chunk_idx: int
    text: str
    title: str
    brand: str | None
    color: str | None
    rrf: float
    # 1-based rank in each retriever's list, None when that retriever did not return the chunk
    dense_rank: int | None
    sparse_rank: int | None
    # the cross encoder score and the place after reranking (1 is best, over the scored chunks),
    # None when no rerank ran and for a chunk whose pair was too long to score
    rerank_score: float | None = None
    rerank_rank: int | None = None


class ChunkResponse(BaseModel):
    request_id: str
    chunks: list[ChunkResult]
    # the parts left out of this answer: dense, sparse, rerank
    degraded: list[str]
    # the chunks whose question and text together were too long for the cross encoder: not sent
    # to it and never cut, they stay in chunks after the scored ones and are listed here as well
    rerank_skipped: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float]


class ChunkFlow:
    def __init__(
        self,
        encoder: QueryEncoder,
        search: QdrantSearch,
        settings: QuerySettings,
        metrics: QueryMetrics,
        reranker: Reranker | None = None,
    ) -> None:
        self._encoder = encoder
        self._search = search
        self._settings = settings
        self._metrics = metrics
        self._reranker = reranker

    async def run(self, request: ChunkRequest, request_id: str) -> ChunkResponse:
        filters = Filters(doc_ids=tuple(request.doc_ids))
        limit = request.per_retriever_limit or self._settings.chunks_per_retriever
        # both retrievers at once, neither can raise (a failure comes back as hits=None), so one
        # failing never cancels the other
        async with asyncio.TaskGroup() as group:
            dense = group.create_task(self._retrieve("dense", request.query, filters, limit))
            sparse = group.create_task(self._retrieve("sparse", request.query, filters, limit))
        retrievals = [dense.result(), sparse.result()]
        timings = {r.name: r.seconds * 1000 for r in retrievals}
        for r in retrievals:
            self._metrics.stage_seconds.labels(flow="chunks", stage=r.name).observe(r.seconds)
            if r.encode_seconds is not None:
                timings[f"encode_{r.name}"] = r.encode_seconds * 1000
                self._metrics.stage_seconds.labels(flow="chunks", stage=f"encode_{r.name}").observe(
                    r.encode_seconds
                )
            if r.search_seconds is not None:
                timings[f"search_{r.name}"] = r.search_seconds * 1000
                self._metrics.stage_seconds.labels(flow="chunks", stage=f"search_{r.name}").observe(
                    r.search_seconds
                )
        rankings = {r.name: r.hits for r in retrievals if r.hits is not None}
        degraded = [r.name for r in retrievals if r.hits is None]
        for name in degraded:
            self._metrics.degraded.labels(flow="chunks", retriever=name).inc()
        if not rankings:
            raise Unavailable("neither retriever answered")

        started = time.perf_counter()
        # the key is the chunk, not the product
        fused = rrf(
            {name: [hit.point_id for hit in hits] for name, hits in rankings.items()},
            k=self._settings.rrf_k,
        )
        by_point = {hit.point_id: hit for hits in rankings.values() for hit in hits}
        chunks = [
            ChunkResult(
                point_id=item.key,
                doc_id=by_point[item.key].doc_id,
                chunk_idx=by_point[item.key].chunk_idx,
                text=by_point[item.key].text,
                title=by_point[item.key].title,
                brand=by_point[item.key].brand,
                color=by_point[item.key].color,
                rrf=item.score,
                dense_rank=item.ranks.get("dense"),
                sparse_rank=item.ranks.get("sparse"),
            )
            for item in fused
        ]
        fuse_seconds = time.perf_counter() - started
        self._metrics.stage_seconds.labels(flow="chunks", stage="fuse").observe(fuse_seconds)
        timings["fuse"] = fuse_seconds * 1000

        # the cross encoder stage, only when the caller asked for it and there is something to score
        rerank_skipped: list[str] = []
        if request.rerank and chunks:
            rerank_started = time.perf_counter()
            fallback_reason: RerankFallbackReason | None = None
            # one score per chunk in the order of the fused list, None for a pair that was too long
            scores: list[float | None] = []
            # the chunks whose pair was too long, in fusion order, they stay in the answer
            unscored: list[ChunkResult] = []
            if self._reranker is None:
                fallback_reason = "not_configured"
            else:
                try:
                    scores = await self._reranker.score(
                        request.query, [chunk.text for chunk in chunks]
                    )
                    if len(scores) != len(chunks):
                        raise ValueError("the reranker returned a different number of scores")
                except RerankUnavailable as error:
                    fallback_reason = error.reason
                except Exception as error:
                    # the type only, an error message may hold the query or a payload
                    log.warning(
                        "rerank failed", extra={"fields": {"error_type": type(error).__name__}}
                    )
                    fallback_reason = "error"
            if fallback_reason is None:
                unscored = [
                    chunk for chunk, score in zip(chunks, scores, strict=True) if score is None
                ]
                rerank_skipped = [chunk.point_id for chunk in unscored]
                self._metrics.rerank_skipped.inc(len(unscored))
                # nothing could be scored, so the rerank did nothing for this request
                if len(unscored) == len(chunks):
                    fallback_reason = "all_skipped"
            if fallback_reason is not None:
                # the fusion order stays, the caller is told and the reason is counted
                degraded.append("rerank")
                self._metrics.rerank_fallbacks.labels(reason=fallback_reason).inc()
            else:
                scored = [
                    (chunk, score)
                    for chunk, score in zip(chunks, scores, strict=True)
                    if score is not None
                ]
                # best first, python's sort keeps the fusion order between equal scores
                scored.sort(key=lambda pair: -pair[1])
                # the scored chunks first with their place, the unscored ones after them
                chunks = [
                    chunk.model_copy(update={"rerank_score": score, "rerank_rank": rank})
                    for rank, (chunk, score) in enumerate(scored, start=1)
                ] + unscored
                rerank_seconds = time.perf_counter() - rerank_started
                self._metrics.stage_seconds.labels(flow="chunks", stage="rerank").observe(
                    rerank_seconds
                )
                timings["rerank"] = rerank_seconds * 1000
        return ChunkResponse(
            request_id=request_id,
            chunks=chunks,
            degraded=degraded,
            rerank_skipped=rerank_skipped,
            timings_ms=timings,
        )

    async def _retrieve(
        self, name: Literal["dense", "sparse"], query: str, filters: Filters, limit: int
    ) -> Retrieval:
        started = time.perf_counter()
        hits: list[Hit] | None = None
        encode_seconds: float | None = None
        search_seconds: float | None = None
        try:
            async with asyncio.timeout(self._settings.retriever_timeout_s):
                step_started = time.perf_counter()
                if name == "dense":
                    vector = await self._encoder.encode_dense(query)
                    encode_seconds = time.perf_counter() - step_started
                    step_started = time.perf_counter()
                    hits = await self._search.chunk_search("dense", vector, filters, limit)
                else:
                    terms = await self._encoder.encode_sparse(query)
                    encode_seconds = time.perf_counter() - step_started
                    step_started = time.perf_counter()
                    hits = await self._search.chunk_search("bm25", terms, filters, limit)
                search_seconds = time.perf_counter() - step_started
        except Exception as error:
            # the type only, an error message may hold the query or a payload
            log.warning(
                "retriever failed",
                extra={"fields": {"retriever": name, "error_type": type(error).__name__}},
            )
        return Retrieval(name, hits, time.perf_counter() - started, encode_seconds, search_seconds)


def register_chunk_route(app: FastAPI, flow: ChunkFlow) -> None:
    @app.post(
        "/v1/chunks",
        responses={
            413: {"model": ErrorBody, "description": "The body is bigger than the limit."},
            422: {"model": ValidationFailedBody, "description": "A field breaks the rules."},
            503: {"model": ErrorBody, "description": "No retriever could answer, or overloaded."},
        },
    )
    async def chunks(body: ChunkRequest, request: Request) -> ChunkResponse:
        response = await flow.run(body, request.state.request_id)
        request.state.outcome = "degraded" if response.degraded else "ok"
        return response
