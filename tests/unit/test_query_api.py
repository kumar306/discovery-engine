"""Both flows through the real http app, with a fake encoder and a fake Qdrant search."""

import ast
import asyncio
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from prometheus_client import CollectorRegistry

from libs.observability.metrics import QueryMetrics
from services.query.app import create_app
from services.query.encoder import SparseQuery
from services.query.flow_chunks import ChunkFlow
from services.query.flow_search import SearchFlow
from services.query.primitives import Hit
from services.query.rerank import RerankFallbackReason, RerankUnavailable
from services.query.search import Filters
from services.query.settings import QuerySettings

# the stages of one answer: each retriever as a whole, its two steps apart, and the fusion
SEARCH_STAGES = {
    "dense",
    "sparse",
    "fuse",
    "encode_dense",
    "search_dense",
    "encode_sparse",
    "search_sparse",
}


def hit(doc_id: str, idx: int = 0, score: float = 1.0, **fields: Any) -> Hit:
    values: dict[str, Any] = {
        "point_id": f"{doc_id}-{idx}",
        "doc_id": doc_id,
        "chunk_idx": idx,
        "score": score,
        "text": f"{doc_id} chunk {idx} " + "word " * 40,
        "title": f"title {doc_id}",
        "brand": None,
        "color": None,
    }
    return Hit(**{**values, **fields})


class FakeEncoder:
    def __init__(self) -> None:
        self.dense_error: BaseException | None = None
        self.sparse_error: BaseException | None = None
        self.dense_queries: list[str] = []
        self.sparse_queries: list[str] = []
        # seconds each encode takes, to tell the encode time from the search time
        self.dense_delay = 0.0
        self.sparse_delay = 0.0

    async def encode_dense(self, query: str) -> list[float]:
        self.dense_queries.append(query)
        await asyncio.sleep(self.dense_delay)
        if self.dense_error is not None:
            raise self.dense_error
        return [1.0, 0.0]

    async def encode_sparse(self, query: str) -> SparseQuery:
        self.sparse_queries.append(query)
        await asyncio.sleep(self.sparse_delay)
        if self.sparse_error is not None:
            raise self.sparse_error
        return SparseQuery([1], [1.0])


class FakeSearch:
    def __init__(self) -> None:
        self.grouped: dict[str, list[Hit]] = {"dense": [], "bm25": []}
        self.chunks: dict[str, list[Hit]] = {"dense": [], "bm25": []}
        # (shape, using) -> an error to raise, or seconds to sleep before answering
        self.errors: dict[tuple[str, str], BaseException] = {}
        self.delays: dict[tuple[str, str], float] = {}
        self.calls: list[tuple[str, str, Filters, int]] = []
        self.entered = asyncio.Event()
        self.hold: asyncio.Event | None = None

    async def _answer(
        self, shape: str, using: str, filters: Filters, limit: int, source: dict[str, list[Hit]]
    ) -> list[Hit]:
        self.calls.append((shape, using, filters, limit))
        self.entered.set()
        if self.hold is not None:
            await self.hold.wait()
        if (shape, using) in self.delays:
            await asyncio.sleep(self.delays[(shape, using)])
        if (shape, using) in self.errors:
            raise self.errors[(shape, using)]
        return list(source[using])

    async def grouped_search(
        self, using: str, vector: Any, filters: Filters, limit: int
    ) -> list[Hit]:
        return await self._answer("grouped", using, filters, limit, self.grouped)

    async def chunk_search(
        self, using: str, vector: Any, filters: Filters, limit: int
    ) -> list[Hit]:
        return await self._answer("chunks", using, filters, limit, self.chunks)


class FakeReranker:
    """Stands in for the cross encoder. A chunk's score is looked up by the first words of its text.

    hit() writes the text 'p1 chunk 1 word word ...', so the key of that chunk is 'p1 chunk 1'.
    A chunk with no entry gets 0.0, an entry of None means the pair was too long and not scored.
    """

    def __init__(self, scores: dict[str, float | None] | None = None) -> None:
        self.scores = scores or {}
        # raise this instead of answering
        self.error: BaseException | None = None
        # answer with only this many scores, to test a reranker that miscounts
        self.answer_length: int | None = None
        # one entry per call: the question and the texts it was given
        self.calls: list[tuple[str, list[str]]] = []

    async def score(self, question: str, texts: Sequence[str]) -> list[float | None]:
        self.calls.append((question, list(texts)))
        if self.error is not None:
            raise self.error
        answer = [self.scores.get(text.split(" word")[0], 0.0) for text in texts]
        return answer if self.answer_length is None else answer[: self.answer_length]


class Rig:
    def __init__(
        self,
        probes: dict[str, Any] | None = None,
        reranker: Any = None,
        relevance: Any = None,
        **settings: Any,
    ) -> None:
        self.settings = QuerySettings(**settings)
        self.encoder = FakeEncoder()
        self.search = FakeSearch()
        self.reranker = reranker
        self.registry = CollectorRegistry()
        metrics = QueryMetrics(self.registry)
        self.app: FastAPI = create_app(
            SearchFlow(self.encoder, self.search, self.settings, metrics, relevance),  # type: ignore[arg-type]
            ChunkFlow(self.encoder, self.search, self.settings, metrics, self.reranker),  # type: ignore[arg-type]
            self.settings,
            metrics,
            self.registry,
            probes=probes,
        )

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://q")

    def gauge(self, name: str) -> float:
        return self.registry.get_sample_value(name) or 0.0

    def degraded_count(self, flow: str, retriever: str) -> float:
        value = self.registry.get_sample_value(
            "query_degraded_total", {"flow": flow, "retriever": retriever}
        )
        return value or 0.0

    def rerank_fallback_count(self, reason: str) -> float:
        value = self.registry.get_sample_value("query_rerank_fallback_total", {"reason": reason})
        return value or 0.0


@pytest.fixture
def rig() -> Rig:
    return Rig()


async def search(rig: Rig, body: Any, **headers: str) -> httpx.Response:
    async with rig.client() as client:
        return await client.post("/v1/search", json=body, headers=headers)


async def chunks(rig: Rig, body: Any) -> httpx.Response:
    async with rig.client() as client:
        return await client.post("/v1/chunks", json=body)


# ---------------- Flow S


def both_retrievers_answer(rig: Rig) -> None:
    rig.search.grouped["dense"] = [hit("a"), hit("b"), hit("c")]
    rig.search.grouped["bm25"] = [hit("b"), hit("a"), hit("d")]


class FakeRelevance:
    """Stands in for the relevance service in the search flow: a fixed score per product."""

    def __init__(self, scores: dict[str, float | None]) -> None:
        self.scores = scores
        self.error: BaseException | None = None
        self.asked: list[list[str]] = []

    async def score_products(self, query: str, doc_ids: Sequence[str]) -> list[float | None]:
        self.asked.append(list(doc_ids))
        if self.error is not None:
            raise self.error
        return [self.scores.get(doc_id, 0.0) for doc_id in doc_ids]


async def test_flow_s_orders_the_fused_candidates_by_relevance_when_configured() -> None:
    relevance = FakeRelevance({"d": 0.9, "c": 0.5, "a": 0.1, "b": None})
    rig = Rig(relevance=relevance, relevance_candidates=3)
    both_retrievers_answer(rig)
    body = (await search(rig, {"query": "red shoes"})).json()
    # only the first three of the fusion order (a, b, c) are sent; scored best first, the unscored
    # one after them, and what was not sent keeps its place after
    assert relevance.asked == [["a", "b", "c"]]
    assert [item["doc_id"] for item in body["results"]] == ["c", "a", "b", "d"]
    assert body["degraded"] == []


async def test_flow_s_keeps_the_fusion_order_when_the_relevance_service_fails() -> None:
    relevance = FakeRelevance({})
    relevance.error = RerankUnavailable("timeout")
    rig = Rig(relevance=relevance)
    both_retrievers_answer(rig)
    body = (await search(rig, {"query": "red shoes"})).json()
    assert [item["doc_id"] for item in body["results"]] == ["a", "b", "c", "d"]
    assert body["degraded"] == ["rerank"]
    fallbacks = rig.registry.get_sample_value(
        "query_relevance_fallback_total", {"reason": "timeout"}
    )
    assert fallbacks == 1
    # the failed call is timed too
    timed = rig.registry.get_sample_value(
        "query_stage_seconds_count", {"flow": "search", "stage": "relevance"}
    )
    assert timed == 1


async def test_flow_s_fuses_the_two_product_rankings(rig: Rig) -> None:
    both_retrievers_answer(rig)
    response = await search(rig, {"query": "red shoes"})
    assert response.status_code == 200
    body = response.json()
    assert [item["doc_id"] for item in body["results"]] == ["a", "b", "c", "d"]
    assert body["degraded"] == []
    assert body["request_id"] == response.headers["x-request-id"]
    assert set(body["timings_ms"]) == SEARCH_STAGES


async def test_explain_is_only_present_when_asked_for(rig: Rig) -> None:
    both_retrievers_answer(rig)
    plain = (await search(rig, {"query": "shoes"})).json()["results"][0]
    assert plain["explain"] is None
    asked = (await search(rig, {"query": "shoes", "explain": True})).json()["results"]
    assert asked[0]["explain"]["dense_rank"] == 1
    assert asked[0]["explain"]["sparse_rank"] == 2
    assert asked[0]["explain"]["rrf"] == pytest.approx(1 / 61 + 1 / 62)
    assert asked[3]["explain"]["dense_rank"] is None
    assert asked[3]["explain"]["sparse_rank"] == 3


async def test_a_result_shows_the_fields_of_its_best_chunk(rig: Rig) -> None:
    rig = Rig(snippet_chars=20)
    rig.search.grouped["dense"] = [hit("a", 2, brand="Nike", color="Red")]
    result = (await search(rig, {"query": "shoes"})).json()["results"][0]
    assert (result["doc_id"], result["title"], result["brand"], result["color"]) == (
        "a",
        "title a",
        "Nike",
        "Red",
    )
    assert result["snippet"] == hit("a", 2).text[:20]
    assert result["score"] == pytest.approx(1 / 61)


async def test_the_answer_has_at_most_k_products(rig: Rig) -> None:
    rig.search.grouped["dense"] = [hit(name) for name in "abcdef"]
    body = (await search(rig, {"query": "shoes", "k": 3})).json()
    assert [item["doc_id"] for item in body["results"]] == ["a", "b", "c"]
    default = (await search(rig, {"query": "shoes"})).json()
    assert len(default["results"]) == 6


async def test_both_retrievers_get_the_same_folded_filters_and_the_configured_depth(
    rig: Rig,
) -> None:
    both_retrievers_answer(rig)
    await search(
        rig, {"query": "shoes", "filters": {"brand": " NIKE ", "color": "Red", "locale": "us"}}
    )
    assert {call[1] for call in rig.search.calls} == {"dense", "bm25"}
    for shape, _, filters, limit in rig.search.calls:
        assert shape == "grouped"
        assert filters == Filters(brand_key="nike", color_key="red", locale="us")
        assert limit == rig.settings.candidates_per_retriever


async def test_no_filters_means_no_filter_conditions(rig: Rig) -> None:
    both_retrievers_answer(rig)
    await search(rig, {"query": "shoes"})
    assert all(call[2] == Filters() for call in rig.search.calls)


async def test_the_query_is_encoded_as_given_the_encoder_does_the_folding(rig: Rig) -> None:
    both_retrievers_answer(rig)
    await search(rig, {"query": "  Red   NIKE shoes "})
    assert rig.encoder.dense_queries == ["Red   NIKE shoes"]
    assert rig.encoder.sparse_queries == ["Red   NIKE shoes"]


@pytest.mark.parametrize(
    ("failing", "left"),
    [("dense", "bm25"), ("bm25", "dense")],
)
@pytest.mark.parametrize("how", ["encoder", "search", "timeout"])
async def test_one_retriever_failing_leaves_the_other_and_says_so(
    failing: str, left: str, how: str
) -> None:
    rig = Rig(retriever_timeout_s=0.05)
    rig.search.grouped["dense"] = [hit("d1"), hit("d2")]
    rig.search.grouped["bm25"] = [hit("s1"), hit("s2")]
    if how == "encoder":
        setattr(
            rig.encoder,
            "dense_error" if failing == "dense" else "sparse_error",
            RuntimeError("boom"),
        )
    elif how == "search":
        rig.search.errors[("grouped", failing)] = RuntimeError("qdrant said no")
    else:
        rig.search.delays[("grouped", failing)] = 1.0
    response = await search(rig, {"query": "shoes"})
    assert response.status_code == 200
    body = response.json()
    name = "dense" if failing == "dense" else "sparse"
    assert body["degraded"] == [name]
    prefix = "d" if left == "dense" else "s"
    assert [item["doc_id"] for item in body["results"]] == [f"{prefix}1", f"{prefix}2"]
    assert rig.degraded_count("search", name) == 1


async def test_a_failing_dense_encoder_never_reaches_the_dense_search() -> None:
    rig = Rig()
    rig.encoder.dense_error = RuntimeError("boom")
    rig.search.grouped["bm25"] = [hit("a")]
    await search(rig, {"query": "shoes"})
    assert [call[1] for call in rig.search.calls] == ["bm25"]


async def test_both_retrievers_failing_is_a_503_with_retry_after() -> None:
    rig = Rig(retry_after_s=4)
    rig.search.errors[("grouped", "dense")] = RuntimeError("down")
    rig.search.errors[("grouped", "bm25")] = RuntimeError("down")
    response = await search(rig, {"query": "shoes"})
    assert response.status_code == 503
    assert response.headers["retry-after"] == "4"
    body = response.json()
    assert (body["error"], body["request_id"]) == ("unavailable", response.headers["x-request-id"])


async def test_two_empty_but_working_retrievers_are_an_empty_200(rig: Rig) -> None:
    response = await search(rig, {"query": "shoes"})
    assert response.status_code == 200
    assert response.json()["results"] == []
    assert response.json()["degraded"] == []


BAD_SEARCHES = [
    pytest.param({"query": ""}, id="empty query"),
    pytest.param({"query": "   "}, id="blank query"),
    pytest.param({"query": "\x0b"}, id="query of a vertical tab"),
    pytest.param({"query": "\u00a0\u2003"}, id="query of unicode spaces"),
    pytest.param({"query": "x" * 513}, id="query too long"),
    pytest.param({"query": 5}, id="query not a string"),
    pytest.param({}, id="no query"),
    pytest.param([], id="not an object"),
    pytest.param({"query": "a", "k": 0}, id="k zero"),
    pytest.param({"query": "a", "k": 101}, id="k too big"),
    pytest.param({"query": "a", "extra": 1}, id="unknown field"),
    pytest.param({"query": "a", "filters": {"locale": "fr"}}, id="unknown locale"),
    pytest.param({"query": "a", "filters": {"brand": ""}}, id="empty brand"),
    pytest.param({"query": "a", "filters": {"brand": "\u00a0"}}, id="brand of a no break space"),
    pytest.param({"query": "a", "filters": {"brand": "x" * 101}}, id="brand too long"),
]


@pytest.mark.parametrize("body", BAD_SEARCHES)
async def test_a_bad_search_is_a_422_in_our_format_and_reaches_nothing(rig: Rig, body: Any) -> None:
    response = await search(rig, body)
    assert response.status_code == 422
    answer = response.json()
    assert answer["error"] == "validation_failed"
    assert answer["request_id"] == response.headers["x-request-id"]
    assert answer["errors"]
    assert {"field", "message", "type"} <= set(answer["errors"][0])
    assert rig.encoder.dense_queries == []
    assert rig.search.calls == []


async def test_a_body_that_is_not_json_is_a_422_invalid_json(rig: Rig) -> None:
    async with rig.client() as client:
        response = await client.post(
            "/v1/search", content=b"{not json", headers={"content-type": "application/json"}
        )
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_json"


@pytest.mark.parametrize("route", ["/v1/search", "/v1/chunks"])
async def test_a_body_that_is_not_even_text_is_a_422_invalid_json(rig: Rig, route: str) -> None:
    async with rig.client() as client:
        response = await client.post(
            route, content=b"\xff\xfe\x00", headers={"content-type": "application/json"}
        )
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_json"
    assert response.json()["request_id"] == response.headers["x-request-id"]
    assert rig.search.calls == []


async def test_a_body_over_the_size_limit_is_a_413_before_anything_runs() -> None:
    rig = Rig(max_body_bytes=200)
    response = await search(rig, {"query": "x" * 400})
    assert response.status_code == 413
    assert response.json()["error"] == "payload_too_large"
    assert rig.search.calls == []


async def test_a_valid_request_id_is_kept_and_an_unsafe_one_is_replaced(rig: Rig) -> None:
    kept = await search(rig, {"query": "a"}, **{"x-request-id": "abc-123"})
    assert (kept.headers["x-request-id"], kept.json()["request_id"]) == ("abc-123", "abc-123")
    replaced = await search(rig, {"query": "a"}, **{"x-request-id": "bad id\nforged line"})
    assert re.fullmatch(r"[0-9a-f]{32}", replaced.headers["x-request-id"])


async def test_a_full_house_answers_503_at_once_and_frees_up_afterwards() -> None:
    rig = Rig(max_inflight_requests=1, admission_wait_s=0.01)
    rig.search.hold = asyncio.Event()
    rig.search.grouped["dense"] = [hit("a")]
    async with rig.client() as client:
        first = asyncio.create_task(client.post("/v1/search", json={"query": "a"}))
        await asyncio.wait_for(rig.search.entered.wait(), timeout=2)
        shed = await client.post("/v1/search", json={"query": "b"})
        rig.search.hold.set()
        assert (await first).status_code == 200
        again = await client.post("/v1/search", json={"query": "c"})
    assert shed.status_code == 503
    assert shed.json()["error"] == "overloaded"
    assert "retry-after" in shed.headers
    assert again.status_code == 200


# ---------------- Flow C


def chunk_rankings(rig: Rig) -> None:
    rig.search.chunks["dense"] = [hit("p1", 0), hit("p1", 1), hit("p2", 0)]
    rig.search.chunks["bm25"] = [hit("p1", 1), hit("p3", 0)]


async def test_flow_c_fuses_chunks_and_keeps_two_chunks_of_one_product_apart(rig: Rig) -> None:
    chunk_rankings(rig)
    response = await chunks(rig, {"query": "shoes"})
    assert response.status_code == 200
    body = response.json()
    assert [item["point_id"] for item in body["chunks"]] == ["p1-1", "p1-0", "p3-0", "p2-0"]
    assert [item["doc_id"] for item in body["chunks"]].count("p1") == 2
    best = body["chunks"][0]
    assert (best["dense_rank"], best["sparse_rank"]) == (2, 1)
    assert best["rrf"] == pytest.approx(1 / 62 + 1 / 61)
    assert (best["title"], best["chunk_idx"]) == ("title p1", 1)
    assert body["degraded"] == []


async def test_flow_c_asks_for_chunks_not_groups_with_the_product_list_and_its_own_depth(
    rig: Rig,
) -> None:
    chunk_rankings(rig)
    await chunks(rig, {"query": "shoes", "doc_ids": ["p1", "p2"], "per_retriever_limit": 7})
    assert {call[0] for call in rig.search.calls} == {"chunks"}
    for _, _, filters, limit in rig.search.calls:
        assert filters == Filters(doc_ids=("p1", "p2"))
        assert limit == 7


async def test_flow_c_defaults_to_the_configured_chunk_depth(rig: Rig) -> None:
    chunk_rankings(rig)
    await chunks(rig, {"query": "shoes"})
    assert {call[3] for call in rig.search.calls} == {rig.settings.chunks_per_retriever}


async def test_flow_c_degrades_like_flow_s_but_counts_under_its_own_name() -> None:
    rig = Rig()
    rig.search.chunks["dense"] = [hit("p1", 0)]
    rig.search.errors[("chunks", "bm25")] = RuntimeError("down")
    response = await chunks(rig, {"query": "shoes"})
    assert response.status_code == 200
    assert response.json()["degraded"] == ["sparse"]
    assert (rig.degraded_count("chunks", "sparse"), rig.degraded_count("search", "sparse")) == (
        1,
        0,
    )


async def test_flow_c_with_both_retrievers_failing_is_a_503() -> None:
    rig = Rig()
    rig.search.errors[("chunks", "dense")] = RuntimeError("down")
    rig.search.errors[("chunks", "bm25")] = RuntimeError("down")
    response = await chunks(rig, {"query": "shoes"})
    assert response.status_code == 503
    assert "retry-after" in response.headers


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"query": ""}, id="empty query"),
        pytest.param({"query": "a", "per_retriever_limit": 0}, id="limit zero"),
        pytest.param({"query": "a", "per_retriever_limit": 101}, id="limit too big"),
        pytest.param({"query": "a", "doc_ids": ["has space"]}, id="bad product id"),
        pytest.param({"query": "a", "doc_ids": ["p"] * 101}, id="too many product ids"),
        pytest.param({"query": "a", "filters": {}}, id="unknown field"),
    ],
)
async def test_a_bad_chunk_request_is_a_422_and_reaches_nothing(rig: Rig, body: Any) -> None:
    response = await chunks(rig, body)
    assert response.status_code == 422
    assert response.json()["error"] == "validation_failed"
    assert rig.search.calls == []


# ---------------- health and structure


async def test_readyz_follows_the_probes() -> None:
    async def down() -> None:
        raise RuntimeError("qdrant is gone")

    async def fine() -> None:
        return None

    for probe, expected in ((fine, 200), (down, 503)):
        async with Rig(probes={"qdrant": probe}).client() as client:
            assert (await client.get("/healthz")).status_code == 200
            assert (await client.get("/readyz")).status_code == expected


def imports_of(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            found.add(node.module)
    return found


QUERY_PACKAGE = Path(__file__).parents[2] / "services" / "query"


def test_the_query_package_never_imports_a_database_or_the_worker() -> None:
    for path in QUERY_PACKAGE.glob("*.py"):
        for name in imports_of(path):
            assert not name.startswith(
                ("psycopg", "libs.db", "services.embed", "services.ingest")
            ), (
                path.name,
                name,
            )


def test_the_two_flows_share_no_handler_code() -> None:
    assert "services.query.flow_chunks" not in imports_of(QUERY_PACKAGE / "flow_search.py")
    assert "services.query.flow_search" not in imports_of(QUERY_PACKAGE / "flow_chunks.py")


# ---------------- stage timers: where the time of one request goes (M1-19)


def stage_count(rig: Rig, flow: str, stage: str) -> float:
    labels = {"flow": flow, "stage": stage}
    return rig.registry.get_sample_value("query_stage_seconds_count", labels) or 0.0


async def test_every_stage_of_a_search_is_timed_once_and_named_in_timings() -> None:
    rig = Rig()
    both_retrievers_answer(rig)
    body = (await search(rig, {"query": "shoes"})).json()
    assert set(body["timings_ms"]) == SEARCH_STAGES
    assert {stage: stage_count(rig, "search", stage) for stage in SEARCH_STAGES} == dict.fromkeys(
        SEARCH_STAGES, 1.0
    )


async def test_every_stage_of_a_chunk_request_is_timed_once_under_its_own_flow() -> None:
    rig = Rig()
    rig.search.chunks["dense"] = [hit("a")]
    rig.search.chunks["bm25"] = [hit("a")]
    body = (await chunks(rig, {"query": "shoes"})).json()
    assert set(body["timings_ms"]) == SEARCH_STAGES
    assert all(stage_count(rig, "chunks", stage) == 1.0 for stage in SEARCH_STAGES)
    assert all(stage_count(rig, "search", stage) == 0.0 for stage in SEARCH_STAGES)


async def test_the_encode_time_and_the_search_time_of_a_retriever_are_measured_apart() -> None:
    rig = Rig()
    both_retrievers_answer(rig)
    rig.encoder.dense_delay = 0.2
    rig.search.delays[("grouped", "dense")] = 0.1
    timings = (await search(rig, {"query": "shoes"})).json()["timings_ms"]
    assert timings["encode_dense"] >= 190
    # at least its own 0.1 s, and well under the 0.2 s of the encode it must not contain
    assert 90 <= timings["search_dense"] < 180
    # a retriever is encode, then search: the whole is at least the two steps (1 ms of slack)
    assert timings["dense"] >= timings["encode_dense"] + timings["search_dense"] - 1.0
    # the sparse retriever had no delay at all
    assert timings["encode_sparse"] < 100
    assert timings["search_sparse"] < 100


async def test_the_search_time_does_not_include_the_encode_time() -> None:
    rig = Rig()
    both_retrievers_answer(rig)
    rig.encoder.sparse_delay = 0.2
    timings = (await search(rig, {"query": "shoes"})).json()["timings_ms"]
    assert timings["encode_sparse"] >= 190
    assert timings["search_sparse"] < 100


async def test_a_failed_encode_leaves_out_both_steps_of_that_retriever_but_not_its_total() -> None:
    rig = Rig()
    both_retrievers_answer(rig)
    rig.encoder.dense_error = RuntimeError("boom")
    body = (await search(rig, {"query": "shoes"})).json()
    assert body["degraded"] == ["dense"]
    assert "encode_dense" not in body["timings_ms"]
    assert "search_dense" not in body["timings_ms"]
    assert "dense" in body["timings_ms"]
    assert stage_count(rig, "search", "encode_dense") == 0.0
    assert stage_count(rig, "search", "search_dense") == 0.0
    assert stage_count(rig, "search", "dense") == 1.0
    # the other retriever is untouched
    assert stage_count(rig, "search", "encode_sparse") == 1.0
    assert stage_count(rig, "search", "search_sparse") == 1.0


async def test_a_failed_search_keeps_the_encode_time_that_did_finish() -> None:
    rig = Rig()
    both_retrievers_answer(rig)
    rig.search.errors[("grouped", "dense")] = RuntimeError("qdrant said no")
    timings = (await search(rig, {"query": "shoes"})).json()["timings_ms"]
    assert "encode_dense" in timings
    assert "search_dense" not in timings


async def test_a_search_that_times_out_is_not_counted_as_a_search_time() -> None:
    rig = Rig(retriever_timeout_s=0.05)
    both_retrievers_answer(rig)
    rig.search.delays[("grouped", "bm25")] = 1.0
    timings = (await search(rig, {"query": "shoes"})).json()["timings_ms"]
    assert "encode_sparse" in timings
    assert "search_sparse" not in timings
    # the total of the retriever still shows the wait, that is where a timeout is seen
    assert timings["sparse"] >= 40


async def test_the_stage_label_has_only_the_eight_agreed_values() -> None:
    rig = Rig(retriever_timeout_s=0.05)
    both_retrievers_answer(rig)
    rig.encoder.dense_error = RuntimeError("boom")
    rig.search.delays[("grouped", "bm25")] = 1.0
    await search(rig, {"query": "shoes"})
    rig.search.chunks["dense"] = [hit("a")]
    await chunks(rig, {"query": "shoes"})
    seen = {
        (sample.labels["flow"], sample.labels["stage"])
        for family in rig.registry.collect()
        for sample in family.samples
        if sample.name == "query_stage_seconds_count"
    }
    # the chunk flow may also have the rerank stage, the search flow never does
    assert {stage for _, stage in seen} <= SEARCH_STAGES | {"rerank"}
    assert ("search", "rerank") not in seen


async def test_the_chunk_flow_also_measures_encode_and_search_apart() -> None:
    rig = Rig()
    rig.search.chunks["dense"] = [hit("a")]
    rig.encoder.dense_delay = 0.2
    rig.search.delays[("chunks", "dense")] = 0.1
    timings = (await chunks(rig, {"query": "shoes"})).json()["timings_ms"]
    assert timings["encode_dense"] >= 190
    assert 90 <= timings["search_dense"] < 180
    assert timings["dense"] >= timings["encode_dense"] + timings["search_dense"] - 1.0


# ---------------- the rerank stage of the chunk flow

RERANK_SCORES: dict[str, float | None] = {
    "p2 chunk 0": 0.9,
    "p3 chunk 0": 0.5,
    "p1 chunk 1": 0.1,
    "p1 chunk 0": -2.0,
}
FUSION_ORDER = ["p1-1", "p1-0", "p3-0", "p2-0"]


@pytest.fixture
def reranked_rig() -> Rig:
    rig = Rig(reranker=FakeReranker(dict(RERANK_SCORES)))
    chunk_rankings(rig)
    return rig


async def test_rerank_is_off_unless_asked_for_and_the_reranker_is_not_called(
    reranked_rig: Rig,
) -> None:
    body = (await chunks(reranked_rig, {"query": "shoes"})).json()
    assert [item["point_id"] for item in body["chunks"]] == FUSION_ORDER
    assert all(item["rerank_score"] is None for item in body["chunks"])
    assert all(item["rerank_rank"] is None for item in body["chunks"])
    assert (body["degraded"], body["rerank_skipped"]) == ([], [])
    assert reranked_rig.reranker.calls == []


async def test_rerank_orders_the_chunks_by_score_and_numbers_them_from_one(
    reranked_rig: Rig,
) -> None:
    body = (await chunks(reranked_rig, {"query": "shoes", "rerank": True})).json()
    assert [item["point_id"] for item in body["chunks"]] == ["p2-0", "p3-0", "p1-1", "p1-0"]
    assert [item["rerank_rank"] for item in body["chunks"]] == [1, 2, 3, 4]
    assert [item["rerank_score"] for item in body["chunks"]] == [0.9, 0.5, 0.1, -2.0]
    # what the fusion said stays on the chunk
    third = body["chunks"][2]
    assert third["rrf"] == pytest.approx(1 / 62 + 1 / 61)
    assert (third["dense_rank"], third["sparse_rank"]) == (2, 1)
    assert (body["degraded"], body["rerank_skipped"]) == ([], [])


async def test_equal_scores_keep_the_fusion_order() -> None:
    # no entries, so every chunk gets 0.0
    rig = Rig(reranker=FakeReranker())
    chunk_rankings(rig)
    body = (await chunks(rig, {"query": "shoes", "rerank": True})).json()
    assert [item["point_id"] for item in body["chunks"]] == FUSION_ORDER
    assert [item["rerank_rank"] for item in body["chunks"]] == [1, 2, 3, 4]


async def test_the_reranker_gets_the_question_as_given_and_the_texts_in_fusion_order(
    reranked_rig: Rig,
) -> None:
    await chunks(reranked_rig, {"query": "  Running SHOES ", "rerank": True})
    assert len(reranked_rig.reranker.calls) == 1
    question, texts = reranked_rig.reranker.calls[0]
    assert question == "Running SHOES"
    assert [text.split(" word")[0] for text in texts] == [
        "p1 chunk 1",
        "p1 chunk 0",
        "p3 chunk 0",
        "p2 chunk 0",
    ]


async def test_an_unscored_chunk_stays_after_the_scored_ones_and_is_listed() -> None:
    rig = Rig(reranker=FakeReranker({**RERANK_SCORES, "p3 chunk 0": None}))
    chunk_rankings(rig)
    body = (await chunks(rig, {"query": "shoes", "rerank": True})).json()
    assert [item["point_id"] for item in body["chunks"]] == ["p2-0", "p1-1", "p1-0", "p3-0"]
    assert [item["rerank_rank"] for item in body["chunks"]] == [1, 2, 3, None]
    assert [item["rerank_score"] for item in body["chunks"]] == [0.9, 0.1, -2.0, None]
    # what the fusion said stays on the unscored chunk
    unscored = body["chunks"][3]
    assert unscored["rrf"] == pytest.approx(1 / 62)
    assert (unscored["dense_rank"], unscored["sparse_rank"]) == (None, 2)
    assert body["rerank_skipped"] == ["p3-0"]
    assert body["degraded"] == []
    assert rig.registry.get_sample_value("query_rerank_skipped_total") == 1.0
    assert rig.rerank_fallback_count("all_skipped") == 0


async def test_an_unscored_chunk_that_fusion_liked_best_ends_last() -> None:
    rig = Rig(reranker=FakeReranker({**RERANK_SCORES, "p1 chunk 1": None}))
    chunk_rankings(rig)
    body = (await chunks(rig, {"query": "shoes", "rerank": True})).json()
    assert [item["point_id"] for item in body["chunks"]] == ["p2-0", "p3-0", "p1-0", "p1-1"]
    assert [item["rerank_rank"] for item in body["chunks"]] == [1, 2, 3, None]
    assert body["rerank_skipped"] == ["p1-1"]


async def test_nothing_scored_keeps_the_fusion_order_and_degrades_the_rerank() -> None:
    rig = Rig(reranker=FakeReranker({label: None for label in RERANK_SCORES}))
    chunk_rankings(rig)
    response = await chunks(rig, {"query": "shoes", "rerank": True})
    assert response.status_code == 200
    body = response.json()
    assert [item["point_id"] for item in body["chunks"]] == FUSION_ORDER
    assert all(item["rerank_score"] is None for item in body["chunks"])
    assert all(item["rerank_rank"] is None for item in body["chunks"])
    assert body["rerank_skipped"] == FUSION_ORDER
    assert body["degraded"] == ["rerank"]
    assert rig.rerank_fallback_count("all_skipped") == 1
    assert rig.registry.get_sample_value("query_rerank_skipped_total") == 4.0
    # the stage did nothing, so it is not timed
    assert "rerank" not in body["timings_ms"]
    assert stage_count(rig, "chunks", "rerank") == 0.0


async def test_rerank_without_a_reranker_falls_back_to_fusion_order_and_says_so() -> None:
    rig = Rig()
    chunk_rankings(rig)
    response = await chunks(rig, {"query": "shoes", "rerank": True})
    assert response.status_code == 200
    body = response.json()
    assert [item["point_id"] for item in body["chunks"]] == FUSION_ORDER
    assert all(item["rerank_score"] is None for item in body["chunks"])
    assert body["degraded"] == ["rerank"]
    assert rig.rerank_fallback_count("not_configured") == 1


@pytest.mark.parametrize("reason", ["timeout", "overloaded"])
async def test_a_reranker_that_says_unavailable_falls_back_with_its_reason(
    reranked_rig: Rig, reason: RerankFallbackReason
) -> None:
    reranked_rig.reranker.error = RerankUnavailable(reason)
    response = await chunks(reranked_rig, {"query": "shoes", "rerank": True})
    assert response.status_code == 200
    body = response.json()
    assert [item["point_id"] for item in body["chunks"]] == FUSION_ORDER
    assert all(item["rerank_rank"] is None for item in body["chunks"])
    assert body["degraded"] == ["rerank"]
    assert reranked_rig.rerank_fallback_count(reason) == 1


async def test_a_reranker_that_crashes_falls_back_and_the_log_has_the_type_only(
    reranked_rig: Rig, caplog: pytest.LogCaptureFixture
) -> None:
    reranked_rig.reranker.error = RuntimeError("secret words from the question")
    with caplog.at_level(logging.WARNING, logger="query.chunks"):
        response = await chunks(reranked_rig, {"query": "shoes", "rerank": True})
    assert response.status_code == 200
    assert response.json()["degraded"] == ["rerank"]
    assert reranked_rig.rerank_fallback_count("error") == 1
    records = [record for record in caplog.records if record.name == "query.chunks"]
    assert [record.__dict__["fields"]["error_type"] for record in records] == ["RuntimeError"]
    assert "secret" not in caplog.text


async def test_a_reranker_with_the_wrong_number_of_scores_falls_back(reranked_rig: Rig) -> None:
    reranked_rig.reranker.answer_length = 2
    body = (await chunks(reranked_rig, {"query": "shoes", "rerank": True})).json()
    assert [item["point_id"] for item in body["chunks"]] == FUSION_ORDER
    assert body["degraded"] == ["rerank"]
    assert reranked_rig.rerank_fallback_count("error") == 1


async def test_nothing_to_rerank_means_no_call_and_nothing_degraded() -> None:
    rig = Rig(reranker=FakeReranker())
    body = (await chunks(rig, {"query": "shoes", "rerank": True})).json()
    assert (body["chunks"], body["degraded"], body["rerank_skipped"]) == ([], [], [])
    assert rig.reranker.calls == []


async def test_the_rerank_stage_is_timed_once_when_it_finished_and_not_when_it_fell_back(
    reranked_rig: Rig,
) -> None:
    body = (await chunks(reranked_rig, {"query": "shoes", "rerank": True})).json()
    assert set(body["timings_ms"]) == SEARCH_STAGES | {"rerank"}
    assert stage_count(reranked_rig, "chunks", "rerank") == 1.0
    assert stage_count(reranked_rig, "search", "rerank") == 0.0

    fallback_rig = Rig()
    chunk_rankings(fallback_rig)
    body = (await chunks(fallback_rig, {"query": "shoes", "rerank": True})).json()
    assert "rerank" not in body["timings_ms"]
    assert stage_count(fallback_rig, "chunks", "rerank") == 0.0


@pytest.mark.parametrize("value", ["yes", 1, None], ids=["text", "number", "null"])
async def test_rerank_must_be_a_real_boolean(reranked_rig: Rig, value: Any) -> None:
    response = await chunks(reranked_rig, {"query": "shoes", "rerank": value})
    assert response.status_code == 422
    assert reranked_rig.search.calls == []


async def test_both_retrievers_failing_is_still_a_503_and_no_rerank_is_tried(
    reranked_rig: Rig,
) -> None:
    reranked_rig.search.errors[("chunks", "dense")] = RuntimeError("down")
    reranked_rig.search.errors[("chunks", "bm25")] = RuntimeError("down")
    response = await chunks(reranked_rig, {"query": "shoes", "rerank": True})
    assert response.status_code == 503
    assert reranked_rig.reranker.calls == []


def test_flow_s_never_imports_the_cpu_cross_encoder() -> None:
    # search has a relevance stage (the gpu service over http) and shares only the failure type
    # with the chunk flow; the cpu cross encoder and its pool stay out of the search path
    imported = imports_of(QUERY_PACKAGE / "flow_search.py")
    assert "services.query.rerank_pool" not in imported
    assert "services.query.rerank_onnx" not in imported


# ---------------- requests inside, waiting for a permit, shed (M1-19 step C)


async def test_the_admission_gauges_follow_the_requests_inside_and_the_ones_shed() -> None:
    rig = Rig(max_inflight_requests=1, admission_wait_s=0.01)
    rig.search.hold = asyncio.Event()
    rig.search.grouped["dense"] = [hit("a")]
    assert (rig.gauge("query_admission_in_flight"), rig.gauge("query_admission_waiting")) == (0, 0)
    async with rig.client() as client:
        first = asyncio.create_task(client.post("/v1/search", json={"query": "a"}))
        await asyncio.wait_for(rig.search.entered.wait(), timeout=2)
        assert rig.gauge("query_admission_in_flight") == 1
        shed = await client.post("/v1/search", json={"query": "b"})
        assert shed.status_code == 503
        assert rig.gauge("query_admission_shed_total") == 1
        # the shed request left the queue again
        assert rig.gauge("query_admission_waiting") == 0
        rig.search.hold.set()
        await first
    assert rig.gauge("query_admission_in_flight") == 0


async def test_a_request_waiting_for_a_permit_is_counted_while_it_waits() -> None:
    rig = Rig(max_inflight_requests=1, admission_wait_s=5.0)
    rig.search.hold = asyncio.Event()
    rig.search.grouped["dense"] = [hit("a")]
    async with rig.client() as client:
        first = asyncio.create_task(client.post("/v1/search", json={"query": "a"}))
        await asyncio.wait_for(rig.search.entered.wait(), timeout=2)
        second = asyncio.create_task(client.post("/v1/search", json={"query": "b"}))
        for _ in range(100):
            if rig.gauge("query_admission_waiting") == 1:
                break
            await asyncio.sleep(0.01)
        assert rig.gauge("query_admission_waiting") == 1
        assert rig.gauge("query_admission_in_flight") == 1
        rig.search.hold.set()
        assert (await first).status_code == 200
        assert (await second).status_code == 200
    assert (rig.gauge("query_admission_in_flight"), rig.gauge("query_admission_waiting")) == (0, 0)
    assert rig.gauge("query_admission_shed_total") == 0


async def test_only_an_overload_counts_as_shed_not_other_errors() -> None:
    rig = Rig()
    rig.search.errors[("grouped", "dense")] = RuntimeError("down")
    rig.search.errors[("grouped", "bm25")] = RuntimeError("down")
    response = await search(rig, {"query": "shoes"})  # a 503, but of the search backend
    assert response.status_code == 503
    assert response.json()["error"] == "unavailable"
    assert rig.gauge("query_admission_shed_total") == 0
