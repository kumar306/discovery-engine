"""The query service's client of the relevance service: answers, refusals and the chunk mapping."""

import json

import httpx
import pytest

from services.query.relevance_client import RelevanceClient
from services.query.rerank import RerankUnavailable


def client_answering(handler: httpx.MockTransport) -> RelevanceClient:
    return RelevanceClient(httpx.AsyncClient(transport=handler), "http://relevance", timeout_s=0.5)


async def test_scores_come_back_in_the_order_of_the_products() -> None:
    seen: list[dict[str, object]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json={"scores": [0.9, None]})

    scores = await client_answering(httpx.MockTransport(answer)).score_products(
        "mouse", ["p1", "p2"]
    )
    assert scores == [0.9, None]
    assert seen == [{"query": "mouse", "product_ids": ["p1", "p2"]}]


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (httpx.Response(503, json={"detail": "overloaded"}), "overloaded"),
        (httpx.Response(500), "error"),
        (httpx.Response(200, json={"scores": [0.1]}), "error"),
        (httpx.Response(200, content=b"not json"), "error"),
        (httpx.Response(200, json={"score": [0.1, 0.2]}), "error"),
        (httpx.Response(200, json={"scores": ["high", "low"]}), "error"),
        (httpx.Response(200, content=b'{"scores": [NaN, 0.2]}'), "error"),
        (httpx.Response(200, content=b'{"scores": [Infinity, 0.2]}'), "error"),
        (httpx.Response(200, json={"scores": [True, 0.2]}), "error"),
        (httpx.Response(200, json=[0.1, 0.2]), "error"),
    ],
    ids=[
        "refused",
        "server error",
        "wrong number of scores",
        "not json",
        "missing key",
        "strings",
        "nan",
        "infinity",
        "boolean",
        "not an object",
    ],
)
async def test_any_bad_answer_becomes_an_unavailable_rerank(
    answer: httpx.Response, reason: str
) -> None:
    client = client_answering(httpx.MockTransport(lambda _: answer))
    with pytest.raises(RerankUnavailable) as raised:
        await client.score_products("mouse", ["p1", "p2"])
    assert raised.value.reason == reason


async def test_a_slow_service_is_a_timeout() -> None:
    def too_slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(RerankUnavailable) as raised:
        await client_answering(httpx.MockTransport(too_slow)).score_products("mouse", ["p1"])
    assert raised.value.reason == "timeout"
