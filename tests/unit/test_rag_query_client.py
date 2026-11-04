import asyncio

import pytest

from services.rag.context import FetchedChunk
from services.rag.query_client import ChunksResult, QueryClient, QueryUnavailable, StubQuery

CHUNK = FetchedChunk(
    point_id="p1",
    doc_id="d1",
    chunk_idx=0,
    text="Title | Brand | red\nsome body",
    title="Title",
    brand="Brand",
    color="red",
    rrf=0.01,
    dense_rank=1,
    sparse_rank=None,
)


async def test_the_stub_answers_with_what_it_was_given() -> None:
    stub: QueryClient = StubQuery(chunks=(CHUNK,), degraded=("rerank",), rerank_skipped=("p9",))
    assert await stub.chunks("shoes", "r-1") == ChunksResult(
        chunks=(CHUNK,), degraded=("rerank",), rerank_skipped=("p9",)
    )


async def test_by_default_it_finds_nothing_and_leaves_nothing_out() -> None:
    result = await StubQuery().chunks("shoes", "r-1")
    assert (result.chunks, result.degraded, result.rerank_skipped) == ((), (), ())


async def test_every_request_is_recorded_in_order() -> None:
    stub = StubQuery()
    await stub.chunks("shoes", "r-1")
    await stub.chunks("boots", "r-2")
    assert stub.requests_received == [("shoes", "r-1"), ("boots", "r-2")]


async def test_fail_raises_and_the_request_is_still_recorded() -> None:
    stub = StubQuery(fail=True)
    with pytest.raises(QueryUnavailable):
        await stub.chunks("shoes", "r-1")
    assert stub.requests_received == [("shoes", "r-1")]
    assert stub.calls_open == 0


async def test_a_call_is_open_while_it_waits_and_a_cancelled_call_is_closed() -> None:
    stub = StubQuery(slow_s=60)
    call = asyncio.create_task(stub.chunks("shoes", "r-1"))
    await asyncio.sleep(0)
    assert stub.calls_open == 1
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert stub.calls_open == 0


async def test_a_caller_that_gives_up_after_its_deadline_stops_the_call() -> None:
    stub = StubQuery(slow_s=60)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(stub.chunks("shoes", "r-1"), timeout=0.05)
    assert stub.calls_open == 0


def test_slow_s_cannot_be_negative() -> None:
    with pytest.raises(ValueError, match="slow_s"):
        StubQuery(slow_s=-1)
