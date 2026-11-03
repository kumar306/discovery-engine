"""The cross encoder adapter with the real MiniLM model: what fakes cannot show.

A handful of tests on purpose: the unit tests prove the machinery with fakes, this file proves the
real model and its real tokenizer behave the way the adapter assumes.
"""

from concurrent.futures import ThreadPoolExecutor

import pytest
from prometheus_client import CollectorRegistry

from libs.observability.metrics import QueryMetrics
from services.query.rerank_onnx import OnnxCrossEncoder, build_onnx_cross_encoder
from services.query.rerank_pool import build_rerank_pool
from services.query.settings import QuerySettings

MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
QUESTION = "running shoes for wide feet"
SHOE = "lightweight mesh running shoe with a wide fit and a cushioned sole"
FRUIT = "ripe bananas sold by the kilo from a family farm in ecuador"
NEVER = float("inf")


@pytest.fixture(scope="module")
def encoder() -> OnnxCrossEncoder:
    return build_onnx_cross_encoder(MODEL, threads=2, batch_size=4)


def test_the_limit_is_the_one_in_the_tokenizer_settings(encoder: OnnxCrossEncoder) -> None:
    assert encoder.max_tokens == 512


def test_a_chunk_that_answers_scores_higher_than_one_that_does_not(
    encoder: OnnxCrossEncoder,
) -> None:
    shoe_score, fruit_score = encoder.score_blocking(QUESTION, [SHOE, FRUIT], NEVER)
    assert shoe_score is not None
    assert fruit_score is not None
    assert shoe_score > fruit_score


def test_scores_in_sorted_batches_match_the_same_texts_scored_one_at_a_time(
    encoder: OnnxCrossEncoder,
) -> None:
    # six texts of different lengths with a batch size of four: the sort changes who shares a
    # batch, the scores must not change, and each must still sit at its own text
    texts = [SHOE * 3, FRUIT, SHOE + " in blue", FRUIT + " and plantains", "usb cable", SHOE]
    together = encoder.score_blocking(QUESTION, texts, NEVER)
    for text, from_batch in zip(texts, together, strict=True):
        (alone,) = encoder.score_blocking(QUESTION, [text], NEVER)
        assert from_batch == pytest.approx(alone, abs=1e-4)


def test_a_pair_over_the_limit_is_none_and_its_neighbours_are_scored(
    encoder: OnnxCrossEncoder,
) -> None:
    too_long = "lightweight mesh trainer " * 200
    scores = encoder.score_blocking(QUESTION, [SHOE, too_long, FRUIT], NEVER)
    assert scores[1] is None
    assert scores[0] is not None
    assert scores[2] is not None


def test_two_threads_can_score_at_the_same_time_on_one_model(encoder: OnnxCrossEncoder) -> None:
    # the rerank pool runs several threads on the one model object
    texts = [SHOE, FRUIT, SHOE + " in blue", "usb cable"]
    alone = encoder.score_blocking(QUESTION, texts, NEVER)
    with ThreadPoolExecutor(max_workers=2) as threads:
        futures = [threads.submit(encoder.score_blocking, QUESTION, texts, NEVER) for _ in range(8)]
        results = [future.result() for future in futures]
    for result in results:
        assert result == pytest.approx(alone, abs=1e-4)


async def test_the_pool_loads_the_real_model_warms_it_up_and_scores() -> None:
    registry = CollectorRegistry()
    pool = build_rerank_pool(QuerySettings(rerank_model=MODEL), QueryMetrics(registry))
    assert pool is not None
    try:
        await pool.start()
        assert pool.model_loaded
        assert registry.get_sample_value("query_rerank_model_loaded") == 1.0
        shoe_score, fruit_score = await pool.score(QUESTION, [SHOE, FRUIT])
        assert shoe_score is not None
        assert fruit_score is not None
        assert shoe_score > fruit_score
    finally:
        pool.close()
