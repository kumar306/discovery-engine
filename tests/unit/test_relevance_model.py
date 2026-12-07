"""The relevance model's scoring loop with a fake tokenizer and a fake onnx session: order, batches,
unknown products, the query length contract and the expected gain. The real model's numbers are
compared with training outside the repo (parity within 1e-5)."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from libs.relevance.text import MAX_QUERY_TOKENS
from services.relevance.model import ProductTokens, QueryTooLong, RelevanceModel


@dataclass
class Encoded:
    ids: list[int]


class WordTokenizer:
    """One word is one token; '|' is 5, 'brand:' 3, 'colour:' 4, any other word 10."""

    def encode(self, text: str, add_special_tokens: bool = False) -> Encoded:
        known = {"|": 5, "brand:": 3, "colour:": 4}
        return Encoded([known.get(word, 10) for word in text.split()])


class FakeSession:
    """Logits that make P(Exact) grow with the input length, so a longer product scores higher;
    records every batch it is given."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def run(self, outputs: list[str], inputs: dict[str, Any]) -> list[np.ndarray]:
        mask = inputs["attention_mask"]
        self.batches.append(len(mask))
        lengths = mask.sum(axis=1).astype(np.float32)
        logits = np.stack(
            [lengths / 10, np.zeros_like(lengths), np.zeros_like(lengths), np.zeros_like(lengths)],
            axis=1,
        )
        return [logits]


def product(words: int) -> ProductTokens:
    return ProductTokens(
        {"title": [10] * words, "brand": [], "colour": [], "bullets": [], "description": []}
    )


def model_with(session: FakeSession, batch_size: int = 2) -> RelevanceModel:
    products = {"short": product(2), "mid": product(5), "long": product(9), "longest": product(14)}
    return RelevanceModel(session, WordTokenizer(), products, batch_size)  # type: ignore[arg-type]


def test_scores_keep_the_order_asked_across_batches_and_unknown_products_get_none() -> None:
    session = FakeSession()
    scores = model_with(session).score_blocking(
        "red shoes", ["mid", "nope", "longest", "short", "long"]
    )
    assert scores[1] is None
    known = [scores[0], scores[2], scores[3], scores[4]]
    assert all(isinstance(score, float) for score in known)
    # a longer input gets a higher P(Exact) from the fake session, so the order follows length
    assert scores[2] > scores[4] > scores[0] > scores[3]  # type: ignore[operator]
    # four known products in batches of two; the unknown one never reaches the model
    assert session.batches == [2, 2]


def test_the_score_is_the_expected_gain_of_the_four_classes() -> None:
    (score,) = model_with(FakeSession()).score_blocking("shoes", ["short"])
    # input: [CLS] shoes [SEP] 10 10 [SEP] = 6 tokens -> logits (0.6, 0, 0, 0)
    exp = np.exp([0.6, 0.0, 0.0, 0.0])
    expected = float((exp / exp.sum()) @ np.array([1.0, 0.1, 0.01, 0.0]))
    assert score == pytest.approx(expected, rel=1e-6)


def test_a_query_longer_than_training_ever_saw_is_refused_not_cut() -> None:
    session = FakeSession()
    long_query = " ".join(["word"] * (MAX_QUERY_TOKENS + 1))
    with pytest.raises(QueryTooLong):
        model_with(session).score_blocking(long_query, ["short"])
    assert session.batches == []
    # the longest accepted query still leaves room for the product
    assert (
        model_with(FakeSession()).score_blocking(" ".join(["word"] * MAX_QUERY_TOKENS), ["short"])[
            0
        ]
        is not None
    )


def test_the_warm_up_product_is_a_real_product_of_the_store() -> None:
    model = model_with(FakeSession())
    assert model.score_blocking("warm up", [model.sample_product_id])[0] is not None
