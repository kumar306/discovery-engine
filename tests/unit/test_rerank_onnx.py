"""The cross encoder adapter: order, the length rule, sorting, batching, garbage scores, deadline.

The real model and its real tokenizer files are in tests/integration/test_rerank_model.py. Three
tests here use a tiny real tokenizer built in memory, because the length rule exists for the way
the tokenizers library behaves when it cuts a long pair.
"""

import logging
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from services.query.rerank_onnx import OnnxCrossEncoder, UntruncatedPairCounter

QUESTION = "red shoes"
# the fake counts a pair as the words of the question, the words of the text and three markers
MARKERS = 3
LIMIT = 20
NEVER = float("inf")


def text(label: str, tokens: int) -> str:
    """A text whose pair with QUESTION counts as `tokens` tokens for the fake counter."""
    return " ".join([label] + ["w"] * (tokens - len(QUESTION.split()) - MARKERS - 1))


class FakeCounter:
    def count(self, question: str, texts: Sequence[str]) -> list[int]:
        return [len(question.split()) + len(item.split()) + MARKERS for item in texts]


class FakeModel:
    """Stands in for the fastembed model. A text's score is looked up by its first word."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        # answer with only this many scores, to test a model that miscounts
        self.answer_length: int | None = None
        # one entry per call: the question, the documents and the batch size it was given
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(
        self, query: str, documents: list[str], batch_size: int = 64, **kwargs: Any
    ) -> Iterable[float]:
        self.calls.append((query, list(documents), batch_size))
        answer = [self.scores[document.split()[0]] for document in documents]
        return answer if self.answer_length is None else answer[: self.answer_length]


def encoder(
    model: FakeModel,
    batch_size: int = 2,
    clock: Callable[[], float] = lambda: 0.0,
    on_nonfinite: Callable[[int], None] | None = None,
) -> OnnxCrossEncoder:
    return OnnxCrossEncoder(
        model, FakeCounter(), LIMIT, batch_size, "fake-model", clock, on_nonfinite
    )


# n, p and m are the garbage: not a number, plus infinity, minus infinity
SCORES = {
    "a": 0.4, "b": 9.9, "c": -1.1, "d": 9.9, "e": 2.3, "f": 0.7, "g": 0.8,
    "n": float("nan"), "p": float("inf"), "m": float("-inf"), "private": float("nan"),
}  # fmt: skip
# a and c and e fit, b and d do not
MIXED = [text("a", 12), text("b", 25), text("c", 18), text("d", 21), text("e", 9)]


def test_scores_go_back_to_the_position_of_their_text() -> None:
    texts = [text("e", 9), text("a", 12), text("c", 18)]
    assert encoder(FakeModel(SCORES)).score_blocking(QUESTION, texts, NEVER) == [2.3, 0.4, -1.1]


def test_a_pair_that_does_not_fit_is_none_and_the_model_never_sees_it() -> None:
    model = FakeModel(SCORES)
    scores = encoder(model).score_blocking(QUESTION, MIXED, NEVER)
    assert scores == [0.4, None, -1.1, None, 2.3]
    seen = [document.split()[0] for _, documents, _ in model.calls for document in documents]
    assert sorted(seen) == ["a", "c", "e"]


def test_a_pair_of_exactly_the_limit_is_scored_and_one_token_more_is_not() -> None:
    texts = [text("f", LIMIT), text("g", LIMIT + 1)]
    assert encoder(FakeModel(SCORES)).score_blocking(QUESTION, texts, NEVER) == [0.7, None]


def test_batches_are_shortest_first_and_scores_return_to_their_positions() -> None:
    # pair tokens: a 12, b 25 (too long), c 18, d 21 (too long), e 9, f 12, g 15
    texts = [text("a", 12), text("b", 25), text("c", 18), text("d", 21)]
    texts += [text("e", 9), text("f", 12), text("g", 15)]
    model = FakeModel(SCORES)
    scores = encoder(model, batch_size=2).score_blocking(QUESTION, texts, NEVER)
    # f follows a because equal lengths keep their order, b and d are in no batch
    assert [[d.split()[0] for d in documents] for _, documents, _ in model.calls] == [
        ["e", "a"],
        ["f", "g"],
        ["c"],
    ]
    # fastembed is told the exact size of each group, so it makes one onnx call per group
    assert [size for _, _, size in model.calls] == [2, 2, 1]
    assert scores == [0.4, None, -1.1, None, 2.3, 0.7, 0.8]


def test_the_question_reaches_the_model_as_given() -> None:
    model = FakeModel(SCORES)
    encoder(model).score_blocking("Running SHOES", [text("a", 12)], NEVER)
    assert model.calls[0][0] == "Running SHOES"


def test_nothing_to_score_does_not_call_the_model() -> None:
    model = FakeModel(SCORES)
    assert encoder(model).score_blocking(QUESTION, [], NEVER) == []
    assert encoder(model).score_blocking(QUESTION, [text("b", 25)], NEVER) == [None]
    assert model.calls == []


def test_a_deadline_that_has_passed_stops_before_the_first_batch() -> None:
    model = FakeModel(SCORES)
    with pytest.raises(TimeoutError):
        encoder(model, clock=lambda: 10.0).score_blocking(QUESTION, MIXED, 5.0)
    assert model.calls == []


def test_a_deadline_that_passes_between_two_batches_stops_before_the_second() -> None:
    model = FakeModel(SCORES)
    readings = iter([0.0, 10.0])
    with pytest.raises(TimeoutError):
        encoder(model, clock=readings.__next__).score_blocking(QUESTION, MIXED, 5.0)
    assert len(model.calls) == 1


def test_a_model_that_returns_the_wrong_number_of_scores_is_an_error() -> None:
    model = FakeModel(SCORES)
    model.answer_length = 1
    with pytest.raises(ValueError, match="shorter"):
        encoder(model).score_blocking(QUESTION, [text("a", 12), text("c", 18)], NEVER)


def test_scores_that_are_not_finite_become_none_and_are_counted_once_per_request() -> None:
    texts = [text("a", 12), text("n", 12), text("c", 18), text("p", 14), text("e", 9)]
    texts += [text("m", 10)]
    counted: list[int] = []
    scores = encoder(FakeModel(SCORES), on_nonfinite=counted.append).score_blocking(
        QUESTION, texts, NEVER
    )
    # not a number, plus infinity and minus infinity all give None, the neighbours keep their own
    assert scores == [0.4, None, -1.1, None, 2.3, None]
    assert counted == [3]


def test_nothing_is_reported_when_every_score_is_finite() -> None:
    counted: list[int] = []
    encoder(FakeModel(SCORES), on_nonfinite=counted.append).score_blocking(QUESTION, MIXED, NEVER)
    assert counted == []


def test_non_finite_scores_are_logged_with_the_model_and_the_counts_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    texts = [text("private", 12), text("a", 12)]
    with caplog.at_level(logging.WARNING, logger="query.rerank"):
        encoder(FakeModel(SCORES)).score_blocking("secret words", texts, NEVER)
    (record,) = [record for record in caplog.records if record.name == "query.rerank"]
    assert record.__dict__["fields"] == {"model": "fake-model", "nonfinite": 1, "pairs": 2}
    assert "secret" not in caplog.text
    assert "private" not in caplog.text


def test_non_finite_scores_before_a_timeout_are_still_counted() -> None:
    texts = [text("n", 9), text("a", 12), text("c", 18)]
    counted: list[int] = []
    readings = iter([0.0, 10.0])
    with pytest.raises(TimeoutError):
        encoder(
            FakeModel(SCORES), clock=readings.__next__, on_nonfinite=counted.append
        ).score_blocking(QUESTION, texts, 5.0)
    assert counted == [1]


@pytest.fixture
def model_tokenizer() -> Tokenizer:
    """A tokenizer like a model's own: markers around a pair, cut at 8 tokens, padded."""
    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "red": 3, "shoes": 4, "w": 5}
    tokenizer = Tokenizer(WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    tokenizer.enable_truncation(max_length=8)
    tokenizer.enable_padding()
    return tokenizer


def test_the_model_tokenizer_cuts_a_long_pair_and_the_counter_does_not(
    model_tokenizer: Tokenizer,
) -> None:
    long_text = " ".join(["w"] * 10)
    assert len(model_tokenizer.encode(QUESTION, long_text).ids) == 8
    assert UntruncatedPairCounter(model_tokenizer).count(QUESTION, [long_text]) == [15]


def test_the_counter_counts_the_markers_and_does_not_pad_to_the_longest(
    model_tokenizer: Tokenizer,
) -> None:
    # 3 markers + 2 question tokens + 1 or 2 text tokens
    assert UntruncatedPairCounter(model_tokenizer).count(QUESTION, ["w", "w w"]) == [6, 7]


def test_building_the_counter_leaves_the_model_tokenizer_cutting_and_padding(
    model_tokenizer: Tokenizer,
) -> None:
    UntruncatedPairCounter(model_tokenizer)
    assert model_tokenizer.truncation is not None
    assert model_tokenizer.padding is not None
