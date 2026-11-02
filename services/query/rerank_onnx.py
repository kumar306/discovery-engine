"""The real cross encoder for the chunk flow: a fastembed model behind a blocking function.

A cross encoder reads the question and one chunk together and gives a score. A chunk can come out
without a score for two different reasons, and they are told apart in the count and the log:

- the pair is too long. The model reads at most max_tokens tokens of a pair and cuts the rest
  without a word, which would score a chunk on part of its text and tell nobody. So every pair is
  counted first, with an untruncated copy of the model's own tokenizer, and a pair that does not
  fit is never cut and never sent to the model.
- the score is not a finite number (NaN or infinity). The model ran and gave garbage, which points
  at a broken model or model file and not at a long text. Such a score never reaches the sort of
  the chunk flow, it is reported to the on_nonfinite callback and in one warning log line with the
  model name and the counts, never the question or a text.

In both cases the score in the answer is None and the chunk flow keeps the chunk, after the scored
ones. The answer cannot tell the two causes apart, the count and the log can.

score_blocking blocks and is meant to run on a worker thread. The pool, the timeout and the
bulkhead that put it behind the async Reranker seam of the chunk flow are not in this file.
"""

import logging
import math
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder

log = logging.getLogger("query.rerank")


class PairModel(Protocol):
    """The part of a fastembed cross encoder we use, so a fake can stand in for it in tests."""

    def rerank(
        self, query: str, documents: list[str], batch_size: int = 64, **kwargs: Any
    ) -> Iterable[float]: ...


class PairLengthCounter(Protocol):
    def count(self, question: str, texts: Sequence[str]) -> list[int]:
        """Tokens the model would read for each (question, text) pair, markers included."""
        ...


class OnnxCrossEncoder:
    def __init__(
        self,
        model: PairModel,
        counter: PairLengthCounter,
        max_tokens: int,
        batch_size: int,
        model_name: str,
        clock: Callable[[], float] = time.monotonic,
        on_nonfinite: Callable[[int], None] | None = None,
    ) -> None:
        self._model = model
        self._counter = counter
        # the model's own cut-off, a pair longer than this is not scored
        self.max_tokens = max_tokens
        self._batch_size = batch_size
        # for the warning log, and the label of the metric that counts them
        self.model_name = model_name
        self._clock = clock
        # told, from the worker thread, how many scores of one request were not finite, nothing
        # happens when it is None
        self._on_nonfinite = on_nonfinite

    def score_blocking(
        self, question: str, texts: Sequence[str], deadline: float
    ) -> list[float | None]:
        # tokens of every pair as the model would read it, nothing cut
        token_counts = self._counter.count(question, texts)
        # a pair that fits is scored, any other keeps its None and the model never sees it
        # shortest first, so a batch holds pairs of about the same length and padding to the longest
        # costs little, sorted keeps the order of equal lengths, the counts are the ones just made
        text_positions_that_fit = sorted(
            (position for position, tokens in enumerate(token_counts) if tokens <= self.max_tokens),
            key=lambda position: token_counts[position],
        )
        scores: list[float | None] = [None] * len(texts)
        nonfinite_scores = 0
        try:
            for start in range(0, len(text_positions_that_fit), self._batch_size):
                # the thread cannot be stopped from outside, so it stops itself between two batches
                if self._clock() >= deadline:
                    raise TimeoutError("the rerank ran out of time between two batches")
                batch_positions = text_positions_that_fit[start : start + self._batch_size]
                batch_scores = self._model.rerank(
                    question,
                    [texts[position] for position in batch_positions],
                    batch_size=len(batch_positions),
                )
                # strict: a model that returns fewer or more scores than texts raises ValueError
                for position, score in zip(batch_positions, batch_scores, strict=True):
                    # NaN or infinity is the model giving garbage, not a long text: the slot stays
                    # None and it is counted, a NaN would break the sort of the chunk flow silently
                    if math.isfinite(score):
                        scores[position] = score
                    else:
                        nonfinite_scores += 1
        finally:
            # reported even when the call stops early, the model produced the garbage all the same
            if nonfinite_scores:
                log.warning(
                    "rerank scores not finite",
                    extra={
                        "fields": {
                            "model": self.model_name,
                            "nonfinite": nonfinite_scores,
                            "pairs": len(texts),
                        }
                    },
                )
                if self._on_nonfinite is not None:
                    self._on_nonfinite(nonfinite_scores)
        return scores


class UntruncatedPairCounter:
    """Counts a pair in the model's own tokens without the cut the model applies."""

    def __init__(self, hf_tokenizer: Any) -> None:
        # the model's tokenizer cuts every pair at its limit, which would hide how long it is, so
        # this is an untruncated copy made through the tokenizer's own class (the same trick as
        # ModelTokenizer in the embedder), and the model keeps its own settings untouched
        copy = type(hf_tokenizer).from_str(hf_tokenizer.to_str())
        copy.no_truncation()
        copy.no_padding()
        self._tokenizer = copy

    def count(self, question: str, texts: Sequence[str]) -> list[int]:
        # a pair, with the marker tokens the model adds around it
        encodings = self._tokenizer.encode_batch([(question, text) for text in texts])
        return [len(encoding.ids) for encoding in encodings]


def build_onnx_cross_encoder(
    model_name: str,
    threads: int,
    batch_size: int,
    on_nonfinite: Callable[[int], None] | None = None,
) -> OnnxCrossEncoder:
    # loads the model now, so a wrong name or a missing file fails here, at start up
    model = TextCrossEncoder(model_name, threads=threads)
    # fastembed types its model as a base class that has no tokenizer, the onnx one has
    hf_tokenizer = model.model.tokenizer  # type: ignore[attr-defined]
    return OnnxCrossEncoder(
        model=model,
        counter=UntruncatedPairCounter(hf_tokenizer),
        # the model cuts pairs at this many tokens and says nothing, the adapter never lets it
        max_tokens=hf_tokenizer.truncation["max_length"],
        batch_size=batch_size,
        model_name=model_name,
        on_nonfinite=on_nonfinite,
    )
