"""The language model seam of the rag service: what the answer flow needs from a model.

The answer flow sends one prompt and reads the answer back as a stream of small pieces of text,
in the order the model writes them. The real model (a provider over the network) arrives in a
later change, here only the contract, the failure type and a stand in with switches exist, so the
flow, the parser and their tests do not depend on a provider, a key or a bill.
"""

import asyncio
from collections.abc import AsyncGenerator
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class Prompt(BaseModel):
    """Everything one model call is given."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    # the whole text sent to the model: rules, the numbered passages, the question
    text: str = Field(min_length=1)
    # how many passages are numbered in the text, so [1] to [chunk_count] are the valid markers
    chunk_count: int = Field(ge=1)


class LlmUnavailable(Exception):
    """The model could not start an answer, or stopped in the middle of one."""


class LlmRefused(LlmUnavailable):
    """The model was not asked: a circuit breaker in front of it is open.

    It is a kind of LlmUnavailable, so the client sees the same end of the answer. It is its own
    type so that the flow counts a refusal apart from a model that really failed.
    """


class LlmClient(Protocol):
    """What the answer flow needs, the real model and the stand in both fit."""

    @property
    def model_id(self) -> str:
        """The name of the model that answers, written in the audit record."""
        ...

    def stream(self, prompt: Prompt) -> AsyncGenerator[str, None]:
        """The answer as pieces of text, in order. Joined together they are the whole answer.

        Nothing is sent until the caller starts reading, so a failure to start and a failure in
        the middle both show up while reading, as LlmUnavailable. A caller that stops reading
        must close the generator (or cancel the task that reads it): that is what makes the
        real client close its connection and stop paying for words nobody reads.
        """
        ...


class StubLlm:
    """A model that answers the same way every time, with switches to make it misbehave.

    The answer cites every numbered passage once, in order, and does not depend on the text of
    the prompt, only on how many passages it numbers. With three passages it is
    "Passage 1 supports the answer [1]. Passage 2 supports the answer [2]. Passage 3 supports
    the answer [3]. That is the whole answer." and it arrives word by word.
    """

    model_id = "stub"

    def __init__(
        self,
        *,
        slow_s: float = 0.0,
        fail: bool = False,
        break_after_n: int | None = None,
        invalid_marker: bool = False,
        split_markers: bool = False,
    ) -> None:
        if slow_s < 0:
            raise ValueError("slow_s cannot be negative")
        if break_after_n is not None and break_after_n < 1:
            raise ValueError("break_after_n must be at least 1, a stream that never starts is fail")
        # seconds to wait before every piece, the first one included, so a first token timeout
        # fires on it and a stream cut off while waiting can be tested
        self._slow_s = slow_s
        # the stream raises LlmUnavailable as soon as it is read, before any piece
        self._fail = fail
        # the stream sends this many pieces and then raises LlmUnavailable, None means never
        self._break_after_n = break_after_n
        # one more sentence cites a passage number that does not exist, with text after it
        self._invalid_marker = invalid_marker
        # one character per piece, so every marker is cut at every possible place
        self._split_markers = split_markers
        # streams that started and have not ended, ended by finishing, failing, being closed or
        # being cancelled; a test reads it to see that a stopped reader stopped the stream
        self.streams_open = 0
        # every prompt a stream was started with, in order, so the tests of the flow can read
        # what it sent
        self.prompts_received: list[Prompt] = []

    async def stream(self, prompt: Prompt) -> AsyncGenerator[str, None]:
        self.prompts_received.append(prompt)
        if self._fail:
            raise LlmUnavailable("the stub is set to fail")
        sentences = [
            f"Passage {number} supports the answer [{number}]."
            for number in range(1, prompt.chunk_count + 1)
        ]
        if self._invalid_marker:
            # one past the last passage, and the closing sentence still follows it
            sentences.append(f"Another source says so too [{prompt.chunk_count + 1}].")
        sentences.append("That is the whole answer.")
        answer = " ".join(sentences)
        if self._split_markers:
            pieces = list(answer)
        else:
            # like the tokens of a model: the space belongs to the start of the next word
            words = answer.split(" ")
            pieces = [words[0]] + [" " + word for word in words[1:]]

        self.streams_open += 1
        try:
            for pieces_sent, piece in enumerate(pieces):
                if self._break_after_n is not None and pieces_sent == self._break_after_n:
                    raise LlmUnavailable("the stub is set to stop in the middle of the answer")
                if self._slow_s > 0:
                    await asyncio.sleep(self._slow_s)
                yield piece
        finally:
            self.streams_open -= 1
