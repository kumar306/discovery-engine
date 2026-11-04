"""The events of one answer and the bytes they become on the wire.

An answer is a stream of server sent events, in this order: one `meta` (the products, before any
text), any number of `token` and `citation`, one `done`. Each event is a frozen model, so the
shape of every event is checked once, where it is built, and the writer only turns it into bytes.
Nothing here calls the network or the model.
"""

import json
import re
from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# the parts of a search that can be left out of an answer, as `query` names them. there is no
# "llm" on purpose: a model that fails is a finish code, never a degraded part
type DegradedPart = Literal["dense", "sparse", "rerank"]

# how an answer ended: it finished, it had nothing to answer from, or the model could not go on
type FinishCode = Literal["stop", "no_results", "llm_unavailable"]

# the number the model cites and the prompt shows, 1 is the first passage
type PassageNumber = Annotated[int, Field(ge=1)]

# half of a character pair with no other half: model provider json can hold one (an escape such
# as backslash u d800), python keeps it in a str, and nothing can write it as UTF-8 text
LONE_SURROGATE = re.compile("[" + chr(0xD800) + "-" + chr(0xDFFF) + "]")
# what a lone surrogate becomes, U+FFFD, the character for text that could not be read
REPLACEMENT_CHARACTER = chr(0xFFFD)


class MetaProduct(BaseModel):
    """A product in the prompt, with the numbers of its passages in prompt order."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    doc_id: str
    title: str
    brand: str | None
    color: str | None
    ns: tuple[PassageNumber, ...] = Field(min_length=1)


class AnswerEvent(BaseModel):
    """What every event has: it is frozen, closed to extra fields, and knows its wire name."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    event_name: ClassVar[str]


class MetaEvent(AnswerEvent):
    """First, always: the products the answer may cite, so the user sees them before any text."""

    event_name: ClassVar[str] = "meta"

    request_id: str = Field(min_length=1)
    products: tuple[MetaProduct, ...]
    degraded: tuple[DegradedPart, ...]


class TokenEvent(AnswerEvent):
    """A piece of the answer, markers already removed. Plain text, never markup."""

    event_name: ClassVar[str] = "token"

    text: str = Field(min_length=1)

    @field_validator("text", mode="before")
    @classmethod
    def replace_lone_surrogates(cls, text: object) -> object:
        # one for one, so the number of characters stays what the parser counted for `at`
        if isinstance(text, str):
            return LONE_SURROGATE.sub(REPLACEMENT_CHARACTER, text)
        return text


class CitationEvent(AnswerEvent):
    """A badge goes at character `at` of the text sent so far. `n` names exactly one passage."""

    event_name: ClassVar[str] = "citation"

    n: PassageNumber
    doc_id: str
    chunk_idx: int = Field(ge=0)
    point_id: str
    at: int = Field(ge=0)


class DoneEvent(AnswerEvent):
    """Last, always. A stream that cannot go on ends here, there is no separate error event."""

    event_name: ClassVar[str] = "done"

    degraded: tuple[DegradedPart, ...]
    invalid_citations: int = Field(ge=0)
    # the passage numbers the answer cited, each once
    cited: tuple[PassageNumber, ...]
    finish: FinishCode


def encode_sse(event: AnswerEvent) -> bytes:
    """One event as a frame: `event: name`, `data: one line of json`, an empty line.

    The data is ASCII only: json.dumps writes every character outside ASCII as an escape, and a
    newline, a carriage return or a control character in a text as an escape too, so a text
    cannot end the line or the frame early and so cannot forge an event of its own.
    """
    data = json.dumps(event.model_dump(), ensure_ascii=True, separators=(",", ":"))
    return f"event: {event.event_name}\ndata: {data}\n\n".encode("ascii")
