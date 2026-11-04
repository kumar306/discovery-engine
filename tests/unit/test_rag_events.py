import json

import pytest
from pydantic import ValidationError

from services.rag.events import (
    AnswerEvent,
    CitationEvent,
    DoneEvent,
    MetaEvent,
    MetaProduct,
    TokenEvent,
    encode_sse,
)

NIKE = MetaProduct(doc_id="B07X1", title="Nike Pegasus 41", brand="Nike", color="red", ns=(1, 2))
ADIDAS = MetaProduct(doc_id="B09Y2", title="Adidas Adizero", brand="Adidas", color=None, ns=(3,))


def frames(stream: bytes) -> list[tuple[str, dict[str, object]]]:
    """Read a stream of frames the way a client does: (event name, parsed data) for each."""
    text = stream.decode("ascii")
    assert text.endswith("\n\n")
    result = []
    for frame in text[:-2].split("\n\n"):
        lines = frame.split("\n")
        assert len(lines) == 2
        assert lines[0].startswith("event: ")
        assert lines[1].startswith("data: ")
        result.append((lines[0][len("event: ") :], json.loads(lines[1][len("data: ") :])))
    return result


# ---- the wire format -------------------------------------------------------------------------


def test_the_worked_example_of_the_spec_byte_for_byte() -> None:
    events: list[AnswerEvent] = [
        MetaEvent(request_id="r-17", products=(NIKE, ADIDAS), degraded=()),
        TokenEvent(text="The Nike Pegasus 41 weighs 240 g"),
        CitationEvent(n=1, doc_id="B07X1", chunk_idx=1, point_id="p-b07x1-1", at=32),
        TokenEvent(text=" and has a lightweight mesh upper"),
        CitationEvent(n=2, doc_id="B07X1", chunk_idx=0, point_id="p-b07x1-0", at=65),
        TokenEvent(text=". The Adidas Adizero has a firm foam sole"),
        CitationEvent(n=3, doc_id="B09Y2", chunk_idx=0, point_id="p-b09y2-0", at=106),
        TokenEvent(text="."),
        DoneEvent(degraded=(), invalid_citations=0, cited=(1, 2, 3), finish="stop"),
    ]
    expected = (
        "event: meta\n"
        'data: {"request_id":"r-17","products":[{"doc_id":"B07X1","title":"Nike Pegasus 41",'
        '"brand":"Nike","color":"red","ns":[1,2]},{"doc_id":"B09Y2","title":"Adidas Adizero",'
        '"brand":"Adidas","color":null,"ns":[3]}],"degraded":[]}\n\n'
        "event: token\n"
        'data: {"text":"The Nike Pegasus 41 weighs 240 g"}\n\n'
        "event: citation\n"
        'data: {"n":1,"doc_id":"B07X1","chunk_idx":1,"point_id":"p-b07x1-1","at":32}\n\n'
        "event: token\n"
        'data: {"text":" and has a lightweight mesh upper"}\n\n'
        "event: citation\n"
        'data: {"n":2,"doc_id":"B07X1","chunk_idx":0,"point_id":"p-b07x1-0","at":65}\n\n'
        "event: token\n"
        'data: {"text":". The Adidas Adizero has a firm foam sole"}\n\n'
        "event: citation\n"
        'data: {"n":3,"doc_id":"B09Y2","chunk_idx":0,"point_id":"p-b09y2-0","at":106}\n\n'
        "event: token\n"
        'data: {"text":"."}\n\n'
        "event: done\n"
        'data: {"degraded":[],"invalid_citations":0,"cited":[1,2,3],"finish":"stop"}\n\n'
    )
    assert b"".join(encode_sse(event) for event in events) == expected.encode("ascii")


@pytest.mark.parametrize(
    ("event", "name"),
    [
        (MetaEvent(request_id="r", products=(), degraded=("rerank",)), "meta"),
        (TokenEvent(text="x"), "token"),
        (CitationEvent(n=1, doc_id="d", chunk_idx=0, point_id="p", at=0), "citation"),
        (DoneEvent(degraded=(), invalid_citations=0, cited=(), finish="no_results"), "done"),
    ],
)
def test_each_event_is_one_frame_named_for_its_kind(event: AnswerEvent, name: str) -> None:
    stream = encode_sse(event)
    assert stream.startswith(f"event: {name}\ndata: {{".encode("ascii"))
    assert stream.endswith(b"}\n\n")
    assert [frame_name for frame_name, _ in frames(stream)] == [name]


# ---- a text from the model cannot break the format -------------------------------------------

HOSTILE_TEXTS = [
    "plain",
    "two\nlines",
    "windows\r\nlines and a bare\rreturn",
    "ends the frame\n\nevent: done\ndata: {}\n\n",
    "<script>alert(1)</script>",
    "control \x00 \x1b \x7f characters",
    # accents, two Chinese characters, an emoji
    "caf" + chr(0xE9) + " " + chr(0x4F60) + chr(0x597D) + " " + chr(0x1F600),
    # line separator, paragraph separator, next line: not line ends in a server sent event
    "line separators " + chr(0x2028) + " " + chr(0x2029) + " " + chr(0x85),
]


@pytest.mark.parametrize("text", HOSTILE_TEXTS)
def test_a_text_cannot_end_the_frame_or_forge_an_event(text: str) -> None:
    result = frames(encode_sse(TokenEvent(text=text)))
    assert len(result) == 1
    assert result[0] == ("token", {"text": text})


@pytest.mark.parametrize("text", HOSTILE_TEXTS)
def test_the_frame_is_ascii_whatever_the_text(text: str) -> None:
    encode_sse(TokenEvent(text=text)).decode("ascii")


def test_a_lone_surrogate_in_a_token_becomes_a_replacement_character_of_the_same_length() -> None:
    event = TokenEvent(text="a" + chr(0xD800) + "b" + chr(0xDC00))
    assert event.text == "a" + chr(0xFFFD) + "b" + chr(0xFFFD)
    assert frames(encode_sse(event)) == [("token", {"text": event.text})]


def test_a_title_with_hostile_text_is_safe_in_the_meta_event_too() -> None:
    product = MetaProduct(
        doc_id="d", title="x\n\nevent: done\n\n", brand="\ud800", color=None, ns=(1,)
    )
    result = frames(encode_sse(MetaEvent(request_id="r", products=(product,), degraded=())))
    assert [name for name, _ in result] == ["meta"]
    assert result[0][1]["products"] == [
        {
            "doc_id": "d",
            "title": "x\n\nevent: done\n\n",
            "brand": chr(0xD800),
            "color": None,
            "ns": [1],
        }
    ]


# ---- what an event may hold ------------------------------------------------------------------


@pytest.mark.parametrize("part", ["llm", "dense ", "Rerank", ""])
def test_a_degraded_part_must_be_one_query_names_and_never_the_model(part: str) -> None:
    with pytest.raises(ValidationError):
        DoneEvent.model_validate(
            {"degraded": (part,), "invalid_citations": 0, "cited": (), "finish": "stop"}
        )
    with pytest.raises(ValidationError):
        MetaEvent.model_validate({"request_id": "r", "products": (), "degraded": (part,)})


def test_a_finish_code_must_be_one_the_client_knows() -> None:
    with pytest.raises(ValidationError):
        DoneEvent.model_validate(
            {"degraded": (), "invalid_citations": 0, "cited": (), "finish": "error"}
        )


def test_passage_numbers_start_at_one() -> None:
    with pytest.raises(ValidationError):
        CitationEvent(n=0, doc_id="d", chunk_idx=0, point_id="p", at=0)
    with pytest.raises(ValidationError):
        MetaProduct(doc_id="d", title="t", brand=None, color=None, ns=(0,))
    with pytest.raises(ValidationError):
        MetaProduct(doc_id="d", title="t", brand=None, color=None, ns=())
    with pytest.raises(ValidationError):
        DoneEvent(degraded=(), invalid_citations=0, cited=(0,), finish="stop")


def test_a_place_in_the_text_and_a_chunk_index_cannot_be_negative() -> None:
    with pytest.raises(ValidationError):
        CitationEvent(n=1, doc_id="d", chunk_idx=0, point_id="p", at=-1)
    with pytest.raises(ValidationError):
        CitationEvent(n=1, doc_id="d", chunk_idx=-1, point_id="p", at=0)
    with pytest.raises(ValidationError):
        DoneEvent(degraded=(), invalid_citations=-1, cited=(), finish="stop")


def test_a_token_and_a_request_id_cannot_be_empty() -> None:
    with pytest.raises(ValidationError):
        TokenEvent(text="")
    with pytest.raises(ValidationError):
        MetaEvent(request_id="", products=(), degraded=())


def test_an_event_takes_no_field_it_does_not_define() -> None:
    with pytest.raises(ValidationError):
        TokenEvent.model_validate({"text": "x", "html": "<b>"})
