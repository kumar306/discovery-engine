import pytest

from services.rag.llm import Prompt, StubLlm
from services.rag.parser import CitationParser, ParsedCitation, ParsedItem, ParsedText

# the model's answer of the worked example in the spec, and what the client must end up with
WORKED_EXAMPLE = (
    "The Nike Pegasus 41 weighs 240 g [1] and has a lightweight mesh upper [2]. "
    "The Adidas Adizero has a firm foam sole [3]."
)
WORKED_EXAMPLE_TEXT = (
    "The Nike Pegasus 41 weighs 240 g and has a lightweight mesh upper. "
    "The Adidas Adizero has a firm foam sole."
)


def read(pieces: list[str], chunk_count: int = 3) -> tuple[str, list[tuple[int, int]], int]:
    """Feed every piece, finish, and return (text for the client, [(n, at)], invalid count)."""
    parser = CitationParser(chunk_count)
    items: list[ParsedItem] = []
    for piece in pieces:
        items += parser.feed(piece)
    items += parser.finish()
    text = "".join(item.text for item in items if isinstance(item, ParsedText))
    citations = [(item.n, item.at) for item in items if isinstance(item, ParsedCitation)]
    return text, citations, parser.invalid_citations


# ---- the worked example ----------------------------------------------------------------------


def test_the_worked_example_of_the_spec_piece_by_piece() -> None:
    parser = CitationParser(3)
    assert parser.feed("The Nike Pegasus 41 weighs 240 g [") == [
        ParsedText("The Nike Pegasus 41 weighs 240 g")
    ]
    assert parser.feed(
        "1] and has a lightweight mesh upper [2]. The Adidas Adizero has a firm foam sole [3]."
    ) == [
        ParsedCitation(1, 32),
        ParsedText(" and has a lightweight mesh upper"),
        ParsedCitation(2, 65),
        ParsedText(". The Adidas Adizero has a firm foam sole"),
        ParsedCitation(3, 106),
        ParsedText("."),
    ]
    assert parser.finish() == []
    assert parser.invalid_citations == 0


# ---- whole texts: removal, offsets, the whitespace rule --------------------------------------

WHOLE_TEXTS = [
    # a marker at the end of a clause takes the space before it
    ("light [1].", 3, "light.", [(1, 5)], 0),
    ("light [1] and", 3, "light and", [(1, 5)], 0),
    ("Yes [1]", 3, "Yes", [(1, 3)], 0),
    # no space before it: nothing to take
    ("light[1] and", 3, "light and", [(1, 5)], 0),
    # at the start of the text or of a line the space after it goes instead
    ("[1] Nike is light", 3, "Nike is light", [(1, 0)], 0),
    ("first.\n[2] Second.", 3, "first.\nSecond.", [(2, 7)], 0),
    (" [1] b", 3, "b", [(1, 0)], 0),
    ("a \n[1] b", 3, "a \nb", [(1, 3)], 0),
    ("a [1]\n[2] b", 3, "a\nb", [(1, 1), (2, 2)], 0),
    # markers in a row
    ("[1][2] x", 3, "x", [(1, 0), (2, 0)], 0),
    ("[1] [2] x", 3, "x", [(1, 0), (2, 0)], 0),
    ("a [1][2].", 3, "a.", [(1, 1), (2, 1)], 0),
    ("a [1] [2].", 3, "a.", [(1, 1), (2, 1)], 0),
    ("one [1] two [2] three [3].", 3, "one two three.", [(1, 3), (2, 7), (3, 13)], 0),
    ("x [1] y [1]", 3, "x y", [(1, 1), (1, 3)], 0),
    # only one space goes, and only a space (not a tab)
    ("a  [1]", 3, "a ", [(1, 2)], 0),
    ("a\t[1]", 3, "a\t", [(1, 2)], 0),
    # the flag that drops the space after a marker ends with the next character
    ("[1]x y", 3, "x y", [(1, 0)], 0),
    ("[1][abc] x", 3, "[abc] x", [(1, 0)], 0),
    ("[1][ x", 3, "[ x", [(1, 0)], 0),
    ("[1]  x", 3, " x", [(1, 0)], 0),
    # what was sent decides whether a marker is at the start of a line
    ("[ [1] x", 3, "[ x", [(1, 1)], 0),
    ("\n  [1] x", 3, "\n  x", [(1, 2)], 0),
    # offsets count characters, not bytes and not UTF-16 units
    ("\U0001f600\U0001f600 [1] ok", 3, "\U0001f600\U0001f600 ok", [(1, 2)], 0),
    ("Köln ist nah [2]", 3, "Köln ist nah", [(2, 12)], 0),
    # the worked example
    (WORKED_EXAMPLE, 3, WORKED_EXAMPLE_TEXT, [(1, 32), (2, 65), (3, 106)], 0),
]


@pytest.mark.parametrize(("text", "chunk_count", "expected", "citations", "invalid"), WHOLE_TEXTS)
def test_markers_are_removed_with_the_right_spaces_and_offsets(
    text: str,
    chunk_count: int,
    expected: str,
    citations: list[tuple[int, int]],
    invalid: int,
) -> None:
    assert read([text], chunk_count) == (expected, citations, invalid)


# ---- valid and invalid numbers ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "chunk_count", "citations", "invalid"),
    [
        ("[1]", 3, [(1, 0)], 0),
        ("[3]", 3, [(3, 0)], 0),
        ("[4]", 3, [], 1),
        ("[0]", 3, [], 1),
        ("[10]", 9, [], 1),
        ("[10]", 10, [(10, 0)], 0),
        ("[1234]", 3, [], 1),
        ("[0001]", 3, [(1, 0)], 0),
        ("[2]", 1, [], 1),
    ],
)
def test_a_number_is_valid_from_one_to_the_number_of_passages(
    text: str, chunk_count: int, citations: list[tuple[int, int]], invalid: int
) -> None:
    assert read([text], chunk_count) == ("", citations, invalid)


def test_an_invalid_marker_is_removed_counted_and_the_stream_goes_on() -> None:
    assert read(["x [7] y [1] z [9]"]) == ("x y z", [(1, 3)], 2)


# ---- what only looks like a marker ------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "[12345]",
        "[00001]",
        "[abc]",
        "[1, 2]",
        "[]",
        "[ 1]",
        "[1 ]",
        "1]",
        "[[",
        "see [x] and [",
        "[1",
        "[1234",
        # digits of other scripts: str.isdigit() would take these and int() would fail on one.
        # Arabic indic three, superscript two, full width one
        "[" + chr(0x0663) + "]",
        "[" + chr(0x00B2) + "]",
        "[" + chr(0xFF11) + "]",
    ],
)
def test_text_that_only_looks_like_a_marker_passes_through_untouched(text: str) -> None:
    assert read([text]) == (text, [], 0)


def test_a_long_run_of_brackets_is_sent_on_and_never_piles_up() -> None:
    parser = CitationParser(3)
    sent = 0
    for _ in range(1000):
        sent += sum(len(item.text) for item in parser.feed("[") if isinstance(item, ParsedText))
    # only the last [ is still held, each earlier one ended its own candidate and was sent
    assert sent == 999


def test_a_candidate_that_fails_is_sent_with_the_space_in_front_of_it() -> None:
    assert read(["see [abc] now"]) == ("see [abc] now", [], 0)


def test_a_failed_candidate_does_not_hide_the_next_marker() -> None:
    # the second [ ends the first candidate and starts the next one
    assert read(["[[1]"]) == ("[", [(1, 1)], 0)
    assert read(["[1[2]"]) == ("[1", [(2, 2)], 0)


@pytest.mark.parametrize(
    "text", ["  two  spaces  ", "line one\nline two", "a b  c", "tabs\tand more"]
)
def test_text_without_markers_is_never_changed(text: str) -> None:
    assert read([text]) == (text, [], 0)
    assert read(list(text)) == (text, [], 0)


# ---- what is held back, and released ---------------------------------------------------------


def test_a_space_is_held_back_until_the_next_character() -> None:
    parser = CitationParser(3)
    assert parser.feed("light ") == [ParsedText("light")]
    assert parser.feed("and") == [ParsedText(" and")]


def test_a_held_space_is_released_when_the_stream_ends() -> None:
    parser = CitationParser(3)
    assert parser.feed("done ") == [ParsedText("done")]
    assert parser.finish() == [ParsedText(" ")]


def test_the_start_of_a_marker_is_held_back_and_released_when_the_stream_ends() -> None:
    parser = CitationParser(3)
    assert parser.feed("see [1") == [ParsedText("see")]
    assert parser.finish() == [ParsedText(" [1")]


def test_a_candidate_is_released_as_soon_as_a_character_cannot_continue_it() -> None:
    parser = CitationParser(3)
    assert parser.feed("[1234") == []
    assert parser.feed("5") == [ParsedText("[12345")]
    assert parser.feed("[1x") == [ParsedText("[1x")]


def test_finish_with_nothing_held_returns_nothing() -> None:
    parser = CitationParser(3)
    assert parser.feed("done") == [ParsedText("done")]
    assert parser.finish() == []


def test_what_finish_released_is_not_released_again() -> None:
    parser = CitationParser(3)
    assert parser.feed("see [1") == [ParsedText("see")]
    assert parser.finish() == [ParsedText(" [1")]
    assert parser.finish() == []


def test_text_sent_by_finish_counts_for_later_offsets() -> None:
    parser = CitationParser(3)
    parser.feed("a ")
    parser.finish()
    assert parser.feed("[1]") == [ParsedCitation(1, 2)]


# ---- a piece can be cut anywhere --------------------------------------------------------------

SPLIT_CASES = [(text, chunk_count) for text, chunk_count, *_ in WHOLE_TEXTS] + [
    ("see [abc] and [1", 3),
    ("[[1]] [12345] [0] [ 1] [1[2]", 3),
    ("a  [1]  [2]  ", 3),
    ("\n[1]\n [2]\n", 3),
]


@pytest.mark.parametrize(("text", "chunk_count"), SPLIT_CASES)
def test_every_two_way_split_gives_the_same_result_as_the_whole_text(
    text: str, chunk_count: int
) -> None:
    whole = read([text], chunk_count)
    for cut in range(len(text) + 1):
        assert read([text[:cut], text[cut:]], chunk_count) == whole, cut


@pytest.mark.parametrize(("text", "chunk_count"), SPLIT_CASES)
def test_one_character_per_piece_gives_the_same_result_as_the_whole_text(
    text: str, chunk_count: int
) -> None:
    assert read(list(text), chunk_count) == read([text], chunk_count)


def test_no_item_is_an_empty_text() -> None:
    parser = CitationParser(3)
    items: list[ParsedItem] = []
    for character in WORKED_EXAMPLE + "  [":
        items += parser.feed(character)
    items += parser.finish()
    assert all(item.text for item in items if isinstance(item, ParsedText))


# ---- the stand in model through the parser ---------------------------------------------------

THREE_PASSAGES = Prompt(text="rules, three numbered passages, the question", chunk_count=3)
STUB_TEXT = (
    "Passage 1 supports the answer. Passage 2 supports the answer. Passage 3 supports the answer."
)


@pytest.mark.parametrize("split_markers", [False, True])
async def test_the_stub_answer_is_parsed_whatever_the_size_of_its_pieces(
    split_markers: bool,
) -> None:
    pieces = [p async for p in StubLlm(split_markers=split_markers).stream(THREE_PASSAGES)]
    assert read(pieces) == (
        STUB_TEXT + " That is the whole answer.",
        [(1, 29), (2, 60), (3, 91)],
        0,
    )


@pytest.mark.parametrize("split_markers", [False, True])
async def test_the_stub_marker_that_does_not_exist_is_removed_and_counted(
    split_markers: bool,
) -> None:
    stub = StubLlm(split_markers=split_markers, invalid_marker=True)
    pieces = [p async for p in stub.stream(THREE_PASSAGES)]
    assert read(pieces) == (
        STUB_TEXT + " Another source says so too. That is the whole answer.",
        [(1, 29), (2, 60), (3, 91)],
        1,
    )


# ---- the constructor -------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_count", [0, -1])
def test_a_parser_needs_at_least_one_passage(chunk_count: int) -> None:
    with pytest.raises(ValueError, match="chunk_count"):
        CitationParser(chunk_count)


def test_a_new_parser_has_counted_nothing() -> None:
    assert CitationParser(3).invalid_citations == 0
