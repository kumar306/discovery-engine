"""Turns the pieces of text the model streams into text for the client plus citations.

The model writes markers like `[2]` inside its answer. The client must never see them: each one
is removed from the text and, when it names a numbered passage, becomes a citation at the place
it stood. Pieces of text arrive cut anywhere, so a marker can be split across pieces, and the
parser keeps back the few characters that could still become a marker. Nothing here calls the
network or the model, and it does not know what a passage is, only how many there are.
"""

from dataclasses import dataclass

# a marker is `[`, one to four of these digits, `]`. ASCII only: str.isdigit() accepts characters
# such as the superscript two, which int() cannot read
MARKER_DIGITS = "0123456789"
MARKER_MAX_DIGITS = 4

type ParsedItem = ParsedText | ParsedCitation


@dataclass(frozen=True)
class ParsedText:
    """Text for the client, markers already removed. Never empty."""

    text: str


@dataclass(frozen=True)
class ParsedCitation:
    """A valid marker that was removed. The client pins a badge for `n` at character `at`."""

    n: int
    # characters (Unicode code points, what len() gives) of text already sent to the client,
    # counted after the removals and before this marker
    at: int


class CitationParser:
    """One parser per answer: `feed` every piece in order, then `finish` once.

    A marker is valid when its number is between 1 and `chunk_count`. A valid marker becomes a
    ParsedCitation, an invalid one (`[7]` with 3 passages, `[0]`) is removed and counted, and the
    stream goes on. Anything else that only looks like a marker (`[abc]`, `[1, 2]`, `[12345]`, a
    lone `[`) is plain text and passes through untouched.

    Spaces around a removed marker: the single space directly before it goes with it, so
    `light [1].` becomes `light.` and `light [1] and` becomes `light and`. If the marker then
    stands at the start of the text or of a line, the single space after it goes too. That is why
    a space is held back until the next character shows whether a marker follows.
    """

    def __init__(self, chunk_count: int) -> None:
        if chunk_count < 1:
            raise ValueError(
                "chunk_count must be at least 1, a flow without passages has no model call"
            )
        self._chunk_count = chunk_count
        # characters of text sent to the client so far
        self._emitted = 0
        # one space seen and not sent yet, because a marker may follow it
        self._held_space = False
        # the start of a possible marker: "" or `[` followed by digits, never longer than 5
        self._candidate = ""
        # nothing sent yet, or the last character sent was a newline
        self._at_line_start = True
        # a marker was just removed at the start of a line, so a single space after it is dropped
        self._drop_next_space = False
        self._invalid_citations = 0

    @property
    def invalid_citations(self) -> int:
        return self._invalid_citations

    def feed(self, piece: str) -> list[ParsedItem]:
        """Read one piece of the answer, return what can be sent now, in order."""
        items: list[ParsedItem] = []
        # text for the client that is not in an item yet
        text_to_send = ""
        for character in piece:
            if self._candidate:
                digits_so_far = len(self._candidate) - 1
                if character in MARKER_DIGITS and digits_so_far < MARKER_MAX_DIGITS:
                    self._candidate += character
                    continue
                if character == "]" and digits_so_far >= 1:
                    number = int(self._candidate[1:])
                    self._candidate = ""
                    # the single space before the marker goes with it
                    self._held_space = False
                    # nothing is left to the left of it, so the space after it goes too
                    self._drop_next_space = self._at_line_start
                    if 1 <= number <= self._chunk_count:
                        if text_to_send:
                            items.append(ParsedText(text_to_send))
                            self._emitted += len(text_to_send)
                            text_to_send = ""
                        items.append(ParsedCitation(number, self._emitted))
                    else:
                        self._invalid_citations += 1
                    continue
                # not a marker: what was held is plain text, and this character is read again
                # below, it may be a space or the start of another candidate
                if self._held_space:
                    text_to_send += " "
                    self._held_space = False
                text_to_send += self._candidate
                self._candidate = ""
                self._at_line_start = False
                self._drop_next_space = False

            if character == "[":
                self._candidate = "["
            elif character == " ":
                if self._drop_next_space:
                    self._drop_next_space = False
                else:
                    if self._held_space:
                        text_to_send += " "
                        self._at_line_start = False
                    self._held_space = True
            else:
                if self._held_space:
                    text_to_send += " "
                    self._held_space = False
                text_to_send += character
                self._at_line_start = character == "\n"
                self._drop_next_space = False

        if text_to_send:
            items.append(ParsedText(text_to_send))
            self._emitted += len(text_to_send)
        return items

    def finish(self) -> list[ParsedItem]:
        """The stream ended: a held space and an unfinished marker are plain text after all."""
        released_text = (" " if self._held_space else "") + self._candidate
        self._held_space = False
        self._candidate = ""
        if not released_text:
            return []
        self._emitted += len(released_text)
        return [ParsedText(released_text)]
