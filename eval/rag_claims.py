"""Tier 1 of the citation check: the free test that runs offline on every recorded answer.

An answer is a few sentences, and a sentence says where it comes from with a marker like `[2]`.
Tier 1 asks one cheap question of each marked piece (a claim): do the numbers and the names it
states appear in the passage it cites? It reads only a record of the audit file (the prompt the
model saw, the raw answer it wrote), so it needs no model and costs nothing.

It is a floor, not a verdict. It cannot catch a paraphrase that shares no word with the passage,
a number that exists in the passage but belongs to another attribute, a negation or a comparison
turned the wrong way, a real unit conversion such as cm to inches (it raises a false alarm), or a
sentence with no marker at all (it counts those and says so). A claim with no number and no name
has no verdict either way. Two names of one unit (`lb`, `pound`, `pounds`) are one unit, the
answer's own words about the passages ("Passage 2 is") are not facts, and a size written `30x40`
is two numbers.
"""

# the flow of one run, from the audit record to the counts
#
#   check_record(record)                one recorded answer, the only reader of a record
#     passages_of_prompt(prompt, n)     the numbered passages the model saw, read from the prompt
#     claims_of_response(response, n)   the answer cut into claims (text and its markers)
#     check_claim(claim, passages)      once for each claim
#       facts_of_claim(claim text)      the numbers and names the claim states
#         numbers_in(claim text)
#       numbers_in(passage text)        the same reader on the passages, so both sides match
#
#   summarize(checks, unusable)         adds up the checks of many answers into counts and rates
#
# why it is built this way
#   passages come first because the parser needs the passage count to tell a valid marker from an
#   invalid one, and the claims need the parser. check_claim comes last because it needs both.
#   numbers_in reads the claim and the passage with the same rules, otherwise "1,500" in one and
#   "1500" in the other would never match. only check_record touches an AuditRecord, every other
#   function takes plain strings and numbers, so a test needs no record and no flow. any step that
#   finds a record it cannot read raises RecordNotUsable, the caller counts it and goes on.

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from services.rag.audit import AuditOutcome, AuditRecord
from services.rag.context import PASSAGES_END, PASSAGES_START
from services.rag.parser import CitationParser, ParsedCitation, ParsedText

type ClaimVerdict = Literal["pass", "fail", "no_facts"]

# a number is only joined to a unit when the word after it is in this list. a guess, written
# for shopping text; a unit that is missing here only makes the fact a bare number (less strict)
UNITS = frozenset(
    {
        "%", "°", "mm", "cm", "m", "km", "in", "inch", "inches", "ft", "feet", "yd",
        "mg", "g", "kg", "oz", "lb", "lbs", "ounce", "ounces", "pound", "pounds",
        "ml", "cl", "l", "gal", "v", "w", "kw", "mah", "wh", "kwh", "mb", "gb", "tb",
        "hz", "khz", "mhz", "ghz", "pack", "packs", "pc", "pcs", "piece", "pieces",
        "ct", "count", "pair", "pairs", "hr", "hrs", "hour", "hours", "min", "mins",
        "minute", "minutes", "year", "years", "month", "months", "degree", "degrees", "foot",
    }
)  # fmt: skip

# the names of one unit are written as the first one of their group, so "5 pounds" in a claim finds
# "5 lb" in a passage. only names of the same unit are here, a conversion (cm to inches) is not
UNIT_CANONICAL = {
    "inch": "in", "inches": "in", "lbs": "lb", "pound": "lb", "pounds": "lb", "ounce": "oz",
    "ounces": "oz", "feet": "ft", "foot": "ft", "degree": "°", "degrees": "°", "pcs": "pc",
    "piece": "pc", "pieces": "pc", "packs": "pack", "pairs": "pair", "hrs": "hr", "hour": "hr",
    "hours": "hr", "mins": "min", "minute": "min", "minutes": "min", "years": "year",
    "months": "month", "count": "ct",
}  # fmt: skip

# one line of a passage in the prompt starts with its number in square brackets
PASSAGE_LINE = re.compile(r"\[(\d+)\] ")
# a sentence ends at . ! or ? before a space or the end, or at a new line. "3.5" has no space
# after the point, so it does not end one
SENTENCE = re.compile(r".+?(?:[.!?]+(?=\s|$)|\n|$)", re.DOTALL)
# a number: an optional currency sign, then digits with points or commas inside, not glued to
# the end of a word ("A4") or to a longer number
NUMBER = re.compile(r"(?:([$€£])\s?)?(?<![\w.,])(\d+(?:[.,]\d+)*)")
# what follows a number: an optional space or hyphen and a word (or % or a degree sign)
AFTER_NUMBER = re.compile(r"([\s-]?)(%|°|[^\W\d_]+)")
WORD = re.compile(r"\w+")
# the words that open a sentence without being a name. only these are skipped at the start of
# a sentence, any other capitalised first word (a brand, a product) is checked. a guess
SENTENCE_OPENERS = frozenset(
    {
        "the", "it", "its", "this", "these", "both", "they", "we", "a", "an", "and", "but", "so",
        "if", "no", "yes", "none", "neither", "note", "another", "other", "some", "all", "what",
        "made",
    }
)  # fmt: skip
# the answer's own words about the passages, never facts about a product ("Passage 2 is a ...")
LISTING_WORDS = frozenset({"passage", "passages", "listing", "listings"})
# "passage 2", "passage #2", "listings 1 and 3", "passages 1, 2 and 3": the numbers are passage
# numbers, not quantities
LISTING_REFERENCE = re.compile(
    r"\b(?:passages?|listings?)\s*#?\d+(?:\s*(?:,|and|&)\s*\d+)*", re.IGNORECASE
)
# the x of a size: after a digit or an inch mark, before a digit ("30x40", "2.4 x1.1x 0.2", 30"x40")
DIMENSION_X = re.compile(r"(?<=[\d\"'\u201d\u2033])\s*[x\u00d7](?=\s*\d)")


class RecordNotUsable(Exception):
    """A recorded answer cannot be checked: no answer, or a prompt that does not match."""


@dataclass(frozen=True)
class Fact:
    """Something a claim states that the passage must also state."""

    kind: Literal["number", "name"]
    # a number as digits (1500, 3.5), a name in lower case
    value: str
    # for a number only: "mm", "$", "" when it has no known unit
    unit: str = ""


@dataclass(frozen=True)
class Claim:
    """A piece of the answer and the passages that its marker (or markers) cite."""

    text: str
    # the cited passage numbers, each once, in the order written
    numbers: tuple[int, ...]
    # the claim begins where its sentence begins, so its first capital letter is grammar
    starts_sentence: bool


@dataclass(frozen=True)
class ClaimsOfAnswer:
    claims: tuple[Claim, ...]
    sentences: int
    # sentences with no valid marker at all
    unmarked_sentences: int
    # sentences that have a marker and also text after the last one, text no claim covers
    uncited_tails: int
    valid_markers: int
    invalid_markers: int


@dataclass(frozen=True)
class ClaimCheck:
    claim: Claim
    facts: tuple[Fact, ...]
    # the facts that no cited passage contains
    missing: tuple[Fact, ...]
    verdict: ClaimVerdict


@dataclass(frozen=True)
class AnswerCheck:
    request_id: str
    outcome: AuditOutcome
    claim_checks: tuple[ClaimCheck, ...]
    sentences: int
    unmarked_sentences: int
    uncited_tails: int
    valid_markers: int
    invalid_markers: int


@dataclass(frozen=True)
class TierOneSummary:
    """Counts over many answers. A rate is None when its denominator is zero."""

    answers: int
    # records that could not be checked, counted by the caller
    unusable: int
    claims: int
    passed: int
    failed: int
    without_facts: int
    # passed / (passed + failed): the claims that had something to check
    pass_rate: float | None
    sentences: int
    unmarked_sentences: int
    unmarked_share: float | None
    uncited_tails: int
    # uncited tails / the sentences that have a marker
    uncited_tail_share: float | None
    valid_markers: int
    invalid_markers: int
    invalid_marker_rate: float | None


# what it does: finds the block of passages inside the recorded prompt and returns it as a map
# from passage number to passage text.
# steps: find the opening line, find the closing line, walk the lines in between. a line that
# starts with the next number ([1], then [2]) opens a passage, any other line is more text of
# the passage before it.
# example: "[1] Nike Pegasus, 10 mm drop\n[2] Adidas Ultraboost" becomes
# {1: "Nike Pegasus, 10 mm drop", 2: "Adidas Ultraboost"}
# why it reads the prompt and not the kept chunks: the prompt is what the model really saw, so
# the check is against the same text the model had. it raises RecordNotUsable when the block
# is missing or the count does not match, so a wrong record is never checked against wrong text.
def passages_of_prompt(prompt: str, passage_count: int) -> dict[int, str]:
    """Read the numbered passages back out of a recorded prompt.

    The prompt is the rules, our opening line, one `[n] text` entry per passage, our closing line
    and the question. A passage text may span lines, so a line belongs to the passage before it
    unless it starts with the next expected number: the cleaning of product text rewrites every
    `[digits]` in it, so a seller can never write one. The question comes after the closing
    line and is never read, so it cannot add passages.
    """
    opening = prompt.find(PASSAGES_START + "\n")
    if opening == -1:
        raise RecordNotUsable("the prompt has no passages block")
    body_start = opening + len(PASSAGES_START) + 1
    closing = prompt.find("\n" + PASSAGES_END, body_start)
    if closing == -1:
        raise RecordNotUsable("the passages block is not closed")
    passages: dict[int, list[str]] = {}
    for line in prompt[body_start:closing].split("\n"):
        match = PASSAGE_LINE.match(line)
        if match and int(match.group(1)) == len(passages) + 1:
            passages[len(passages) + 1] = [line[match.end() :]]
        elif passages:
            passages[len(passages)].append(line)
        else:
            raise RecordNotUsable("text before the first numbered passage")
    if len(passages) != passage_count:
        raise RecordNotUsable(f"the prompt has {len(passages)} passages, expected {passage_count}")
    return {number: "\n".join(lines) for number, lines in passages.items()}


# what it does: turns the raw answer into claims, and counts what it cannot turn into a claim.
# steps: 1 run the live CitationParser, it gives the clean text and the markers with their
# position. 2 cut the clean text into sentences. 3 for each sentence, collect its markers and
# group the ones side by side. 4 each group gets the text before it as its claim (the text from
# the sentence start, or from the marker before). 5 count the sentence as unmarked if it has no
# marker, and count a tail if text is left after the last marker.
# example: "Nike is light [1] and has a 12 mm drop [2]. Fine." gives two claims ("Nike is light"
# cites 1, "and has a 12 mm drop" cites 2), two sentences, one unmarked ("Fine."), no tail.
# why it reuses the live parser: the client saw exactly this text and these markers, a second
# parser could disagree with it. the counts (unmarked, tail, invalid) are returned next to the
# claims so the summary shows what the check did not cover, not only what it passed.
def claims_of_response(response: str, passage_count: int) -> ClaimsOfAnswer:
    """Split a raw answer into claims, one for each marker (or group of markers side by side).

    The answer goes through the same parser the client's stream went through, so markers are
    found, validated and removed exactly as the client saw it. The clean text is cut into
    sentences. In a sentence, the text from the start (or from the marker before) up to a marker
    is the claim of that marker. Markers side by side (`[1][2]`, `[1] [2]`) share one claim. A
    marker at the very start of a sentence takes the text after it. Text after the last marker
    of a sentence belongs to no claim. A sentence with no valid marker is counted, not checked.
    """
    parser = CitationParser(passage_count)
    items = parser.feed(response) + parser.finish()
    text = "".join(item.text for item in items if isinstance(item, ParsedText))
    markers = [(item.at, item.n) for item in items if isinstance(item, ParsedCitation)]

    claims: list[Claim] = []
    sentences = 0
    unmarked_sentences = 0
    uncited_tails = 0
    for match in SENTENCE.finditer(text):
        raw = match.group()
        if not raw.strip():
            continue
        sentences += 1
        start = match.start() + len(raw) - len(raw.lstrip())
        end = match.start() + len(raw.rstrip())
        # the markers of this sentence, side by side ones grouped: (position, passage numbers)
        groups: list[tuple[int, list[int]]] = []
        for at, number in markers:
            if start <= at <= end:
                if groups and groups[-1][0] == at:
                    if number not in groups[-1][1]:
                        groups[-1][1].append(number)
                else:
                    groups.append((at, [number]))
        if not groups:
            unmarked_sentences += 1
            continue
        cursor = start
        # how far into the sentence the claims have read, what lies after it is the tail
        read_to = start
        for index, (at, numbers) in enumerate(groups):
            before = text[cursor:at].strip()
            if before or index > 0:
                claim_text = before
                read_to = at
            else:
                following = groups[1][0] if len(groups) > 1 else end
                claim_text = text[at:following].strip()
                read_to = following
            claims.append(Claim(claim_text, tuple(numbers), starts_sentence=index == 0))
            cursor = at
        # a tail is text with a letter or a digit in it, a closing full stop is not one
        if any(character.isalnum() for character in text[read_to:end]):
            uncited_tails += 1
    return ClaimsOfAnswer(
        claims=tuple(claims),
        sentences=sentences,
        unmarked_sentences=unmarked_sentences,
        uncited_tails=uncited_tails,
        valid_markers=len(markers),
        invalid_markers=parser.invalid_citations,
    )


# what it does: finds every number in a text and returns it as a Fact with its position and unit.
# steps: normalise the text, find number shapes with the NUMBER pattern, write each one the same
# way (remove thousand commas, turn a decimal comma into a point, drop trailing zeros), then
# join the unit that follows it if the unit is in UNITS, or skip it if letters are glued to it.
# example: "Costs $1,500, 10.0 mm wide, 3rd place" gives (1500, unit "$"), (10, unit "mm") and no
# fact for "3rd".
# why one function for both sides: the claim and the passage are read by the same rules, so the
# same quantity always becomes the same Fact. the position is returned so facts_of_claim can
# keep the order in which the claim wrote them.
def numbers_in(text: str) -> list[tuple[int, Fact]]:
    """The numbers of a text with their position, written one way and joined to their unit.

    The text is normalised first (compatibility forms such as full width digits become plain
    ones, letters lower case). `1,500` is 1500, `3,5` is 3.5, `10.0` is 10. A unit counts when it
    is in `UNITS` (`10 mm` and `10mm` are the same fact); a currency sign before the number is
    its unit. Digits glued to other letters (`3rd`, `4k`) are part of a word, not a number.
    """
    normalised = unicodedata.normalize("NFKC", text).casefold()
    # the x of a size is blanked with spaces of its own length (the positions stay), so "30x40"
    # reads as 30 and 40 and not as the digits of a word
    normalised = DIMENSION_X.sub(lambda match: " " * len(match.group()), normalised)
    numbers: list[tuple[int, Fact]] = []
    for match in NUMBER.finditer(normalised):
        value = match.group(2)
        if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", value):
            value = value.replace(",", "")
        else:
            value = value.replace(",", ".")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        unit = match.group(1) or ""
        following = AFTER_NUMBER.match(normalised, match.end())
        if following and not unit:
            if following.group(2) in UNITS:
                unit = UNIT_CANONICAL.get(following.group(2), following.group(2))
            elif not following.group(1):
                # letters glued to the digits: "3rd", "4k", "5xl"
                continue
        numbers.append((match.start(), Fact("number", value, unit)))
    return numbers


# what it does: lists what a claim states that a passage must also state, numbers and names.
# steps: take the numbers from numbers_in, add every capitalised word of two letters or more as
# a name (skipping the first word of the sentence only when it is in SENTENCE_OPENERS), sort by
# position, drop repeats.
# example: ("Adidas has a 12 mm drop", starts_sentence=True) gives name "adidas" and number 12 mm.
# ("The shoe has 12 mm", True) gives only the number, because "The" is a common opener.
# why names are a plain capital letter test: it needs no model and no dictionary. it can be
# wrong in both directions (a lower case brand is missed, a sentence opener not in the list is
# taken as a name), which is why the module is called a floor and the list is one constant.
def facts_of_claim(text: str, starts_sentence: bool) -> tuple[Fact, ...]:
    """The numbers and the names a claim states, each once, in the order they are written.

    A name is a word that starts with a capital letter and has two letters or more (`Nike`,
    `USB`). The first word of a sentence, or a word after a colon, is skipped only when it is one
    of the common words in `SENTENCE_OPENERS` (`The`, `It`, `Note`): a capital there is grammar.
    Any other first word, such as a brand, is a name and is checked. The words of `LISTING_WORDS`
    and the numbers after them ("Passage 2") say which passage, not what a product is, so they
    are not facts.
    """
    # a reference to a passage ("Passage 2") is blanked with spaces of its own length first
    blanked = LISTING_REFERENCE.sub(lambda match: " " * len(match.group()), text)
    found = list(numbers_in(blanked))
    normalised = unicodedata.normalize("NFKC", blanked)
    for index, word in enumerate(WORD.finditer(normalised)):
        lowered = word.group().casefold()
        # a capital after a colon opens a phrase, as the start of a sentence does
        opens_phrase = (starts_sentence and index == 0) or (
            ":" in normalised[max(0, word.start() - 4) : word.start()]
        )
        if (
            word.group()[0].isupper()
            and len(word.group()) >= 2
            and lowered not in LISTING_WORDS
            and not (opens_phrase and lowered in SENTENCE_OPENERS)
        ):
            found.append((word.start(), Fact("name", lowered)))
    facts: list[Fact] = []
    for _, fact in sorted(found, key=lambda pair: pair[0]):
        if fact not in facts:
            facts.append(fact)
    return tuple(facts)


# what it does: gives one claim a verdict, pass, fail or no_facts.
# steps: get the facts of the claim (none means no_facts), collect the numbers and the words of
# every passage the claim cites, then look each fact up. a name must be a whole word in the
# passages. a number with a unit must match value and unit. a number without a unit matches the
# value with any unit. every fact not found goes in missing, any missing fact means fail.
# example: claim "Nike has a 12 mm drop" citing [1] = "Nike Pegasus, 10 mm drop": name nike is
# found, number 12 mm is not, so the verdict is fail and missing is (12 mm).
# why no_facts is its own verdict and not a pass: a claim with no number and no name proves
# nothing, counting it as a pass would make the pass rate look better than the evidence.
def check_claim(claim: Claim, passages: Mapping[int, str]) -> ClaimCheck:
    """Test that every fact of the claim is in one of the passages it cites.

    A number written with a unit needs the same number with the same unit (`lb`, `pound` and
    `pounds` are one unit, `lb` and `oz` are not). A number written without one matches that
    number with any unit or none, and only as a whole number (`10` is not found in `100`). A name
    matches a whole word in any case. With two passages cited side by side a fact may be in
    either one.
    """
    facts = facts_of_claim(claim.text, claim.starts_sentence)
    if not facts:
        return ClaimCheck(claim, (), (), "no_facts")
    cited_texts = []
    for number in claim.numbers:
        if number not in passages:
            raise RecordNotUsable(f"the claim cites passage {number}, which is not in the prompt")
        cited_texts.append(passages[number])
    values: set[str] = set()
    values_with_unit: set[tuple[str, str]] = set()
    words: set[str] = set()
    for cited in cited_texts:
        for _, passage_fact in numbers_in(cited):
            values.add(passage_fact.value)
            if passage_fact.unit:
                values_with_unit.add((passage_fact.value, passage_fact.unit))
        words.update(WORD.findall(unicodedata.normalize("NFKC", cited).casefold()))
    missing = []
    for fact in facts:
        if fact.kind == "name":
            found = fact.value in words
        elif fact.unit:
            found = (fact.value, fact.unit) in values_with_unit
        else:
            found = fact.value in values
        if not found:
            missing.append(fact)
    return ClaimCheck(claim, facts, tuple(missing), "fail" if missing else "pass")


# what it does: the orchestrator. it checks one recorded answer from start to end.
# steps: refuse a record where no model was called (no prompt or no response), read the passages
# from the prompt, cut the response into claims, check each claim, and return the verdicts with
# the counts of the answer.
# example: a record with response "Nike is light [1]." and a prompt that holds "[1] Nike Pegasus"
# returns one claim check with the verdict pass.
# why it is the only function that takes an AuditRecord: the rest work on strings, so they are
# easy to test and to reuse. the caller catches RecordNotUsable and counts the record as unusable,
# one bad record never stops a run over thousands.
def check_record(record: AuditRecord) -> AnswerCheck:
    """Check one recorded answer against the passages in its own recorded prompt."""
    if record.prompt is None or record.response is None:
        raise RecordNotUsable("no model was called for this request")
    passages = passages_of_prompt(record.prompt, len(record.kept))
    answer = claims_of_response(record.response, len(passages))
    return AnswerCheck(
        request_id=record.request_id,
        outcome=record.outcome,
        claim_checks=tuple(check_claim(claim, passages) for claim in answer.claims),
        sentences=answer.sentences,
        unmarked_sentences=answer.unmarked_sentences,
        uncited_tails=answer.uncited_tails,
        valid_markers=answer.valid_markers,
        invalid_markers=answer.invalid_markers,
    )


# what it does: adds up the answer checks of a whole run into counts and rates.
# steps: gather the verdicts, count pass, fail and no_facts, add the sentence, tail and marker
# counts, then divide. a rate whose denominator is zero is None, not 0, so "nothing to measure"
# never looks like "everything failed".
# example: 3 passes and 1 fail give pass_rate 0.75. the no_facts claims are not in the rate.
# why the unusable count comes from the caller: a record that could not be read never became an
# AnswerCheck, so only the caller knows how many there were. it is carried through so a run that
# lost half its records cannot look healthy.
def summarize(checks: Sequence[AnswerCheck], unusable: int) -> TierOneSummary:
    """Add up the checks of many answers."""
    verdicts = [claim_check.verdict for check in checks for claim_check in check.claim_checks]
    passed = verdicts.count("pass")
    failed = verdicts.count("fail")
    sentences = sum(check.sentences for check in checks)
    unmarked = sum(check.unmarked_sentences for check in checks)
    tails = sum(check.uncited_tails for check in checks)
    valid = sum(check.valid_markers for check in checks)
    invalid = sum(check.invalid_markers for check in checks)
    return TierOneSummary(
        answers=len(checks),
        unusable=unusable,
        claims=len(verdicts),
        passed=passed,
        failed=failed,
        without_facts=verdicts.count("no_facts"),
        pass_rate=passed / (passed + failed) if passed + failed else None,
        sentences=sentences,
        unmarked_sentences=unmarked,
        unmarked_share=unmarked / sentences if sentences else None,
        uncited_tails=tails,
        uncited_tail_share=tails / (sentences - unmarked) if sentences > unmarked else None,
        valid_markers=valid,
        invalid_markers=invalid,
        invalid_marker_rate=invalid / (valid + invalid) if valid + invalid else None,
    )
