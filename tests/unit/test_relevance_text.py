"""The relevance model's input: the same fields, cleaning and token allocation as its training.

The model only scores well on inputs laid out the way it was trained, so these tests pin the
layout. A word tokenizer stands in for the real one (one word is one token) so the counts are easy
to read; the real tokenizer's ids are compared with the training code outside the repo.
"""

import pytest

from libs.relevance.text import (
    CLS_ID,
    MAX_LEN,
    SEP_ID,
    allocate,
    clean,
    encode,
)

# every field's overhead with a word tokenizer: brand: and colour: are one token each
COST = {"title": 0, "brand": 1, "colour": 1, "bullets": 0, "description": 0}


def test_missing_values_become_empty_and_never_the_word_nan() -> None:
    assert clean("brand", None) == ""
    assert clean("brand", float("nan")) == ""
    assert clean("title", "  two   spaces\n") == "two spaces"


def test_the_description_loses_html_tags_and_entities() -> None:
    assert clean("description", "<p>soft &amp; warm</p>") == "soft & warm"


def test_a_short_product_keeps_every_field_whole() -> None:
    lengths = {"title": 5, "brand": 1, "colour": 1, "bullets": 10, "description": 10}
    assert allocate(lengths, budget=100, cost=COST) == lengths


def test_identity_comes_first_the_title_is_capped_and_refilled_at_the_end() -> None:
    # a long title gets 64 tokens, then brand and colour, then bullets, then the description,
    # and only what is left goes back to the title
    lengths = {"title": 100, "brand": 2, "colour": 2, "bullets": 40, "description": 40}
    given = allocate(lengths, budget=120, cost=COST)
    assert given["brand"] == 2
    assert given["colour"] == 2
    # the bullets fit whole, the description gets the rest: 120 minus title 64, brand 2 + prefix 1 +
    # separator 1, colour the same, bullets 40 + separator 1, the description's separator 1
    assert given["bullets"] == 40
    assert given["description"] == 120 - 64 - 4 - 4 - 41 - 1
    # nothing is left, so the title stays at its cap
    assert given["title"] == 64


def test_the_query_is_never_cut_and_the_input_never_passes_the_limit() -> None:
    query = list(range(10, 30))
    fields = {
        "title": list(range(100, 200)),
        "brand": [7],
        "colour": [8],
        "bullets": list(range(300, 500)),
        "description": list(range(600, 800)),
    }
    ids = encode(query, fields, separator_id=5, prefix_ids={"brand": [3], "colour": [4]})
    assert len(ids) == MAX_LEN
    # the layout: the start token, the whole query, a separator, the product, an end separator
    assert ids[0] == CLS_ID
    assert ids[1 : 1 + len(query)] == query
    assert ids[1 + len(query)] == SEP_ID
    assert ids[-1] == SEP_ID


def test_fields_appear_in_a_fixed_order_with_their_prefixes_and_separators() -> None:
    fields = {"title": [100, 101], "brand": [7], "colour": [], "bullets": [300], "description": []}
    ids = encode([10], fields, separator_id=5, prefix_ids={"brand": [3], "colour": [4]})
    # title | brand: B | bullets, a missing field leaves no trace
    assert ids == [CLS_ID, 10, SEP_ID, 100, 101, 5, 3, 7, 5, 300, SEP_ID]


@pytest.mark.parametrize("budget", [0, 1, 5, 33])
def test_a_tiny_budget_never_goes_negative(budget: int) -> None:
    lengths = {"title": 50, "brand": 3, "colour": 3, "bullets": 50, "description": 50}
    given = allocate(lengths, budget=budget, cost=COST)
    assert all(value >= 0 for value in given.values())
    spent = sum(given.values()) + sum(COST[f] + 1 for f in given if given[f]) - 1
    assert spent <= max(budget, 0) or sum(given.values()) == 0
