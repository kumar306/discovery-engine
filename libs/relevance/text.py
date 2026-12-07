"""The relevance model's input, built exactly as in its training (DeBERTa-v3-base, ESCI classes).

One input is token ids, never a re-tokenised string:
  [CLS] query [SEP] title | brand: B | colour: C | bullets | description [SEP]
The query is never cut. The product fields share what is left of MAX_LEN tokens (the query, the
separators, the field prefixes and the special tokens all count). Identity first: the title gets up
to 64 tokens, then brand (12) and colour (16), then the bullets, then the description, and anything
left goes back to the title. A change here changes what the model sees, so it is a model change.
"""

import html
import re

# the training length and the special tokens of the DeBERTa-v3 vocabulary; the loader checks the two
# ids against the tokenizer it reads
MAX_LEN = 128
CLS_ID, SEP_ID = 1, 2
SPECIAL_TOKENS = 3
# the serving contract for the query: in training every pair left at least 32 tokens for the
# product after the query (measured: no row had fewer; the longest training query was 35 tokens),
# so a longer query is refused, never cut, because the model never saw a cut query
MIN_PRODUCT_TOKENS = 32
MAX_QUERY_TOKENS = MAX_LEN - SPECIAL_TOKENS - MIN_PRODUCT_TOKENS

FIELDS = ("title", "brand", "colour", "bullets", "description")
PREFIX = {"title": "", "brand": "brand:", "colour": "colour:", "bullets": "", "description": ""}
SEPARATOR = "|"
# the order fields are given tokens, with a cap or None for no cap; the title comes twice, the
# second time it takes whatever is left
ORDER: tuple[tuple[str, int | None], ...] = (
    ("title", 64),
    ("brand", 12),
    ("colour", 16),
    ("bullets", None),
    ("description", None),
    ("title", None),
)
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def clean(field: str, value: object) -> str:
    """Empty when missing. The description loses html entities and tags. Whitespace collapsed."""
    # missing: None, or a float NaN from a parquet reader; str(NaN) would put nan in the input
    if value is None or (isinstance(value, float) and value != value):
        return ""
    text = str(value)
    if field == "description":
        text = _TAG.sub(" ", html.unescape(text))
    return _SPACE.sub(" ", text).strip()


def allocate(lengths: dict[str, int], budget: int, cost: dict[str, int]) -> dict[str, int]:
    """Tokens given to each field. lengths: each field's own token count (0 is missing). budget:
    MAX_LEN minus the special tokens and the query. cost: the tokens a field adds once it gets
    any (its prefix, plus one separator unless it is the first piece). Same inputs, same output."""
    given = dict.fromkeys(FIELDS, 0)
    left = budget
    started = False
    for field, cap in ORDER:
        need = lengths.get(field, 0) - given[field]
        if need <= 0 or left <= 0:
            continue
        # the prefix and separator are paid once, when the field gets its first token
        overhead = 0 if given[field] else cost[field] + (1 if started else 0)
        room = left - overhead
        if room <= 0:
            continue
        take = min(need, room) if cap is None else min(need, room, max(cap - given[field], 0))
        if take <= 0:
            continue
        given[field] += take
        left -= take + overhead
        started = True
    return given


def encode(
    query_ids: list[int],
    field_ids: dict[str, list[int]],
    separator_id: int,
    prefix_ids: dict[str, list[int]],
) -> list[int]:
    """One model input. field_ids: each field's own token ids, no special tokens. prefix_ids: the
    tokens of "brand:" and "colour:". Never longer than MAX_LEN."""
    cost = {field: len(prefix_ids.get(field, [])) for field in FIELDS}
    budget = MAX_LEN - SPECIAL_TOKENS - len(query_ids)
    given = allocate({field: len(field_ids[field]) for field in FIELDS}, budget, cost)
    product: list[int] = []
    # the layout order is fixed, the allocation only decides how many tokens each field gets
    for field in FIELDS:
        if given[field] == 0:
            continue
        if product:
            product.append(separator_id)
        product += prefix_ids.get(field, []) + field_ids[field][: given[field]]
    ids = [CLS_ID, *query_ids, SEP_ID, *product, SEP_ID]
    assert len(ids) <= MAX_LEN, (len(ids), MAX_LEN)
    return ids
