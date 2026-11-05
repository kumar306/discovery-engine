"""Tier 2 of the citation check: the judge port, the stub, the cache, the cap and the sample."""

import hashlib
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from eval.rag_claims import passages_of_prompt
from eval.rag_judge import (
    JUDGE_PROMPT_TEMPLATE,
    PROMPT_HASH,
    JudgeCache,
    JudgedClaim,
    JudgeIsAnswerer,
    JudgePrice,
    JudgeReply,
    JudgeRun,
    JudgeSettings,
    JudgeUnavailable,
    StubJudge,
    input_hash,
    judge_answers,
    render_judge_prompt,
    sample_records,
    summarize_judgements,
)
from services.rag.audit import AuditRecord
from tests.support.rag_records import a_chunk, a_recorded_answer

NIKE = a_chunk("a", "Nike Pegasus | Nike | blue\nweighs 8.5 oz with a 10 mm drop")
ADIDAS = a_chunk("b", "Adidas Ultraboost | Adidas | red\nvery soft foam, $120", doc_id="e")

# one dollar a token, so a call costs its tokens in dollars and a test can add them up
DOLLAR_A_TOKEN = JudgePrice(input_per_million=1_000_000.0, output_per_million=1_000_000.0)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("RAG_"):
            monkeypatch.delenv(name)


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[JudgeCache]:
    with JudgeCache(tmp_path / "judge.sqlite") as opened:
        yield opened


def cost_of(claim: str, passage: str) -> float:
    """What the stub judge charges for one pair: every byte of the prompt, and one word back."""
    return float(len(render_judge_prompt(claim, passage).encode()) + 1)


# ---- the prompt and the keys of the cache -----------------------------------------------------


def test_the_prompt_holds_the_claim_and_the_passage_between_fences() -> None:
    prompt = render_judge_prompt("Nike is light", "Nike Pegasus weighs 8.5 oz")
    assert "Nike is light" in prompt
    assert "Nike Pegasus weighs 8.5 oz" in prompt
    assert prompt.index("Nike is light") < prompt.index("Nike Pegasus weighs 8.5 oz")


def test_the_prompt_hash_is_the_sha256_of_the_template() -> None:
    assert hashlib.sha256(JUDGE_PROMPT_TEMPLATE.encode()).hexdigest() == PROMPT_HASH


def test_the_input_hash_does_not_confuse_where_the_claim_ends() -> None:
    assert input_hash("ab", "c") != input_hash("a", "bc")
    assert input_hash("a", "b") == input_hash("a", "b")


# ---- the stub judge ---------------------------------------------------------------------------


def test_the_stub_supports_a_claim_whose_long_words_are_all_in_the_passage() -> None:
    reply = StubJudge().judge("Pegasus weighs 8.5", "Nike Pegasus weighs 8.5 oz")
    assert reply.verdict == "supported"


def test_the_stub_rejects_a_claim_with_a_long_word_that_the_passage_lacks() -> None:
    reply = StubJudge().judge("Pegasus glides", "Nike Pegasus weighs 8.5 oz")
    assert reply.verdict == "not_supported"


def test_the_stub_reports_every_byte_of_the_prompt_as_a_token_and_one_word_back() -> None:
    reply = StubJudge().judge("Pegasus weighs", "Nike Pegasus weighs 8.5 oz")
    prompt = render_judge_prompt("Pegasus weighs", "Nike Pegasus weighs 8.5 oz")
    assert reply.input_tokens == len(prompt.encode())
    assert reply.output_tokens == 1


def test_the_stub_can_be_told_to_fail() -> None:
    with pytest.raises(JudgeUnavailable):
        StubJudge(fail=True).judge("claim", "passage")


def test_the_stub_remembers_the_pairs_it_was_asked_about() -> None:
    judge = StubJudge()
    judge.judge("first claim", "first passage")
    judge.judge("second claim", "second passage")
    assert judge.pairs_received == [
        ("first claim", "first passage"),
        ("second claim", "second passage"),
    ]


# ---- the cache --------------------------------------------------------------------------------


def test_the_cache_returns_what_was_put_and_none_for_a_miss(cache: JudgeCache) -> None:
    reply = JudgeReply(verdict="supported", input_tokens=120, output_tokens=1)
    assert cache.get("judge-a", "p1", "i1") is None
    cache.put("judge-a", "p1", "i1", reply)
    assert cache.get("judge-a", "p1", "i1") == reply


@pytest.mark.parametrize(
    ("model", "prompt", "inputs"),
    [("judge-b", "p1", "i1"), ("judge-a", "p2", "i1"), ("judge-a", "p1", "i2")],
)
def test_the_cache_key_has_three_parts_and_any_other_part_is_a_miss(
    cache: JudgeCache, model: str, prompt: str, inputs: str
) -> None:
    cache.put(
        "judge-a", "p1", "i1", JudgeReply(verdict="supported", input_tokens=1, output_tokens=1)
    )
    assert cache.get(model, prompt, inputs) is None


def test_the_cache_replaces_an_entry_with_the_same_key(cache: JudgeCache) -> None:
    cache.put("m", "p", "i", JudgeReply(verdict="supported", input_tokens=1, output_tokens=1))
    newer = JudgeReply(verdict="not_supported", input_tokens=2, output_tokens=1)
    cache.put("m", "p", "i", newer)
    assert cache.get("m", "p", "i") == newer


def test_the_cache_survives_closing_and_opening_the_file(tmp_path: Path) -> None:
    reply = JudgeReply(verdict="not_supported", input_tokens=7, output_tokens=1)
    with JudgeCache(tmp_path / "again.sqlite") as first:
        first.put("m", "p", "i", reply)
    with JudgeCache(tmp_path / "again.sqlite") as second:
        assert second.get("m", "p", "i") == reply


def test_a_reply_cannot_have_a_negative_token_count_or_an_unknown_verdict() -> None:
    with pytest.raises(ValidationError):
        JudgeReply(verdict="supported", input_tokens=-1, output_tokens=1)
    with pytest.raises(ValidationError):
        JudgeReply(verdict="maybe", input_tokens=1, output_tokens=1)  # type: ignore[arg-type]


# ---- the sample -------------------------------------------------------------------------------


def records_named(count: int) -> list[AuditRecord]:
    return [
        a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id=f"r-{n}") for n in range(count)
    ]


def test_the_same_seed_picks_the_same_answers_whatever_the_order_of_the_input() -> None:
    records = records_named(30)
    first = sample_records(records, 10, seed=7)
    second = sample_records(list(reversed(records)), 10, seed=7)
    assert [r.request_id for r in first] == [r.request_id for r in second]
    assert len(first) == 10


def test_another_seed_picks_other_answers() -> None:
    records = records_named(30)
    first = {r.request_id for r in sample_records(records, 10, seed=1)}
    second = {r.request_id for r in sample_records(records, 10, seed=2)}
    assert first != second


def test_a_sample_larger_than_the_records_is_all_of_them_and_zero_is_none() -> None:
    records = records_named(5)
    assert len(sample_records(records, 50, seed=1)) == 5
    assert sample_records(records, 0, seed=1) == []


def test_a_negative_sample_size_is_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        sample_records(records_named(3), -1, seed=1)


# ---- the settings -----------------------------------------------------------------------------


def test_the_judge_may_spend_nothing_unless_the_owner_sets_a_cap() -> None:
    assert JudgeSettings().max_spend == 0.0


def test_the_cap_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_JUDGE_MAX_SPEND", "2.5")
    assert JudgeSettings().max_spend == 2.5


@pytest.mark.parametrize("bad", ["-1", "inf", "nan"])
def test_a_cap_that_is_negative_or_not_a_number_is_refused(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    monkeypatch.setenv("RAG_JUDGE_MAX_SPEND", bad)
    with pytest.raises(ValidationError):
        JudgeSettings()


# ---- judging the answers ----------------------------------------------------------------------

ONE_ANSWER = "Pegasus weighs [1]. Pegasus drop [1]. Pegasus cushions [1]."


def test_each_claim_is_asked_about_its_own_passage_and_the_verdicts_are_kept(
    cache: JudgeCache,
) -> None:
    judge = StubJudge()
    run = judge_answers([a_recorded_answer([NIKE], ONE_ANSWER)], judge, cache, max_spend=0.0)
    assert [(c.text, c.verdict) for c in run.claims] == [
        ("Pegasus weighs", "supported"),
        ("Pegasus drop", "supported"),
        ("Pegasus cushions", "not_supported"),
    ]
    assert [pair[0] for pair in judge.pairs_received] == [
        "Pegasus weighs",
        "Pegasus drop",
        "Pegasus cushions",
    ]
    assert (run.answers, run.calls, run.cache_hits, run.failures, run.unusable) == (1, 3, 0, 0, 0)
    assert run.stopped == "finished"
    assert run.model_id == "stub-judge"
    assert run.prompt_hash == PROMPT_HASH


def test_a_claim_with_no_number_and_no_name_is_still_judged(cache: JudgeCache) -> None:
    judge = StubJudge()
    run = judge_answers([a_recorded_answer([NIKE], "Very light [1].")], judge, cache, 0.0)
    assert len(run.claims) == 1
    assert len(judge.pairs_received) == 1


def test_markers_side_by_side_stop_at_the_first_passage_that_supports_the_claim(
    cache: JudgeCache,
) -> None:
    judge = StubJudge()
    record = a_recorded_answer([NIKE, ADIDAS], "Pegasus weighs [1][2].")
    run = judge_answers([record], judge, cache, max_spend=0.0)
    assert run.claims[0].verdict == "supported"
    assert run.claims[0].cited == (1, 2)
    assert len(judge.pairs_received) == 1


def test_markers_side_by_side_ask_the_second_passage_when_the_first_does_not_support(
    cache: JudgeCache,
) -> None:
    judge = StubJudge()
    record = a_recorded_answer([NIKE, ADIDAS], "Ultraboost foam [1][2].")
    run = judge_answers([record], judge, cache, max_spend=0.0)
    assert run.claims[0].verdict == "supported"
    assert len(judge.pairs_received) == 2


def test_a_claim_that_no_cited_passage_supports_is_not_supported(cache: JudgeCache) -> None:
    judge = StubJudge()
    record = a_recorded_answer([NIKE, ADIDAS], "Pegasus glides [1][2].")
    run = judge_answers([record], judge, cache, max_spend=0.0)
    assert run.claims[0].verdict == "not_supported"
    assert len(judge.pairs_received) == 2


def test_a_second_run_over_the_same_answers_costs_no_call(cache: JudgeCache) -> None:
    records = [a_recorded_answer([NIKE], ONE_ANSWER)]
    first = judge_answers(records, StubJudge(price=DOLLAR_A_TOKEN), cache, max_spend=10_000.0)
    second_judge = StubJudge(price=DOLLAR_A_TOKEN)
    second = judge_answers(records, second_judge, cache, max_spend=0.0)
    assert first.calls == 3
    assert (second.calls, second.cache_hits, second.spent) == (0, 3, 0.0)
    assert second_judge.pairs_received == []
    assert [c.verdict for c in second.claims] == [c.verdict for c in first.claims]
    assert second.stopped == "finished"


def test_a_cached_verdict_of_one_judge_model_is_not_used_for_another(cache: JudgeCache) -> None:
    records = [a_recorded_answer([NIKE], "Pegasus weighs [1].")]
    judge_answers(records, StubJudge(model_id="judge-a"), cache, max_spend=0.0)
    other = StubJudge(model_id="judge-b")
    run = judge_answers(records, other, cache, max_spend=0.0)
    assert (run.calls, run.cache_hits) == (1, 0)


def test_the_money_spent_is_the_tokens_times_the_price(cache: JudgeCache) -> None:
    record = a_recorded_answer([NIKE], "Pegasus weighs [1].")
    run = judge_answers([record], StubJudge(price=DOLLAR_A_TOKEN), cache, max_spend=10_000.0)
    passage = passages_of_prompt(record.prompt or "", 1)[1]
    assert run.spent == pytest.approx(cost_of("Pegasus weighs", passage))


def test_a_call_that_might_go_over_the_cap_is_never_made(cache: JudgeCache) -> None:
    record = a_recorded_answer([NIKE], ONE_ANSWER)
    passage = passages_of_prompt(record.prompt or "", 1)[1]
    # the cap pays for exactly the first two calls
    cap = cost_of("Pegasus weighs", passage) + cost_of("Pegasus drop", passage)
    judge = StubJudge(price=DOLLAR_A_TOKEN)
    run = judge_answers([record], judge, cache, max_spend=cap)
    assert run.stopped == "spend_cap"
    assert run.calls == 2
    assert run.spent <= cap
    assert [c.verdict for c in run.claims] == ["supported", "supported", "unjudged"]


def test_a_cap_of_zero_stops_a_judge_that_costs_money_before_its_first_call(
    cache: JudgeCache,
) -> None:
    judge = StubJudge(price=DOLLAR_A_TOKEN)
    run = judge_answers([a_recorded_answer([NIKE], ONE_ANSWER)], judge, cache, max_spend=0.0)
    assert (run.calls, run.spent, run.stopped) == (0, 0.0, "spend_cap")
    assert judge.pairs_received == []


def test_the_answers_after_the_stop_are_not_looked_at(cache: JudgeCache) -> None:
    records = records_named(3)
    run = judge_answers(records, StubJudge(price=DOLLAR_A_TOKEN), cache, max_spend=0.0)
    assert run.stopped == "spend_cap"
    assert run.answers == 1


def test_an_answer_in_the_cache_is_served_after_the_cap_is_reached(cache: JudgeCache) -> None:
    first = a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id="r-1")
    second = a_recorded_answer([NIKE], "Pegasus cushions [1].", request_id="r-2")
    judge_answers([first], StubJudge(price=DOLLAR_A_TOKEN), cache, max_spend=10_000.0)
    run = judge_answers([first, second], StubJudge(price=DOLLAR_A_TOKEN), cache, max_spend=0.0)
    assert run.cache_hits == 1
    assert run.claims[0].verdict == "supported"
    assert run.claims[1].verdict == "unjudged"
    assert run.stopped == "spend_cap"


def test_a_judge_that_fails_leaves_the_claim_unjudged_and_the_run_goes_on(
    cache: JudgeCache,
) -> None:
    record = a_recorded_answer([NIKE], ONE_ANSWER)
    run = judge_answers([record], StubJudge(fail=True), cache, max_spend=0.0)
    assert [c.verdict for c in run.claims] == ["unjudged", "unjudged", "unjudged"]
    assert (run.calls, run.failures, run.spent, run.stopped) == (0, 3, 0.0, "finished")


def test_a_failed_call_is_not_cached_so_the_next_run_asks_again(cache: JudgeCache) -> None:
    record = a_recorded_answer([NIKE], "Pegasus weighs [1].")
    judge_answers([record], StubJudge(fail=True), cache, max_spend=0.0)
    run = judge_answers([record], StubJudge(), cache, max_spend=0.0)
    assert (run.calls, run.cache_hits) == (1, 0)


def test_a_judge_that_is_the_model_that_answered_is_refused_before_any_call(
    cache: JudgeCache,
) -> None:
    record = a_recorded_answer([NIKE], "Pegasus weighs [1].", llm_model_id="the-model")
    judge = StubJudge(model_id="the-model")
    with pytest.raises(JudgeIsAnswerer):
        judge_answers([record], judge, cache, max_spend=0.0)
    assert judge.pairs_received == []


def test_a_record_that_cannot_be_read_is_counted_and_the_others_are_judged(
    cache: JudgeCache,
) -> None:
    no_model_call = a_recorded_answer([NIKE], None, request_id="r-1", with_prompt=False)
    broken = a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id="r-2").model_copy(
        update={"prompt": "no passages block at all"}
    )
    good = a_recorded_answer([NIKE], "Pegasus weighs [1].", request_id="r-3")
    run = judge_answers([no_model_call, broken, good], StubJudge(), cache, max_spend=0.0)
    assert (run.unusable, run.answers) == (2, 1)
    assert [c.request_id for c in run.claims] == ["r-3"]


def test_a_marker_with_no_text_before_or_after_makes_no_claim_to_judge(cache: JudgeCache) -> None:
    judge = StubJudge()
    run = judge_answers([a_recorded_answer([NIKE], "[1]")], judge, cache, max_spend=0.0)
    assert run.claims == ()
    assert judge.pairs_received == []


# ---- the summary and its interval -------------------------------------------------------------


def a_run(*answers: tuple[int, int, int]) -> JudgeRun:
    """A run whose answers have (supported, not supported, unjudged) claims, built by hand."""
    claims: list[JudgedClaim] = []
    for index, (supported, not_supported, unjudged) in enumerate(answers):
        claims += [JudgedClaim(f"r-{index}", "c", (1,), "supported")] * supported
        claims += [JudgedClaim(f"r-{index}", "c", (1,), "not_supported")] * not_supported
        claims += [JudgedClaim(f"r-{index}", "c", (1,), "unjudged")] * unjudged
    return JudgeRun(
        model_id="m",
        prompt_hash="p",
        answers=len(answers),
        unusable=0,
        claims=tuple(claims),
        calls=0,
        cache_hits=0,
        failures=0,
        spent=0.0,
        stopped="finished",
    )


def test_the_summary_counts_the_verdicts_and_leaves_unjudged_claims_out_of_the_rate() -> None:
    summary = summarize_judgements(a_run((3, 1, 0), (2, 0, 4)), resamples=200, seed=1)
    assert (summary.claims, summary.supported, summary.not_supported, summary.unjudged) == (
        10,
        5,
        1,
        4,
    )
    assert summary.supported_rate == pytest.approx(5 / 6)


def test_the_same_seed_gives_the_same_interval_inside_zero_and_one() -> None:
    run = a_run((3, 1, 0), (2, 0, 0), (1, 2, 0), (0, 3, 0), (4, 0, 0))
    first = summarize_judgements(run, resamples=500, seed=3)
    second = summarize_judgements(run, resamples=500, seed=3)
    assert first == second
    assert first.low is not None
    assert first.high is not None
    assert 0.0 <= first.low <= first.high <= 1.0


def test_answers_that_are_all_supported_have_a_flat_interval_at_one() -> None:
    summary = summarize_judgements(a_run((2, 0, 0), (3, 0, 0)), resamples=100, seed=1)
    assert (summary.supported_rate, summary.low, summary.high) == (1.0, 1.0, 1.0)


def test_answers_that_differ_a_lot_have_a_wide_interval() -> None:
    run = a_run((5, 0, 0), (0, 5, 0), (5, 0, 0), (0, 5, 0))
    summary = summarize_judgements(run, resamples=500, seed=1)
    assert summary.low is not None
    assert summary.high is not None
    assert summary.high - summary.low > 0.3


def test_nothing_decided_gives_no_rate_and_no_interval() -> None:
    summary = summarize_judgements(a_run((0, 0, 3)), resamples=100, seed=1)
    assert (summary.supported_rate, summary.low, summary.high) == (None, None, None)
    empty = summarize_judgements(a_run(), resamples=100, seed=1)
    assert (empty.claims, empty.supported_rate) == (0, None)


def test_the_interval_refuses_no_resamples_and_a_confidence_outside_zero_and_one() -> None:
    with pytest.raises(ValueError, match="resample"):
        summarize_judgements(a_run((1, 0, 0)), resamples=0, seed=1)
    with pytest.raises(ValueError, match="confidence"):
        summarize_judgements(a_run((1, 0, 0)), resamples=10, seed=1, confidence=1.0)
